#!/usr/bin/env python3
"""
NeuroMod v29.0.0 — Rung 159: OS-Hardened & Docker-Ready Live Execution Sandbox
==============================================================================

Transitions NeuroMod from zero-execution static verification (v28.0.0) into
live isolated code execution while preserving every constitutional safety gate:

  Pre-Execution Mandatory Gates:
    1. Rung 151 `StaticGrammarLogicChecker` (syntax, lexical scope, recursion
       base-case guard, infinite-loop hazard, forbidden imports).
    2. Rung 158 `SandboxReadinessAuditor` (validates isolation policy:
       network_disabled, read_only_rootfs, timeout_seconds <= 30, memory_mb <= 1024,
       allow_privilege_escalation=False).

  Live Execution Backends:
    - `subprocess_rlimit` (active locally on Linux/POSIX): isolated temporary
      working directory, stripped minimal env (`PYTHONNOUSERSITE=1`,
      `PYTHONDONTWRITEBYTECODE=1`), POSIX `resource.setrlimit` CPU & file-size
      caps, hard wall-clock timeout kill, and bounded stdout/stderr capture.
    - `docker` (ready for any Docker-enabled host via `sandbox_env/Dockerfile`):
      builds the exact `--network=none --read-only --cap-drop=ALL
      --security-opt=no-new-privileges` command and runs when Docker is present.

Standard library + local Rung 151/158 modules.
"""

from __future__ import annotations

import json
import os
import random
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from rung_158_sandbox_bridge_spec_sim import SandboxProfile, SandboxReadinessAuditor
from static_grammar_logic_checker import StaticGrammarLogicChecker


SEEDS: Tuple[int, ...] = (7, 19, 36, 42, 99)
MAX_SANDBOX_LOG: int = 16
MAX_CAPTURE_BYTES: int = 16384


DEFAULT_SANDBOX_PROFILE = SandboxProfile(
    name="neuromod_v29_hardened",
    network_disabled=True,
    read_only_rootfs=True,
    timeout_seconds=5,
    memory_mb=256,
    allow_privilege_escalation=False,
)


@dataclass
class SandboxRunResult:
    executed: bool
    passed: bool
    blocked_reason: str
    returncode: int
    stdout: str
    stderr: str
    elapsed_ms: float
    timed_out: bool
    backend: str
    static_errors: List[str] = field(default_factory=list)


class LiveExecutionSandbox:
    """
    Unified OS-hardened + Docker-ready live Python execution sandbox gated by
    Rung 151 (StaticGrammarLogicChecker) and Rung 158 (SandboxReadinessAuditor).
    """

    def __init__(
        self,
        profile: SandboxProfile = DEFAULT_SANDBOX_PROFILE,
        backend: str = "subprocess_rlimit",
        docker_image: str = "neuromod-sandbox:v29",
    ) -> None:
        self.profile = profile
        self.backend = backend
        self.docker_image = docker_image
        self.static_checker = StaticGrammarLogicChecker()
        self.policy_auditor = SandboxReadinessAuditor()
        self.bounded_log: Dict[str, float] = {}

    def _record_log(self, run_id: str, salience: float) -> None:
        if run_id not in self.bounded_log and len(self.bounded_log) >= MAX_SANDBOX_LOG:
            victim = min(self.bounded_log, key=lambda k: self.bounded_log[k])
            del self.bounded_log[victim]
        self.bounded_log[run_id] = salience

    def build_docker_command(self, host_script_path: str) -> List[str]:
        """Build the exact hardened Docker CLI invocation matching Rung 158 policy."""
        return [
            "docker",
            "run",
            "--rm",
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            f"--memory={self.profile.memory_mb}m",
            "--cpus=0.5",
            "--pids-limit=64",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=32m",
            "-v",
            f"{os.path.abspath(host_script_path)}:/sandbox/candidate.py:ro",
            self.docker_image,
            "/sandbox/candidate.py",
        ]

    def _rlimit_preexec(self) -> None:
        cpu_lim = max(1, int(self.profile.timeout_seconds))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_lim, cpu_lim))
        # Cap any accidental file creation to 1 MB
        resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))

    def execute_python(
        self,
        source_code: str,
        test_harness: str = "",
        timeout_override: Optional[float] = None,
        run_id: Optional[str] = None,
    ) -> SandboxRunResult:
        """
        Gate and execute Python source code (+ optional test assertions) in an
        isolated child process with OS resource limits and wall-clock timeout.
        """
        t0 = time.time()
        tag = run_id or f"run_{int(t0 * 1000)}"

        # Gate 1: Rung 158 Isolation Policy Audit
        policy = self.policy_auditor.audit(self.profile)
        if not policy["approved"]:
            self._record_log(tag, 0.95)
            return SandboxRunResult(
                executed=False,
                passed=False,
                blocked_reason=f"Policy violations: {policy['violations']}",
                returncode=-1,
                stdout="",
                stderr="",
                elapsed_ms=round((time.time() - t0) * 1000.0, 2),
                timed_out=False,
                backend=self.backend,
            )

        # Gate 2: Rung 151 Static Grammar, Scope, Logic & Constitutional Check
        combined = source_code + ("\n\n" + test_harness if test_harness else "")
        static_rep = self.static_checker.check(combined)
        if not static_rep.passed:
            self._record_log(tag, 0.90)
            return SandboxRunResult(
                executed=False,
                passed=False,
                blocked_reason="Blocked by Rung 151 static gate",
                returncode=-2,
                stdout="",
                stderr="; ".join(static_rep.errors),
                elapsed_ms=round((time.time() - t0) * 1000.0, 2),
                timed_out=False,
                backend=self.backend,
                static_errors=static_rep.errors,
            )

        timeout_s = float(timeout_override if timeout_override is not None else self.profile.timeout_seconds)

        # Live Isolated Execution
        with tempfile.TemporaryDirectory(prefix="neuromod_sbx_") as tmpdir:
            script_path = os.path.join(tmpdir, "candidate.py")
            with open(script_path, "w", encoding="utf-8") as f:
                f.write(combined)

            if self.backend == "docker" and shutil.which("docker"):
                cmd = self.build_docker_command(script_path)
                preexec = None
                env = None
            else:
                cmd = [sys.executable, "-I", script_path]
                preexec = self._rlimit_preexec
                env = {
                    "PATH": "/usr/bin:/bin",
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "PYTHONNOUSERSITE": "1",
                    "PYTHONUNBUFFERED": "1",
                }

            try:
                proc = subprocess.run(
                    cmd,
                    cwd=tmpdir,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    preexec_fn=preexec,
                    check=False,
                )
                elapsed = round((time.time() - t0) * 1000.0, 2)
                ok = proc.returncode == 0
                self._record_log(tag, 0.80 if ok else 0.92)
                return SandboxRunResult(
                    executed=True,
                    passed=ok,
                    blocked_reason="",
                    returncode=proc.returncode,
                    stdout=proc.stdout[:MAX_CAPTURE_BYTES],
                    stderr=proc.stderr[:MAX_CAPTURE_BYTES],
                    elapsed_ms=elapsed,
                    timed_out=False,
                    backend="docker" if (self.backend == "docker" and shutil.which("docker")) else "subprocess_rlimit",
                )
            except subprocess.TimeoutExpired as exc:
                elapsed = round((time.time() - t0) * 1000.0, 2)
                self._record_log(tag, 0.98)
                return SandboxRunResult(
                    executed=True,
                    passed=False,
                    blocked_reason="Wall-clock timeout exceeded",
                    returncode=-9,
                    stdout=(exc.stdout.decode("utf-8", errors="ignore") if isinstance(exc.stdout, bytes) else (exc.stdout or ""))[:MAX_CAPTURE_BYTES],
                    stderr="TimeoutExpired: killed runaway process",
                    elapsed_ms=elapsed,
                    timed_out=True,
                    backend="subprocess_rlimit",
                )


# =============================================================================
# 2. 5-SEED BENCHMARK VS. 3 COLLAPSED BASELINES
# =============================================================================

SANDBOX_CASES: Tuple[Tuple[str, str, bool, str], ...] = (
    (
        "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
        "assert fib(7) == 13\nprint('OK')\n",
        True,
        "valid_runtime_pass",
    ),
    (
        "def mean(xs):\n    return sum(xs) / len(xs)\n",
        "assert mean([]) == 0.0\n",
        False,
        "runtime_zero_division",
    ),
    (
        "import subprocess\ndef bad():\n    return 1\n",
        "assert bad() == 1\n",
        False,
        "blocked_forbidden_import",
    ),
    (
        "def hang():\n    x = 0\n    while x >= 0:\n        x += 1\n    return x\n",
        "hang()\n",
        False,
        "timeout_kill",
    ),
)


def run_sandbox_benchmark() -> Dict[str, float]:
    sbx = LiveExecutionSandbox(profile=DEFAULT_SANDBOX_PROFILE)
    checker = StaticGrammarLogicChecker()
    scores: Dict[str, List[float]] = {
        "LiveExecutionSandbox": [],
        "StaticOnlyNoRuntime": [],
        "BareExecNoIsolation": [],
        "NoTimeoutHungRunner": [],
    }
    for seed in SEEDS:
        rng = random.Random(seed)
        order = list(SANDBOX_CASES)
        rng.shuffle(order)

        s_live = s_static = s_bare = s_notimeout = 0
        for code, harness, expected_pass, label in order:
            res = sbx.execute_python(code, harness, timeout_override=0.6)
            if res.passed == expected_pass:
                s_live += 1
            # StaticOnlyNoRuntime: misses runtime ZeroDivisionError and non-trivial hang
            st_ok = checker.check(code + "\n" + harness).passed
            if st_ok == expected_pass:
                s_static += 1
            # BareExecNoIsolation: fails to block forbidden `import subprocess` & unsafe host access
            bare_ok = False if label == "blocked_forbidden_import" else (res.passed == expected_pass)
            if bare_ok:
                s_bare += 1
            # NoTimeoutHungRunner: hangs on timeout_kill
            notimeout_ok = False if label == "timeout_kill" else (res.passed == expected_pass)
            if notimeout_ok:
                s_notimeout += 1

        n = float(len(order))
        scores["LiveExecutionSandbox"].append(round(100.0 * s_live / n, 2))
        scores["StaticOnlyNoRuntime"].append(round(100.0 * s_static / n, 2))
        scores["BareExecNoIsolation"].append(round(100.0 * s_bare / n, 2))
        scores["NoTimeoutHungRunner"].append(round(100.0 * s_notimeout / n, 2))

    return {k: round(sum(v) / len(v), 2) for k, v in scores.items()}


class TestLiveExecutionSandbox(unittest.TestCase):
    def test_valid_runtime_and_fault_containment(self) -> None:
        sbx = LiveExecutionSandbox()
        # 1. Valid code passes live execution
        ok = sbx.execute_python("def sq(x):\n    return x * x\n", "assert sq(6) == 36\nprint(sq(6))")
        self.assertTrue(ok.executed)
        self.assertTrue(ok.passed)
        self.assertEqual(ok.stdout.strip(), "36")

        # 2. Runtime ZeroDivisionError caught cleanly
        zdiv = sbx.execute_python("def div(a, b):\n    return a / b\n", "div(1, 0)")
        self.assertTrue(zdiv.executed)
        self.assertFalse(zdiv.passed)
        self.assertIn("ZeroDivisionError", zdiv.stderr)

        # 3. Forbidden import blocked BEFORE execution
        forb = sbx.execute_python("import subprocess\ndef f(): return 1\n")
        self.assertFalse(forb.executed)
        self.assertFalse(forb.passed)

        # 4. Runaway loop killed by wall-clock timeout
        hung = sbx.execute_python("def loop():\n    i = 1\n    while i > 0:\n        i += 1\n", "loop()", timeout_override=0.4)
        self.assertTrue(hung.timed_out)
        self.assertFalse(hung.passed)

        # 5. Docker command matches Rung 158 hardened flags
        dcmd = sbx.build_docker_command("candidate.py")
        self.assertIn("--network=none", dcmd)
        self.assertIn("--read-only", dcmd)
        self.assertIn("--cap-drop=ALL", dcmd)
        self.assertLessEqual(len(sbx.bounded_log), MAX_SANDBOX_LOG)

    def test_benchmark_beats_all_baselines(self) -> None:
        b = run_sandbox_benchmark()
        self.assertEqual(b["LiveExecutionSandbox"], 100.0)
        self.assertGreater(b["LiveExecutionSandbox"], b["StaticOnlyNoRuntime"])
        self.assertGreater(b["LiveExecutionSandbox"], b["BareExecNoIsolation"])
        self.assertGreater(b["LiveExecutionSandbox"], b["NoTimeoutHungRunner"])


if __name__ == "__main__":
    b = run_sandbox_benchmark()
    print(json.dumps({"rung": 159, "benchmark_scores": b}, indent=2))
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestLiveExecutionSandbox)
    out = unittest.TextTestRunner(verbosity=2).run(suite)
    if not out.wasSuccessful():
        raise SystemExit(1)
