from __future__ import annotations

import os
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from architecture_mutator import ArchitectureMutator, load_blueprint, save_blueprint
from fractal_blueprint import compile_blueprint
from fractal_hardened import ThreadSafeScratchpad
from fractal_registry import ModuleRegistry, ObservedModule, TelemetryLedger
from fractal_ummi_v2 import Budget, Manifest, Request, Response, UMMIModule
from order1_substrate import BackendProfile, BackendResult, CallableBackend, SwappableOrder1Module


# =============================================================================
# 1. CANARY METRICS & DECISION RECORD
# =============================================================================

@dataclass(frozen=True)
class CanaryDecision:
    outcome: str  # "evaluating" | "promoted" | "rolled_back"
    trials: int
    reason: str
    incumbent_metrics: Dict[str, float] = field(default_factory=dict)
    candidate_metrics: Dict[str, float] = field(default_factory=dict)


@dataclass
class _ArmStats:
    calls: int = 0
    errors: int = 0
    total_ms: float = 0.0
    total_conf: float = 0.0
    total_tokens: int = 0

    def record(self, res: Response) -> None:
        self.calls += 1
        if res.status != "ok":
            self.errors += 1
        self.total_ms += res.latency_ms
        self.total_conf += res.confidence
        self.total_tokens += res.tokens_used

    def summary(self) -> Dict[str, float]:
        if self.calls == 0:
            return {"calls": 0, "error_rate": 0.0, "avg_ms": 0.0, "avg_conf": 0.0, "avg_tokens": 0.0}
        return {
            "calls": float(self.calls),
            "error_rate": round(self.errors / self.calls, 3),
            "avg_ms": round(self.total_ms / self.calls, 1),
            "avg_conf": round(self.total_conf / self.calls, 3),
            "avg_tokens": round(self.total_tokens / self.calls, 1),
        }


# =============================================================================
# 2. CANARY SHADOW DEPLOYMENT (UMMI-Compliant A/B Gate + Auto-Rollback)
# =============================================================================

class CanaryDeployment(UMMIModule):
    """
    Transparent UMMI wrapper that runs a mutated candidate architecture in
    isolated shadow mode alongside the live incumbent.

    - During evaluation: serves incumbent to caller, runs candidate in parallel
      on an isolated scratchpad so candidate cannot corrupt live state.
    - At `min_trials`: automatically promotes candidate (and persists its JSON
      blueprint if `blueprint_path` is provided) only if it strictly improves
      latency or confidence without regressing reliability; otherwise rolls back.
    """

    def __init__(
        self,
        incumbent: UMMIModule,
        candidate: UMMIModule,
        scratchpad: ThreadSafeScratchpad,
        candidate_blueprint: Optional[Dict[str, Any]] = None,
        blueprint_path: Optional[str] = None,
        min_trials: int = 5,
        min_latency_reduction: float = 0.20,
        min_conf_gain: float = 0.05,
        max_conf_regression: float = 0.03,
        max_error_rate: float = 0.10,
    ) -> None:
        super().__init__(incumbent.manifest, scratchpad)
        self._lock = threading.RLock()
        self._incumbent = incumbent
        self._candidate: Optional[UMMIModule] = candidate
        self._active: UMMIModule = incumbent
        self._candidate_blueprint = candidate_blueprint
        self._blueprint_path = blueprint_path

        self.min_trials = min_trials
        self.min_latency_reduction = min_latency_reduction
        self.min_conf_gain = min_conf_gain
        self.max_conf_regression = max_conf_regression
        self.max_error_rate = max_error_rate

        self._inc_stats = _ArmStats()
        self._cand_stats = _ArmStats()
        self._state = "evaluating"  # "evaluating" | "promoted" | "rolled_back"
        self._decision = CanaryDecision(
            outcome="evaluating",
            trials=0,
            reason=f"Collecting shadow trials (0/{min_trials}).",
        )

    @property
    def decision(self) -> CanaryDecision:
        with self._lock:
            return self._decision

    @property
    def active_module(self) -> UMMIModule:
        with self._lock:
            return self._active

    def _evaluate_locked(self) -> None:
        inc = self._inc_stats.summary()
        cand = self._cand_stats.summary()
        trials = int(inc["calls"])

        if trials < self.min_trials:
            self._decision = CanaryDecision(
                outcome="evaluating",
                trials=trials,
                reason=f"Collecting shadow trials ({trials}/{self.min_trials}).",
                incumbent_metrics=inc,
                candidate_metrics=cand,
            )
            return

        # Gate 1: Safety / no reliability regression
        error_ok = cand["error_rate"] <= max(inc["error_rate"], self.max_error_rate)
        conf_no_regress = cand["avg_conf"] >= (inc["avg_conf"] - self.max_conf_regression)

        # Gate 2: Must deliver a concrete win (faster OR more confident)
        faster_enough = inc["avg_ms"] > 0 and cand["avg_ms"] <= inc["avg_ms"] * (1.0 - self.min_latency_reduction)
        more_confident = cand["avg_conf"] >= (inc["avg_conf"] + self.min_conf_gain)

        if error_ok and conf_no_regress and (faster_enough or more_confident):
            assert self._candidate is not None
            self._state = "promoted"
            self._active = self._candidate
            self.manifest = self._candidate.manifest
            if self._blueprint_path and self._candidate_blueprint is not None:
                save_blueprint(self._candidate_blueprint, self._blueprint_path)
            wins: List[str] = []
            if faster_enough:
                wins.append(f"latency {inc['avg_ms']}ms -> {cand['avg_ms']}ms")
            if more_confident:
                wins.append(f"conf {inc['avg_conf']} -> {cand['avg_conf']}")
            self._decision = CanaryDecision(
                outcome="promoted",
                trials=trials,
                reason=f"Promoted candidate {self._candidate.manifest.id!r} ({', '.join(wins)}).",
                incumbent_metrics=inc,
                candidate_metrics=cand,
            )
        else:
            self._state = "rolled_back"
            self._active = self._incumbent
            self._candidate = None
            self._decision = CanaryDecision(
                outcome="rolled_back",
                trials=trials,
                reason=(
                    f"Rolled back candidate (error_ok={error_ok}, conf_no_regress={conf_no_regress}, "
                    f"faster={faster_enough}, more_conf={more_confident})."
                ),
                incumbent_metrics=inc,
                candidate_metrics=cand,
            )

    def invoke(self, req: Request) -> Response:
        with self._lock:
            state = self._state
            active = self._active
            candidate = self._candidate

        if state != "evaluating" or candidate is None:
            return active.invoke(req)

        # Shadow execution: run incumbent + isolated candidate concurrently
        shadow_ref = self.scratchpad.create()
        shadow_req = Request(
            task=req.task,
            payload=dict(req.payload),
            scratchpad_ref=shadow_ref,
            budget=req.budget,
            priors=req.priors,
        )

        with ThreadPoolExecutor(max_workers=2) as pool:
            inc_future = pool.submit(active.invoke, req)
            cand_future = pool.submit(candidate.invoke, shadow_req)
            inc_res = inc_future.result()
            try:
                cand_res = cand_future.result()
            except Exception as exc:
                cand_res = Response(
                    status="error",
                    output={"error": str(exc)},
                    confidence=0.0,
                    latency_ms=1,
                    tokens_used=0,
                    trace_summary=f"[shadow_exception:{type(exc).__name__}]",
                )

        with self._lock:
            if self._state == "evaluating":
                self._inc_stats.record(inc_res)
                self._cand_stats.record(cand_res)
                self._evaluate_locked()

        # Always return incumbent response while evaluating (zero blast radius)
        return inc_res


# =============================================================================
# 3. UNIT TESTS: SHADOW PROMOTION, AUTO-ROLLBACK, AND SCRATCHPAD ISOLATION
# =============================================================================

class TestArchitectureCanary(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.ledger = TelemetryLedger(os.path.join(self.tmpdir.name, "telemetry.db"))
        self.sb = ThreadSafeScratchpad()
        self.reg = ModuleRegistry()

    def tearDown(self) -> None:
        self.ledger.close()
        self.tmpdir.cleanup()

    def test_canary_promotes_faster_mutated_candidate_and_persists_blueprint(self) -> None:
        self.reg.register(SwappableOrder1Module(
            "reflex-1b", ["fast_qa"], self.sb,
            CallableBackend(
                BackendProfile("local", "1b", "lightweight", 10, 0.2),
                lambda r, _: BackendResult({"text": "fast reflex"}, 0.92, 20),
            ),
        ))

        def slow_stage(r: Request, _sb: Any) -> BackendResult:
            time.sleep(0.055)
            return BackendResult({"text": "slow pipeline"}, 0.93, 80)

        self.reg.register(SwappableOrder1Module(
            "slow-3b", ["qa"], self.sb,
            CallableBackend(BackendProfile("local", "3b", "lightweight", 60, 1.0), slow_stage),
        ))

        incumbent_bp = {
            "type": "promoted",
            "id": "qa-pipe-o2",
            "kernel": "pipeline",
            "capabilities": ["qa"],
            "children": [{"type": "ref", "module_id": "slow-3b"}],
        }
        bp_path = os.path.join(self.tmpdir.name, "active_blueprint.json")
        save_blueprint(incumbent_bp, bp_path)

        incumbent = compile_blueprint(incumbent_bp, self.reg, self.sb)
        obs = ObservedModule(incumbent, self.ledger)
        for i in range(3):
            obs.invoke(Request(f"Q{i}", {}, self.sb.create(), Budget(3, 3000, 500)))

        # Mutate slow pipeline -> Order-3 subsumption candidate
        mutator = ArchitectureMutator(min_calls=3, latency_threshold_ms=40.0)
        cand_bp, report = mutator.mutate(incumbent_bp, self.ledger, self.reg, reflex_capability="fast_qa")
        self.assertTrue(report.mutated)
        candidate = compile_blueprint(cand_bp, self.reg, self.sb, cache_dir=self.tmpdir.name)

        canary = CanaryDeployment(
            incumbent=incumbent,
            candidate=candidate,
            scratchpad=self.sb,
            candidate_blueprint=cand_bp,
            blueprint_path=bp_path,
            min_trials=4,
            min_latency_reduction=0.25,
        )

        # 4 shadow trials -> caller gets incumbent while canary evaluates
        for i in range(4):
            res = canary.invoke(Request(f"Trial {i}", {}, self.sb.create(), Budget(3, 3000, 500)))
            self.assertEqual(res.output["text"], "slow pipeline")

        self.assertEqual(canary.decision.outcome, "promoted")
        self.assertEqual(canary.active_module.manifest.order, 3)
        self.assertEqual(load_blueprint(bp_path)["kernel"], "subsumption")

        # Post-promotion traffic now goes directly to fast Order-3 candidate
        live_res = canary.invoke(Request("Post-promo", {}, self.sb.create(), Budget(3, 3000, 500)))
        self.assertEqual(live_res.output["text"], "fast reflex")
        self.assertLess(live_res.latency_ms, 35)

        if candidate._l1_cache is not None:
            candidate._l1_cache.close()

    def test_canary_rolls_back_regressing_candidate_without_touching_disk(self) -> None:
        incumbent = SwappableOrder1Module(
            "solid-3b", ["qa"], self.sb,
            CallableBackend(
                BackendProfile("local", "3b", "lightweight", 20, 1.0),
                lambda r, _: BackendResult({"text": "reliable answer"}, 0.94, 50),
            ),
        )
        regressing_candidate = SwappableOrder1Module(
            "broken-1b", ["qa"], self.sb,
            CallableBackend(
                BackendProfile("local", "1b", "lightweight", 5, 0.2),
                lambda r, _: BackendResult({"text": "hallucinated"}, 0.40, 15),
            ),
        )

        bp_path = os.path.join(self.tmpdir.name, "active_blueprint.json")
        inc_bp = {"type": "ref", "module_id": "solid-3b"}
        cand_bp = {"type": "ref", "module_id": "broken-1b"}
        save_blueprint(inc_bp, bp_path)

        canary = CanaryDeployment(
            incumbent=incumbent,
            candidate=regressing_candidate,
            scratchpad=self.sb,
            candidate_blueprint=cand_bp,
            blueprint_path=bp_path,
            min_trials=3,
        )

        for i in range(3):
            res = canary.invoke(Request(f"Check {i}", {}, self.sb.create(), Budget(2, 2000, 200)))
            self.assertEqual(res.output["text"], "reliable answer")

        self.assertEqual(canary.decision.outcome, "rolled_back")
        self.assertEqual(canary.active_module.manifest.id, "solid-3b")
        self.assertEqual(load_blueprint(bp_path), inc_bp)

    def test_canary_isolates_candidate_scratchpad_from_incumbent(self) -> None:
        incumbent = SwappableOrder1Module(
            "inc", ["qa"], self.sb,
            CallableBackend(
                BackendProfile("local", "3b", "lightweight", 10, 1.0),
                lambda r, sb: BackendResult({"text": "clean"}, 0.90, 20),
            ),
        )

        def noisy_candidate(r: Request, sb: ThreadSafeScratchpad) -> BackendResult:
            sb.write(r.scratchpad_ref, "poison", True)
            return BackendResult({"text": "noisy"}, 0.90, 20)

        candidate = SwappableOrder1Module(
            "cand", ["qa"], self.sb,
            CallableBackend(BackendProfile("local", "1b", "lightweight", 10, 0.5), noisy_candidate),
        )

        canary = CanaryDeployment(incumbent, candidate, self.sb, min_trials=2)
        live_ref = self.sb.create()
        canary.invoke(Request("Isolation test", {}, live_ref, Budget(2, 2000, 200)))
        self.assertIsNone(self.sb.read(live_ref, "poison"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
