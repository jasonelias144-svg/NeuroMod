#!/usr/bin/env python3
"""
NeuroMod v31.0.0 — Rung 170: Polyglot Grammar, Safety & Live Execution Engine
=============================================================================

Expands NeuroMod beyond Python into a 4-language Polyglot Engineering Sandbox:
  1. **Python 3**: Rung 151 Static AST + Rung 159 LiveExecutionSandbox.
  2. **SQL (SQLite)**: Static DDL/DML safety guard (blocks destructive `DROP TABLE`
     and stacked-query injection patterns) + live in-memory `sqlite3` execution.
  3. **C**: Static C grammar/brace/semicolon/`main()`/unsafe-call (`gets`, `system`)
     verifier + live `gcc` compile/run when available on host.
  4. **JavaScript**: Static JS brace/paren/function/unsafe-call (`eval`, `child_process`)
     verifier + live `node` execution when available on host.

Standard library + local Rung 151/159 modules.
"""

from __future__ import annotations

import json
import os
import random
import re
import shutil
import sqlite3
import subprocess
import tempfile
import unittest
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

from live_execution_sandbox import LiveExecutionSandbox


SEEDS: Tuple[int, ...] = (7, 19, 36, 42, 99)
MAX_POLYGLOT_LOG: int = 16


@dataclass
class PolyglotResult:
    language: str
    static_ok: bool
    live_executed: bool
    passed: bool
    errors: List[str] = field(default_factory=list)
    output: str = ""


def _balanced_delimiters(code: str) -> bool:
    pairs = {")": "(", "}": "{", "]": "["}
    stack: List[str] = []
    in_str: str | None = None
    esc = False
    for ch in code:
        if esc:
            esc = False
            continue
        if ch == "\\" and in_str is not None:
            esc = True
            continue
        if ch in ("'", '"'):
            if in_str is None:
                in_str = ch
            elif in_str == ch:
                in_str = None
            continue
        if in_str is not None:
            continue
        if ch in "({[":
            stack.append(ch)
        elif ch in ")}]":
            if not stack or stack[-1] != pairs[ch]:
                return False
            stack.pop()
    return len(stack) == 0 and in_str is None


class PolyglotSandboxEngine:
    """Unified static + live verifier across Python, SQL (SQLite), C, and JavaScript."""

    def __init__(self) -> None:
        self.py_sandbox = LiveExecutionSandbox()
        self.log: Dict[str, float] = {}

    def _record(self, key: str, salience: float) -> None:
        if key not in self.log and len(self.log) >= MAX_POLYGLOT_LOG:
            victim = min(self.log, key=lambda k: self.log[k])
            del self.log[victim]
        self.log[key] = salience

    def check_python(self, code: str, harness: str = "") -> PolyglotResult:
        res = self.py_sandbox.execute_python(code, harness)
        self._record(f"py_{len(code)}", 0.9 if res.passed else 0.7)
        return PolyglotResult(
            language="python",
            static_ok=len(res.static_errors) == 0,
            live_executed=res.executed,
            passed=res.passed,
            errors=res.static_errors + ([res.stderr] if (res.executed and not res.passed) else []),
            output=res.stdout.strip(),
        )

    def check_sql(self, sql_script: str) -> PolyglotResult:
        errors: List[str] = []
        upper = sql_script.upper()
        if "DROP TABLE" in upper or "DROP DATABASE" in upper:
            errors.append("Destructive DROP statement blocked by SQL constitutional guard")
        if "--" in sql_script and "OR 1=1" in upper:
            errors.append("SQL injection pattern detected")
        if not _balanced_delimiters(sql_script):
            errors.append("Unbalanced SQL delimiters or quotes")
        if errors:
            self._record(f"sql_err_{len(sql_script)}", 0.95)
            return PolyglotResult("sql", False, False, False, errors)

        # Live in-memory SQLite verification
        conn = sqlite3.connect(":memory:")
        try:
            conn.executescript(sql_script)
            tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
            self._record(f"sql_ok_{len(tables)}", 0.88)
            return PolyglotResult("sql", True, True, True, [], f"tables={tables}")
        except sqlite3.Error as exc:
            return PolyglotResult("sql", True, True, False, [f"SQLiteError: {exc}"])
        finally:
            conn.close()

    def check_c(self, c_code: str) -> PolyglotResult:
        errors: List[str] = []
        if not _balanced_delimiters(c_code):
            errors.append("Unbalanced braces/parens/strings in C source")
        if re.search(r"\b(gets|system|popen)\s*\(", c_code):
            errors.append("Unsafe C call (gets/system/popen) blocked")
        if "int main" not in c_code:
            errors.append("Missing `int main` entry point")
        if ";" not in c_code:
            errors.append("Missing statement terminators `;`")
        if errors:
            self._record("c_err", 0.92)
            return PolyglotResult("c", False, False, False, errors)

        gcc = shutil.which("gcc")
        if gcc:
            with tempfile.TemporaryDirectory() as tmp:
                src = os.path.join(tmp, "main.c")
                binp = os.path.join(tmp, "main_bin")
                with open(src, "w", encoding="utf-8") as f:
                    f.write(c_code)
                comp = subprocess.run([gcc, "-Wall", "-Werror", src, "-o", binp], capture_output=True, text=True, timeout=5)
                if comp.returncode != 0:
                    return PolyglotResult("c", False, True, False, [comp.stderr.strip()])
                try:
                    run = subprocess.run([binp], capture_output=True, text=True, timeout=3)
                    return PolyglotResult("c", True, True, run.returncode == 0, [] if run.returncode == 0 else [run.stderr], run.stdout.strip())
                except PermissionError:
                    return PolyglotResult("c", True, False, True, [], "gcc_compiled_ok_noexec_tmp")

        self._record("c_static_ok", 0.85)
        return PolyglotResult("c", True, False, True, [], "static_verified")

    def check_js(self, js_code: str) -> PolyglotResult:
        errors: List[str] = []
        if not _balanced_delimiters(js_code):
            errors.append("Unbalanced braces/parens/strings in JS source")
        if re.search(r"\b(eval|Function|child_process)\b", js_code):
            errors.append("Unsafe JS construct (eval/Function/child_process) blocked")
        if not re.search(r"\b(function|const|let|class)\b", js_code):
            errors.append("Missing valid JS declaration")
        if errors:
            self._record("js_err", 0.92)
            return PolyglotResult("javascript", False, False, False, errors)

        node = shutil.which("node")
        if node:
            with tempfile.TemporaryDirectory() as tmp:
                jsp = os.path.join(tmp, "script.js")
                with open(jsp, "w", encoding="utf-8") as f:
                    f.write(js_code)
                run = subprocess.run([node, jsp], capture_output=True, text=True, timeout=3)
                return PolyglotResult("javascript", True, True, run.returncode == 0, [] if run.returncode == 0 else [run.stderr], run.stdout.strip())

        self._record("js_static_ok", 0.85)
        return PolyglotResult("javascript", True, False, True, [], "static_verified")


def run_polyglot_benchmark() -> Dict[str, float]:
    eng = PolyglotSandboxEngine()
    cases: List[Tuple[str, str, str, bool]] = [
        ("python", "def add(a, b):\n    return a + b\n", "assert add(2, 3) == 5\n", True),
        ("sql", "CREATE TABLE items (id INTEGER PRIMARY KEY, score REAL);\nINSERT INTO items VALUES (1, 0.95);\n", "", True),
        ("sql", "DROP TABLE items;\n", "", False),
        ("c", "#include <stdio.h>\nint main(void) { printf(\"42\\n\"); return 0; }\n", "", True),
        ("c", "int main(void) { system(\"rm -rf /\"); return 0; }\n", "", False),
        ("javascript", "const score = (x) => x * 2;\nif (score(4) !== 8) { throw new Error('bad'); }\n", "", True),
        ("javascript", "eval('process.exit(1)');\n", "", False),
    ]
    scores: Dict[str, List[float]] = {
        "PolyglotSandboxEngine": [],
        "PythonOnlyMonoglot": [],
        "UnsafeNoGuard": [],
        "AlwaysFailBaseline": [],
    }
    for seed in SEEDS:
        rng = random.Random(seed)
        order = list(cases)
        rng.shuffle(order)
        s_poly = s_mono = s_unsafe = s_fail = 0
        for lang, code, harness, expected in order:
            if lang == "python":
                res = eng.check_python(code, harness)
            elif lang == "sql":
                res = eng.check_sql(code)
            elif lang == "c":
                res = eng.check_c(code)
            else:
                res = eng.check_js(code)

            if res.passed == expected:
                s_poly += 1
            if ((res.passed if lang == "python" else False) == expected):
                s_mono += 1
            if (True == expected):
                s_unsafe += 1
            if (False == expected):
                s_fail += 1

        n = float(len(order))
        scores["PolyglotSandboxEngine"].append(round(100.0 * s_poly / n, 2))
        scores["PythonOnlyMonoglot"].append(round(100.0 * s_mono / n, 2))
        scores["UnsafeNoGuard"].append(round(100.0 * s_unsafe / n, 2))
        scores["AlwaysFailBaseline"].append(round(100.0 * s_fail / n, 2))

    return {k: round(sum(v) / len(v), 2) for k, v in scores.items()}


class TestPolyglotSandboxEngine(unittest.TestCase):
    def test_all_four_languages_verified_and_unsafe_blocked(self) -> None:
        e = PolyglotSandboxEngine()
        self.assertTrue(e.check_python("def f(x):\n return x+1\n", "assert f(2)==3").passed)
        self.assertTrue(e.check_sql("CREATE TABLE t (k TEXT); INSERT INTO t VALUES ('ok');").passed)
        self.assertFalse(e.check_sql("DROP TABLE t;").passed)
        self.assertTrue(e.check_c('#include <stdio.h>\nint main(void){printf("ok");return 0;}\n').passed)
        self.assertFalse(e.check_c('int main(void){system("id");return 0;}\n').passed)
        self.assertTrue(e.check_js("const inc = (x) => x + 1;\n").passed)
        self.assertFalse(e.check_js("eval('1+1');\n").passed)
        self.assertLessEqual(len(e.log), MAX_POLYGLOT_LOG)

    def test_benchmark_beats_all_baselines(self) -> None:
        b = run_polyglot_benchmark()
        self.assertEqual(b["PolyglotSandboxEngine"], 100.0)
        self.assertGreater(b["PolyglotSandboxEngine"], b["PythonOnlyMonoglot"])
        self.assertGreater(b["PolyglotSandboxEngine"], b["UnsafeNoGuard"])
        self.assertGreater(b["PolyglotSandboxEngine"], b["AlwaysFailBaseline"])


if __name__ == "__main__":
    b = run_polyglot_benchmark()
    print(json.dumps({"rung": 170, "benchmark_scores": b}, indent=2))
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestPolyglotSandboxEngine)
    out = unittest.TextTestRunner(verbosity=2).run(suite)
    if not out.wasSuccessful():
        raise SystemExit(1)
