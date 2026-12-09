from __future__ import annotations

import ast
import re
import sqlite3
import threading
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Tuple

from fractal_hardened import ThreadSafeScratchpad
from fractal_ummi_v2 import (
    Budget,
    DownwardPriors,
    Manifest,
    Request,
    Response,
    TrustRecord,
    UMMIModule,
    UpwardErrorSignals,
)
from order1_substrate import (
    BackendProfile,
    BackendResult,
    CallableBackend,
    SwappableOrder1Module,
)


# =============================================================================
# 1. DOMAIN-SCOPED PLASTIC TRUST MATRIX (Discovers Division of Labor)
# =============================================================================

class DomainPlasticTrustMatrix:
    """
    Tracks empirical trust & calibration per (domain, module_id) so an Order-2
    router organically learns which specialist owns which domain.
    """

    def __init__(self, module_ids: List[str], initial_trust: float = 0.80, lr: float = 0.40) -> None:
        self._lock = threading.RLock()
        self.module_ids = list(module_ids)
        self.initial_trust = initial_trust
        self.lr = lr
        self.records: Dict[Tuple[str, str], TrustRecord] = {}

    def _rec(self, domain: str, mid: str) -> TrustRecord:
        return self.records.setdefault((domain, mid), TrustRecord(trust=self.initial_trust))

    def select_primary(self, domain: str, exploration_temp: float = 0.10) -> str:
        with self._lock:
            def score(mid: str) -> float:
                r = self._rec(domain, mid)
                return r.trust + (exploration_temp / (1.0 + r.calls))
            return max(self.module_ids, key=score)

    def calibrate(self, domain: str, mid: str, raw_conf: float) -> float:
        with self._lock:
            r = self._rec(domain, mid)
            return max(0.0, min(1.0, raw_conf + r.calibration_bias))

    def update(self, domain: str, mid: str, reported_conf: float, passed: bool) -> float:
        with self._lock:
            r = self._rec(domain, mid)
            target = 1.0 if passed else 0.0
            delta = target - reported_conf
            r.trust = max(0.05, min(0.99, (1 - self.lr) * r.trust + self.lr * target))
            r.calibration_bias = (1 - self.lr) * r.calibration_bias + self.lr * delta
            r.calls += 1
            return round(delta, 3)


# =============================================================================
# 2. REAL EXECUTABLE VERIFIERS (SQLite3, Python AST/Eval, Regex Compile)
# =============================================================================

def verify_sql(sql: str, setup_sql: str, expected_rows: List[Tuple[Any, ...]]) -> Tuple[bool, str]:
    try:
        conn = sqlite3.connect(":memory:")
        conn.executescript(setup_sql)
        rows = conn.execute(sql).fetchall()
        conn.close()
        return (rows == expected_rows, f"rows={rows}")
    except Exception as exc:
        return (False, f"sql_error={exc}")


def verify_python(expr: str, env: Dict[str, Any], expected: Any) -> Tuple[bool, str]:
    try:
        tree = ast.parse(expr, mode="eval")
        # Block imports or dunder access in sandboxed expression check
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
                return (False, "blocked_dunder")
        result = eval(compile(tree, "<candidate>", "eval"), {"__builtins__": {"sorted": sorted}}, dict(env))
        return (result == expected, f"result={result}")
    except Exception as exc:
        return (False, f"py_error={exc}")


def verify_regex(pattern: str, must_match: List[str], must_reject: List[str]) -> Tuple[bool, str]:
    try:
        rx = re.compile(pattern)
        ok_pos = all(rx.fullmatch(s) is not None for s in must_match)
        ok_neg = all(rx.fullmatch(s) is None for s in must_reject)
        return (ok_pos and ok_neg, f"pos={ok_pos}, neg={ok_neg}")
    except re.error as exc:
        return (False, f"regex_error={exc}")


# =============================================================================
# 3. DOMAIN-AWARE ORDER-2 CASCADE WITH EXECUTABLE BOUNDARY VERIFICATION
# =============================================================================

class Order2DomainCascade(UMMIModule):
    def __init__(
        self,
        manifest: Manifest,
        scratchpad: ThreadSafeScratchpad,
        specialists: Dict[str, UMMIModule],
        verifier: UMMIModule,
        trust: DomainPlasticTrustMatrix,
    ) -> None:
        super().__init__(manifest, scratchpad)
        self.specialists = specialists
        self.verifier = verifier
        self.trust = trust

    def invoke(self, req: Request) -> Response:
        domain = req.payload["domain"]
        priors = req.priors.for_child()
        primary_id = self.trust.select_primary(domain, priors.exploration_temp)

        p_res = self.specialists[primary_id].invoke(
            Request(req.task, req.payload, req.scratchpad_ref, req.budget.slice_for_child(0.5), priors)
        )
        tokens = p_res.tokens_used
        self.scratchpad.write(req.scratchpad_ref, "candidate", p_res.output)
        v1 = self.verifier.invoke(
            Request("verify", req.payload, req.scratchpad_ref, req.budget.slice_for_child(0.2), priors)
        )
        passed = bool(v1.output.get("passed"))
        cal = self.trust.update(domain, primary_id, p_res.confidence, passed)

        if passed:
            return Response(
                status="ok",
                output=p_res.output,
                confidence=round(self.trust.calibrate(domain, primary_id, p_res.confidence), 3),
                latency_ms=p_res.latency_ms,
                tokens_used=tokens,
                trace_summary=f"[O2:fast:{primary_id}]",
                error_signals=UpwardErrorSignals(calibration_delta=cal),
            )

        # Escalate to peer specialist
        for bid, mod in self.specialists.items():
            if bid == primary_id:
                continue
            b_res = mod.invoke(
                Request(req.task, req.payload, req.scratchpad_ref, req.budget.slice_for_child(0.4), priors)
            )
            tokens += b_res.tokens_used
            self.scratchpad.write(req.scratchpad_ref, "candidate", b_res.output)
            v2 = self.verifier.invoke(
                Request("verify", req.payload, req.scratchpad_ref, req.budget.slice_for_child(0.2), priors)
            )
            p2 = bool(v2.output.get("passed"))
            cal2 = self.trust.update(domain, bid, b_res.confidence, p2)
            if p2:
                return Response(
                    status="ok",
                    output=b_res.output,
                    confidence=round(self.trust.calibrate(domain, bid, b_res.confidence), 3),
                    latency_ms=p_res.latency_ms + b_res.latency_ms,
                    tokens_used=tokens,
                    trace_summary=f"[O2:escalated:{primary_id}->{bid}]",
                    error_signals=UpwardErrorSignals(calibration_delta=cal2),
                )

        return Response("error", p_res.output, 0.0, p_res.latency_ms, tokens, f"[O2:failed:{primary_id}]")


# =============================================================================
# 4. EXECUTABLE TASK SUITE & TWO-EPOCH SELF-ORGANIZATION EXPERIMENT
# =============================================================================

@dataclass(frozen=True)
class ExecTask:
    id: str
    domain: str
    prompt: str
    check_fn: Callable[[str], Tuple[bool, str]]


EXEC_SUITE: List[ExecTask] = [
    ExecTask(
        "S1", "sql", "Active user IDs",
        lambda s: verify_sql(
            s,
            "CREATE TABLE users(id INT, status_code INT); INSERT INTO users VALUES (1,1),(2,0),(3,1);",
            [(1,), (3,)],
        ),
    ),
    ExecTask(
        "S2", "sql", "Order count by region",
        lambda s: verify_sql(
            s,
            "CREATE TABLE orders(id INT, region TEXT); INSERT INTO orders VALUES (1,'W'),(2,'E'),(3,'W');",
            [("E", 1), ("W", 2)],
        ),
    ),
    ExecTask(
        "P1", "python", "Square even numbers",
        lambda s: verify_python(s, {"nums": [1, 2, 3, 4]}, [4, 16]),
    ),
    ExecTask(
        "P2", "python", "Invert dict d",
        lambda s: verify_python(s, {"d": {"a": 1, "b": 2}}, {1: "a", 2: "b"}),
    ),
    ExecTask(
        "R1", "regex", "ISO date YYYY-MM-DD",
        lambda s: verify_regex(s, ["2026-12-05", "1999-01-01"], ["26-12-05", "2026/12/05"]),
    ),
    ExecTask(
        "R2", "regex", "5-digit US zip",
        lambda s: verify_regex(s, ["85701", "10001"], ["8570", "857012", "abcde"]),
    ),
]

_GOOD_ANSWERS = {
    "S1": "SELECT id FROM users WHERE status_code = 1 ORDER BY id;",
    "S2": "SELECT region, COUNT(*) FROM orders GROUP BY region ORDER BY region;",
    "P1": "[x ** 2 for x in nums if x % 2 == 0]",
    "P2": "{v: k for k, v in d.items()}",
    "R1": r"\d{4}-\d{2}-\d{2}",
    "R2": r"\d{5}",
}


def run_experiment() -> None:
    sb = ThreadSafeScratchpad()
    task_map = {t.id: t for t in EXEC_SUITE}

    # Specialist A excels at SQL, fails Python/Regex; Specialist B excels at Python/Regex, fails SQL
    spec_a = SwappableOrder1Module(
        "slm-sql-1.5b", ["sql"], sb,
        CallableBackend(
            BackendProfile("local", "sql-1.5b", "lightweight", 90, 1.0),
            lambda r, _: BackendResult(
                {"answer": _GOOD_ANSWERS[r.payload["tid"]] if r.payload["domain"] == "sql" else "INVALID_EXPR"},
                0.90, 95,
            ),
        ),
    )
    spec_b = SwappableOrder1Module(
        "slm-code-3b", ["python", "regex"], sb,
        CallableBackend(
            BackendProfile("local", "code-3b", "lightweight", 140, 1.5),
            lambda r, _: BackendResult(
                {"answer": _GOOD_ANSWERS[r.payload["tid"]] if r.payload["domain"] != "sql" else "SELECT * FROM nope;"},
                0.90, 110,
            ),
        ),
    )
    exec_verifier = SwappableOrder1Module(
        "exec-verifier", ["verify"], sb,
        CallableBackend(
            BackendProfile("sandbox", "sqlite+ast+re", "deterministic", 8, 0.05),
            lambda r, s: (
                lambda res: BackendResult({"passed": res[0], "detail": res[1]}, 0.99, 0)
            )(task_map[r.payload["tid"]].check_fn(str((s.read(r.scratchpad_ref, "candidate") or {}).get("answer", "")))),
        ),
    )

    trust = DomainPlasticTrustMatrix(["slm-sql-1.5b", "slm-code-3b"], initial_trust=0.80, lr=0.45)
    o2 = Order2DomainCascade(
        Manifest("self-organizing-o2", 2, ["sql", "python", "regex"], 200, 1.5),
        sb, {"slm-sql-1.5b": spec_a, "slm-code-3b": spec_b}, exec_verifier, trust,
    )

    for epoch in (1, 2):
        fast_hits = 0
        escalations = 0
        passed = 0
        print(f"=== EPOCH {epoch} ===")
        for t in EXEC_SUITE:
            ref = sb.create()
            res = o2.invoke(
                Request(
                    t.prompt, {"tid": t.id, "domain": t.domain}, ref,
                    Budget(2, 4000, 500), DownwardPriors(exploration_temp=0.05),
                )
            )
            passed += int(res.status == "ok")
            if "fast" in res.trace_summary:
                fast_hits += 1
            else:
                escalations += 1
            print(f"  {t.id} ({t.domain:<6}): {res.trace_summary:<38} | status={res.status} | conf={res.confidence:.2f}")
        print(f"  Summary -> Accuracy: {passed}/{len(EXEC_SUITE)} | Fast-path: {fast_hits} | Escalations: {escalations}\n")

    print("=== LEARNED DOMAIN TRUST MATRIX (Emergent Division of Labor) ===")
    for dom in ("sql", "python", "regex"):
        ta = trust.records[(dom, "slm-sql-1.5b")].trust
        tb = trust.records[(dom, "slm-code-3b")].trust
        owner = "slm-sql-1.5b" if ta > tb else "slm-code-3b"
        print(f"  Domain={dom:<6} -> slm-sql-1.5b: {ta:.2f} | slm-code-3b: {tb:.2f}  => Learned Owner: {owner}")


if __name__ == "__main__":
    run_experiment()
