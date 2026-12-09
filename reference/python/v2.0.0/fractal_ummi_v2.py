from __future__ import annotations

import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional


# =============================================================================
# 1. UNIVERSAL MODEL-MODULE INTERFACE (UMMI v2: Bidirectional + Plastic)
# =============================================================================

@dataclass(frozen=True)
class Manifest:
    id: str
    order: int
    capabilities: List[str]
    median_ms: int
    relative_cost: float


@dataclass
class Budget:
    remaining_depth: int
    max_latency_ms: int
    max_tokens: int

    def slice_for_child(self, fraction: float = 0.6) -> Budget:
        return Budget(
            remaining_depth=max(0, self.remaining_depth - 1),
            max_latency_ms=max(100, int(self.max_latency_ms * fraction)),
            max_tokens=max(64, int(self.max_tokens * fraction)),
        )


@dataclass(frozen=True)
class Assumption:
    claim: str
    weight: float          # 1.0 = hard constraint, < 1.0 = challengeable soft prior
    source_order: int


@dataclass(frozen=True)
class DownwardPriors:
    risk_posture: Literal["fast_approximate", "balanced", "strict_verified"] = "balanced"
    min_confidence: float = 0.80
    assumptions: List[Assumption] = field(default_factory=list)
    focus_tags: List[str] = field(default_factory=list)
    exploration_temp: float = 0.15

    def for_child(self, local_min_conf: float = 0.75, temp_decay: float = 0.8) -> DownwardPriors:
        return DownwardPriors(
            risk_posture=self.risk_posture,
            min_confidence=max(local_min_conf, self.min_confidence),
            assumptions=[a for a in self.assumptions if a.weight >= 0.4],
            focus_tags=list(self.focus_tags),
            exploration_temp=round(self.exploration_temp * temp_decay, 3),
        )


@dataclass(frozen=True)
class AssumptionConflict:
    claim: str
    observed: str
    severity: float        # 0.0 -> 1.0


@dataclass(frozen=True)
class UpwardErrorSignals:
    assumption_conflicts: List[AssumptionConflict] = field(default_factory=list)
    calibration_delta: float = 0.0   # verified_outcome - predicted_confidence
    novelty_score: float = 0.0
    residual_uncertainty: List[str] = field(default_factory=list)

    @staticmethod
    def coarse_grain(
        child_signals: List[UpwardErrorSignals],
        resolved_claims: set[str],
        severity_cutoff: float = 0.5,
    ) -> UpwardErrorSignals:
        if not child_signals:
            return UpwardErrorSignals()
        unresolved = [
            c for s in child_signals for c in s.assumption_conflicts
            if c.claim not in resolved_claims and c.severity >= severity_cutoff
        ]
        avg_cal = sum(s.calibration_delta for s in child_signals) / len(child_signals)
        max_nov = max(s.novelty_score for s in child_signals)
        uncert: List[str] = []
        for s in child_signals:
            for u in s.residual_uncertainty:
                if u not in uncert and len(uncert) < 3:
                    uncert.append(u)
        return UpwardErrorSignals(
            assumption_conflicts=unresolved,
            calibration_delta=round(avg_cal, 3),
            novelty_score=round(max_nov, 3),
            residual_uncertainty=uncert,
        )


@dataclass
class Request:
    task: str
    payload: Dict[str, Any]
    scratchpad_ref: str
    budget: Budget
    priors: DownwardPriors = field(default_factory=DownwardPriors)


@dataclass
class Response:
    status: str  # "ok" | "conflict" | "budget_exhausted"
    output: Dict[str, Any]
    confidence: float
    latency_ms: int
    tokens_used: int
    trace_summary: str
    error_signals: UpwardErrorSignals = field(default_factory=UpwardErrorSignals)


class Scratchpad:
    def __init__(self) -> None:
        self._store: Dict[str, Dict[str, Any]] = {}

    def create(self, initial: Optional[Dict[str, Any]] = None) -> str:
        ref = f"sb://{uuid.uuid4().hex[:8]}"
        self._store[ref] = dict(initial or {})
        return ref

    def read(self, ref: str, key: Optional[str] = None) -> Any:
        board = self._store.setdefault(ref, {})
        return board if key is None else board.get(key)

    def write(self, ref: str, key: str, value: Any) -> None:
        self._store.setdefault(ref, {})[key] = value


class UMMIModule(ABC):
    def __init__(self, manifest: Manifest, scratchpad: Scratchpad) -> None:
        self.manifest = manifest
        self.scratchpad = scratchpad

    @abstractmethod
    def invoke(self, req: Request) -> Response:
        ...


# =============================================================================
# 2. PLASTIC TRUST MATRIX (Hebbian / EMA Trust + Calibration Tracking)
# =============================================================================

@dataclass
class TrustRecord:
    trust: float = 0.80            # Empirical reliability in [0.05, 0.99]
    calibration_bias: float = 0.0  # EMA of (verified_outcome - reported_conf)
    calls: int = 0


class PlasticTrustMatrix:
    """Learns which child modules are actually trustworthy & calibrated over time."""

    def __init__(self, initial_trust: Dict[str, float], lr: float = 0.35) -> None:
        self.records: Dict[str, TrustRecord] = {
            mid: TrustRecord(trust=t) for mid, t in initial_trust.items()
        }
        self.lr = lr

    def select_primary(self, candidates: List[str], exploration_temp: float) -> str:
        def score(mid: str) -> float:
            rec = self.records.setdefault(mid, TrustRecord())
            # Small under-explored bonus scaled by downward exploration_temp
            explore_bonus = exploration_temp / (1.0 + rec.calls)
            return rec.trust + explore_bonus

        return max(candidates, key=score)

    def calibrate_confidence(self, module_id: str, raw_confidence: float) -> float:
        rec = self.records.setdefault(module_id, TrustRecord())
        return max(0.0, min(1.0, raw_confidence + rec.calibration_bias))

    def update(self, module_id: str, reported_conf: float, verified_score: float) -> float:
        rec = self.records.setdefault(module_id, TrustRecord())
        delta = verified_score - reported_conf
        rec.trust = max(0.05, min(0.99, (1 - self.lr) * rec.trust + self.lr * verified_score))
        rec.calibration_bias = (1 - self.lr) * rec.calibration_bias + self.lr * delta
        rec.calls += 1
        return round(delta, 3)


# =============================================================================
# 3. ORDER-1, ORDER-2 (PLASTIC CASCADE), AND ORDER-3 (ADAPTIVE META-AGENT)
# =============================================================================

class Order1Module(UMMIModule):
    def __init__(
        self,
        manifest: Manifest,
        scratchpad: Scratchpad,
        backend_fn: Callable[[Request, Scratchpad], tuple[Dict[str, Any], float, int, UpwardErrorSignals]],
    ) -> None:
        assert manifest.order == 1
        super().__init__(manifest, scratchpad)
        self._backend_fn = backend_fn

    def invoke(self, req: Request) -> Response:
        t0 = time.perf_counter()
        output, conf, tokens, err = self._backend_fn(req, self.scratchpad)
        elapsed_ms = max(1, int((time.perf_counter() - t0) * 1000))
        status = "conflict" if err.assumption_conflicts else "ok"
        return Response(
            status=status,
            output=output,
            confidence=conf,
            latency_ms=elapsed_ms,
            tokens_used=tokens,
            trace_summary=f"[{self.manifest.id}|O1] conf={conf:.2f}",
            error_signals=err,
        )


class Order2PlasticCascade(UMMIModule):
    """
    Order-2 black box with:
      - PlasticTrustMatrix routing (adapts around degraded specialists)
      - Confidence Gate controlled by parent's DownwardPriors.min_confidence
      - Local verification that updates plastic trust & emits calibration_delta
      - Coarse-grained UpwardErrorSignals for unresolved assumption conflicts
    """

    def __init__(
        self,
        manifest: Manifest,
        scratchpad: Scratchpad,
        specialists: Dict[str, UMMIModule],
        verifier: UMMIModule,
        trust_matrix: PlasticTrustMatrix,
    ) -> None:
        super().__init__(manifest, scratchpad)
        self.specialists = specialists
        self.verifier = verifier
        self.trust = trust_matrix

    def invoke(self, req: Request) -> Response:
        t0 = time.perf_counter()
        total_tokens = 0
        traces: List[str] = []
        child_errors: List[UpwardErrorSignals] = []
        child_priors = req.priors.for_child()

        # 1. Plastic routing selects the highest-trust specialist
        primary_id = self.trust.select_primary(
            list(self.specialists.keys()), child_priors.exploration_temp
        )
        primary_res = self.specialists[primary_id].invoke(
            Request(req.task, req.payload, req.scratchpad_ref, req.budget.slice_for_child(0.5), child_priors)
        )
        total_tokens += primary_res.tokens_used
        traces.append(primary_res.trace_summary)
        child_errors.append(primary_res.error_signals)

        # 2. If child hit a high-severity assumption conflict, bubble it upward immediately
        if primary_res.status == "conflict":
            coarse_err = UpwardErrorSignals.coarse_grain(child_errors, resolved_claims=set())
            elapsed_ms = max(1, int((time.perf_counter() - t0) * 1000))
            return Response(
                status="conflict",
                output=primary_res.output,
                confidence=primary_res.confidence,
                latency_ms=elapsed_ms,
                tokens_used=total_tokens,
                trace_summary=f"[{self.manifest.id}|O2:conflict] " + " -> ".join(traces),
                error_signals=coarse_err,
            )

        # 3. Verify primary output and update Plastic Trust Matrix
        self.scratchpad.write(req.scratchpad_ref, "candidate", primary_res.output)
        ver_res = self.verifier.invoke(
            Request("Verify candidate", {"key": "candidate"}, req.scratchpad_ref, req.budget.slice_for_child(0.2), child_priors)
        )
        total_tokens += ver_res.tokens_used
        passed = bool(ver_res.output.get("passed"))
        cal_delta = self.trust.update(primary_id, primary_res.confidence, 1.0 if passed else 0.0)
        eff_conf = self.trust.calibrate_confidence(primary_id, primary_res.confidence)

        if passed and eff_conf >= child_priors.min_confidence:
            elapsed_ms = max(1, int((time.perf_counter() - t0) * 1000))
            return Response(
                status="ok",
                output=primary_res.output,
                confidence=round(eff_conf, 3),
                latency_ms=elapsed_ms,
                tokens_used=total_tokens,
                trace_summary=f"[{self.manifest.id}|O2:fast:{primary_id}] " + " -> ".join(traces),
                error_signals=UpwardErrorSignals(calibration_delta=cal_delta),
            )

        # 4. Escalate to backup peer when primary fails verification or confidence gate
        backup_ids = [sid for sid in self.specialists if sid != primary_id]
        best_res = primary_res
        best_id = primary_id
        for bid in backup_ids:
            peer_res = self.specialists[bid].invoke(
                Request(req.task, req.payload, req.scratchpad_ref, req.budget.slice_for_child(0.4), child_priors)
            )
            total_tokens += peer_res.tokens_used
            traces.append(peer_res.trace_summary)
            self.scratchpad.write(req.scratchpad_ref, "candidate", peer_res.output)
            v2 = self.verifier.invoke(
                Request("Verify peer", {"key": "candidate"}, req.scratchpad_ref, req.budget.slice_for_child(0.2), child_priors)
            )
            total_tokens += v2.tokens_used
            p2 = bool(v2.output.get("passed"))
            cal2 = self.trust.update(bid, peer_res.confidence, 1.0 if p2 else 0.0)
            if p2:
                best_res, best_id, cal_delta = peer_res, bid, cal2
                break

        elapsed_ms = max(1, int((time.perf_counter() - t0) * 1000))
        return Response(
            status="ok",
            output=best_res.output,
            confidence=round(self.trust.calibrate_confidence(best_id, best_res.confidence), 3),
            latency_ms=elapsed_ms,
            tokens_used=total_tokens,
            trace_summary=f"[{self.manifest.id}|O2:escalated->{best_id}] " + " -> ".join(traces),
            error_signals=UpwardErrorSignals(calibration_delta=cal_delta),
        )


class Order3AdaptiveMetaAgent(UMMIModule):
    """
    Order-3 black box that revises its own DownwardPriors when Order-2
    bubbles up AssumptionConflicts from an Order-1 leaf.
    """

    def __init__(
        self,
        manifest: Manifest,
        scratchpad: Scratchpad,
        domain_solver: UMMIModule,
        schema_lookup: UMMIModule,
    ) -> None:
        super().__init__(manifest, scratchpad)
        self.domain_solver = domain_solver
        self.schema_lookup = schema_lookup

    def invoke(self, req: Request) -> Response:
        t0 = time.perf_counter()
        total_tokens = 0
        traces: List[str] = []
        priors = req.priors

        for attempt in range(1, 3):
            res = self.domain_solver.invoke(
                Request(req.task, req.payload, req.scratchpad_ref, req.budget.slice_for_child(0.65), priors)
            )
            total_tokens += res.tokens_used
            traces.append(res.trace_summary)

            if res.status == "ok":
                elapsed_ms = max(1, int((time.perf_counter() - t0) * 1000))
                return Response(
                    status="ok",
                    output=res.output,
                    confidence=res.confidence,
                    latency_ms=elapsed_ms,
                    tokens_used=total_tokens,
                    trace_summary=f"[{self.manifest.id}|O3:ok@{attempt}] " + " || ".join(traces),
                    error_signals=res.error_signals,
                )

            # Bottom-up surprise! Revise downward priors using schema_lookup
            if res.status == "conflict" and res.error_signals.assumption_conflicts:
                conflicted_claims = {c.claim for c in res.error_signals.assumption_conflicts}
                lookup_res = self.schema_lookup.invoke(
                    Request(
                        task="Resolve schema conflict",
                        payload={"uncertainties": res.error_signals.residual_uncertainty},
                        scratchpad_ref=req.scratchpad_ref,
                        budget=req.budget.slice_for_child(0.25),
                        priors=priors.for_child(),
                    )
                )
                total_tokens += lookup_res.tokens_used
                traces.append(lookup_res.trace_summary)

                # Drop falsified soft priors; inject verified hard fact for Attempt 2
                kept = [a for a in priors.assumptions if a.claim not in conflicted_claims]
                kept.append(Assumption(lookup_res.output["verified_rule"], weight=1.0, source_order=3))
                priors = DownwardPriors(
                    risk_posture=priors.risk_posture,
                    min_confidence=priors.min_confidence,
                    assumptions=kept,
                    focus_tags=priors.focus_tags,
                    exploration_temp=priors.exploration_temp,
                )

        elapsed_ms = max(1, int((time.perf_counter() - t0) * 1000))
        return Response("budget_exhausted", {}, 0.0, elapsed_ms, total_tokens, " || ".join(traces))


# =============================================================================
# 4. SIMULATIONS: (A) ASSUMPTION REVISION & (B) FAULT-TOLERANT PLASTIC ROUTING
# =============================================================================

def run_simulations() -> None:
    sb = Scratchpad()
    alpha_degraded = {"flag": False}  # Toggle to inject silent degradation mid-run

    def sql_alpha_backend(req: Request, s: Scratchpad):
        schema = s.read(req.scratchpad_ref, "db_schema") or []
        # Check whether any downward prior contradicts actual schema
        for a in req.priors.assumptions:
            if "users.active" in a.claim and "active" not in schema:
                return (
                    {"sql": None},
                    0.30,
                    90,
                    UpwardErrorSignals(
                        assumption_conflicts=[
                            AssumptionConflict(a.claim, f"Actual columns are {schema}", severity=0.92)
                        ],
                        novelty_score=0.65,
                        residual_uncertainty=["Which status_code integer represents active users?"],
                    ),
                )
        if alpha_degraded["flag"]:
            # Silently broken & overconfident! Claims 0.91 confidence on invalid SQL
            return ({"sql": "SELECT broken_col FROM users WHERE ???"}, 0.91, 120, UpwardErrorSignals())
        return ({"sql": "SELECT id FROM users WHERE status_code = 1;"}, 0.92, 110, UpwardErrorSignals())

    def sql_beta_backend(req: Request, s: Scratchpad):
        return ({"sql": "SELECT id FROM users WHERE status_code = 1;"}, 0.89, 135, UpwardErrorSignals())

    def verifier_backend(req: Request, s: Scratchpad):
        cand = s.read(req.scratchpad_ref, req.payload["key"]) or {}
        sql = cand.get("sql") or ""
        ok = "status_code = 1" in sql and "???" not in sql
        return ({"passed": ok}, 0.96, 40, UpwardErrorSignals())

    def schema_lookup_backend(req: Request, s: Scratchpad):
        s.write(req.scratchpad_ref, "active_mapping", "status_code = 1")
        return ({"verified_rule": "active users have status_code = 1"}, 0.98, 45, UpwardErrorSignals())

    sql_alpha = Order1Module(Manifest("sql-alpha-3b", 1, ["sql"], 140, 1.0), sb, sql_alpha_backend)
    sql_beta = Order1Module(Manifest("sql-beta-3b", 1, ["sql"], 160, 1.1), sb, sql_beta_backend)
    verifier = Order1Module(Manifest("sql-verify-1b", 1, ["verify"], 45, 0.4), sb, verifier_backend)
    lookup = Order1Module(Manifest("schema-lookup-1b", 1, ["schema"], 50, 0.5), sb, schema_lookup_backend)

    trust = PlasticTrustMatrix({"sql-alpha-3b": 0.90, "sql-beta-3b": 0.72}, lr=0.40)
    order2 = Order2PlasticCascade(
        Manifest("sql-domain-o2", 2, ["sql"], 350, 2.0),
        sb,
        specialists={"sql-alpha-3b": sql_alpha, "sql-beta-3b": sql_beta},
        verifier=verifier,
        trust_matrix=trust,
    )
    order3 = Order3AdaptiveMetaAgent(
        Manifest("meta-agent-o3", 3, ["end_to_end"], 800, 4.0),
        sb,
        domain_solver=order2,
        schema_lookup=lookup,
    )

    # --- SIMULATION A: Bottom-up assumption conflict overturns Order-3 prior ---
    print("=== SIMULATION A: Bidirectional Assumption Revision ===")
    ref_a = sb.create({"db_schema": ["id", "status_code", "created_at"]})
    stale_priors = DownwardPriors(
        risk_posture="strict_verified",
        min_confidence=0.88,
        assumptions=[Assumption("users.active exists", weight=0.80, source_order=3)],
        focus_tags=["sql", "schema"],
    )
    res_a = order3.invoke(
        Request("Fetch active user IDs", {}, ref_a, Budget(3, 5000, 2000), stale_priors)
    )
    print(f"Final Status: {res_a.status} | Output: {res_a.output} | Tokens: {res_a.tokens_used}")
    print(f"Trace: {res_a.trace_summary}\n")

    # --- SIMULATION B: Mid-run specialist degradation & plastic self-healing ---
    print("=== SIMULATION B: Plastic Routing Around a Degraded Module ===")
    clean_priors = DownwardPriors(
        risk_posture="strict_verified",
        min_confidence=0.85,
        assumptions=[Assumption("active users have status_code = 1", weight=1.0, source_order=3)],
        exploration_temp=0.05,
    )
    for step in range(1, 8):
        if step == 3:
            alpha_degraded["flag"] = True
            print("  --> [FAULT INJECTED] sql-alpha-3b is now silently broken & overconfident!")
        ref_b = sb.create({"db_schema": ["id", "status_code"]})
        res_b = order2.invoke(
            Request("Fetch active user IDs", {}, ref_b, Budget(2, 3000, 1000), clean_priors)
        )
        ta = trust.records["sql-alpha-3b"]
        tb = trust.records["sql-beta-3b"]
        print(
            f"Run {step}: {res_b.trace_summary:<78} | "
            f"trust(alpha={ta.trust:.2f}, bias={ta.calibration_bias:+.2f}) "
            f"trust(beta={tb.trust:.2f})"
        )


if __name__ == "__main__":
    run_simulations()
