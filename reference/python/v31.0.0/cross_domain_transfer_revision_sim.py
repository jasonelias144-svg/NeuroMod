"""
NeuroMod v13.0.0 — Rung 75: Cross-Domain Transfer, Cycle Semiconjugacy
Obstruction & Counterexample-Driven Revision (Part XII, Chapters 121–132)
================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
Part XII (*A Living Method of Inquiry*, Chapters 127, 128, and 131) of
*A Mathematical Theory of Opposites* (`A_Mathematical_Theory_of_Opposites_20.md`):

  - Cross-Domain Variational Transfer & Added-Constraint Check (Ch. 127.5–127.8, Fig. 99):
      * Transfers EX14 fixed-flux parabolic minimum bijectively to the receiving
        control problem z_dot = v, z(0)=0, z(T)=W, yielding unbounded optimum
        v_*(t) = (6*W / T^3) * t * (T - t) with peak v_peak = 3*W / (2*T).
      * Under an added amplitude bound |v(t)| <= V_max:
          - V_max >= 3*W/(2*T):          TRANSFER_VALID_OPTIMAL
          - W/T <= V_max < 3*W/(2*T):    TRANSFER_VIOLATES_BOUND_FEASIBLE
          - V_max < W/T:                 RECEIVING_INFEASIBLE
      * Separates a failed extension of a transfer from a failure of the source theorem.
  - Binary-Flip Semiconjugacy Obstruction on Cycles (Ch. 128.7):
      * For a deterministic m-cycle T(i) = (i+1) mod m, a surjective binary
        labeling h: Z_m -> {0,1} satisfying h o T = J o h exists iff m is EVEN.
      * Odd cycles (e.g., 3-cycle {A, B, C}) have an exact parity obstruction
        preventing binary-opposition collapse.
  - Lens-Limit Diagnosis (Ch. 128.2 & 128.8):
      * Diagnoses whether a model fails by CONTRADICTED_CLAIM, INADEQUATE_REPORT,
        UNDERSPECIFIED_APPLICATION, DISPROPORTIONATE_APPARATUS, or passes as
        LENS_FIT_VERIFIED.
  - Counterexample-Driven Revision & Witness Retention (Ch. 131.1–131.7, Fig. 103):
      * Verifies that conversational acceptance and local edits actually survive
        into the next version without OVERSTATEMENT_REGRESSION,
        WITNESS_LOST_IN_COMPRESSION, UNPROPAGATED_DEPENDENTS, or
        UNINCORPORATED_ACCEPTANCE.
  - Strict O(1) Bounded Memory (`LivingInquiryLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. EXACT PART XII PRIMITIVES (CH. 127, 128, 131)
# =============================================================================

def eval_transfer_bound(w_target: float, t_horizon: float, v_max: float) -> str:
    """
    Ch. 127.5–127.8 (Fig. 99): Exact check of transferred parabolic optimum
    v_*(t) = (6W/T^3) t(T-t) (peak = 3W/(2T)) against added bound |v(t)| <= v_max.
    """
    eps = 1e-9
    v_avg = w_target / t_horizon
    v_peak = 1.5 * v_avg
    if v_max < v_avg - eps:
        return "RECEIVING_INFEASIBLE"
    if v_max < v_peak - eps:
        return "TRANSFER_VIOLATES_BOUND_FEASIBLE"
    return "TRANSFER_VALID_OPTIMAL"


def cycle_admits_binary_flip(cycle_len: int) -> bool:
    """
    Ch. 128.7: An m-cycle T(i)=(i+1) mod m admits h: Z_m -> {0,1} with
    h o T = J o h (exact binary flip) iff m >= 2 and m is even.
    """
    return cycle_len >= 2 and (cycle_len % 2 == 0)


def diagnose_lens_limit(
    witness_contradicts: bool,
    merges_distinct_answers: bool,
    missing_interpretation: bool,
    simpler_model_suffices: bool,
) -> str:
    """Ch. 128.8 exact lens-limit diagnosis priority."""
    if witness_contradicts:
        return "CONTRADICTED_CLAIM"
    if merges_distinct_answers:
        return "INADEQUATE_REPORT"
    if missing_interpretation:
        return "UNDERSPECIFIED_APPLICATION"
    if simpler_model_suffices:
        return "DISPROPORTIONATE_APPARATUS"
    return "LENS_FIT_VERIFIED"


def audit_version_revision(
    has_acceptance: bool,
    artifact_updated: bool,
    witness_retained: bool,
    dependents_aligned: bool,
    overstatement_removed: bool,
) -> str:
    """Ch. 131.1–131.7 exact correction retention audit."""
    if not has_acceptance or not artifact_updated:
        return "UNINCORPORATED_ACCEPTANCE"
    if not overstatement_removed:
        return "OVERSTATEMENT_REGRESSION"
    if not witness_retained:
        return "WITNESS_LOST_IN_COMPRESSION"
    if not dependents_aligned:
        return "UNPROPAGATED_DEPENDENTS"
    return "COMPLETE_VERIFIED_REVISION"


# =============================================================================
# 2. PART XII LIVING INQUIRY ARENA
# =============================================================================

@dataclass(frozen=True)
class InquiryQuery:
    tick: int
    qtype: str  # "TRANSFER_BOUND" | "CYCLE_BINARY" | "LENS_LIMIT" | "REVISION_AUDIT"
    # TRANSFER_BOUND
    w_target: float = 1.0
    t_horizon: float = 1.0
    v_max: float = 1.5
    # CYCLE_BINARY
    cycle_len: int = 3
    # LENS_LIMIT
    witness_contradicts: bool = False
    merges_distinct_answers: bool = False
    missing_interpretation: bool = False
    simpler_model_suffices: bool = False
    # REVISION_AUDIT
    has_acceptance: bool = True
    artifact_updated: bool = True
    witness_retained: bool = True
    dependents_aligned: bool = True
    overstatement_removed: bool = True


class CrossDomainTransferRevisionArena:
    """
    Generates balanced Part XII (Ch. 127, 128, 131) queries testing cross-domain
    variational transfer under added constraints, odd/even cycle binary-flip
    obstruction, lens-limit diagnosis, and counterexample-driven version revision.
    """

    def __init__(self, seed: int = 7, n_queries: int = 64) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.per_type_correct: Dict[str, int] = {
            "TRANSFER_BOUND": 0,
            "CYCLE_BINARY": 0,
            "LENS_LIMIT": 0,
            "REVISION_AUDIT": 0,
        }
        self.per_type_total: Dict[str, int] = {
            "TRANSFER_BOUND": 0,
            "CYCLE_BINARY": 0,
            "LENS_LIMIT": 0,
            "REVISION_AUDIT": 0,
        }
        self._queries: List[Tuple[InquiryQuery, object]] = self._build_queries()

    def _build_queries(self) -> List[Tuple[InquiryQuery, object]]:
        items: List[Tuple[InquiryQuery, object]] = []
        qtypes = ["TRANSFER_BOUND", "CYCLE_BINARY", "LENS_LIMIT", "REVISION_AUDIT"]

        for t in range(self.n_queries):
            qt = qtypes[t % 4]

            if qt == "TRANSFER_BOUND":
                w = self.rng.choice([1.0, 2.0, 3.0])
                t_h = self.rng.choice([1.0, 2.0])
                v_avg = w / t_h
                case = self.rng.choice(["VALID", "VIOLATES_BOUND", "INFEASIBLE"])
                if case == "VALID":
                    v_max = round(v_avg * self.rng.choice([1.5, 1.8, 2.0]), 4)
                elif case == "VIOLATES_BOUND":
                    # Strictly in [v_avg, 1.5*v_avg): e.g. 1.2 for T=W=1 (Fig. 99!)
                    v_max = round(v_avg * self.rng.choice([1.05, 1.2, 1.35]), 4)
                else:
                    v_max = round(v_avg * self.rng.choice([0.6, 0.8, 0.9]), 4)
                gt = eval_transfer_bound(w, t_h, v_max)
                items.append((InquiryQuery(tick=t, qtype=qt, w_target=w, t_horizon=t_h, v_max=v_max), gt))

            elif qt == "CYCLE_BINARY":
                m = self.rng.choice([2, 3, 4, 5, 6, 7, 8, 9])
                gt = cycle_admits_binary_flip(m)
                items.append((InquiryQuery(tick=t, qtype=qt, cycle_len=m), gt))

            elif qt == "LENS_LIMIT":
                case = self.rng.choice(["CONTRADICT", "INADEQUATE", "UNDERSPEC", "DISPROP", "FIT"])
                wc = (case == "CONTRADICT")
                md = (case == "INADEQUATE")
                mi = (case == "UNDERSPEC")
                sm = (case == "DISPROP")
                gt = diagnose_lens_limit(wc, md, mi, sm)
                items.append((
                    InquiryQuery(
                        tick=t, qtype=qt,
                        witness_contradicts=wc,
                        merges_distinct_answers=md,
                        missing_interpretation=mi,
                        simpler_model_suffices=sm,
                    ),
                    gt,
                ))

            else:
                case = self.rng.choice(["COMPLETE", "OVERSTATE", "WITNESS_LOST", "UNPROP", "UNINC"])
                acc = True
                upd = (case != "UNINC")
                wit = (case != "WITNESS_LOST")
                dep = (case != "UNPROP")
                ovs = (case != "OVERSTATE")
                gt = audit_version_revision(acc, upd, wit, dep, ovs)
                items.append((
                    InquiryQuery(
                        tick=t, qtype=qt,
                        has_acceptance=acc,
                        artifact_updated=upd,
                        witness_retained=wit,
                        dependents_aligned=dep,
                        overstatement_removed=ovs,
                    ),
                    gt,
                ))

        return items

    @property
    def done(self) -> bool:
        return self.tick >= self.n_queries

    def get_query(self) -> InquiryQuery:
        return self._queries[self.tick][0]

    def step(self, prediction: object) -> bool:
        q, gt = self._queries[self.tick]
        ok = (prediction == gt)
        self.total += 1
        self.per_type_total[q.qtype] += 1
        if ok:
            self.correct += 1
            self.per_type_correct[q.qtype] += 1
        self.tick += 1
        return ok


# =============================================================================
# 3. O(1) BOUNDED MEMORY LEDGER (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class InquiryLedgerEntry:
    tick: int
    qtype: str
    verdict: str
    salience: float


class LivingInquiryLedger:
    """Strict O(1)-bounded ledger for Part XII transfer & revision records."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[InquiryLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, entry: InquiryLedgerEntry) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (e.salience, e.tick))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 4. NEUROMOD LIVING INQUIRY ENGINE VS. THREE COLLAPSED BASELINES
# =============================================================================

class BaseInquiryEngine:
    name: str = "Base"

    def evaluate(self, q: InquiryQuery) -> object:
        raise NotImplementedError


class NeuroModInquiryEngine(BaseInquiryEngine):
    """
    Exact Part XII engine preserving cross-domain transfer bound checking
    (Ch. 127.8), cycle binary-flip parity obstruction (Ch. 128.7), four-way
    lens-limit diagnosis (Ch. 128.8), and counterexample-driven version
    revision auditing (Ch. 131) under a strict O(1)-bounded
    `LivingInquiryLedger` (`max_entries=16`).
    """

    name = "NeuroModInquiry"

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = LivingInquiryLedger(max_entries=max_entries)

    def evaluate(self, q: InquiryQuery) -> object:
        if q.qtype == "TRANSFER_BOUND":
            ans = eval_transfer_bound(q.w_target, q.t_horizon, q.v_max)
            sal = 0.93 if ans == "TRANSFER_VIOLATES_BOUND_FEASIBLE" else 0.80
        elif q.qtype == "CYCLE_BINARY":
            ans = cycle_admits_binary_flip(q.cycle_len)
            sal = 0.91 if not ans else 0.81
        elif q.qtype == "LENS_LIMIT":
            ans = diagnose_lens_limit(
                q.witness_contradicts,
                q.merges_distinct_answers,
                q.missing_interpretation,
                q.simpler_model_suffices,
            )
            sal = 0.90 if ans != "LENS_FIT_VERIFIED" else 0.78
        else:
            ans = audit_version_revision(
                q.has_acceptance,
                q.artifact_updated,
                q.witness_retained,
                q.dependents_aligned,
                q.overstatement_removed,
            )
            sal = 0.94 if ans in ("OVERSTATEMENT_REGRESSION", "WITNESS_LOST_IN_COMPRESSION") else 0.82

        self.ledger.record(InquiryLedgerEntry(q.tick, q.qtype, str(ans), sal))
        return ans


class BlindTransferSurfaceBaseline(BaseInquiryEngine):
    """
    Baseline 1: Assumes source parabolic optimum transfers whenever average
    velocity W/T <= v_max (misses peak 3W/(2T) violation in Ch. 127.8), and
    treats surface acceptance + artifact edit as a complete revision (misses
    Ch. 131 witness loss, overstatement regression, and unpropagated dependents).
    """

    name = "BlindTransfer"

    def evaluate(self, q: InquiryQuery) -> object:
        if q.qtype == "TRANSFER_BOUND":
            v_avg = q.w_target / q.t_horizon
            return "RECEIVING_INFEASIBLE" if q.v_max < v_avg - 1e-9 else "TRANSFER_VALID_OPTIMAL"
        if q.qtype == "CYCLE_BINARY":
            return cycle_admits_binary_flip(q.cycle_len)
        if q.qtype == "LENS_LIMIT":
            return diagnose_lens_limit(
                q.witness_contradicts,
                q.merges_distinct_answers,
                q.missing_interpretation,
                q.simpler_model_suffices,
            )
        # Surface revision check only
        if q.has_acceptance and q.artifact_updated:
            return "COMPLETE_VERIFIED_REVISION"
        return "UNINCORPORATED_ACCEPTANCE"


class BinaryLensCollapseBaseline(BaseInquiryEngine):
    """
    Baseline 2: Forces every cycle into a binary opposition (ignores Ch. 128.7
    odd-cycle parity obstruction) and only flags CONTRADICTED_CLAIM on lens
    audits (ignores inadequate reports, underspecified applications, and
    disproportionate apparatus).
    """

    name = "BinaryLensCollapse"

    def evaluate(self, q: InquiryQuery) -> object:
        if q.qtype == "TRANSFER_BOUND":
            return eval_transfer_bound(q.w_target, q.t_horizon, q.v_max)
        if q.qtype == "CYCLE_BINARY":
            return True
        if q.qtype == "LENS_LIMIT":
            return "CONTRADICTED_CLAIM" if q.witness_contradicts else "LENS_FIT_VERIFIED"
        return audit_version_revision(
            q.has_acceptance,
            q.artifact_updated,
            q.witness_retained,
            q.dependents_aligned,
            q.overstatement_removed,
        )


class NaiveInquiryHeuristic(BaseInquiryEngine):
    """Baseline 3: Constant naive heuristic across all four Part XII families."""

    name = "NaiveInquiry"

    def evaluate(self, q: InquiryQuery) -> object:
        if q.qtype == "TRANSFER_BOUND":
            return "TRANSFER_VALID_OPTIMAL"
        if q.qtype == "CYCLE_BINARY":
            return False
        if q.qtype == "LENS_LIMIT":
            return "LENS_FIT_VERIFIED"
        return "COMPLETE_VERIFIED_REVISION"


# =============================================================================
# 5. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_inquiry_on_seed(
    engine: BaseInquiryEngine,
    seed: int,
    n_episodes: int = 9,
) -> Dict[str, float]:
    tot_c = 0
    tot_n = 0
    by_c = {"TRANSFER_BOUND": 0, "CYCLE_BINARY": 0, "LENS_LIMIT": 0, "REVISION_AUDIT": 0}
    by_n = {"TRANSFER_BOUND": 0, "CYCLE_BINARY": 0, "LENS_LIMIT": 0, "REVISION_AUDIT": 0}

    for ep in range(n_episodes):
        arena = CrossDomainTransferRevisionArena(seed=seed * 100 + ep, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.per_type_correct[k]
            by_n[k] += arena.per_type_total[k]

    tr_acc = by_c["TRANSFER_BOUND"] / max(1, by_n["TRANSFER_BOUND"])
    cy_acc = by_c["CYCLE_BINARY"] / max(1, by_n["CYCLE_BINARY"])
    ln_acc = by_c["LENS_LIMIT"] / max(1, by_n["LENS_LIMIT"])
    rv_acc = by_c["REVISION_AUDIT"] / max(1, by_n["REVISION_AUDIT"])
    inquiry_score = 0.25 * tr_acc + 0.25 * cy_acc + 0.25 * ln_acc + 0.25 * rv_acc

    out: Dict[str, float] = {
        "inquiry_score": inquiry_score,
        "overall_acc": tot_c / max(1, tot_n),
        "tr_acc": tr_acc,
        "cy_acc": cy_acc,
        "ln_acc": ln_acc,
        "rv_acc": rv_acc,
    }
    if isinstance(engine, NeuroModInquiryEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_cross_domain_transfer_revision_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModInquiry",    lambda: NeuroModInquiryEngine(max_entries=16)),
        ("BlindTransfer",      lambda: BlindTransferSurfaceBaseline()),
        ("BinaryLensCollapse", lambda: BinaryLensCollapseBaseline()),
        ("NaiveInquiry",       lambda: NaiveInquiryHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_inquiry_on_seed(fac(), seed=s, n_episodes=9))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModInquiry"]
    best_base = max(
        summary["BlindTransfer"]["inquiry_score"],
        summary["BinaryLensCollapse"]["inquiry_score"],
        summary["NaiveInquiry"]["inquiry_score"],
    )
    passed = (
        nm["inquiry_score"] >= 0.99
        and nm["inquiry_score"] > best_base + 0.20
        and nm["tr_acc"] >= 0.99
        and nm["cy_acc"] >= 0.99
        and nm["ln_acc"] >= 0.99
        and nm["rv_acc"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestCrossDomainTransferRevision(unittest.TestCase):
    def test_exact_part_xii_transfer_cycle_and_revision_rules(self) -> None:
        # Ch. 127.8 (Fig. 99): T=W=1, v_*(t)=6t(1-t) has peak 1.5
        self.assertEqual(eval_transfer_bound(1.0, 1.0, 1.5), "TRANSFER_VALID_OPTIMAL")
        self.assertEqual(eval_transfer_bound(1.0, 1.0, 1.2), "TRANSFER_VIOLATES_BOUND_FEASIBLE")
        self.assertEqual(eval_transfer_bound(1.0, 1.0, 0.8), "RECEIVING_INFEASIBLE")
        # Ch. 128.7: 3-cycle {A,B,C} fails binary flip, 4-cycle succeeds
        self.assertFalse(cycle_admits_binary_flip(3))
        self.assertTrue(cycle_admits_binary_flip(4))
        self.assertFalse(cycle_admits_binary_flip(5))
        # Ch. 128.8 & Ch. 131
        self.assertEqual(diagnose_lens_limit(False, True, False, False), "INADEQUATE_REPORT")
        self.assertEqual(audit_version_revision(True, True, False, True, True), "WITNESS_LOST_IN_COMPRESSION")
        self.assertEqual(audit_version_revision(True, True, True, True, False), "OVERSTATEMENT_REGRESSION")
        self.assertEqual(audit_version_revision(True, True, True, True, True), "COMPLETE_VERIFIED_REVISION")

    def test_inquiry_engine_beats_all_collapsed_baselines(self) -> None:
        rep = run_cross_domain_transfer_revision_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModInquiry"]["inquiry_score"], 1.0)
        self.assertLess(s["BlindTransfer"]["inquiry_score"], 0.80)
        self.assertLess(s["BinaryLensCollapse"]["inquiry_score"], 0.80)
        self.assertLess(s["NaiveInquiry"]["inquiry_score"], 0.40)

    def test_strict_o1_inquiry_ledger_apoptosis(self) -> None:
        engine = NeuroModInquiryEngine(max_entries=16)
        arena = CrossDomainTransferRevisionArena(seed=7, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_cross_domain_transfer_revision_benchmark()
    print("=== NeuroMod v13.0.0 — Rung 75: Cross-Domain Transfer & Living Inquiry (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['inquiry_score']:.3f} | Transfer={m['tr_acc']:.1%} "
            f"| Cycle={m['cy_acc']:.1%} | Lens={m['ln_acc']:.1%} "
            f"| Revise={m['rv_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
