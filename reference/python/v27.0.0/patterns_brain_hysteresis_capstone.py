"""
NeuroMod v14.0.0 — Rung 81: Patterns, Quotients, Robust Dimension & Hysteresis
Capstone (Unified 4-Phase, 64-Tick Benchmark)
================================================================================

Zero-dependency Python 3 capstone integrating Rungs 77–80 from
`012-00-00-DPSK-Patterns_and_the_Brain.txt` under a single O(1)-bounded ledger
(`PatternsBrainCapstoneLedger`, max_entries=16):

  - Phase 1 (QUOTIENT_LUMP, ticks 0–15):
      Exact Moore partition refinement, coarsening distortion D(~), strong
      stochastic lumpability, and (eps, delta) approximation tradeoffs.
  - Phase 2 (ROBUST_DIM, ticks 16–31):
      Dimension Freedom (d=1), geometric sphere-packing bound d_pack, Fano
      capacity bound d_Fano + hard SNR ceiling R^2/(2 sigma^2), and combined
      two-constraint regime classification.
  - Phase 3 (SPARSE_META, ticks 32–47):
      Sparse expansion capacity scaling, Sleep-APL inhibition gain control,
      linear descent ker(T) <= ker(q) + Eckart–Young SVD error, and Bayesian
      MESU uncertainty-gated metaplasticity.
  - Phase 4 (HYST_RAFT, ticks 48–63):
      Preisach relay hysteresis, Return-Point Memory / wiping-out erasure,
      Operator-vs-State identity separation, and controlled raft whirlpool escape.

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from joint_sufficiency_lumpability_sim import (
    InstantTaskOnlyBaseline,
    JointSufficiencyLumpabilityArena,
    NaiveQuotientHeuristic,
    NeuroModQuotientEngine,
)
from preisach_hysteresis_raft_sim import (
    MemorylessInstantBaseline,
    NaiveHysteresisHeuristic,
    NeuroModHysteresisRaftEngine,
    PreisachHysteresisRaftArena,
)
from robust_dimension_fano_sim import (
    NaiveDimHeuristic,
    NaiveLog2PRBaseline,
    NeuroModDimensionEngine,
    RobustDimensionFanoArena,
)
from sparse_capacity_metaplasticity_sim import (
    DenseSGDNoMESUBaseline,
    NaiveSparseHeuristic,
    NeuroModSparseMetaEngine,
    SparseCapacityMetaplasticityArena,
)


# =============================================================================
# 1. UNIFIED 4-PHASE, 64-TICK CAPSTONE ARENA
# =============================================================================

@dataclass(frozen=True)
class PatternsCapstoneTask:
    tick: int
    phase: str  # "QUOTIENT_LUMP" | "ROBUST_DIM" | "SPARSE_META" | "HYST_RAFT"
    payload: object


class PatternsBrainCapstoneArena:
    """
    4-phase, 64-tick capstone arena sequencing 16 queries from each of
    Rungs 77, 78, 79, and 80.
    """

    PHASES = ("QUOTIENT_LUMP", "ROBUST_DIM", "SPARSE_META", "HYST_RAFT")

    def __init__(self, seed: int = 7) -> None:
        self.a77 = JointSufficiencyLumpabilityArena(seed=seed * 17 + 1, n_queries=16)
        self.a78 = RobustDimensionFanoArena(seed=seed * 17 + 2, n_queries=16)
        self.a79 = SparseCapacityMetaplasticityArena(seed=seed * 17 + 3, n_queries=16)
        self.a80 = PreisachHysteresisRaftArena(seed=seed * 17 + 4, n_queries=16)
        self.tick = 0
        self.total_ticks = 64
        self.phase_correct: Dict[str, int] = {p: 0 for p in self.PHASES}
        self.phase_total: Dict[str, int] = {p: 0 for p in self.PHASES}

    @property
    def done(self) -> bool:
        return self.tick >= self.total_ticks

    def _active_phase_and_arena(self) -> Tuple[str, object]:
        idx = self.tick // 16
        phase = self.PHASES[idx]
        if idx == 0:
            return phase, self.a77
        if idx == 1:
            return phase, self.a78
        if idx == 2:
            return phase, self.a79
        return phase, self.a80

    def get_task(self) -> PatternsCapstoneTask:
        phase, arena = self._active_phase_and_arena()
        return PatternsCapstoneTask(tick=self.tick, phase=phase, payload=arena.get_query())

    def step(self, prediction: object) -> bool:
        phase, arena = self._active_phase_and_arena()
        ok = arena.step(prediction)
        self.phase_total[phase] += 1
        if ok:
            self.phase_correct[phase] += 1
        self.tick += 1
        return ok


# =============================================================================
# 2. UNIFIED O(1) BOUNDED CAPSTONE LEDGER (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class PatternsCapstoneLedgerEntry:
    tick: int
    phase: str
    verdict: str
    salience: float


class PatternsBrainCapstoneLedger:
    """Strict O(1)-bounded unified ledger across all four v14.0.0 phases."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[PatternsCapstoneLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, entry: PatternsCapstoneLedgerEntry) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (e.salience, e.tick))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 3. UNIFIED NEUROMOD CAPSTONE ENGINE VS. THREE COLLAPSED BASELINES
# =============================================================================

class BasePatternsCapstoneEngine:
    name: str = "Base"

    def evaluate(self, task: PatternsCapstoneTask) -> object:
        raise NotImplementedError


class NeuroModPatternsCapstoneEngine(BasePatternsCapstoneEngine):
    """
    Unified NeuroMod v14.0.0 capstone engine routing across Rungs 77–80 under
    one O(1)-bounded `PatternsBrainCapstoneLedger`.
    """

    name = "NeuroModV14Cap"

    def __init__(self, max_entries: int = 16) -> None:
        self.e77 = NeuroModQuotientEngine(max_entries=max_entries)
        self.e78 = NeuroModDimensionEngine(max_entries=max_entries)
        self.e79 = NeuroModSparseMetaEngine(max_entries=max_entries)
        self.e80 = NeuroModHysteresisRaftEngine(max_entries=max_entries)
        self.ledger = PatternsBrainCapstoneLedger(max_entries=max_entries)

    def evaluate(self, task: PatternsCapstoneTask) -> object:
        if task.phase == "QUOTIENT_LUMP":
            ans = self.e77.evaluate(task.payload)
            sal = 0.88
        elif task.phase == "ROBUST_DIM":
            ans = self.e78.evaluate(task.payload)
            sal = 0.92
        elif task.phase == "SPARSE_META":
            ans = self.e79.evaluate(task.payload)
            sal = 0.90
        else:
            ans = self.e80.evaluate(task.payload)
            sal = 0.94

        self.ledger.record(PatternsCapstoneLedgerEntry(task.tick, task.phase, str(ans), sal))
        return ans


class NoDimNoHystBaseline(BasePatternsCapstoneEngine):
    """
    Baseline 1: Exact on Quotient (P1) and Sparse-MESU (P3), but collapses to
    refuted log2(C) on Dimension (P2) and memoryless instant on Hysteresis (P4).
    """

    name = "NoDimNoHyst"

    def __init__(self) -> None:
        self.e77 = NeuroModQuotientEngine(max_entries=16)
        self.e78 = NaiveLog2PRBaseline()
        self.e79 = NeuroModSparseMetaEngine(max_entries=16)
        self.e80 = MemorylessInstantBaseline()

    def evaluate(self, task: PatternsCapstoneTask) -> object:
        if task.phase == "QUOTIENT_LUMP":
            return self.e77.evaluate(task.payload)
        if task.phase == "ROBUST_DIM":
            return self.e78.evaluate(task.payload)
        if task.phase == "SPARSE_META":
            return self.e79.evaluate(task.payload)
        return self.e80.evaluate(task.payload)


class NoQuotientNoSparseBaseline(BasePatternsCapstoneEngine):
    """
    Baseline 2: Exact on Dimension (P2) and Hysteresis (P4), but collapses to
    InstantTaskOnly on Quotient (P1) and DenseSGDNoMESU on Sparse-MESU (P3).
    """

    name = "NoQuotNoSparse"

    def __init__(self) -> None:
        self.e77 = InstantTaskOnlyBaseline()
        self.e78 = NeuroModDimensionEngine(max_entries=16)
        self.e79 = DenseSGDNoMESUBaseline()
        self.e80 = NeuroModHysteresisRaftEngine(max_entries=16)

    def evaluate(self, task: PatternsCapstoneTask) -> object:
        if task.phase == "QUOTIENT_LUMP":
            return self.e77.evaluate(task.payload)
        if task.phase == "ROBUST_DIM":
            return self.e78.evaluate(task.payload)
        if task.phase == "SPARSE_META":
            return self.e79.evaluate(task.payload)
        return self.e80.evaluate(task.payload)


class NaivePatternsCapstoneBaseline(BasePatternsCapstoneEngine):
    """Baseline 3: Naive heuristics across all four v14.0.0 phases."""

    name = "NaiveV14Cap"

    def __init__(self) -> None:
        self.e77 = NaiveQuotientHeuristic()
        self.e78 = NaiveDimHeuristic()
        self.e79 = NaiveSparseHeuristic()
        self.e80 = NaiveHysteresisHeuristic()

    def evaluate(self, task: PatternsCapstoneTask) -> object:
        if task.phase == "QUOTIENT_LUMP":
            return self.e77.evaluate(task.payload)
        if task.phase == "ROBUST_DIM":
            return self.e78.evaluate(task.payload)
        if task.phase == "SPARSE_META":
            return self.e79.evaluate(task.payload)
        return self.e80.evaluate(task.payload)


# =============================================================================
# 4. EVALUATION & 5-SEED CAPSTONE BENCHMARK
# =============================================================================

def evaluate_patterns_capstone_on_seed(
    engine: BasePatternsCapstoneEngine,
    seed: int,
    n_episodes: int = 8,
) -> Dict[str, float]:
    by_c = {p: 0 for p in PatternsBrainCapstoneArena.PHASES}
    by_n = {p: 0 for p in PatternsBrainCapstoneArena.PHASES}

    for ep in range(n_episodes):
        arena = PatternsBrainCapstoneArena(seed=seed * 100 + ep)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_task()))
        for p in PatternsBrainCapstoneArena.PHASES:
            by_c[p] += arena.phase_correct[p]
            by_n[p] += arena.phase_total[p]

    p1 = by_c["QUOTIENT_LUMP"] / max(1, by_n["QUOTIENT_LUMP"])
    p2 = by_c["ROBUST_DIM"] / max(1, by_n["ROBUST_DIM"])
    p3 = by_c["SPARSE_META"] / max(1, by_n["SPARSE_META"])
    p4 = by_c["HYST_RAFT"] / max(1, by_n["HYST_RAFT"])
    cap_score = 0.25 * p1 + 0.25 * p2 + 0.25 * p3 + 0.25 * p4

    out: Dict[str, float] = {
        "capstone_score": cap_score,
        "p1_quotient": p1,
        "p2_dim": p2,
        "p3_sparse": p3,
        "p4_hyst": p4,
    }
    if isinstance(engine, NeuroModPatternsCapstoneEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_patterns_brain_hysteresis_capstone_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModV14Cap", lambda: NeuroModPatternsCapstoneEngine(max_entries=16)),
        ("NoQuotNoSparse", lambda: NoQuotientNoSparseBaseline()),
        ("NoDimNoHyst",    lambda: NoDimNoHystBaseline()),
        ("NaiveV14Cap",    lambda: NaivePatternsCapstoneBaseline()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_patterns_capstone_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModV14Cap"]
    best_base = max(
        summary["NoQuotNoSparse"]["capstone_score"],
        summary["NoDimNoHyst"]["capstone_score"],
        summary["NaiveV14Cap"]["capstone_score"],
    )
    passed = (
        nm["capstone_score"] >= 0.99
        and nm["capstone_score"] > best_base + 0.12
        and nm["p1_quotient"] >= 0.99
        and nm["p2_dim"] >= 0.99
        and nm["p3_sparse"] >= 0.99
        and nm["p4_hyst"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 5. UNIT TESTS
# =============================================================================

class TestPatternsBrainHysteresisCapstone(unittest.TestCase):
    def test_capstone_beats_all_collapsed_baselines(self) -> None:
        rep = run_patterns_brain_hysteresis_capstone_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModV14Cap"]["capstone_score"], 1.0)
        self.assertLess(s["NoQuotNoSparse"]["capstone_score"], 0.88)
        self.assertLess(s["NoDimNoHyst"]["capstone_score"], 0.80)
        self.assertLess(s["NaiveV14Cap"]["capstone_score"], 0.25)

    def test_strict_o1_unified_capstone_ledger_apoptosis(self) -> None:
        engine = NeuroModPatternsCapstoneEngine(max_entries=16)
        arena = PatternsBrainCapstoneArena(seed=7)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_task()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_patterns_brain_hysteresis_capstone_benchmark()
    print("=== NeuroMod v14.0.0 — Rung 81: Patterns, Quotients, Robust Dimension & Hysteresis Capstone (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:16s} | Score={m['capstone_score']:.3f} | P1(Quot)={m['p1_quotient']:.1%} "
            f"| P2(Dim)={m['p2_dim']:.1%} | P3(Sparse)={m['p3_sparse']:.1%} "
            f"| P4(Hyst)={m['p4_hyst']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
