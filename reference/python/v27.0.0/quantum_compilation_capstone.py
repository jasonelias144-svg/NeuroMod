"""
NeuroMod v21.0.0 — Rung 116: Unified 4-Phase Quantum Circuit Compilation Capstone
================================================================================

Zero-dependency Python 3 capstone simulation and benchmark uniting Rungs 112–115
into a single 4-phase, 64-tick pipeline governed by one strict O(1)-bounded
ledger (`QuantumCompilationLedger`, max_entries=16):

  - Phase 0 (Ticks  0–15): Inverse-Square-Root Phasing, Geometric/Prefix Minimax,
                           Coupled Chebyshev Rounding & Bipolar Parity (Rung 112)
  - Phase 1 (Ticks 16–31): Finite-Field F_{2^12} Tower Arithmetic, Bilinear Rank
                           Bounds, Dual-Norm Derivatives & HMR Erasure (Rung 113)
  - Phase 2 (Ticks 32–47): Reversible DQI Decoding, Rescaled Berlekamp-Massey,
                           Frobenius-Newton Block-Toeplitz & Cyclic-Ring (Rung 114)
  - Phase 3 (Ticks 48–63): Chemistry SOS/Gauge Invariance, Plane-Rotation Concavity,
                           Mixed-Difference XOR & QIS Subsystem Recovery (Rung 115)

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from chemistry_gauge_qis_sim import (
    ChemQISArena,
    NaiveChemQISHeuristic,
    NeuroModChemQISEngine,
    UncheckedGaugeInteriorRotBaseline,
    UncheckedXORQISBaseline,
)
from dqi_bm_block_schur_sim import (
    DQIDecodingArena,
    NaiveDQIHeuristic,
    NeuroModDQIDecodingEngine,
    OverShiftLinearQTCostBaseline,
    ZeroRetainUncheckedToeplitzBaseline,
)
from gf_tower_bilinear_sim import (
    Blanket15cUncheckedDualBaseline,
    FlatChainNoRankCheckBaseline,
    GFTowerBilinearArena,
    NaiveGFHeuristic,
    NeuroModGFTowerEngine,
)
from invsqrt_minimax_phase_sim import (
    ArithMidpointUncheckedLPBaseline,
    InvSqrtPhaseArena,
    NaiveInvSqrtHeuristic,
    NeuroModInvSqrtPhaseEngine,
    UncoupledEqualWidthBaseline,
)


# =============================================================================
# 1. UNIFIED 4-PHASE, 64-TICK CAPSTONE ARENA
# =============================================================================

@dataclass(frozen=True)
class V21CapstoneQuery:
    tick: int
    phase: int  # 0=InvSqrtPhase, 1=GFTower, 2=DQIBM, 3=ChemQIS
    payload: object


class QuantumCompilationCapstoneArena:
    """4-phase, 64-tick arena (16 ticks per phase) uniting Rungs 112–115."""

    PHASE_NAMES = ("invsqrt_phase", "gf_tower", "dqi_bm", "chem_qis")

    def __init__(self, seed: int = 7) -> None:
        self.a0 = InvSqrtPhaseArena(seed=seed * 10 + 1, n_queries=16)
        self.a1 = GFTowerBilinearArena(seed=seed * 10 + 2, n_queries=16)
        self.a2 = DQIDecodingArena(seed=seed * 10 + 3, n_queries=16)
        self.a3 = ChemQISArena(seed=seed * 10 + 4, n_queries=16)
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.phase_correct: List[int] = [0, 0, 0, 0]
        self.phase_total: List[int] = [0, 0, 0, 0]

    @property
    def done(self) -> bool:
        return self.tick >= 64

    def _active_arena(self) -> Tuple[int, object]:
        phase = self.tick // 16
        return phase, (self.a0, self.a1, self.a2, self.a3)[phase]

    def get_query(self) -> V21CapstoneQuery:
        phase, arena = self._active_arena()
        return V21CapstoneQuery(tick=self.tick, phase=phase, payload=arena.get_query())

    def step(self, verdict: str) -> bool:
        phase, arena = self._active_arena()
        ok = arena.step(verdict)
        self.total += 1
        self.phase_total[phase] += 1
        if ok:
            self.correct += 1
            self.phase_correct[phase] += 1
        self.tick += 1
        return ok


# =============================================================================
# 2. STRICT O(1) BOUNDED LEDGER & UNIFIED CAPSTONE ENGINE
# =============================================================================

@dataclass(frozen=True)
class V21CapstoneLedgerEntry:
    tick: int
    phase: int
    verdict: str


class QuantumCompilationLedger:
    """Strict O(1) bounded unified ledger with oldest-entry apoptosis."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[V21CapstoneLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, tick: int, phase: int, verdict: str) -> None:
        self.entries.append(V21CapstoneLedgerEntry(tick, phase, verdict))
        while len(self.entries) > self.max_entries:
            self.entries.pop(0)
            self.pruned_count += 1


class NeuroModQuantumCompilationCapstone:
    """Unified NeuroMod v21.0.0 Rung 116 capstone engine across Rungs 112–115."""

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = QuantumCompilationLedger(max_entries=max_entries)
        self.e0 = NeuroModInvSqrtPhaseEngine(max_entries=max_entries)
        self.e1 = NeuroModGFTowerEngine(max_entries=max_entries)
        self.e2 = NeuroModDQIDecodingEngine(max_entries=max_entries)
        self.e3 = NeuroModChemQISEngine(max_entries=max_entries)

    def evaluate(self, q: V21CapstoneQuery) -> str:
        if q.phase == 0:
            verdict = self.e0.evaluate(q.payload)
        elif q.phase == 1:
            verdict = self.e1.evaluate(q.payload)
        elif q.phase == 2:
            verdict = self.e2.evaluate(q.payload)
        else:
            verdict = self.e3.evaluate(q.payload)
        self.ledger.record(q.tick, q.phase, verdict)
        return verdict


# =============================================================================
# 3. COLLAPSED CAPSTONE BASELINES
# =============================================================================

class CollapsedCapstoneA:
    """Collapsed capstone baseline #1 (uncoupled/flat/zero-retain/unchecked-gauge)."""

    def __init__(self) -> None:
        self.b0 = UncoupledEqualWidthBaseline()
        self.b1 = FlatChainNoRankCheckBaseline()
        self.b2 = ZeroRetainUncheckedToeplitzBaseline()
        self.b3 = UncheckedGaugeInteriorRotBaseline()

    def evaluate(self, q: V21CapstoneQuery) -> str:
        return (self.b0, self.b1, self.b2, self.b3)[q.phase].evaluate(q.payload)


class CollapsedCapstoneB:
    """Collapsed capstone baseline #2 (arith-LP/blanket-1.5c/overshift/unchecked-QIS)."""

    def __init__(self) -> None:
        self.b0 = ArithMidpointUncheckedLPBaseline()
        self.b1 = Blanket15cUncheckedDualBaseline()
        self.b2 = OverShiftLinearQTCostBaseline()
        self.b3 = UncheckedXORQISBaseline()

    def evaluate(self, q: V21CapstoneQuery) -> str:
        return (self.b0, self.b1, self.b2, self.b3)[q.phase].evaluate(q.payload)


class NaiveCapstoneBaseline:
    """Coarse permissive capstone baseline."""

    def __init__(self) -> None:
        self.b0 = NaiveInvSqrtHeuristic()
        self.b1 = NaiveGFHeuristic()
        self.b2 = NaiveDQIHeuristic()
        self.b3 = NaiveChemQISHeuristic()

    def evaluate(self, q: V21CapstoneQuery) -> str:
        return (self.b0, self.b1, self.b2, self.b3)[q.phase].evaluate(q.payload)


# =============================================================================
# 4. BENCHMARK HARNESS
# =============================================================================

def evaluate_quantum_capstone_on_seed(
    engine: object,
    seed: int = 7,
    n_episodes: int = 8,
) -> Dict[str, float]:
    p_c = [0, 0, 0, 0]
    p_n = [0, 0, 0, 0]
    tot_c = 0
    tot_n = 0

    for ep in range(n_episodes):
        arena = QuantumCompilationCapstoneArena(seed=seed * 100 + ep)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for i in range(4):
            p_c[i] += arena.phase_correct[i]
            p_n[i] += arena.phase_total[i]

    p0 = p_c[0] / max(1, p_n[0])
    p1 = p_c[1] / max(1, p_n[1])
    p2 = p_c[2] / max(1, p_n[2])
    p3 = p_c[3] / max(1, p_n[3])
    score = 0.25 * (p0 + p1 + p2 + p3)

    out: Dict[str, float] = {
        "quantum_cap_score": score,
        "overall_acc": tot_c / max(1, tot_n),
        "p0_invsqrt": p0,
        "p1_gftower": p1,
        "p2_dqibm": p2,
        "p3_chemqis": p3,
    }
    if isinstance(engine, NeuroModQuantumCompilationCapstone):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_quantum_compilation_capstone_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModV21Cap",  lambda: NeuroModQuantumCompilationCapstone(max_entries=16)),
        ("ArithFlatCap",    lambda: CollapsedCapstoneA()),
        ("LPBlanketQISCap", lambda: CollapsedCapstoneB()),
        ("NaiveQuantumCap", lambda: NaiveCapstoneBaseline()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_quantum_capstone_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModV21Cap"]
    best_base = max(
        summary["ArithFlatCap"]["quantum_cap_score"],
        summary["LPBlanketQISCap"]["quantum_cap_score"],
        summary["NaiveQuantumCap"]["quantum_cap_score"],
    )
    passed = (
        nm["quantum_cap_score"] >= 0.99
        and nm["quantum_cap_score"] > best_base + 0.15
        and nm["p0_invsqrt"] >= 0.99
        and nm["p1_gftower"] >= 0.99
        and nm["p2_dqibm"] >= 0.99
        and nm["p3_chemqis"] >= 0.99
    )
    return {"seeds": list(seeds), "summary": summary, "passed": passed}


# =============================================================================
# 5. UNIT TESTS
# =============================================================================

class TestQuantumCompilationCapstone(unittest.TestCase):
    def test_four_phase_64_tick_pipeline_and_o1_apoptosis(self) -> None:
        arena = QuantumCompilationCapstoneArena(seed=7)
        engine = NeuroModQuantumCompilationCapstone(max_entries=16)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertEqual(arena.total, 64)
        self.assertEqual(arena.correct, 64)
        self.assertEqual(arena.phase_total, [16, 16, 16, 16])
        self.assertEqual(arena.phase_correct, [16, 16, 16, 16])
        self.assertEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)

    def test_capstone_benchmark_beats_collapsed_baselines(self) -> None:
        rep = run_quantum_compilation_capstone_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModV21Cap"]["quantum_cap_score"], 1.0)
        self.assertLess(s["ArithFlatCap"]["quantum_cap_score"], 0.80)
        self.assertLess(s["LPBlanketQISCap"]["quantum_cap_score"], 0.80)
        self.assertLess(s["NaiveQuantumCap"]["quantum_cap_score"], 0.40)


if __name__ == "__main__":
    report = run_quantum_compilation_capstone_benchmark()
    print("=== NeuroMod v21.0.0 — Rung 116: Quantum Circuit Compilation Capstone (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['quantum_cap_score']:.3f} | P0={m['p0_invsqrt']:.1%} "
            f"| P1={m['p1_gftower']:.1%} | P2={m['p2_dqibm']:.1%} "
            f"| P3={m['p3_chemqis']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
