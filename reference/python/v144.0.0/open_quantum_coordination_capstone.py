"""
NeuroMod v22.0.0 — Rung 121: Unified 4-Phase Open-Quantum & Coordination Control Capstone
================================================================================

Zero-dependency Python 3 capstone simulation and benchmark uniting Rungs 117–120
into a single 4-phase, 64-tick pipeline governed by one strict O(1)-bounded
ledger (`OpenQuantumCoordinationLedger`, max_entries=16):

  - Phase 0 (Ticks  0–15): Switched-System Coordination-Mode Churn, Delayed-Relay
                           Spectrum, Role-Placed Polyphony & Memory Recovery (Rung 117)
  - Phase 1 (Ticks 16–31): Finite-Capacity Directed Routing, BC < gC Compatibility,
                           Uncertain-Rate Quantifiers & Exact Fixed-Gain Reserves (Rung 118)
  - Phase 2 (Ticks 32–47): Pooled Volume & Dual Networks, Polymatroid Slivers,
                           Transport Razumikhin & Actuation Smith Predictor (Rung 119)
  - Phase 3 (Ticks 48–63): Affine-Seeded Quantum Cleanup, Sampling-Degree & Q^2 T,
                           QEC/Open-Worlds Adaptive Potential & Two Repair Shops (Rung 120)

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from certified_cleanup_openworlds_sim import (
    CleanupOpenWorldsArena,
    NaiveCleanupOpenWorldsHeuristic,
    NeuroModCleanupOpenWorldsEngine,
    UncheckedCleanupSamplingBaseline,
    UncheckedQecHearingBaseline,
)
from coordination_churn_polyphony_sim import (
    CoordChurnPolyphonyArena,
    NaiveCoordChurnHeuristic,
    NeuroModCoordChurnEngine,
    UncheckedChurnRelayBaseline,
    UnlabelledGraphFrozenMemBaseline,
)
from finite_capacity_routing_sim import (
    CrudeReserveCornerBaseline,
    FiniteCapRoutingArena,
    NaiveFiniteCapHeuristic,
    NeuroModFiniteCapRoutingEngine,
    UncheckedDirectedCompatBaseline,
)
from polymatroid_delay_control_sim import (
    DelayBlindBaseline,
    NaivePolymatroidDelayHeuristic,
    NeuroModPolymatroidDelayEngine,
    PolymatroidDelayArena,
    UncheckedPoolSliverBaseline,
)


# =============================================================================
# 1. UNIFIED 4-PHASE, 64-TICK CAPSTONE ARENA
# =============================================================================

@dataclass(frozen=True)
class V22CapstoneQuery:
    tick: int
    phase: int  # 0=CoordChurn, 1=FiniteCap, 2=PolymatroidDelay, 3=CleanupOpenWorlds
    payload: object


class OpenQuantumCoordinationCapstoneArena:
    """4-phase, 64-tick arena (16 ticks per phase) uniting Rungs 117–120."""

    PHASE_NAMES = ("coord_churn", "finite_cap", "polymatroid_delay", "cleanup_openworlds")

    def __init__(self, seed: int = 7) -> None:
        self.a0 = CoordChurnPolyphonyArena(seed=seed * 10 + 1, n_queries=16)
        self.a1 = FiniteCapRoutingArena(seed=seed * 10 + 2, n_queries=16)
        self.a2 = PolymatroidDelayArena(seed=seed * 10 + 3, n_queries=16)
        self.a3 = CleanupOpenWorldsArena(seed=seed * 10 + 4, n_queries=16)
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

    def get_query(self) -> V22CapstoneQuery:
        phase, arena = self._active_arena()
        return V22CapstoneQuery(tick=self.tick, phase=phase, payload=arena.get_query())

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
class V22CapstoneLedgerEntry:
    tick: int
    phase: int
    verdict: str


class OpenQuantumCoordinationLedger:
    """Strict O(1) bounded unified ledger with oldest-entry apoptosis."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[V22CapstoneLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, tick: int, phase: int, verdict: str) -> None:
        self.entries.append(V22CapstoneLedgerEntry(tick, phase, verdict))
        while len(self.entries) > self.max_entries:
            self.entries.pop(0)
            self.pruned_count += 1


class NeuroModOpenQuantumCoordCapstone:
    """Unified NeuroMod v22.0.0 Rung 121 capstone engine with strict O(1) ledger."""

    def __init__(self, max_entries: int = 16) -> None:
        self.e0 = NeuroModCoordChurnEngine(max_entries=max_entries)
        self.e1 = NeuroModFiniteCapRoutingEngine(max_entries=max_entries)
        self.e2 = NeuroModPolymatroidDelayEngine(max_entries=max_entries)
        self.e3 = NeuroModCleanupOpenWorldsEngine(max_entries=max_entries)
        self.ledger = OpenQuantumCoordinationLedger(max_entries=max_entries)

    def evaluate(self, q: V22CapstoneQuery) -> str:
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

class V22CollapsedControlBaseline:
    """Collapses Rungs 117–118 (churn/relay + directed/compat) while keeping Rungs 119–120."""

    def __init__(self) -> None:
        self.e0 = UncheckedChurnRelayBaseline()
        self.e1 = UncheckedDirectedCompatBaseline()
        self.e2 = NeuroModPolymatroidDelayEngine(max_entries=16)
        self.e3 = NeuroModCleanupOpenWorldsEngine(max_entries=16)

    def evaluate(self, q: V22CapstoneQuery) -> str:
        return (self.e0, self.e1, self.e2, self.e3)[q.phase].evaluate(q.payload)


class V22CollapsedDelayCleanupBaseline:
    """Keeps Rungs 117–118 while collapsing Rungs 119–120 (polymatroid/delay + cleanup/hearing)."""

    def __init__(self) -> None:
        self.e0 = NeuroModCoordChurnEngine(max_entries=16)
        self.e1 = NeuroModFiniteCapRoutingEngine(max_entries=16)
        self.e2 = UncheckedPoolSliverBaseline()
        self.e3 = UncheckedQecHearingBaseline()

    def evaluate(self, q: V22CapstoneQuery) -> str:
        return (self.e0, self.e1, self.e2, self.e3)[q.phase].evaluate(q.payload)


class V22NaiveCapstoneHeuristic:
    """Coarse permissive baseline across all 4 phases."""

    def __init__(self) -> None:
        self.e0 = NaiveCoordChurnHeuristic()
        self.e1 = NaiveFiniteCapHeuristic()
        self.e2 = NaivePolymatroidDelayHeuristic()
        self.e3 = NaiveCleanupOpenWorldsHeuristic()

    def evaluate(self, q: V22CapstoneQuery) -> str:
        return (self.e0, self.e1, self.e2, self.e3)[q.phase].evaluate(q.payload)


# =============================================================================
# 4. BENCHMARK HARNESS
# =============================================================================

def evaluate_v22_capstone_on_seed(
    engine: object,
    seed: int = 7,
    n_episodes: int = 8,
) -> Dict[str, float]:
    ph_c = [0, 0, 0, 0]
    ph_n = [0, 0, 0, 0]
    tot_c = 0
    tot_n = 0

    for ep in range(n_episodes):
        arena = OpenQuantumCoordinationCapstoneArena(seed=seed * 100 + ep)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for i in range(4):
            ph_c[i] += arena.phase_correct[i]
            ph_n[i] += arena.phase_total[i]

    p0 = ph_c[0] / max(1, ph_n[0])
    p1 = ph_c[1] / max(1, ph_n[1])
    p2 = ph_c[2] / max(1, ph_n[2])
    p3 = ph_c[3] / max(1, ph_n[3])
    score = 0.25 * (p0 + p1 + p2 + p3)

    out: Dict[str, float] = {
        "v22_capstone_score": score,
        "overall_acc": tot_c / max(1, tot_n),
        "coord_churn_acc": p0,
        "finite_cap_acc": p1,
        "polymatroid_delay_acc": p2,
        "cleanup_openworlds_acc": p3,
    }
    if isinstance(engine, NeuroModOpenQuantumCoordCapstone):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_v22_capstone_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModV22Cap",   lambda: NeuroModOpenQuantumCoordCapstone(max_entries=16)),
        ("CollapseCtrl",     lambda: V22CollapsedControlBaseline()),
        ("CollapseDelClean", lambda: V22CollapsedDelayCleanupBaseline()),
        ("NaiveV22Heur",     lambda: V22NaiveCapstoneHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_v22_capstone_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModV22Cap"]
    best_base = max(
        summary["CollapseCtrl"]["v22_capstone_score"],
        summary["CollapseDelClean"]["v22_capstone_score"],
        summary["NaiveV22Heur"]["v22_capstone_score"],
    )
    passed = (
        nm["v22_capstone_score"] >= 0.99
        and nm["v22_capstone_score"] > best_base + 0.15
        and nm["coord_churn_acc"] >= 0.99
        and nm["finite_cap_acc"] >= 0.99
        and nm["polymatroid_delay_acc"] >= 0.99
        and nm["cleanup_openworlds_acc"] >= 0.99
    )
    return {"seeds": list(seeds), "summary": summary, "passed": passed}


# =============================================================================
# 5. UNIT TESTS
# =============================================================================

class TestOpenQuantumCoordinationCapstone(unittest.TestCase):
    def test_4_phase_64_tick_pipeline_and_o1_ledger(self) -> None:
        engine = NeuroModOpenQuantumCoordCapstone(max_entries=16)
        arena = OpenQuantumCoordinationCapstoneArena(seed=7)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertEqual(arena.total, 64)
        self.assertEqual(arena.correct, 64)
        self.assertEqual(arena.phase_correct, [16, 16, 16, 16])
        self.assertEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)

    def test_capstone_benchmark_beats_all_collapsed_baselines(self) -> None:
        rep = run_v22_capstone_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModV22Cap"]["v22_capstone_score"], 1.0)
        self.assertLess(s["CollapseCtrl"]["v22_capstone_score"], 0.85)
        self.assertLess(s["CollapseDelClean"]["v22_capstone_score"], 0.85)
        self.assertLess(s["NaiveV22Heur"]["v22_capstone_score"], 0.40)


if __name__ == "__main__":
    report = run_v22_capstone_benchmark()
    print("=== NeuroMod v22.0.0 — Rung 121: Unified Open-Quantum & Coordination Control Capstone (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['v22_capstone_score']:.3f} | P0_Churn={m['coord_churn_acc']:.1%} "
            f"| P1_FinCap={m['finite_cap_acc']:.1%} | P2_PolyDel={m['polymatroid_delay_acc']:.1%} "
            f"| P3_CleanOW={m['cleanup_openworlds_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
