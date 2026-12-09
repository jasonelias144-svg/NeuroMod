"""
NeuroMod v15.0.0 — Rung 86: Unified Resonant Pattern Stack Capstone
(Standing Waves & 4f Optics + Typed Pattern Calculus + Platonic Supersolid
Galois/SSH Topology + Home-Kit Analog Learning under Strict O(1) Apoptosis)
================================================================================

Zero-dependency Python 3 capstone unifying all four primitives extracted from
`012-01-00-DPSK-Patterns_Texts_and_Inventions.txt` across a 4-phase, 64-tick
unified arena under a single O(1)-bounded ledger (`ResonantPatternLedger`,
max_entries=16):

  - Phase 1 (RESONANCE, ticks  0..15): Rung 82 — quarter/half-wave eigenmodes,
    coupled-mode efficiency, Schumann cavity modes & optical 4f diffraction.
  - Phase 2 (PPL_CALC,  ticks 16..31): Rung 83 — typed Pattern Programming
    Language sort checking, confluent distributive rewriting, purity & L_PL.
  - Phase 3 (TOPOLOGY,  ticks 32..47): Rung 84 — Platonic Galois solvability,
    hybridized supersolid sound speeds, SSH edge localization & fiber holonomy.
  - Phase 4 (ANALOG_HW, ticks 48..63): Rung 85 — 3-bit Flash ADC, window-
    comparator XOR, 4-bit Hamming associative recall & analog TD(0) credit.

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from coupled_mode_standing_wave_sim import (
    CoupledModeStandingWaveArena,
    NaiveResonanceHeuristic,
    NeuroModResonanceEngine,
    ResonanceQuery,
    WeakCouplingNoCutoffBaseline,
)
from optical_analog_learning_sim import (
    AnalogQuery,
    ExactMatchNoBackupBaseline,
    NaiveAnalogHeuristic,
    NeuroModAnalogEngine,
    OpticalAnalogLearningArena,
)
from supersolid_galois_topology_sim import (
    NaiveTopologyHeuristic,
    NeuroModTopologyEngine,
    PeriodicUncoupledBaseline,
    SupersolidGaloisTopologyArena,
    TopologyQuery,
)
from typed_pattern_calculus_sim import (
    NaivePPLHeuristic,
    NeuroModPPLEngine,
    PPLQuery,
    TypedPatternCalculusArena,
    UntypedNoDistBaseline,
)


# =============================================================================
# 1. UNIFIED 4-PHASE, 64-TICK ARENA
# =============================================================================

@dataclass(frozen=True)
class V15CapstoneQuery:
    tick: int
    phase: str  # "RESONANCE" | "PPL_CALC" | "TOPOLOGY" | "ANALOG_HW"
    payload: object


class ResonantPatternStackArena:
    """
    Unified 4-phase, 64-tick arena (16 ticks per phase) testing all four
    NeuroMod v15.0.0 pillars sequentially.
    """

    def __init__(self, seed: int = 7) -> None:
        self.seed = seed
        self.tick = 0
        self.total_ticks = 64
        self.correct = 0
        self.total = 0

        self._res_arena = CoupledModeStandingWaveArena(seed=seed * 101 + 1, n_queries=16)
        self._ppl_arena = TypedPatternCalculusArena(seed=seed * 101 + 2, n_queries=16)
        self._top_arena = SupersolidGaloisTopologyArena(seed=seed * 101 + 3, n_queries=16)
        self._ana_arena = OpticalAnalogLearningArena(seed=seed * 101 + 4, n_queries=16)

        self.phase_correct: Dict[str, int] = {
            "RESONANCE": 0,
            "PPL_CALC": 0,
            "TOPOLOGY": 0,
            "ANALOG_HW": 0,
        }
        self.phase_total: Dict[str, int] = {
            "RESONANCE": 0,
            "PPL_CALC": 0,
            "TOPOLOGY": 0,
            "ANALOG_HW": 0,
        }

    @property
    def done(self) -> bool:
        return self.tick >= self.total_ticks

    def _current_phase(self) -> str:
        if self.tick < 16:
            return "RESONANCE"
        if self.tick < 32:
            return "PPL_CALC"
        if self.tick < 48:
            return "TOPOLOGY"
        return "ANALOG_HW"

    def get_query(self) -> V15CapstoneQuery:
        phase = self._current_phase()
        if phase == "RESONANCE":
            return V15CapstoneQuery(self.tick, phase, self._res_arena.get_query())
        if phase == "PPL_CALC":
            return V15CapstoneQuery(self.tick, phase, self._ppl_arena.get_query())
        if phase == "TOPOLOGY":
            return V15CapstoneQuery(self.tick, phase, self._top_arena.get_query())
        return V15CapstoneQuery(self.tick, phase, self._ana_arena.get_query())

    def step(self, prediction: object) -> bool:
        phase = self._current_phase()
        if phase == "RESONANCE":
            ok = self._res_arena.step(prediction)
        elif phase == "PPL_CALC":
            ok = self._ppl_arena.step(prediction)
        elif phase == "TOPOLOGY":
            ok = self._top_arena.step(prediction)
        else:
            ok = self._ana_arena.step(prediction)

        self.total += 1
        self.phase_total[phase] += 1
        if ok:
            self.correct += 1
            self.phase_correct[phase] += 1
        self.tick += 1
        return ok


# =============================================================================
# 2. UNIFIED O(1) BOUNDED LEDGER (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class V15LedgerEntry:
    tick: int
    phase: str
    verdict: str
    salience: float


class ResonantPatternLedger:
    """Strict O(1)-bounded unified ledger across all four v15.0.0 phases."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[V15LedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, entry: V15LedgerEntry) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (e.salience, e.tick))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 3. NEUROMOD V15 CAPSTONE AGENT VS. THREE COLLAPSED BASELINES
# =============================================================================

class BaseV15CapstoneAgent:
    name: str = "Base"

    def act(self, q: V15CapstoneQuery) -> object:
        raise NotImplementedError


class NeuroModV15CapstoneAgent(BaseV15CapstoneAgent):
    """
    Full NeuroMod v15.0.0 stack coordinating Rungs 82, 83, 84, and 85 under a
    single O(1)-bounded ledger (`max_entries=16`).
    """

    name = "NeuroModV15"

    def __init__(self, max_entries: int = 16) -> None:
        self.res_engine = NeuroModResonanceEngine(max_entries=max_entries)
        self.ppl_engine = NeuroModPPLEngine(max_entries=max_entries)
        self.top_engine = NeuroModTopologyEngine(max_entries=max_entries)
        self.ana_engine = NeuroModAnalogEngine(max_entries=max_entries)
        self.ledger = ResonantPatternLedger(max_entries=max_entries)

    def act(self, q: V15CapstoneQuery) -> object:
        if q.phase == "RESONANCE":
            assert isinstance(q.payload, ResonanceQuery)
            ans = self.res_engine.evaluate(q.payload)
            sal = 0.88
        elif q.phase == "PPL_CALC":
            assert isinstance(q.payload, PPLQuery)
            ans = self.ppl_engine.evaluate(q.payload)
            sal = 0.90
        elif q.phase == "TOPOLOGY":
            assert isinstance(q.payload, TopologyQuery)
            ans = self.top_engine.evaluate(q.payload)
            sal = 0.92
        else:
            assert isinstance(q.payload, AnalogQuery)
            ans = self.ana_engine.evaluate(q.payload)
            sal = 0.89

        self.ledger.record(V15LedgerEntry(q.tick, q.phase, str(ans), sal))
        return ans


class NoResonanceOrPPLBaseline(BaseV15CapstoneAgent):
    """Baseline 1: Collapses Rung 82 (weak coupling / no cutoff) and Rung 83 (untyped / no dist)."""

    name = "NoResOrPPL"

    def __init__(self) -> None:
        self.res_engine = WeakCouplingNoCutoffBaseline()
        self.ppl_engine = UntypedNoDistBaseline()
        self.top_engine = NeuroModTopologyEngine(max_entries=16)
        self.ana_engine = NeuroModAnalogEngine(max_entries=16)

    def act(self, q: V15CapstoneQuery) -> object:
        if q.phase == "RESONANCE":
            assert isinstance(q.payload, ResonanceQuery)
            return self.res_engine.evaluate(q.payload)
        if q.phase == "PPL_CALC":
            assert isinstance(q.payload, PPLQuery)
            return self.ppl_engine.evaluate(q.payload)
        if q.phase == "TOPOLOGY":
            assert isinstance(q.payload, TopologyQuery)
            return self.top_engine.evaluate(q.payload)
        assert isinstance(q.payload, AnalogQuery)
        return self.ana_engine.evaluate(q.payload)


class NoTopologyOrAnalogBaseline(BaseV15CapstoneAgent):
    """Baseline 2: Collapses Rung 84 (periodic/uncoupled) and Rung 85 (exact match / no TD0 backup)."""

    name = "NoTopoOrAnalog"

    def __init__(self) -> None:
        self.res_engine = NeuroModResonanceEngine(max_entries=16)
        self.ppl_engine = NeuroModPPLEngine(max_entries=16)
        self.top_engine = PeriodicUncoupledBaseline()
        self.ana_engine = ExactMatchNoBackupBaseline()

    def act(self, q: V15CapstoneQuery) -> object:
        if q.phase == "RESONANCE":
            assert isinstance(q.payload, ResonanceQuery)
            return self.res_engine.evaluate(q.payload)
        if q.phase == "PPL_CALC":
            assert isinstance(q.payload, PPLQuery)
            return self.ppl_engine.evaluate(q.payload)
        if q.phase == "TOPOLOGY":
            assert isinstance(q.payload, TopologyQuery)
            return self.top_engine.evaluate(q.payload)
        assert isinstance(q.payload, AnalogQuery)
        return self.ana_engine.evaluate(q.payload)


class NaiveV15CapstoneBaseline(BaseV15CapstoneAgent):
    """Baseline 3: Naive constant heuristics across all four v15.0.0 phases."""

    name = "NaiveV15"

    def __init__(self) -> None:
        self.res_engine = NaiveResonanceHeuristic()
        self.ppl_engine = NaivePPLHeuristic()
        self.top_engine = NaiveTopologyHeuristic()
        self.ana_engine = NaiveAnalogHeuristic()

    def act(self, q: V15CapstoneQuery) -> object:
        if q.phase == "RESONANCE":
            assert isinstance(q.payload, ResonanceQuery)
            return self.res_engine.evaluate(q.payload)
        if q.phase == "PPL_CALC":
            assert isinstance(q.payload, PPLQuery)
            return self.ppl_engine.evaluate(q.payload)
        if q.phase == "TOPOLOGY":
            assert isinstance(q.payload, TopologyQuery)
            return self.top_engine.evaluate(q.payload)
        assert isinstance(q.payload, AnalogQuery)
        return self.ana_engine.evaluate(q.payload)


# =============================================================================
# 4. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_v15_capstone_on_seed(
    agent: BaseV15CapstoneAgent,
    seed: int,
    n_episodes: int = 8,
) -> Dict[str, float]:
    tot_c = 0
    tot_n = 0
    by_c = {"RESONANCE": 0, "PPL_CALC": 0, "TOPOLOGY": 0, "ANALOG_HW": 0}
    by_n = {"RESONANCE": 0, "PPL_CALC": 0, "TOPOLOGY": 0, "ANALOG_HW": 0}

    for ep in range(n_episodes):
        arena = ResonantPatternStackArena(seed=seed * 100 + ep)
        while not arena.done:
            arena.step(agent.act(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.phase_correct[k]
            by_n[k] += arena.phase_total[k]

    r_acc = by_c["RESONANCE"] / max(1, by_n["RESONANCE"])
    p_acc = by_c["PPL_CALC"] / max(1, by_n["PPL_CALC"])
    t_acc = by_c["TOPOLOGY"] / max(1, by_n["TOPOLOGY"])
    a_acc = by_c["ANALOG_HW"] / max(1, by_n["ANALOG_HW"])
    cap_score = 0.25 * r_acc + 0.25 * p_acc + 0.25 * t_acc + 0.25 * a_acc

    out: Dict[str, float] = {
        "capstone_score": cap_score,
        "overall_acc": tot_c / max(1, tot_n),
        "res_acc": r_acc,
        "ppl_acc": p_acc,
        "topo_acc": t_acc,
        "analog_acc": a_acc,
    }
    if isinstance(agent, NeuroModV15CapstoneAgent):
        out["ledger_retained"] = float(len(agent.ledger.entries))
        out["ledger_pruned"] = float(agent.ledger.pruned_count)
    return out


def run_resonant_pattern_stack_capstone_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModV15",    lambda: NeuroModV15CapstoneAgent(max_entries=16)),
        ("NoTopoOrAnalog", lambda: NoTopologyOrAnalogBaseline()),
        ("NoResOrPPL",     lambda: NoResonanceOrPPLBaseline()),
        ("NaiveV15",       lambda: NaiveV15CapstoneBaseline()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_v15_capstone_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModV15"]
    best_base = max(
        summary["NoTopoOrAnalog"]["capstone_score"],
        summary["NoResOrPPL"]["capstone_score"],
        summary["NaiveV15"]["capstone_score"],
    )
    passed = (
        nm["capstone_score"] >= 0.99
        and nm["capstone_score"] > best_base + 0.15
        and nm["res_acc"] >= 0.99
        and nm["ppl_acc"] >= 0.99
        and nm["topo_acc"] >= 0.99
        and nm["analog_acc"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 5. UNIT TESTS
# =============================================================================

class TestResonantPatternStackCapstone(unittest.TestCase):
    def test_unified_v15_capstone_beats_all_collapsed_baselines(self) -> None:
        rep = run_resonant_pattern_stack_capstone_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModV15"]["capstone_score"], 1.0)
        self.assertLess(s["NoTopoOrAnalog"]["capstone_score"], 0.85)
        self.assertLess(s["NoResOrPPL"]["capstone_score"], 0.84)
        self.assertLess(s["NaiveV15"]["capstone_score"], 0.25)

    def test_strict_o1_unified_v15_ledger_apoptosis(self) -> None:
        agent = NeuroModV15CapstoneAgent(max_entries=16)
        arena = ResonantPatternStackArena(seed=7)
        while not arena.done:
            arena.step(agent.act(arena.get_query()))
        self.assertLessEqual(len(agent.ledger.entries), 16)
        self.assertEqual(agent.ledger.pruned_count, 48)
        self.assertLessEqual(len(agent.res_engine.ledger.entries), 16)
        self.assertLessEqual(len(agent.ppl_engine.ledger.entries), 16)
        self.assertLessEqual(len(agent.top_engine.ledger.entries), 16)
        self.assertLessEqual(len(agent.ana_engine.ledger.entries), 16)


if __name__ == "__main__":
    report = run_resonant_pattern_stack_capstone_benchmark()
    print("=== NeuroMod v15.0.0 — Rung 86: Resonant Pattern Stack Capstone (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:15s} | Score={m['capstone_score']:.3f} | Res={m['res_acc']:.1%} "
            f"| PPL={m['ppl_acc']:.1%} | Topo={m['topo_acc']:.1%} "
            f"| Analog={m['analog_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
