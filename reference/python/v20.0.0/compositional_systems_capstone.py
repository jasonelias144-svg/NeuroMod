"""
NeuroMod v16.0.0 — Rung 91: Compositional Systems Capstone
(MNA Circuits + Spiking Meta-Learning + Sacred Self-Modification +
Valence/R* Ecology & Bach Fugue Architecture)
================================================================================

Zero-dependency Python 3 capstone benchmark unifying Rungs 87–90 across four
interleaved 16-tick phases (64 ticks per episode) under a single O(1)-bounded
apoptosis ledger (`CompositionalCapstoneLedger`, max_entries=16):

  - Phase 1 (`P1_CIRCUIT`, ticks 0..15):
      MNA Backward-Euler RC step, Newton-Raphson Shockley diode, behavioral
      op-amp rail saturation & 555 timer dynamics (Rung 87).
  - Phase 2 (`P2_SPIKING`, ticks 16..31):
      Exact LIF f-I curve, pair-STDP + Tsodyks-Markram STP, 3-factor R-STDP &
      feature-gated meta-transfer (Rung 88).
  - Phase 3 (`P3_SELFMOD`, ticks 32..47):
      Three-gate safe self-modification (AST + Sacred Functions + Shadow A/B),
      SHA-256 hash-chained auditor, fractional Kelly & saturation/exhaustion (Rung 89).
  - Phase 4 (`P4_CHEM_BACH`, ticks 48..63):
      Valence molecular graphs + Monod R*, Well-Tempered tuning quality,
      Fux first-species counterpoint & Bach fugue/large-scale form (Rung 90).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from mna_circuit_newton_sim import (
    CircuitQuery,
    LinearIdealDiodeBaseline,
    MNACircuitArena,
    NeuroModCircuitEngine,
    SteadyStateNo555Baseline,
)
from spiking_gated_metalearn_sim import (
    NeuroModSpikingMetaEngine,
    RateNoPlasticityBaseline,
    SpikingMetaArena,
    SpikingMetaQuery,
    TwoFactorFixedBlendBaseline,
)
from sacred_selfmod_kelly_sim import (
    FullKellyStaticMarketBaseline,
    NeuroModSacredSelfModEngine,
    SacredSelfModArena,
    SacredSelfModQuery,
    ShadowOnlyNoSacredBaseline,
)
from chemical_ecology_bach_sim import (
    ChemBachArena,
    ChemBachQuery,
    HarmonicOnlyRealFugueBaseline,
    HighGrowthJustTuningBaseline,
    NeuroModChemBachEngine,
)


# =============================================================================
# 1. UNIFIED 4-PHASE COMPOSITIONAL SYSTEMS ARENA
# =============================================================================

PHASES = ("P1_CIRCUIT", "P2_SPIKING", "P3_SELFMOD", "P4_CHEM_BACH")


@dataclass(frozen=True)
class CapstoneStep:
    tick: int
    phase: str
    payload: object


class CompositionalSystemsArena:
    """4-phase, 64-tick unified arena (16 ticks per phase)."""

    def __init__(self, seed: int = 7, ticks_per_phase: int = 16) -> None:
        self.ticks_per_phase = ticks_per_phase
        self.n_ticks = 4 * ticks_per_phase
        self.tick = 0
        self.a1 = MNACircuitArena(seed=seed * 10 + 1, n_queries=ticks_per_phase)
        self.a2 = SpikingMetaArena(seed=seed * 10 + 2, n_queries=ticks_per_phase)
        self.a3 = SacredSelfModArena(seed=seed * 10 + 3, n_queries=ticks_per_phase)
        self.a4 = ChemBachArena(seed=seed * 10 + 4, n_queries=ticks_per_phase)
        self.phase_correct: Dict[str, int] = {p: 0 for p in PHASES}
        self.phase_total: Dict[str, int] = {p: 0 for p in PHASES}

    @property
    def done(self) -> bool:
        return self.tick >= self.n_ticks

    def get_step(self) -> CapstoneStep:
        idx = self.tick // self.ticks_per_phase
        phase = PHASES[idx]
        if phase == "P1_CIRCUIT":
            payload: object = self.a1.get_query()
        elif phase == "P2_SPIKING":
            payload = self.a2.get_query()
        elif phase == "P3_SELFMOD":
            payload = self.a3.get_query()
        else:
            payload = self.a4.get_query()
        return CapstoneStep(tick=self.tick, phase=phase, payload=payload)

    def step(self, prediction: object) -> bool:
        idx = self.tick // self.ticks_per_phase
        phase = PHASES[idx]
        if phase == "P1_CIRCUIT":
            ok = self.a1.step(prediction)
        elif phase == "P2_SPIKING":
            ok = self.a2.step(prediction)
        elif phase == "P3_SELFMOD":
            ok = self.a3.step(prediction)
        else:
            ok = self.a4.step(prediction)
        self.phase_total[phase] += 1
        if ok:
            self.phase_correct[phase] += 1
        self.tick += 1
        return ok


# =============================================================================
# 2. UNIFIED O(1) BOUNDED APOPTOSIS LEDGER
# =============================================================================

@dataclass
class CapstoneLedgerEntry:
    tick: int
    phase: str
    verdict: str
    salience: float


class CompositionalCapstoneLedger:
    """Strict O(1)-bounded ledger across all 4 compositional phases."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[CapstoneLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, entry: CapstoneLedgerEntry) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (e.salience, e.tick))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 3. NEUROMOD COMPOSITIONAL STACK VS. THREE COLLAPSED BASELINES
# =============================================================================

class BaseCompositionalStack:
    name: str = "Base"

    def evaluate(self, step: CapstoneStep) -> object:
        raise NotImplementedError


class NeuroModCompositionalStack(BaseCompositionalStack):
    """Unified Rungs 87–90 engine governed by a single O(1)-bounded ledger."""

    name = "NeuroModCompV16"

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = CompositionalCapstoneLedger(max_entries=max_entries)
        self.e1 = NeuroModCircuitEngine(max_entries=max_entries)
        self.e2 = NeuroModSpikingMetaEngine(max_entries=max_entries)
        self.e3 = NeuroModSacredSelfModEngine(max_entries=max_entries)
        self.e4 = NeuroModChemBachEngine(max_entries=max_entries)

    def evaluate(self, step: CapstoneStep) -> object:
        if step.phase == "P1_CIRCUIT":
            assert isinstance(step.payload, CircuitQuery)
            ans = self.e1.evaluate(step.payload)
            sal = 0.88
        elif step.phase == "P2_SPIKING":
            assert isinstance(step.payload, SpikingMetaQuery)
            ans = self.e2.evaluate(step.payload)
            sal = 0.91
        elif step.phase == "P3_SELFMOD":
            assert isinstance(step.payload, SacredSelfModQuery)
            ans = self.e3.evaluate(step.payload)
            sal = 0.94
        else:
            assert isinstance(step.payload, ChemBachQuery)
            ans = self.e4.evaluate(step.payload)
            sal = 0.92

        self.ledger.record(CapstoneLedgerEntry(step.tick, step.phase, str(ans), sal))
        return ans


class CircuitSpikingCollapsedStack(BaseCompositionalStack):
    """Baseline 1: Collapses Phases 1 & 2, preserves Phases 3 & 4."""

    name = "CktSpikeCollapsed"

    def __init__(self) -> None:
        self.e1 = LinearIdealDiodeBaseline()
        self.e2 = RateNoPlasticityBaseline()
        self.e3 = NeuroModSacredSelfModEngine(max_entries=16)
        self.e4 = NeuroModChemBachEngine(max_entries=16)

    def evaluate(self, step: CapstoneStep) -> object:
        if step.phase == "P1_CIRCUIT":
            assert isinstance(step.payload, CircuitQuery)
            return self.e1.evaluate(step.payload)
        if step.phase == "P2_SPIKING":
            assert isinstance(step.payload, SpikingMetaQuery)
            return self.e2.evaluate(step.payload)
        if step.phase == "P3_SELFMOD":
            assert isinstance(step.payload, SacredSelfModQuery)
            return self.e3.evaluate(step.payload)
        assert isinstance(step.payload, ChemBachQuery)
        return self.e4.evaluate(step.payload)


class SelfModBachCollapsedStack(BaseCompositionalStack):
    """Baseline 2: Preserves Phases 1 & 2, collapses Phases 3 & 4."""

    name = "SelfModBachCol"

    def __init__(self) -> None:
        self.e1 = NeuroModCircuitEngine(max_entries=16)
        self.e2 = NeuroModSpikingMetaEngine(max_entries=16)
        self.e3 = ShadowOnlyNoSacredBaseline()
        self.e4 = HarmonicOnlyRealFugueBaseline()

    def evaluate(self, step: CapstoneStep) -> object:
        if step.phase == "P1_CIRCUIT":
            assert isinstance(step.payload, CircuitQuery)
            return self.e1.evaluate(step.payload)
        if step.phase == "P2_SPIKING":
            assert isinstance(step.payload, SpikingMetaQuery)
            return self.e2.evaluate(step.payload)
        if step.phase == "P3_SELFMOD":
            assert isinstance(step.payload, SacredSelfModQuery)
            return self.e3.evaluate(step.payload)
        assert isinstance(step.payload, ChemBachQuery)
        return self.e4.evaluate(step.payload)


class AllPhasesCollapsedStack(BaseCompositionalStack):
    """Baseline 3: Collapses all four phases simultaneously."""

    name = "AllCollapsed"

    def __init__(self) -> None:
        self.e1 = SteadyStateNo555Baseline()
        self.e2 = TwoFactorFixedBlendBaseline()
        self.e3 = FullKellyStaticMarketBaseline()
        self.e4 = HighGrowthJustTuningBaseline()

    def evaluate(self, step: CapstoneStep) -> object:
        if step.phase == "P1_CIRCUIT":
            assert isinstance(step.payload, CircuitQuery)
            return self.e1.evaluate(step.payload)
        if step.phase == "P2_SPIKING":
            assert isinstance(step.payload, SpikingMetaQuery)
            return self.e2.evaluate(step.payload)
        if step.phase == "P3_SELFMOD":
            assert isinstance(step.payload, SacredSelfModQuery)
            return self.e3.evaluate(step.payload)
        assert isinstance(step.payload, ChemBachQuery)
        return self.e4.evaluate(step.payload)


# =============================================================================
# 4. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_capstone_on_seed(
    stack: BaseCompositionalStack,
    seed: int,
    n_episodes: int = 8,
) -> Dict[str, float]:
    by_c: Dict[str, int] = {p: 0 for p in PHASES}
    by_n: Dict[str, int] = {p: 0 for p in PHASES}

    for ep in range(n_episodes):
        arena = CompositionalSystemsArena(seed=seed * 100 + ep, ticks_per_phase=16)
        while not arena.done:
            arena.step(stack.evaluate(arena.get_step()))
        for p in PHASES:
            by_c[p] += arena.phase_correct[p]
            by_n[p] += arena.phase_total[p]

    p1 = by_c["P1_CIRCUIT"] / max(1, by_n["P1_CIRCUIT"])
    p2 = by_c["P2_SPIKING"] / max(1, by_n["P2_SPIKING"])
    p3 = by_c["P3_SELFMOD"] / max(1, by_n["P3_SELFMOD"])
    p4 = by_c["P4_CHEM_BACH"] / max(1, by_n["P4_CHEM_BACH"])
    score = 0.25 * (p1 + p2 + p3 + p4)

    out: Dict[str, float] = {
        "capstone_score": score,
        "p1_circuit": p1,
        "p2_spiking": p2,
        "p3_selfmod": p3,
        "p4_chem_bach": p4,
    }
    if isinstance(stack, NeuroModCompositionalStack):
        out["ledger_retained"] = float(len(stack.ledger.entries))
        out["ledger_pruned"] = float(stack.ledger.pruned_count)
    return out


def run_compositional_systems_capstone_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModCompV16",   lambda: NeuroModCompositionalStack(max_entries=16)),
        ("CktSpikeCollapsed", lambda: CircuitSpikingCollapsedStack()),
        ("SelfModBachCol",    lambda: SelfModBachCollapsedStack()),
        ("AllCollapsed",      lambda: AllPhasesCollapsedStack()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_capstone_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModCompV16"]
    best_base = max(
        summary["CktSpikeCollapsed"]["capstone_score"],
        summary["SelfModBachCol"]["capstone_score"],
        summary["AllCollapsed"]["capstone_score"],
    )
    passed = (
        nm["capstone_score"] >= 0.99
        and nm["capstone_score"] > best_base + 0.10
        and nm["p1_circuit"] >= 0.99
        and nm["p2_spiking"] >= 0.99
        and nm["p3_selfmod"] >= 0.99
        and nm["p4_chem_bach"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 5. UNIT TESTS
# =============================================================================

class TestCompositionalSystemsCapstone(unittest.TestCase):
    def test_four_phase_capstone_beats_all_collapsed_stacks(self) -> None:
        rep = run_compositional_systems_capstone_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModCompV16"]["capstone_score"], 1.0)
        self.assertLess(s["CktSpikeCollapsed"]["capstone_score"], 0.85)
        self.assertLess(s["SelfModBachCol"]["capstone_score"], 0.90)
        self.assertLess(s["AllCollapsed"]["capstone_score"], 0.65)

    def test_strict_o1_unified_capstone_ledger_apoptosis(self) -> None:
        stack = NeuroModCompositionalStack(max_entries=16)
        arena = CompositionalSystemsArena(seed=7, ticks_per_phase=16)
        while not arena.done:
            arena.step(stack.evaluate(arena.get_step()))
        self.assertLessEqual(len(stack.ledger.entries), 16)
        self.assertEqual(stack.ledger.pruned_count, 48)
        self.assertLessEqual(len(stack.e1.ledger.entries), 16)
        self.assertLessEqual(len(stack.e2.ledger.entries), 16)
        self.assertLessEqual(len(stack.e3.ledger.entries), 16)
        self.assertLessEqual(len(stack.e4.ledger.entries), 16)


if __name__ == "__main__":
    report = run_compositional_systems_capstone_benchmark()
    print("=== NeuroMod v16.0.0 — Rung 91: Compositional Systems Capstone (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:17s} | Score={m['capstone_score']:.3f} | P1-Ckt={m['p1_circuit']:.1%} "
            f"| P2-Spk={m['p2_spiking']:.1%} | P3-Mod={m['p3_selfmod']:.1%} "
            f"| P4-Bach={m['p4_chem_bach']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
