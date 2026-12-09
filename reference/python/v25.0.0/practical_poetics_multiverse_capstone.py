"""
NeuroMod v17.0.0 — Rung 96: Unified 4-Phase Practical Poetics,
Aristotelian Cybernetics & Federated Multiverse Capstone
================================================================================

Zero-dependency Python 3 capstone simulation and benchmark uniting Rungs 92–95
from `012-03-02-DPSK-Patterns_Texts_and_Inventions.txt` into a single 4-phase,
64-tick pipeline governed by one strict O(1)-bounded ledger (max_entries=16):

  - Phase 0 (Ticks  0–15): Aristotelian Cybernetics & Telos Hierarchy (Rung 92)
  - Phase 1 (Ticks 16–31): Transformation-Invariant Music Listener & Dual-Grammar
                           Poetic Scansion / Enjambment (Rung 93)
  - Phase 2 (Ticks 32–47): Poetic Spiral Foregrounding, Native-Substrate Purity,
                           Living Collection Brief & SHA-256 Provenance (Rung 94)
  - Phase 3 (Ticks 48–63): Multi-Agent Polyphony Protocol, Negative Capability,
                           Echo Convergence & Federated Multiverse Passports (Rung 95)

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from aristotle_cybernetics_telos_sim import (
    AristotleCyberneticsArena,
    MeanNoTragedyBaseline,
    NeuroModTelosControlEngine,
    TelosControlQuery,
)
from listener_dual_grammar_sim import (
    ListenerDualGrammarArena,
    ListenerPoeticsQuery,
    NeuroModListenerPoeticsEngine,
    PitchOnlyNoHallidayBaseline,
)
from poetic_spiral_provenance_sim import (
    NeuroModPoeticSpiralEngine,
    NoNegationNoOverlapBaseline,
    PoeticSpiralArena,
    PoeticSpiralQuery,
)
from polyphony_multiverse_passport_sim import (
    NeuroModPolyphonyPassportEngine,
    NoNegCapNoEchoBaseline,
    PolyphonyMultiverseArena,
    PolyphonyPassportQuery,
)


# =============================================================================
# 1. UNIFIED 4-PHASE CAPSTONE ARENA (64 TICKS)
# =============================================================================

@dataclass(frozen=True)
class CapstoneStep:
    tick: int
    phase: str  # "TELOS" | "LISTENER" | "SPIRAL" | "POLYPHONY"
    payload: object


class PracticalPoeticsMultiverseArena:
    """
    64-tick unified 4-phase arena:
      - Phase 0 (16 ticks): TELOS      (Rung 92)
      - Phase 1 (16 ticks): LISTENER   (Rung 93)
      - Phase 2 (16 ticks): SPIRAL     (Rung 94)
      - Phase 3 (16 ticks): POLYPHONY  (Rung 95)
    """

    def __init__(self, seed: int = 7) -> None:
        self.seed = seed
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.phase_correct: Dict[str, int] = {
            "TELOS": 0,
            "LISTENER": 0,
            "SPIRAL": 0,
            "POLYPHONY": 0,
        }
        self.phase_total: Dict[str, int] = dict(self.phase_correct)

        self._a_telos = AristotleCyberneticsArena(seed=seed * 17 + 1, n_queries=16)
        self._a_listen = ListenerDualGrammarArena(seed=seed * 17 + 2, n_queries=16)
        self._a_spiral = PoeticSpiralArena(seed=seed * 17 + 3, n_queries=16)
        self._a_poly = PolyphonyMultiverseArena(seed=seed * 17 + 4, n_queries=16)

    @property
    def done(self) -> bool:
        return self.tick >= 64

    def _active_phase_and_arena(self) -> Tuple[str, object]:
        if self.tick < 16:
            return ("TELOS", self._a_telos)
        if self.tick < 32:
            return ("LISTENER", self._a_listen)
        if self.tick < 48:
            return ("SPIRAL", self._a_spiral)
        return ("POLYPHONY", self._a_poly)

    def get_step(self) -> CapstoneStep:
        phase, sub = self._active_phase_and_arena()
        return CapstoneStep(tick=self.tick, phase=phase, payload=sub.get_query())

    def step(self, prediction: object) -> bool:
        phase, sub = self._active_phase_and_arena()
        ok = sub.step(prediction)
        self.total += 1
        self.phase_total[phase] += 1
        if ok:
            self.correct += 1
            self.phase_correct[phase] += 1
        self.tick += 1
        return ok


# =============================================================================
# 2. UNIFIED O(1) BOUNDED CAPSTONE LEDGER (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class PracticalPoeticsLedgerEntry:
    tick: int
    phase: str
    summary: str
    salience: float


class PracticalPoeticsCapstoneLedger:
    """Single strict O(1)-bounded ledger spanning all 4 capstone phases."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[PracticalPoeticsLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, entry: PracticalPoeticsLedgerEntry) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (e.salience, e.tick))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 3. NEUROMOD PRACTICAL POETICS CAPSTONE ENGINE VS. THREE BASELINES
# =============================================================================

class BasePracticalPoeticsEngine:
    name: str = "Base"

    def evaluate(self, st: CapstoneStep) -> object:
        raise NotImplementedError


class NeuroModPracticalPoeticsEngine(BasePracticalPoeticsEngine):
    """
    Unified 4-phase NeuroMod v17.0.0 capstone engine routing across Rungs 92–95
    under one strict O(1)-bounded ledger (max_entries=16).
    """

    name = "NeuroModV17Cap"

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = PracticalPoeticsCapstoneLedger(max_entries=max_entries)
        self._telos = NeuroModTelosControlEngine(max_entries=max_entries)
        self._listen = NeuroModListenerPoeticsEngine(max_entries=max_entries)
        self._spiral = NeuroModPoeticSpiralEngine(max_entries=max_entries)
        self._poly = NeuroModPolyphonyPassportEngine(max_entries=max_entries)

    def evaluate(self, st: CapstoneStep) -> object:
        if st.phase == "TELOS":
            ans = self._telos.evaluate(st.payload)  # type: ignore[arg-type]
            sal = 0.92
        elif st.phase == "LISTENER":
            ans = self._listen.evaluate(st.payload)  # type: ignore[arg-type]
            sal = 0.91
        elif st.phase == "SPIRAL":
            ans = self._spiral.evaluate(st.payload)  # type: ignore[arg-type]
            sal = 0.93
        else:
            ans = self._poly.evaluate(st.payload)  # type: ignore[arg-type]
            sal = 0.94

        self.ledger.record(PracticalPoeticsLedgerEntry(st.tick, st.phase, str(ans), sal))
        return ans


class CollapsedTelosListenerBaseline(BasePracticalPoeticsEngine):
    """
    Baseline 1: Uses exact Spiral & Polyphony engines (Phases 2–3), but collapses
    Telos (arithmetic mean / no tragedy) and Listener (raw pitch / no Halliday).
    """

    name = "NoTelosNoListen"

    def __init__(self) -> None:
        self._telos = MeanNoTragedyBaseline()
        self._listen = PitchOnlyNoHallidayBaseline()
        self._spiral = NeuroModPoeticSpiralEngine(max_entries=16)
        self._poly = NeuroModPolyphonyPassportEngine(max_entries=16)

    def evaluate(self, st: CapstoneStep) -> object:
        if st.phase == "TELOS":
            return self._telos.evaluate(st.payload)  # type: ignore[arg-type]
        if st.phase == "LISTENER":
            return self._listen.evaluate(st.payload)  # type: ignore[arg-type]
        if st.phase == "SPIRAL":
            return self._spiral.evaluate(st.payload)  # type: ignore[arg-type]
        return self._poly.evaluate(st.payload)  # type: ignore[arg-type]


class CollapsedSpiralPolyphonyBaseline(BasePracticalPoeticsEngine):
    """
    Baseline 2: Uses exact Telos & Listener engines (Phases 0–1), but collapses
    Spiral (no negation / no overlap) and Polyphony (no Negative Capability / no echo Jaccard).
    """

    name = "NoSpiralNoPoly"

    def __init__(self) -> None:
        self._telos = NeuroModTelosControlEngine(max_entries=16)
        self._listen = NeuroModListenerPoeticsEngine(max_entries=16)
        self._spiral = NoNegationNoOverlapBaseline()
        self._poly = NoNegCapNoEchoBaseline()

    def evaluate(self, st: CapstoneStep) -> object:
        if st.phase == "TELOS":
            return self._telos.evaluate(st.payload)  # type: ignore[arg-type]
        if st.phase == "LISTENER":
            return self._listen.evaluate(st.payload)  # type: ignore[arg-type]
        if st.phase == "SPIRAL":
            return self._spiral.evaluate(st.payload)  # type: ignore[arg-type]
        return self._poly.evaluate(st.payload)  # type: ignore[arg-type]


class NaivePracticalPoeticsHeuristic(BasePracticalPoeticsEngine):
    """Baseline 3: Constant heuristic across all 4 phases."""

    name = "NaiveV17Cap"

    def evaluate(self, st: CapstoneStep) -> object:
        if st.phase == "TELOS":
            return "VIRTUOUS"
        if st.phase == "LISTENER":
            return (0.0, "END_STOPPED")
        if st.phase == "SPIRAL":
            return (0.5, "DRAFT_REVISION")
        return ("ACTIVE_HOME", False)


# =============================================================================
# 4. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_practical_poetics_capstone_on_seed(
    engine: BasePracticalPoeticsEngine,
    seed: int,
    n_episodes: int = 8,
) -> Dict[str, float]:
    tot_c = 0
    tot_n = 0
    by_c = {"TELOS": 0, "LISTENER": 0, "SPIRAL": 0, "POLYPHONY": 0}
    by_n = dict(by_c)

    for ep in range(n_episodes):
        arena = PracticalPoeticsMultiverseArena(seed=seed * 100 + ep)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_step()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.phase_correct[k]
            by_n[k] += arena.phase_total[k]

    t_acc = by_c["TELOS"] / max(1, by_n["TELOS"])
    l_acc = by_c["LISTENER"] / max(1, by_n["LISTENER"])
    s_acc = by_c["SPIRAL"] / max(1, by_n["SPIRAL"])
    p_acc = by_c["POLYPHONY"] / max(1, by_n["POLYPHONY"])
    score = 0.25 * (t_acc + l_acc + s_acc + p_acc)

    out: Dict[str, float] = {
        "capstone_score": score,
        "overall_acc": tot_c / max(1, tot_n),
        "telos_acc": t_acc,
        "listener_acc": l_acc,
        "spiral_acc": s_acc,
        "polyphony_acc": p_acc,
    }
    if isinstance(engine, NeuroModPracticalPoeticsEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_practical_poetics_multiverse_capstone_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModV17Cap",  lambda: NeuroModPracticalPoeticsEngine(max_entries=16)),
        ("NoTelosNoListen", lambda: CollapsedTelosListenerBaseline()),
        ("NoSpiralNoPoly",  lambda: CollapsedSpiralPolyphonyBaseline()),
        ("NaiveV17Cap",     lambda: NaivePracticalPoeticsHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_practical_poetics_capstone_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModV17Cap"]
    best_base = max(
        summary["NoTelosNoListen"]["capstone_score"],
        summary["NoSpiralNoPoly"]["capstone_score"],
        summary["NaiveV17Cap"]["capstone_score"],
    )
    passed = (
        nm["capstone_score"] >= 0.99
        and nm["capstone_score"] > best_base + 0.10
        and nm["telos_acc"] >= 0.99
        and nm["listener_acc"] >= 0.99
        and nm["spiral_acc"] >= 0.99
        and nm["polyphony_acc"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 5. UNIT TESTS
# =============================================================================

class TestPracticalPoeticsMultiverseCapstone(unittest.TestCase):
    def test_unified_four_phase_capstone_beats_collapsed_baselines(self) -> None:
        rep = run_practical_poetics_multiverse_capstone_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModV17Cap"]["capstone_score"], 1.0)
        self.assertLess(s["NoTelosNoListen"]["capstone_score"], 0.90)
        self.assertLess(s["NoSpiralNoPoly"]["capstone_score"], 0.90)
        self.assertLess(s["NaiveV17Cap"]["capstone_score"], 0.15)

    def test_strict_o1_capstone_ledger_apoptosis(self) -> None:
        engine = NeuroModPracticalPoeticsEngine(max_entries=16)
        arena = PracticalPoeticsMultiverseArena(seed=7)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_step()))
        self.assertEqual(arena.correct, 64)
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_practical_poetics_multiverse_capstone_benchmark()
    print("=== NeuroMod v17.0.0 — Rung 96: Unified 4-Phase Practical Poetics & Multiverse Capstone (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:16s} | Score={m['capstone_score']:.3f} | Telos={m['telos_acc']:.1%} "
            f"| Listen={m['listener_acc']:.1%} | Spiral={m['spiral_acc']:.1%} "
            f"| Poly={m['polyphony_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
