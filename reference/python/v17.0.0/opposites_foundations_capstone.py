"""
NeuroMod v11.0.0 — Rung 66: Opposites Foundations Capstone (Parts I–V)
================================================================================

Zero-dependency Python 3 capstone benchmark uniting all four foundational
engines from Parts I–V of *A Mathematical Theory of Opposites* (Rungs 62–65)
into a single 4-phase, 64-tick cognitive-algebraic stress arena:

  - Phase 1 (Ticks 0–15,  Rung 62 — Parts I–II): Four-region predicate atlas,
      unknown-vs-neither epistemic separation (G16), carrier restriction V ∩ E0
      (G03), and empty-pole complements (G02).
  - Phase 2 (Ticks 16–31, Rung 63 — Part III): Six-line hexagram acting-family
      orbits (C6 vs C2^3 vs G24, G13), non-commuting composition (R o T != T o R),
      double inversion vs self-application (G12), and EX04 reciprocal log midpoint.
  - Phase 3 (Ticks 32–47, Rung 64 — Part IV): Multi-kind typed triples (G06),
      3-bit joint parity vs pairwise-projection blindness (G07), cycle frustration,
      and three-phase sharp bound optimization Q* = 3/2 (G20).
  - Phase 4 (Ticks 48–63, Rung 65 — Part V): Exact coarse fiber criterion (G08),
      stitched-path refutation (G09), relation-reflection isomorphism (G10), and
      information-state belief memory (Ch. 46).
  - Strict O(1) Bounded Memory (`OppositesFoundationsLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence

from opposites_four_region_sim import (
    IgnoreRestrictionClassifier,
    NeuroModRelationalAtlasAgent,
    NonEmptyPoleHeuristic,
    RelationalAtlasArena,
    UnknownAsFalseClassifier,
)
from hexagram_orbit_involution_sim import (
    CommutativeApproxEngine,
    HammingWeightHeuristic,
    HexagramGroupArena,
    InvolutionCollapseEngine,
    NeuroModOrbitEngine,
)
from joint_frustration_parity_sim import (
    JointFrustrationArena,
    NaiveLocalHeuristic,
    NeuroModJointConstraintEngine,
    PairwiseProjectionBaseline,
    SingleKindGreedyBaseline,
)
from coarse_fiber_lifting_sim import (
    BijectionOnlyBaseline,
    CoarseFiberArena,
    ExistentialQuotientBaseline,
    MemorylessCoarseBaseline,
    NeuroModCoarseFiberEngine,
)


# =============================================================================
# 1. O(1) BOUNDED UNIFIED FOUNDATIONS LEDGER (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class FoundationsLedgerEntry:
    tick: int
    phase: int
    verdict_ok: bool
    salience: float


class OppositesFoundationsLedger:
    """Strict O(1)-bounded ledger spanning all 4 Parts I–V capstone phases."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[FoundationsLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, entry: FoundationsLedgerEntry) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (e.salience, e.tick))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 2. UNIFIED 4-PHASE CAPSTONE AGENT VS. THREE BASELINES
# =============================================================================

class BaseFoundationsAgent:
    name: str = "Base"

    def run_episode(self, seed: int, phase_ticks: int = 16) -> Dict[str, float]:
        raise NotImplementedError


class NeuroModOppositesFoundationsAgent(BaseFoundationsAgent):
    """
    Unified NeuroMod v11.0.0 Opposites Foundations stack combining Rungs 62–65
    under a single O(1)-bounded `OppositesFoundationsLedger` (`max_entries=16`).
    """

    name = "NeuroModOpposites"

    def __init__(self, max_entries: int = 16) -> None:
        self.atlas = NeuroModRelationalAtlasAgent(max_entries=16)
        self.orbit = NeuroModOrbitEngine(max_entries=16)
        self.joint = NeuroModJointConstraintEngine(max_entries=16)
        self.fiber = NeuroModCoarseFiberEngine(max_entries=16)
        self.ledger = OppositesFoundationsLedger(max_entries=max_entries)
        self._global_tick: int = 0

    def run_episode(self, seed: int, phase_ticks: int = 16) -> Dict[str, float]:
        # Phase 1: Parts I–II Four-Region Epistemic Atlas
        a1 = RelationalAtlasArena(seed=seed * 100 + 1, n_queries=phase_ticks)
        while not a1.done:
            ok = a1.step(self.atlas.classify(a1.get_query()))
            self.ledger.record(FoundationsLedgerEntry(self._global_tick, 1, ok, 0.85))
            self._global_tick += 1
        p1 = a1.correct / max(1, a1.total)

        # Phase 2: Part III Non-Commuting Transformation Groups & Log Geometry
        a2 = HexagramGroupArena(seed=seed * 100 + 2, n_queries=phase_ticks)
        while not a2.done:
            ok = a2.step(self.orbit.answer(a2.get_query()))
            self.ledger.record(FoundationsLedgerEntry(self._global_tick, 2, ok, 0.88))
            self._global_tick += 1
        p2 = a2.correct / max(1, a2.total)

        # Phase 3: Part IV Joint Parity, Multi-Kind Triples & Three-Phase Frustration
        a3 = JointFrustrationArena(seed=seed * 100 + 3, n_queries=phase_ticks)
        while not a3.done:
            ok = a3.step(self.joint.solve(a3.get_query()))
            self.ledger.record(FoundationsLedgerEntry(self._global_tick, 3, ok, 0.90))
            self._global_tick += 1
        p3 = a3.correct / max(1, a3.total)

        # Phase 4: Part V Exact Coarse Fiber Criterion, Stitched Paths & Belief Memory
        a4 = CoarseFiberArena(seed=seed * 100 + 4, n_queries=phase_ticks)
        while not a4.done:
            ok = a4.step(self.fiber.evaluate(a4.get_query()))
            self.ledger.record(FoundationsLedgerEntry(self._global_tick, 4, ok, 0.92))
            self._global_tick += 1
        p4 = a4.correct / max(1, a4.total)

        return {"p1": p1, "p2": p2, "p3": p3, "p4": p4}


class StaticProjectionBaseline(BaseFoundationsAgent):
    """Baseline 1: Unknown-as-False + Involution-Collapse + Pairwise-Projection + Existential-Quotient."""

    name = "StaticProjection"

    def __init__(self) -> None:
        self.atlas = UnknownAsFalseClassifier()
        self.orbit = InvolutionCollapseEngine()
        self.joint = PairwiseProjectionBaseline()
        self.fiber = ExistentialQuotientBaseline()

    def run_episode(self, seed: int, phase_ticks: int = 16) -> Dict[str, float]:
        a1 = RelationalAtlasArena(seed=seed * 100 + 1, n_queries=phase_ticks)
        while not a1.done:
            a1.step(self.atlas.classify(a1.get_query()))
        a2 = HexagramGroupArena(seed=seed * 100 + 2, n_queries=phase_ticks)
        while not a2.done:
            a2.step(self.orbit.answer(a2.get_query()))
        a3 = JointFrustrationArena(seed=seed * 100 + 3, n_queries=phase_ticks)
        while not a3.done:
            a3.step(self.joint.solve(a3.get_query()))
        a4 = CoarseFiberArena(seed=seed * 100 + 4, n_queries=phase_ticks)
        while not a4.done:
            a4.step(self.fiber.evaluate(a4.get_query()))
        return {
            "p1": a1.correct / max(1, a1.total),
            "p2": a2.correct / max(1, a2.total),
            "p3": a3.correct / max(1, a3.total),
            "p4": a4.correct / max(1, a4.total),
        }


class CommutativeGreedyBaseline(BaseFoundationsAgent):
    """Baseline 2: Ignore-Restriction + Commutative-Approx + Single-Kind-Greedy + Bijection-Only."""

    name = "CommutativeGreedy"

    def __init__(self) -> None:
        self.atlas = IgnoreRestrictionClassifier()
        self.orbit = CommutativeApproxEngine()
        self.joint = SingleKindGreedyBaseline()
        self.fiber = BijectionOnlyBaseline()

    def run_episode(self, seed: int, phase_ticks: int = 16) -> Dict[str, float]:
        a1 = RelationalAtlasArena(seed=seed * 100 + 1, n_queries=phase_ticks)
        while not a1.done:
            a1.step(self.atlas.classify(a1.get_query()))
        a2 = HexagramGroupArena(seed=seed * 100 + 2, n_queries=phase_ticks)
        while not a2.done:
            a2.step(self.orbit.answer(a2.get_query()))
        a3 = JointFrustrationArena(seed=seed * 100 + 3, n_queries=phase_ticks)
        while not a3.done:
            a3.step(self.joint.solve(a3.get_query()))
        a4 = CoarseFiberArena(seed=seed * 100 + 4, n_queries=phase_ticks)
        while not a4.done:
            a4.step(self.fiber.evaluate(a4.get_query()))
        return {
            "p1": a1.correct / max(1, a1.total),
            "p2": a2.correct / max(1, a2.total),
            "p3": a3.correct / max(1, a3.total),
            "p4": a4.correct / max(1, a4.total),
        }


class NaiveCollapsedBaseline(BaseFoundationsAgent):
    """Baseline 3: NonEmpty-Heuristic + Hamming-Heuristic + Naive-Local + Memoryless-Coarse."""

    name = "NaiveCollapsed"

    def __init__(self) -> None:
        self.atlas = NonEmptyPoleHeuristic()
        self.orbit = HammingWeightHeuristic()
        self.joint = NaiveLocalHeuristic()
        self.fiber = MemorylessCoarseBaseline()

    def run_episode(self, seed: int, phase_ticks: int = 16) -> Dict[str, float]:
        a1 = RelationalAtlasArena(seed=seed * 100 + 1, n_queries=phase_ticks)
        while not a1.done:
            a1.step(self.atlas.classify(a1.get_query()))
        a2 = HexagramGroupArena(seed=seed * 100 + 2, n_queries=phase_ticks)
        while not a2.done:
            a2.step(self.orbit.answer(a2.get_query()))
        a3 = JointFrustrationArena(seed=seed * 100 + 3, n_queries=phase_ticks)
        while not a3.done:
            a3.step(self.joint.solve(a3.get_query()))
        a4 = CoarseFiberArena(seed=seed * 100 + 4, n_queries=phase_ticks)
        while not a4.done:
            a4.step(self.fiber.evaluate(a4.get_query()))
        return {
            "p1": a1.correct / max(1, a1.total),
            "p2": a2.correct / max(1, a2.total),
            "p3": a3.correct / max(1, a3.total),
            "p4": a4.correct / max(1, a4.total),
        }


# =============================================================================
# 3. EVALUATION & 5-SEED CAPSTONE BENCHMARK
# =============================================================================

def evaluate_foundations_on_seed(
    agent: BaseFoundationsAgent,
    seed: int,
    n_episodes: int = 8,
) -> Dict[str, float]:
    p1_sum = 0.0
    p2_sum = 0.0
    p3_sum = 0.0
    p4_sum = 0.0
    for ep in range(n_episodes):
        res = agent.run_episode(seed=seed * 50 + ep, phase_ticks=16)
        p1_sum += res["p1"]
        p2_sum += res["p2"]
        p3_sum += res["p3"]
        p4_sum += res["p4"]

    n = max(1, n_episodes)
    p1 = p1_sum / n
    p2 = p2_sum / n
    p3 = p3_sum / n
    p4 = p4_sum / n
    capstone_score = 0.25 * p1 + 0.25 * p2 + 0.25 * p3 + 0.25 * p4

    out: Dict[str, float] = {
        "capstone_score": capstone_score,
        "p1_atlas": p1,
        "p2_orbit": p2,
        "p3_joint": p3,
        "p4_fiber": p4,
    }
    if isinstance(agent, NeuroModOppositesFoundationsAgent):
        out["ledger_retained"] = float(len(agent.ledger.entries))
        out["ledger_pruned"] = float(agent.ledger.pruned_count)
    return out


def run_opposites_foundations_capstone(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModOpposites", lambda: NeuroModOppositesFoundationsAgent(max_entries=16)),
        ("StaticProjection",  lambda: StaticProjectionBaseline()),
        ("CommutativeGreedy", lambda: CommutativeGreedyBaseline()),
        ("NaiveCollapsed",    lambda: NaiveCollapsedBaseline()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_foundations_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModOpposites"]
    best_base = max(
        summary["StaticProjection"]["capstone_score"],
        summary["CommutativeGreedy"]["capstone_score"],
        summary["NaiveCollapsed"]["capstone_score"],
    )
    passed = (
        nm["capstone_score"] >= 0.99
        and nm["capstone_score"] > best_base + 0.25
        and nm["p1_atlas"] >= 0.99
        and nm["p2_orbit"] >= 0.99
        and nm["p3_joint"] >= 0.99
        and nm["p4_fiber"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 4. UNIT TESTS
# =============================================================================

class TestOppositesFoundationsCapstone(unittest.TestCase):
    def test_capstone_beats_all_collapsed_baselines(self) -> None:
        rep = run_opposites_foundations_capstone(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModOpposites"]["capstone_score"], 1.0)
        self.assertLess(s["StaticProjection"]["capstone_score"], 0.75)
        self.assertLess(s["CommutativeGreedy"]["capstone_score"], 0.72)
        self.assertLess(s["NaiveCollapsed"]["capstone_score"], 0.45)

    def test_strict_o1_foundations_ledger_apoptosis(self) -> None:
        agent = NeuroModOppositesFoundationsAgent(max_entries=16)
        agent.run_episode(seed=7, phase_ticks=16)
        self.assertLessEqual(len(agent.ledger.entries), 16)
        self.assertEqual(agent.ledger.pruned_count, 48)
        self.assertLessEqual(len(agent.atlas.ledger.entries), 16)
        self.assertLessEqual(len(agent.orbit.ledger.entries), 16)
        self.assertLessEqual(len(agent.joint.ledger.entries), 16)
        self.assertLessEqual(len(agent.fiber.ledger.entries), 16)


if __name__ == "__main__":
    report = run_opposites_foundations_capstone()
    print("=== NeuroMod v11.0.0 — Rung 66: Opposites Foundations Capstone (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['capstone_score']:.3f} | P1_Atlas={m['p1_atlas']:.1%} "
            f"| P2_Orbit={m['p2_orbit']:.1%} | P3_Joint={m['p3_joint']:.1%} "
            f"| P4_Fiber={m['p4_fiber']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
