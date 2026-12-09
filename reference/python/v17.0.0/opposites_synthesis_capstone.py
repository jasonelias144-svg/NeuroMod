"""
NeuroMod v13.0.0 — Rung 76: Opposites Synthesis Capstone
(Parts IX–XII, Rungs 72–75)
================================================================================

Zero-dependency Python 3 capstone benchmark uniting all four Parts IX–XII
engines from *A Mathematical Theory of Opposites* (Rungs 72–75) into a single
4-phase, 64-tick arts-of-change, constrained-repair, typed-composition, and
living-inquiry stress arena:

  - Phase 1 (Ticks 0–15,  Rung 72 — Part IX): Diatonic vs. chromatic
      reflection (EX17, Contrapunctus I/IV), non-commuting pitch algebra
      (R_K o T_c = T_{-c} o R_K), temporal passing-tone resolution (Ch. 92),
      and non-commuting ring-modulation/filter routing (Ch. 93.6).
  - Phase 2 (Ticks 16–31, Rung 73 — Part X): Constrained counterweight repair
      at R=4 ((3,1) -> (2,1) reduction only, EX06, G11), joint role
      compatibility vs. goal satisfaction (G17), one-shot vs. revised payoff
      regimes, and repeated-horizon grim-trigger discount thresholds (EX20).
  - Phase 3 (Ticks 32–47, Rung 74 — Part XI): Held-fixed domain dependence
      vs. pair recoverability (G14, EX21), additive contrast Delta F (G15),
      fiber-based partial recovery (Ch. 116.4), and G04 empty-carrier /
      new-sort controls.
  - Phase 4 (Ticks 48–63, Rung 75 — Part XII): Cross-domain variational
      transfer under added amplitude bounds (Ch. 127.8, Fig. 99), cycle
      binary-flip parity obstruction (Ch. 128.7), four-way lens-limit
      diagnosis (Ch. 128.8), and counterexample-driven revision auditing
      (Ch. 131).
  - Strict O(1) Bounded Memory (`OppositesSynthesisLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence

from musical_kinematic_noncomm_sim import (
    CommutativeOrderBaseline,
    MusicalKinematicNonCommArena,
    NaiveArtsHeuristic,
    NeuroModArtsEngine,
    StaticConsonanceChromaticBaseline,
)
from constrained_repair_incentive_sim import (
    AddOneShotBaseline,
    ConstrainedRepairIncentiveArena,
    NaiveEthicsHeuristic,
    NeuroModRepairEngine,
    OpposedRoleGreedyBaseline,
)
from typed_composition_contrast_sim import (
    DepAsInteractionBaseline,
    InjectivityAndNonemptyBaseline,
    NaiveCompositionHeuristic,
    NeuroModCompositionEngine,
    TypedCompositionContrastArena,
)
from cross_domain_transfer_revision_sim import (
    BinaryLensCollapseBaseline,
    BlindTransferSurfaceBaseline,
    CrossDomainTransferRevisionArena,
    NaiveInquiryHeuristic,
    NeuroModInquiryEngine,
)


# =============================================================================
# 1. O(1) BOUNDED UNIFIED SYNTHESIS LEDGER (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class SynthesisCapstoneEntry:
    tick: int
    phase: int
    verdict_ok: bool
    salience: float


class OppositesSynthesisLedger:
    """Strict O(1)-bounded ledger spanning all 4 Parts IX–XII capstone phases."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[SynthesisCapstoneEntry] = []
        self.pruned_count: int = 0

    def record(self, entry: SynthesisCapstoneEntry) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (e.salience, e.tick))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 2. UNIFIED 4-PHASE CAPSTONE AGENT VS. THREE COLLAPSED BASELINES
# =============================================================================

class BaseOppositesV13Agent:
    name: str = "Base"

    def run_episode(self, seed: int, phase_ticks: int = 16) -> Dict[str, float]:
        raise NotImplementedError


class NeuroModOppositesV13Agent(BaseOppositesV13Agent):
    """
    Unified NeuroMod v13.0.0 Opposites Synthesis stack combining Rungs 72–75
    under a single O(1)-bounded `OppositesSynthesisLedger` (`max_entries=16`).
    """

    name = "NeuroModOppositesV13"

    def __init__(self, max_entries: int = 16) -> None:
        self.arts = NeuroModArtsEngine(max_entries=16)
        self.repair = NeuroModRepairEngine(max_entries=16)
        self.comp = NeuroModCompositionEngine(max_entries=16)
        self.inquiry = NeuroModInquiryEngine(max_entries=16)
        self.ledger = OppositesSynthesisLedger(max_entries=max_entries)
        self._global_tick: int = 0

    def run_episode(self, seed: int, phase_ticks: int = 16) -> Dict[str, float]:
        # Phase 1: Part IX Non-Commuting Arts & Passing Resolution
        a1 = MusicalKinematicNonCommArena(seed=seed * 100 + 1, n_queries=phase_ticks)
        while not a1.done:
            ok = a1.step(self.arts.evaluate(a1.get_query()))
            self.ledger.record(SynthesisCapstoneEntry(self._global_tick, 1, ok, 0.87))
            self._global_tick += 1
        p1 = a1.correct / max(1, a1.total)

        # Phase 2: Part X Constrained Repair & Repeated Incentives
        a2 = ConstrainedRepairIncentiveArena(seed=seed * 100 + 2, n_queries=phase_ticks)
        while not a2.done:
            ok = a2.step(self.repair.evaluate(a2.get_query()))
            self.ledger.record(SynthesisCapstoneEntry(self._global_tick, 2, ok, 0.90))
            self._global_tick += 1
        p2 = a2.correct / max(1, a2.total)

        # Phase 3: Part XI Typed Composition & Additive Contrast
        a3 = TypedCompositionContrastArena(seed=seed * 100 + 3, n_queries=phase_ticks)
        while not a3.done:
            ok = a3.step(self.comp.evaluate(a3.get_query()))
            self.ledger.record(SynthesisCapstoneEntry(self._global_tick, 3, ok, 0.92))
            self._global_tick += 1
        p3 = a3.correct / max(1, a3.total)

        # Phase 4: Part XII Cross-Domain Transfer & Living Inquiry
        a4 = CrossDomainTransferRevisionArena(seed=seed * 100 + 4, n_queries=phase_ticks)
        while not a4.done:
            ok = a4.step(self.inquiry.evaluate(a4.get_query()))
            self.ledger.record(SynthesisCapstoneEntry(self._global_tick, 4, ok, 0.94))
            self._global_tick += 1
        p4 = a4.correct / max(1, a4.total)

        return {"p1": p1, "p2": p2, "p3": p3, "p4": p4}


class StaticAddInjectBlindBaseline(BaseOppositesV13Agent):
    """Baseline 1: StaticConsonance + AddOneShot + InjectiveNonempty + BlindTransfer."""

    name = "StaticAddInjectBlind"

    def __init__(self) -> None:
        self.arts = StaticConsonanceChromaticBaseline()
        self.repair = AddOneShotBaseline()
        self.comp = InjectivityAndNonemptyBaseline()
        self.inquiry = BlindTransferSurfaceBaseline()

    def run_episode(self, seed: int, phase_ticks: int = 16) -> Dict[str, float]:
        a1 = MusicalKinematicNonCommArena(seed=seed * 100 + 1, n_queries=phase_ticks)
        while not a1.done:
            a1.step(self.arts.evaluate(a1.get_query()))
        a2 = ConstrainedRepairIncentiveArena(seed=seed * 100 + 2, n_queries=phase_ticks)
        while not a2.done:
            a2.step(self.repair.evaluate(a2.get_query()))
        a3 = TypedCompositionContrastArena(seed=seed * 100 + 3, n_queries=phase_ticks)
        while not a3.done:
            a3.step(self.comp.evaluate(a3.get_query()))
        a4 = CrossDomainTransferRevisionArena(seed=seed * 100 + 4, n_queries=phase_ticks)
        while not a4.done:
            a4.step(self.inquiry.evaluate(a4.get_query()))
        return {
            "p1": a1.correct / max(1, a1.total),
            "p2": a2.correct / max(1, a2.total),
            "p3": a3.correct / max(1, a3.total),
            "p4": a4.correct / max(1, a4.total),
        }


class CommOpposedDepBinBaseline(BaseOppositesV13Agent):
    """Baseline 2: CommutativeOrder + OpposedRoleGreedy + DepAsInteraction + BinaryLensCollapse."""

    name = "CommOpposedDepBin"

    def __init__(self) -> None:
        self.arts = CommutativeOrderBaseline()
        self.repair = OpposedRoleGreedyBaseline()
        self.comp = DepAsInteractionBaseline()
        self.inquiry = BinaryLensCollapseBaseline()

    def run_episode(self, seed: int, phase_ticks: int = 16) -> Dict[str, float]:
        a1 = MusicalKinematicNonCommArena(seed=seed * 100 + 1, n_queries=phase_ticks)
        while not a1.done:
            a1.step(self.arts.evaluate(a1.get_query()))
        a2 = ConstrainedRepairIncentiveArena(seed=seed * 100 + 2, n_queries=phase_ticks)
        while not a2.done:
            a2.step(self.repair.evaluate(a2.get_query()))
        a3 = TypedCompositionContrastArena(seed=seed * 100 + 3, n_queries=phase_ticks)
        while not a3.done:
            a3.step(self.comp.evaluate(a3.get_query()))
        a4 = CrossDomainTransferRevisionArena(seed=seed * 100 + 4, n_queries=phase_ticks)
        while not a4.done:
            a4.step(self.inquiry.evaluate(a4.get_query()))
        return {
            "p1": a1.correct / max(1, a1.total),
            "p2": a2.correct / max(1, a2.total),
            "p3": a3.correct / max(1, a3.total),
            "p4": a4.correct / max(1, a4.total),
        }


class NaiveCollapsedV13Baseline(BaseOppositesV13Agent):
    """Baseline 3: NaiveArts + NaiveEthics + NaiveComp + NaiveInquiry."""

    name = "NaiveCollapsedV13"

    def __init__(self) -> None:
        self.arts = NaiveArtsHeuristic()
        self.repair = NaiveEthicsHeuristic()
        self.comp = NaiveCompositionHeuristic()
        self.inquiry = NaiveInquiryHeuristic()

    def run_episode(self, seed: int, phase_ticks: int = 16) -> Dict[str, float]:
        a1 = MusicalKinematicNonCommArena(seed=seed * 100 + 1, n_queries=phase_ticks)
        while not a1.done:
            a1.step(self.arts.evaluate(a1.get_query()))
        a2 = ConstrainedRepairIncentiveArena(seed=seed * 100 + 2, n_queries=phase_ticks)
        while not a2.done:
            a2.step(self.repair.evaluate(a2.get_query()))
        a3 = TypedCompositionContrastArena(seed=seed * 100 + 3, n_queries=phase_ticks)
        while not a3.done:
            a3.step(self.comp.evaluate(a3.get_query()))
        a4 = CrossDomainTransferRevisionArena(seed=seed * 100 + 4, n_queries=phase_ticks)
        while not a4.done:
            a4.step(self.inquiry.evaluate(a4.get_query()))
        return {
            "p1": a1.correct / max(1, a1.total),
            "p2": a2.correct / max(1, a2.total),
            "p3": a3.correct / max(1, a3.total),
            "p4": a4.correct / max(1, a4.total),
        }


# =============================================================================
# 3. EVALUATION & 5-SEED CAPSTONE BENCHMARK
# =============================================================================

def evaluate_opposites_v13_on_seed(
    agent: BaseOppositesV13Agent,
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
        "p1_arts": p1,
        "p2_repair": p2,
        "p3_comp": p3,
        "p4_inquiry": p4,
    }
    if isinstance(agent, NeuroModOppositesV13Agent):
        out["ledger_retained"] = float(len(agent.ledger.entries))
        out["ledger_pruned"] = float(agent.ledger.pruned_count)
    return out


def run_opposites_synthesis_capstone(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModOppositesV13", lambda: NeuroModOppositesV13Agent(max_entries=16)),
        ("StaticAddInjectBlind", lambda: StaticAddInjectBlindBaseline()),
        ("CommOpposedDepBin",    lambda: CommOpposedDepBinBaseline()),
        ("NaiveCollapsedV13",    lambda: NaiveCollapsedV13Baseline()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_opposites_v13_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModOppositesV13"]
    best_base = max(
        summary["StaticAddInjectBlind"]["capstone_score"],
        summary["CommOpposedDepBin"]["capstone_score"],
        summary["NaiveCollapsedV13"]["capstone_score"],
    )
    passed = (
        nm["capstone_score"] >= 0.99
        and nm["capstone_score"] > best_base + 0.15
        and nm["p1_arts"] >= 0.99
        and nm["p2_repair"] >= 0.99
        and nm["p3_comp"] >= 0.99
        and nm["p4_inquiry"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 4. UNIT TESTS
# =============================================================================

class TestOppositesSynthesisCapstone(unittest.TestCase):
    def test_capstone_beats_all_collapsed_baselines(self) -> None:
        rep = run_opposites_synthesis_capstone(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModOppositesV13"]["capstone_score"], 1.0)
        self.assertLess(s["StaticAddInjectBlind"]["capstone_score"], 0.85)
        self.assertLess(s["CommOpposedDepBin"]["capstone_score"], 0.78)
        self.assertLess(s["NaiveCollapsedV13"]["capstone_score"], 0.35)

    def test_strict_o1_synthesis_ledger_apoptosis(self) -> None:
        agent = NeuroModOppositesV13Agent(max_entries=16)
        agent.run_episode(seed=7, phase_ticks=16)
        self.assertLessEqual(len(agent.ledger.entries), 16)
        self.assertEqual(agent.ledger.pruned_count, 48)
        self.assertLessEqual(len(agent.arts.ledger.entries), 16)
        self.assertLessEqual(len(agent.repair.ledger.entries), 16)
        self.assertLessEqual(len(agent.comp.ledger.entries), 16)
        self.assertLessEqual(len(agent.inquiry.ledger.entries), 16)


if __name__ == "__main__":
    report = run_opposites_synthesis_capstone()
    print("=== NeuroMod v13.0.0 — Rung 76: Opposites Synthesis Capstone (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:20s} | Score={m['capstone_score']:.3f} | P1_Arts={m['p1_arts']:.1%} "
            f"| P2_Rep={m['p2_repair']:.1%} | P3_Comp={m['p3_comp']:.1%} "
            f"| P4_Inq={m['p4_inquiry']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
