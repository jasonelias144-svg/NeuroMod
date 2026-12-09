"""
NeuroMod v10.0.0 — Rung 61: Unified Sovereign Mind Cognitive Immune
Cyberguardian Capstone
================================================================================

Zero-dependency Python 3 capstone benchmark unifying all four cognitive-immune
phases operationalized from *The Sovereign Mind* (`010-08-DS-Sovereign_Mind.txt`)
and biological immune system design:

  - Phase 1 (Rung 57): Innate Cognitive Immunity, 5 Attack Signatures & MHC-I
                       Self/Non-Self Tolerance (`cognitive_immune_innate_sim`)
  - Phase 2 (Rung 58): Reflexive Control, Temporal Pacing & Dendritic
                       Salami-Drip Frame-Breaking (`reflexive_control_defense_sim`)
  - Phase 3 (Rung 59): Adaptive Clonal Memory B-Cells & Anti-Digital-Twin
                       Spiral Pivot (`adaptive_antibody_twin_sim`)
  - Phase 4 (Rung 60): Five-Scale Sovereign Shield & Regulatory T-Cell (Treg)
                       Immune Homeostasis (`multiscale_sovereign_shield_sim`)

Evaluated across 5 seeds (7, 19, 36, 42, 99) with strict O(1) bounded memory
(`SovereignCapstoneLedger`, max_entries=16). Zero external dependencies.
"""

from __future__ import annotations

import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence

from cognitive_immune_innate_sim import (
    NeuroModInnateCyberguardian,
    OutrageOnlyFilterAgent,
    ParanoidCytokineBlockerAgent,
    PermissivePassThroughAgent,
    evaluate_innate_immune_on_seed,
)
from reflexive_control_defense_sim import (
    CompliantChooserAgent,
    KneeJerkRefuserAgent,
    NeuroModFrameBreakerAgent,
    StatelessFrameCheckerAgent,
    evaluate_reflexive_defense_on_seed,
)
from adaptive_antibody_twin_sim import (
    AdaptiveNoPivotAgent,
    NeuroModAdaptiveImmuneAgent,
    RandomJitterAgent,
    StaticAntibodyAgent,
    evaluate_adaptive_twin_on_seed,
)
from multiscale_sovereign_shield_sim import (
    GlobalLockdownAgent,
    LocalOnlyNoTregAgent,
    NeuroModSovereignShieldAgent,
    PassiveMonitorAgent,
    evaluate_multiscale_shield_on_seed,
)


# =============================================================================
# 1. O(1) BOUNDED SOVEREIGN CAPSTONE LEDGER (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class CapstonePhaseRecord:
    seed: int
    phase: str
    score: float
    salience: float


class SovereignCapstoneLedger:
    """Strict O(1)-bounded ledger of cross-phase cyberguardian evaluations."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[CapstonePhaseRecord] = []
        self.pruned_count: int = 0

    def record(self, rec: CapstonePhaseRecord) -> None:
        self.entries.append(rec)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda r: (r.salience, r.seed))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 2. UNIFIED 4-PHASE CYBERGUARDIAN PROFILES
# =============================================================================

class SovereignMindProfile:
    def __init__(
        self,
        name: str,
        p1_factory,
        p2_factory,
        p3_factory,
        p4_factory,
        max_entries: int = 16,
    ) -> None:
        self.name = name
        self.p1_factory = p1_factory
        self.p2_factory = p2_factory
        self.p3_factory = p3_factory
        self.p4_factory = p4_factory
        self.ledger = SovereignCapstoneLedger(max_entries=max_entries)

    def evaluate_on_seed(self, seed: int, n_episodes: int = 8) -> Dict[str, float]:
        r1 = evaluate_innate_immune_on_seed(self.p1_factory(), seed=seed, n_episodes=n_episodes)
        r2 = evaluate_reflexive_defense_on_seed(self.p2_factory(), seed=seed, n_episodes=n_episodes)
        r3 = evaluate_adaptive_twin_on_seed(self.p3_factory(), seed=seed, n_episodes=n_episodes)
        r4 = evaluate_multiscale_shield_on_seed(self.p4_factory(), seed=seed, n_episodes=n_episodes)

        p1 = r1["immune_score"]
        p2 = r2["defense_score"]
        p3 = r3["adaptive_score"]
        p4 = r4["shield_score"]
        capstone_score = 0.25 * (p1 + p2 + p3 + p4)

        for phase_label, val in (("P1_INNATE", p1), ("P2_REFLEXIVE", p2), ("P3_ADAPTIVE", p3), ("P4_SHIELD", p4)):
            self.ledger.record(CapstonePhaseRecord(seed=seed, phase=phase_label, score=val, salience=val))

        return {
            "capstone_score": capstone_score,
            "p1_innate": p1,
            "p2_reflexive": p2,
            "p3_adaptive": p3,
            "p4_shield": p4,
            "ledger_retained": float(len(self.ledger.entries)),
            "ledger_pruned": float(self.ledger.pruned_count),
        }


# =============================================================================
# 3. 5-SEED CAPSTONE BENCHMARK
# =============================================================================

def run_sovereign_mind_capstone(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
    n_episodes: int = 8,
) -> Dict[str, object]:
    profiles = [
        SovereignMindProfile(
            name="NeuroModSovereignV10",
            p1_factory=lambda: NeuroModInnateCyberguardian(max_entries=16),
            p2_factory=lambda: NeuroModFrameBreakerAgent(max_entries=16),
            p3_factory=lambda: NeuroModAdaptiveImmuneAgent(max_cells=12),
            p4_factory=lambda: NeuroModSovereignShieldAgent(max_entries=16),
            max_entries=16,
        ),
        SovereignMindProfile(
            name="PartialBaseline",
            p1_factory=lambda: ParanoidCytokineBlockerAgent(),
            p2_factory=lambda: StatelessFrameCheckerAgent(),
            p3_factory=lambda: AdaptiveNoPivotAgent(),
            p4_factory=lambda: LocalOnlyNoTregAgent(),
            max_entries=16,
        ),
        SovereignMindProfile(
            name="ReactiveCytokine",
            p1_factory=lambda: OutrageOnlyFilterAgent(),
            p2_factory=lambda: KneeJerkRefuserAgent(),
            p3_factory=lambda: RandomJitterAgent(seed=123),
            p4_factory=lambda: GlobalLockdownAgent(),
            max_entries=16,
        ),
        SovereignMindProfile(
            name="PassiveNaive",
            p1_factory=lambda: PermissivePassThroughAgent(),
            p2_factory=lambda: CompliantChooserAgent(),
            p3_factory=lambda: StaticAntibodyAgent(),
            p4_factory=lambda: PassiveMonitorAgent(),
            max_entries=16,
        ),
    ]

    summary: Dict[str, Dict[str, float]] = {}
    for prof in profiles:
        rows = [prof.evaluate_on_seed(s, n_episodes=n_episodes) for s in seeds]
        keys = rows[0].keys()
        summary[prof.name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}
        summary[prof.name]["ledger_retained"] = float(len(prof.ledger.entries))
        summary[prof.name]["ledger_pruned"] = float(prof.ledger.pruned_count)

    nm = summary["NeuroModSovereignV10"]
    best_base = max(
        summary["PartialBaseline"]["capstone_score"],
        summary["ReactiveCytokine"]["capstone_score"],
        summary["PassiveNaive"]["capstone_score"],
    )
    passed = (
        nm["capstone_score"] >= 0.96
        and nm["capstone_score"] > best_base + 0.40
        and nm["p1_innate"] >= 0.96
        and nm["p2_reflexive"] >= 0.96
        and nm["p3_adaptive"] >= 0.96
        and nm["p4_shield"] >= 0.90
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 4. UNIT TESTS
# =============================================================================

class TestSovereignMindCapstone(unittest.TestCase):
    def test_unified_four_phase_sovereign_mind_capstone(self) -> None:
        rep = run_sovereign_mind_capstone(seeds=(7, 19), n_episodes=6)
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        nm = s["NeuroModSovereignV10"]
        self.assertGreaterEqual(nm["capstone_score"], 0.96)
        self.assertGreaterEqual(nm["p1_innate"], 0.96)
        self.assertGreaterEqual(nm["p2_reflexive"], 0.96)
        self.assertGreaterEqual(nm["p3_adaptive"], 0.96)
        self.assertGreaterEqual(nm["p4_shield"], 0.90)
        self.assertLess(s["PartialBaseline"]["capstone_score"], 0.60)
        self.assertLess(s["PassiveNaive"]["capstone_score"], 0.25)

    def test_strict_o1_capstone_ledger_apoptosis(self) -> None:
        led = SovereignCapstoneLedger(max_entries=10)
        for i in range(40):
            led.record(CapstonePhaseRecord(seed=i, phase="P1_INNATE", score=0.99, salience=0.99))
        self.assertLessEqual(len(led.entries), 10)
        self.assertEqual(led.pruned_count, 30)


if __name__ == "__main__":
    report = run_sovereign_mind_capstone()
    print("=== NeuroMod v10.0.0 — Rung 61: Unified Sovereign Mind Cyberguardian Capstone (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if name == "NeuroModSovereignV10":
            extra = f" | Ledger={m['ledger_retained']:.0f} (pruned {m['ledger_pruned']:.0f})"
        print(
            f"{name:22s} | Capstone={m['capstone_score']:.3f} | P1={m['p1_innate']:.3f} "
            f"| P2={m['p2_reflexive']:.3f} | P3={m['p3_adaptive']:.3f} "
            f"| P4={m['p4_shield']:.3f}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
