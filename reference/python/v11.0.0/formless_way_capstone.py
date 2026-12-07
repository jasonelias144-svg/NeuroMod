"""
NeuroMod v9.0.0 — Rung 56: The Formless Way Unified 4-Phase Capstone
================================================================================

Zero-dependency Python 3 capstone benchmark unifying all four *Formless Way*
layers of NeuroMod v9.0.0 across a single end-to-end 4-phase evaluation:

  - Phase 1 (Rung 52 — `threshold_pause_sim.py`):
      One-Breath Pause & Five-Mode Threshold Switching
  - Phase 2 (Rung 53 — `geometric_grammar_sim.py`):
      Twelve Movements & Geometric Grammar 2D Polar Kinematic Control
  - Phase 3 (Rung 54 — `seven_field_revision_sim.py`):
      Seven-Field Decision Architecture, Observation/Inference Separator & Stopping Rule
  - Phase 4 (Rung 55 — `dan_mastery_spiral_sim.py`):
      Shodan-to-Judan (1st–10th Dan) Spiral Mastery & Virtuous/Vicious Reversal

Maintains strict O(1) bounded cross-phase memory (`FormlessWayMemory`,
`max_entries=16`) and verifies dominance over three multi-phase baselines across
5 seeds `(7, 19, 36, 42, 99)`.

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence

from threshold_pause_sim import (
    HesitantPauserAgent,
    NeuroModThresholdStrategist,
    ReactiveSwitcherAgent,
    SingleModeGrooveAgent,
    evaluate_threshold_on_seed,
)
from geometric_grammar_sim import (
    NeuroModGeometryController,
    PureCircleLoopAgent,
    PureLineForceAgent,
    ReactiveJitterAgent,
    evaluate_geometry_on_seed,
)
from seven_field_revision_sim import (
    AnalysisParalysisAgent,
    InferenceJumperAgent,
    NeuroModSevenFieldStrategist,
    UnrevisedObserverAgent,
    evaluate_seven_field_on_seed,
)
from dan_mastery_spiral_sim import (
    CircularRepeaterAgent,
    NeuroModDanMasteryStrategist,
    PrematureFinalityAgent,
    UnreversedGrinderAgent,
    evaluate_dan_mastery_on_seed,
)


# =============================================================================
# 1. STRICT O(1) CROSS-PHASE FORMLESS WAY MEMORY
# =============================================================================

@dataclass
class PhaseDigest:
    seed: int
    phase: str
    score: float
    salience: float


class FormlessWayMemory:
    """Strict O(1)-bounded cross-phase capstone digest ledger."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[PhaseDigest] = []
        self.pruned_count: int = 0

    def record(self, digest: PhaseDigest) -> None:
        self.entries.append(digest)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda d: (d.salience, d.seed))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 2. UNIFIED 4-PHASE CAPSTONE AGENT & THREE MULTI-PHASE BASELINES
# =============================================================================

class FormlessWayCapstoneBundle:
    """Pairs 4 phase controllers under a single named capstone configuration."""

    def __init__(self, name: str, p1_fac, p2_fac, p3_fac, p4_fac, use_memory: bool = False) -> None:
        self.name = name
        self.p1_fac = p1_fac
        self.p2_fac = p2_fac
        self.p3_fac = p3_fac
        self.p4_fac = p4_fac
        self.memory = FormlessWayMemory(max_entries=16) if use_memory else None

    def evaluate_seed(self, seed: int, n_episodes: int = 8) -> Dict[str, float]:
        r1 = evaluate_threshold_on_seed(self.p1_fac(), seed=seed, n_episodes=n_episodes)
        r2 = evaluate_geometry_on_seed(self.p2_fac(), seed=seed, n_episodes=n_episodes)
        r3 = evaluate_seven_field_on_seed(self.p3_fac(), seed=seed, n_episodes=n_episodes)
        r4 = evaluate_dan_mastery_on_seed(self.p4_fac(), seed=seed, n_episodes=n_episodes)

        p1 = r1["threshold_score"]
        p2 = r2["geometry_score"]
        p3 = r3["seven_field_score"]
        p4 = r4["mastery_score"]
        unified = 0.25 * (p1 + p2 + p3 + p4)

        if self.memory is not None:
            for phase_name, sc in (("P1_THRESHOLD", p1), ("P2_GEOMETRY", p2), ("P3_SEVEN_FIELD", p3), ("P4_DAN_SPIRAL", p4)):
                self.memory.record(PhaseDigest(seed=seed, phase=phase_name, score=sc, salience=sc))

        out: Dict[str, float] = {
            "unified_score": unified,
            "p1_threshold": p1,
            "p2_geometry": p2,
            "p3_seven_field": p3,
            "p4_dan_spiral": p4,
        }
        if self.memory is not None:
            out["mem_retained"] = float(len(self.memory.entries))
            out["mem_pruned"] = float(self.memory.pruned_count)
        return out


def build_v9_capstone_bundles() -> List[FormlessWayCapstoneBundle]:
    return [
        FormlessWayCapstoneBundle(
            name="NeuroModFormlessV9",
            p1_fac=lambda: NeuroModThresholdStrategist(max_entries=16),
            p2_fac=lambda: NeuroModGeometryController(max_entries=16),
            p3_fac=lambda: NeuroModSevenFieldStrategist(max_entries=16),
            p4_fac=lambda: NeuroModDanMasteryStrategist(max_entries=16),
            use_memory=True,
        ),
        FormlessWayCapstoneBundle(
            name="ReactiveForcerV9",
            p1_fac=lambda: ReactiveSwitcherAgent(),
            p2_fac=lambda: PureLineForceAgent(),
            p3_fac=lambda: InferenceJumperAgent(),
            p4_fac=lambda: CircularRepeaterAgent(),
        ),
        FormlessWayCapstoneBundle(
            name="HabitualGrooveV9",
            p1_fac=lambda: SingleModeGrooveAgent(),
            p2_fac=lambda: PureCircleLoopAgent(),
            p3_fac=lambda: UnrevisedObserverAgent(),
            p4_fac=lambda: PrematureFinalityAgent(),
        ),
        FormlessWayCapstoneBundle(
            name="HesitantParalysisV9",
            p1_fac=lambda: HesitantPauserAgent(),
            p2_fac=lambda: ReactiveJitterAgent(),
            p3_fac=lambda: AnalysisParalysisAgent(),
            p4_fac=lambda: UnreversedGrinderAgent(),
        ),
    ]


# =============================================================================
# 3. 5-SEED CAPSTONE BENCHMARK
# =============================================================================

def run_formless_way_capstone_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
    n_episodes: int = 8,
) -> Dict[str, object]:
    bundles = build_v9_capstone_bundles()
    accum: Dict[str, List[Dict[str, float]]] = {b.name: [] for b in bundles}

    for s in seeds:
        for b in bundles:
            accum[b.name].append(b.evaluate_seed(seed=s, n_episodes=n_episodes))

    summary: Dict[str, Dict[str, float]] = {}
    for b in bundles:
        rows = accum[b.name]
        keys = rows[0].keys()
        summary[b.name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}
        if b.memory is not None:
            summary[b.name]["mem_retained"] = float(len(b.memory.entries))
            summary[b.name]["mem_pruned"] = float(b.memory.pruned_count)

    nm = summary["NeuroModFormlessV9"]
    best_base = max(
        summary["ReactiveForcerV9"]["unified_score"],
        summary["HabitualGrooveV9"]["unified_score"],
        summary["HesitantParalysisV9"]["unified_score"],
    )
    passed = (
        nm["unified_score"] >= 0.94
        and nm["unified_score"] > best_base + 0.50
        and nm["p1_threshold"] >= 0.90
        and nm["p2_geometry"] >= 0.95
        and nm["p3_seven_field"] >= 0.90
        and nm["p4_dan_spiral"] >= 0.96
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 4. UNIT TESTS
# =============================================================================

class TestFormlessWayCapstone(unittest.TestCase):
    def test_unified_four_phase_formless_way_dominance(self) -> None:
        rep = run_formless_way_capstone_benchmark(seeds=(7, 19), n_episodes=6)
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        nm = s["NeuroModFormlessV9"]
        self.assertGreaterEqual(nm["unified_score"], 0.94)
        self.assertLess(s["ReactiveForcerV9"]["unified_score"], 0.30)
        self.assertLess(s["HabitualGrooveV9"]["unified_score"], 0.40)
        self.assertLess(s["HesitantParalysisV9"]["unified_score"], 0.35)

    def test_strict_o1_capstone_memory_apoptosis(self) -> None:
        mem = FormlessWayMemory(max_entries=16)
        for i in range(40):
            mem.record(PhaseDigest(seed=i, phase="P4_DAN_SPIRAL", score=0.95, salience=0.95))
        self.assertLessEqual(len(mem.entries), 16)
        self.assertEqual(mem.pruned_count, 24)


if __name__ == "__main__":
    report = run_formless_way_capstone_benchmark()
    print("=== NeuroMod v9.0.0 — Rung 56: The Formless Way 4-Phase Capstone (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "mem_retained" in m:
            extra = f" | Mem={m['mem_retained']:.0f} (pruned {m['mem_pruned']:.0f})"
        print(
            f"{name:19s} | Unified={m['unified_score']:.3f} "
            f"| P1={m['p1_threshold']:.3f} | P2={m['p2_geometry']:.3f} "
            f"| P3={m['p3_seven_field']:.3f} | P4={m['p4_dan_spiral']:.3f}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
