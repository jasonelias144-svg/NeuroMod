"""
NeuroMod v19.0.0 — Rung 106: Unified 4-Phase Open-Worlds Multiverse Capstone
================================================================================

Zero-dependency Python 3 capstone simulation and benchmark uniting Rungs 102–105
into a single 4-phase, 64-tick pipeline governed by one strict O(1)-bounded
ledger (`OpenWorldsMultiverseLedger`, max_entries=16):

  - Phase 0 (Ticks  0–15): Hierarchical World Governance, Scoped Authority,
                           Immutable Branching & Batched-Head Wire Audit (Rung 102)
  - Phase 1 (Ticks 16–31): 4-Class Agency Taxonomy, Directional Coupling Gain,
                           Heterogeneous WorldAdapter & DRR Scheduling (Rung 103)
  - Phase 2 (Ticks 32–47): Portable 4-File Individual Bundles, Split-at-K
                           Lifecycle, O(1) CompactAncestry & Non-Transitive
                           TreeRecognition (Rung 104)
  - Phase 3 (Ticks 48–63): GardenCurator Policies, Cycle-Safe /pin & /explain,
                           did:key Dealer Moderation & Personal HomeRoom (Rung 105)

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from coupled_adapter_scheduler_sim import (
    CoupledAdapterQuery,
    CoupledAdapterSchedulerArena,
    NaiveDynamicsHeuristic,
    NeuroModCoupledAdapterEngine,
    PlatformRngNoCollisionBaseline,
    TrustAdapterStickyBurstBaseline,
)
from curator_commons_homeroom_sim import (
    AutoExecNoDepthBaseline,
    CuratorCommonsHomeRoomArena,
    CuratorCommonsQuery,
    NaiveCommonsHeuristic,
    NeuroModCuratorCommonsEngine,
    SharedModelSingleSigBaseline,
)
from portable_individual_lifecycle_sim import (
    BasicOnlyTransitiveBaseline,
    IndividualLifecycleQuery,
    NaiveLifecycleHeuristic,
    NeuroModIndividualLifecycleEngine,
    NoSplitSigLooseScopeBaseline,
    PortableIndividualLifecycleArena,
)
from world_hierarchy_governance_sim import (
    NaiveWorldGovHeuristic,
    NeuroModWorldHierarchyEngine,
    SinglePassBareSignBaseline,
    StaticScopeMutateBaseline,
    WorldHierarchyGovernanceArena,
    WorldHierarchyQuery,
)


# =============================================================================
# 1. UNIFIED 4-PHASE CAPSTONE ARENA (64 TICKS)
# =============================================================================

@dataclass(frozen=True)
class OpenWorldsCapstoneStep:
    tick: int
    phase: str  # "WORLD_HIER" | "COUPLED_DRR" | "INDIVIDUAL" | "COMMONS_HR"
    payload: object


class OpenWorldsMultiverseCapstoneArena:
    """
    64-tick unified 4-phase arena:
      - Phase 0 (16 ticks): WORLD_HIER  (Rung 102)
      - Phase 1 (16 ticks): COUPLED_DRR (Rung 103)
      - Phase 2 (16 ticks): INDIVIDUAL  (Rung 104)
      - Phase 3 (16 ticks): COMMONS_HR  (Rung 105)
    """

    PHASES = ("WORLD_HIER", "COUPLED_DRR", "INDIVIDUAL", "COMMONS_HR")

    def __init__(self, seed: int = 7) -> None:
        self.seed = seed
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.phase_correct: Dict[str, int] = {p: 0 for p in self.PHASES}
        self.phase_total: Dict[str, int] = {p: 0 for p in self.PHASES}

        self._a_hier = WorldHierarchyGovernanceArena(seed=seed * 17 + 1, n_queries=16)
        self._a_coup = CoupledAdapterSchedulerArena(seed=seed * 17 + 2, n_queries=16)
        self._a_ind = PortableIndividualLifecycleArena(seed=seed * 17 + 3, n_queries=16)
        self._a_com = CuratorCommonsHomeRoomArena(seed=seed * 17 + 4, n_queries=16)

    @property
    def done(self) -> bool:
        return self.tick >= 64

    def _active_phase_and_arena(self) -> Tuple[str, object]:
        if self.tick < 16:
            return ("WORLD_HIER", self._a_hier)
        if self.tick < 32:
            return ("COUPLED_DRR", self._a_coup)
        if self.tick < 48:
            return ("INDIVIDUAL", self._a_ind)
        return ("COMMONS_HR", self._a_com)

    def get_step(self) -> OpenWorldsCapstoneStep:
        phase, sub = self._active_phase_and_arena()
        return OpenWorldsCapstoneStep(tick=self.tick, phase=phase, payload=sub.get_query())

    def step(self, prediction: str) -> bool:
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
# 2. STRICT O(1) UNIFIED LEDGER & NEUROMOD V19 CAPSTONE AGENT
# =============================================================================

@dataclass(frozen=True)
class OpenWorldsLedgerEntry:
    tick: int
    phase: str
    verdict: str


class OpenWorldsMultiverseLedger:
    """Strict O(1) bounded unified ledger across all 4 Open-Worlds phases."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[OpenWorldsLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, tick: int, phase: str, verdict: str) -> None:
        self.entries.append(OpenWorldsLedgerEntry(tick, phase, verdict))
        while len(self.entries) > self.max_entries:
            self.entries.pop(0)
            self.pruned_count += 1


class NeuroModV19Cap:
    """Unified 4-phase NeuroMod v19.0.0 Open-Worlds Multiverse capstone engine."""

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = OpenWorldsMultiverseLedger(max_entries=max_entries)
        self._e_hier = NeuroModWorldHierarchyEngine(max_entries=max_entries)
        self._e_coup = NeuroModCoupledAdapterEngine(max_entries=max_entries)
        self._e_ind = NeuroModIndividualLifecycleEngine(max_entries=max_entries)
        self._e_com = NeuroModCuratorCommonsEngine(max_entries=max_entries)

    def evaluate(self, s: OpenWorldsCapstoneStep) -> str:
        if s.phase == "WORLD_HIER":
            assert isinstance(s.payload, WorldHierarchyQuery)
            verdict = self._e_hier.evaluate(s.payload)
        elif s.phase == "COUPLED_DRR":
            assert isinstance(s.payload, CoupledAdapterQuery)
            verdict = self._e_coup.evaluate(s.payload)
        elif s.phase == "INDIVIDUAL":
            assert isinstance(s.payload, IndividualLifecycleQuery)
            verdict = self._e_ind.evaluate(s.payload)
        else:
            assert isinstance(s.payload, CuratorCommonsQuery)
            verdict = self._e_com.evaluate(s.payload)
        self.ledger.record(s.tick, s.phase, verdict)
        return verdict


# =============================================================================
# 3. COLLAPSED CAPSTONE BASELINES
# =============================================================================

class UncheckedHeadAndRngSuite:
    def __init__(self) -> None:
        self._h = StaticScopeMutateBaseline()
        self._c = PlatformRngNoCollisionBaseline()
        self._i = BasicOnlyTransitiveBaseline()
        self._m = AutoExecNoDepthBaseline()

    def evaluate(self, s: OpenWorldsCapstoneStep) -> str:
        if s.phase == "WORLD_HIER":
            return self._h.evaluate(s.payload)  # type: ignore[arg-type]
        if s.phase == "COUPLED_DRR":
            return self._c.evaluate(s.payload)  # type: ignore[arg-type]
        if s.phase == "INDIVIDUAL":
            return self._i.evaluate(s.payload)  # type: ignore[arg-type]
        return self._m.evaluate(s.payload)  # type: ignore[arg-type]


class SinglePassLooseAuthSuite:
    def __init__(self) -> None:
        self._h = SinglePassBareSignBaseline()
        self._c = TrustAdapterStickyBurstBaseline()
        self._i = NoSplitSigLooseScopeBaseline()
        self._m = SharedModelSingleSigBaseline()

    def evaluate(self, s: OpenWorldsCapstoneStep) -> str:
        if s.phase == "WORLD_HIER":
            return self._h.evaluate(s.payload)  # type: ignore[arg-type]
        if s.phase == "COUPLED_DRR":
            return self._c.evaluate(s.payload)  # type: ignore[arg-type]
        if s.phase == "INDIVIDUAL":
            return self._i.evaluate(s.payload)  # type: ignore[arg-type]
        return self._m.evaluate(s.payload)  # type: ignore[arg-type]


class NaiveOpenWorldsSuite:
    def __init__(self) -> None:
        self._h = NaiveWorldGovHeuristic()
        self._c = NaiveDynamicsHeuristic()
        self._i = NaiveLifecycleHeuristic()
        self._m = NaiveCommonsHeuristic()

    def evaluate(self, s: OpenWorldsCapstoneStep) -> str:
        if s.phase == "WORLD_HIER":
            return self._h.evaluate(s.payload)  # type: ignore[arg-type]
        if s.phase == "COUPLED_DRR":
            return self._c.evaluate(s.payload)  # type: ignore[arg-type]
        if s.phase == "INDIVIDUAL":
            return self._i.evaluate(s.payload)  # type: ignore[arg-type]
        return self._m.evaluate(s.payload)  # type: ignore[arg-type]


# =============================================================================
# 4. BENCHMARK HARNESS
# =============================================================================

def evaluate_open_worlds_capstone_on_seed(
    engine: object,
    seed: int = 7,
    n_episodes: int = 6,
) -> Dict[str, float]:
    by_c: Dict[str, int] = {p: 0 for p in OpenWorldsMultiverseCapstoneArena.PHASES}
    by_n: Dict[str, int] = {p: 0 for p in OpenWorldsMultiverseCapstoneArena.PHASES}
    tot_c = 0
    tot_n = 0

    for ep in range(n_episodes):
        arena = OpenWorldsMultiverseCapstoneArena(seed=seed * 100 + ep)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_step()))
        tot_c += arena.correct
        tot_n += arena.total
        for p in by_c:
            by_c[p] += arena.phase_correct[p]
            by_n[p] += arena.phase_total[p]

    p0 = by_c["WORLD_HIER"] / max(1, by_n["WORLD_HIER"])
    p1 = by_c["COUPLED_DRR"] / max(1, by_n["COUPLED_DRR"])
    p2 = by_c["INDIVIDUAL"] / max(1, by_n["INDIVIDUAL"])
    p3 = by_c["COMMONS_HR"] / max(1, by_n["COMMONS_HR"])
    score = 0.25 * (p0 + p1 + p2 + p3)

    out: Dict[str, float] = {
        "capstone_score": score,
        "overall_acc": tot_c / max(1, tot_n),
        "hier_acc": p0,
        "coupled_acc": p1,
        "indiv_acc": p2,
        "commons_acc": p3,
    }
    if isinstance(engine, NeuroModV19Cap):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_open_worlds_multiverse_capstone_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModV19Cap",     lambda: NeuroModV19Cap(max_entries=16)),
        ("UncheckedHeadRng",   lambda: UncheckedHeadAndRngSuite()),
        ("SinglePassLooseAut", lambda: SinglePassLooseAuthSuite()),
        ("NaiveOpenWorlds",    lambda: NaiveOpenWorldsSuite()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_open_worlds_capstone_on_seed(fac(), seed=s, n_episodes=6))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModV19Cap"]
    best_base = max(
        summary["UncheckedHeadRng"]["capstone_score"],
        summary["SinglePassLooseAut"]["capstone_score"],
        summary["NaiveOpenWorlds"]["capstone_score"],
    )
    passed = (
        nm["capstone_score"] >= 0.99
        and nm["capstone_score"] > best_base + 0.15
        and nm["hier_acc"] >= 0.99
        and nm["coupled_acc"] >= 0.99
        and nm["indiv_acc"] >= 0.99
        and nm["commons_acc"] >= 0.99
    )
    return {"seeds": list(seeds), "summary": summary, "passed": passed}


# =============================================================================
# 5. UNIT TESTS
# =============================================================================

class TestOpenWorldsMultiverseCapstone(unittest.TestCase):
    def test_capstone_64_tick_four_phase_progression_and_o1_apoptosis(self) -> None:
        arena = OpenWorldsMultiverseCapstoneArena(seed=7)
        agent = NeuroModV19Cap(max_entries=16)
        seen_phases: List[str] = []
        while not arena.done:
            st = arena.get_step()
            seen_phases.append(st.phase)
            self.assertTrue(arena.step(agent.evaluate(st)))
        self.assertEqual(arena.total, 64)
        self.assertEqual(arena.correct, 64)
        self.assertEqual(seen_phases[0], "WORLD_HIER")
        self.assertEqual(seen_phases[16], "COUPLED_DRR")
        self.assertEqual(seen_phases[32], "INDIVIDUAL")
        self.assertEqual(seen_phases[48], "COMMONS_HR")
        self.assertLessEqual(len(agent.ledger.entries), 16)
        self.assertEqual(agent.ledger.pruned_count, 48)

    def test_capstone_beats_all_collapsed_baselines(self) -> None:
        rep = run_open_worlds_multiverse_capstone_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModV19Cap"]["capstone_score"], 1.0)
        self.assertLess(s["UncheckedHeadRng"]["capstone_score"], 0.80)
        self.assertLess(s["SinglePassLooseAut"]["capstone_score"], 0.85)
        self.assertLess(s["NaiveOpenWorlds"]["capstone_score"], 0.40)


if __name__ == "__main__":
    report = run_open_worlds_multiverse_capstone_benchmark()
    print("=== NeuroMod v19.0.0 — Rung 106: Open-Worlds Multiverse Unified 4-Phase Capstone (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['capstone_score']:.3f} | P0-Hier={m['hier_acc']:.1%} "
            f"| P1-Coup={m['coupled_acc']:.1%} | P2-Indiv={m['indiv_acc']:.1%} "
            f"| P3-Comm={m['commons_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
