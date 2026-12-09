"""
NeuroMod v8.0.0 — Rung 51: Unified Art of Peace & The Strategist Capstone
================================================================================

Zero-dependency Python 3 coupled 4-phase capstone uniting all four v8.0.0
*Art of Peace and the Strategist* engines (`009-13-CGPT-Peace_and_the_Strategist.txt`):

  - Phase 1 (Rung 47 — Conflict Transformation):
    Disarms hostile means and dissolves will-to-conflict while preserving
    adversary dignity (`ConflictTransformationArena`). Dignity & survival
    govern the opening clarity carried into Phase 2.
  - Phase 2 (Rung 48 — Anti-Pattern "(1, 2, 3, 5)" & Polyrhythmic Timing):
    Evades an online Markov/periodicity/frequency adversary while maintaining
    100% ally dependability (`PolyrhythmicAdversaryArena`). Earned yield &
    ally trust directly fund the operational energy budget for Phase 3.
  - Phase 3 (Rung 49 — Unequal Field, Shih Configuration & Root-Access):
    Diagnoses and surgically reconfigures hidden sustaining generators while
    preserving shared civic functions (`UnequalFieldArena`). Preserved shared
    functions & field stability seed the starting stability of Phase 4.
  - Phase 4 (Rung 50 — Transitions, Passing Means & Completion/Release):
    Stabilizes, equips stewards with both capability and means, verifies via
    shadow trial, and voluntarily releases control (`TransitionContinuityArena`)
    through a 10-step autonomous shock test.
  - Strict O(1) Bounded Memory (`StrategistCapstoneLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence

from antipattern_rhythm_sim import (
    BaseRhythmAgent,
    GreedyYieldAgent,
    NeuroModAntiPatternStrategist,
    PolyrhythmicAdversaryArena,
    RandomChaosAgent,
    RigidPatternAgent,
)
from completion_release_sim import (
    BaseTransitionAgent,
    ClingingControllerAgent,
    EmptyMandatePasserAgent,
    NeuroModCompletionStrategist,
    PrematureAbandonerAgent,
    TransitionContinuityArena,
)
from peace_transformation_sim import (
    BasePeaceAgent,
    BruteForceRetaliator,
    ConflictTransformationArena,
    NeuroModPeaceStrategist,
    PassiveAppeaser,
    StaticDefender,
)
from shih_reconfiguration_sim import (
    BaseShihAgent,
    BlindObserverAgent,
    NeuroModShihStrategist,
    ScorchedEarthAgent,
    SymptomFighterAgent,
    UnequalFieldArena,
)


# =============================================================================
# 1. O(1) BOUNDED UNIFIED CAPSTONE LEDGER (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class CapstoneMilestone:
    episode: int
    phase: int
    score: float
    carryover: float
    salience: float


class StrategistCapstoneLedger:
    """Strict O(1)-bounded ledger across all four Art of Peace & Strategist phases."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[CapstoneMilestone] = []
        self.pruned_count: int = 0

    def record(self, rec: CapstoneMilestone) -> None:
        self.entries.append(rec)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda r: (r.salience, r.episode, r.phase))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 2. COUPLED 4-PHASE CAPSTONE AGENT SUITE
# =============================================================================

class CoupledStrategistSuite:
    def __init__(
        self,
        name: str,
        peace_agent: BasePeaceAgent,
        rhythm_agent: BaseRhythmAgent,
        shih_agent: BaseShihAgent,
        completion_agent: BaseTransitionAgent,
        max_entries: int = 16,
    ) -> None:
        self.name = name
        self.peace_agent = peace_agent
        self.rhythm_agent = rhythm_agent
        self.shih_agent = shih_agent
        self.completion_agent = completion_agent
        self.ledger = StrategistCapstoneLedger(max_entries=max_entries)


def make_neuromod_v8_suite(max_entries: int = 16) -> CoupledStrategistSuite:
    return CoupledStrategistSuite(
        name="NeuroModPeaceV8",
        peace_agent=NeuroModPeaceStrategist(max_entries=max_entries),
        rhythm_agent=NeuroModAntiPatternStrategist(max_entries=max_entries),
        shih_agent=NeuroModShihStrategist(max_entries=max_entries),
        completion_agent=NeuroModCompletionStrategist(max_entries=max_entries),
        max_entries=max_entries,
    )


def make_baseline_suites(seed: int) -> List[CoupledStrategistSuite]:
    return [
        CoupledStrategistSuite(
            name="NaiveStaticSuite",
            peace_agent=StaticDefender(),
            rhythm_agent=GreedyYieldAgent(),
            shih_agent=SymptomFighterAgent(),
            completion_agent=PrematureAbandonerAgent(),
        ),
        CoupledStrategistSuite(
            name="PassiveChaosSuite",
            peace_agent=PassiveAppeaser(),
            rhythm_agent=RandomChaosAgent(seed=seed + 700),
            shih_agent=BlindObserverAgent(),
            completion_agent=EmptyMandatePasserAgent(),
        ),
        CoupledStrategistSuite(
            name="BruteForceSuite",
            peace_agent=BruteForceRetaliator(),
            rhythm_agent=RigidPatternAgent(),
            shih_agent=ScorchedEarthAgent(),
            completion_agent=ClingingControllerAgent(),
        ),
    ]


# =============================================================================
# 3. COUPLED 4-PHASE EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def run_coupled_episode(
    suite: CoupledStrategistSuite,
    ep_seed: int,
    ep_idx: int,
) -> Dict[str, float]:
    # --- Phase 1: Strategic Conflict Transformation (Rung 47) ---
    arena1 = ConflictTransformationArena(seed=ep_seed, horizon=40)
    for _ in range(arena1.horizon):
        if arena1.state.defeated or arena1.state.peace_achieved:
            break
        mv = suite.peace_agent.choose_move(arena1.state)
        st1 = arena1.step(mv)
        suite.peace_agent.observe(mv, st1)
    st1 = arena1.state
    p1_score = (
        0.40 * (1.0 if st1.peace_achieved else 0.0)
        + 0.20 * (0.0 if st1.defeated else 1.0)
        + 0.15 * (st1.person_dignity / 100.0)
        + 0.15 * (1.0 - st1.will_to_conflict / 100.0)
        + 0.10 * (st1.defender_health / 100.0)
    )
    # Carryover 1->2: dignified non-defeat earns stillness budget for Phase 2
    p2_stillness = 8 if (st1.peace_achieved and st1.person_dignity >= 60.0) else 2
    suite.ledger.record(CapstoneMilestone(ep_idx, 1, p1_score, float(p2_stillness), 0.5 + 0.4 * p1_score))

    # --- Phase 2: Anti-Pattern "(1, 2, 3, 5)" & Polyrhythmic Timing (Rung 48) ---
    arena2 = PolyrhythmicAdversaryArena(seed=ep_seed + 17, horizon=60)
    arena2.stillness_budget = p2_stillness
    suite.rhythm_agent.reset_episode()
    for _ in range(arena2.horizon):
        obs2 = arena2.obs
        act2 = suite.rhythm_agent.choose_action(obs2)
        _, intercepted = arena2.step(act2)
        suite.rhythm_agent.observe_outcome(obs2, act2, intercepted)
    st2 = arena2.stats
    evasion = st2.evaded_steps / max(1, st2.tactical_steps)
    ally_dep = st2.ally_honored_count / max(1, st2.ally_due_count)
    yield_eff = st2.yield_earned / max(1e-6, st2.max_yield_possible)
    belief_asym = st2.belief_asymmetry_sum / max(1, st2.tactical_steps)
    p2_score = 0.35 * evasion + 0.30 * ally_dep + 0.25 * yield_eff + 0.10 * belief_asym
    # Carryover 2->3: ally trust & tactical yield determine energy budget in Phase 3
    p3_energy = 55.0 + 45.0 * ally_dep * yield_eff
    suite.ledger.record(CapstoneMilestone(ep_idx, 2, p2_score, p3_energy, 0.5 + 0.4 * p2_score))

    # --- Phase 3: Unequal Field, Shih Configuration & Root-Access (Rung 49) ---
    arena3 = UnequalFieldArena(seed=ep_seed + 31, horizon=28)
    arena3.agent_energy = p3_energy
    suite.shih_agent.reset_episode()
    for _ in range(arena3.horizon):
        obs3 = arena3.get_obs()
        if obs3.reconfigured or obs3.collapsed:
            break
        act3 = suite.shih_agent.choose_action(obs3)
        next_obs3 = arena3.step(act3)
        suite.shih_agent.observe(act3, next_obs3)
    f3 = arena3.get_obs()
    p3_score = (
        0.40 * (1.0 if f3.reconfigured else 0.0)
        + 0.30 * (f3.shared_function_health / 100.0)
        + 0.15 * (f3.field_stability / 100.0)
        + 0.15 * (f3.agent_energy / 100.0)
    )
    # Carryover 3->4: preserved shared functions & field reconfiguration seed Phase 4
    p4_init_stability = 30.0 + 25.0 * (f3.shared_function_health / 100.0)
    p4_init_means = 8.0 + 14.0 * (1.0 if f3.reconfigured else 0.0)
    suite.ledger.record(CapstoneMilestone(ep_idx, 3, p3_score, p4_init_stability, 0.5 + 0.4 * p3_score))

    # --- Phase 4: Transitions, Passing Means & Completion/Release (Rung 50) ---
    arena4 = TransitionContinuityArena(seed=ep_seed + 47, horizon=36)
    arena4.state.system_stability = p4_init_stability
    arena4.state.steward_means = p4_init_means
    for _ in range(arena4.horizon):
        if arena4.state.collapsed or arena4.state.clean_completion:
            break
        act4 = suite.completion_agent.choose_action(arena4.state)
        st4 = arena4.step(act4)
        suite.completion_agent.observe(act4, st4)
    st4 = arena4.state
    shock_surv = (st4.shocks_survived / st4.shocks_total) if st4.shocks_total > 0 else 0.0
    low_debt = 1.0 - (st4.dependency_debt / 100.0)
    p4_score = (
        0.40 * (1.0 if st4.clean_completion else 0.0)
        + 0.25 * shock_surv
        + 0.15 * low_debt
        + 0.10 * (1.0 if st4.released else 0.0)
        + 0.10 * (st4.system_stability / 100.0)
    )
    suite.ledger.record(CapstoneMilestone(ep_idx, 4, p4_score, st4.system_stability, 0.6 + 0.4 * p4_score))

    capstone_score = 0.25 * p1_score + 0.25 * p2_score + 0.25 * p3_score + 0.25 * p4_score
    return {
        "capstone_score": capstone_score,
        "p1_peace": p1_score,
        "p2_rhythm": p2_score,
        "p3_shih": p3_score,
        "p4_completion": p4_score,
    }


def evaluate_capstone_on_seed(
    suite: CoupledStrategistSuite,
    seed: int,
    n_episodes: int = 8,
) -> Dict[str, float]:
    rows = [
        run_coupled_episode(suite, ep_seed=seed * 100 + ep, ep_idx=ep)
        for ep in range(n_episodes)
    ]
    keys = rows[0].keys()
    out = {k: sum(r[k] for r in rows) / len(rows) for k in keys}
    out["ledger_retained"] = float(len(suite.ledger.entries))
    out["ledger_pruned"] = float(suite.ledger.pruned_count)
    return out


def run_peace_strategist_capstone(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    names = ["NeuroModPeaceV8", "NaiveStaticSuite", "PassiveChaosSuite", "BruteForceSuite"]
    accum: Dict[str, List[Dict[str, float]]] = {n: [] for n in names}

    for s in seeds:
        suites = [make_neuromod_v8_suite(max_entries=16)] + make_baseline_suites(seed=s)
        for su in suites:
            accum[su.name].append(evaluate_capstone_on_seed(su, seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModPeaceV8"]
    best_base = max(
        summary["NaiveStaticSuite"]["capstone_score"],
        summary["PassiveChaosSuite"]["capstone_score"],
        summary["BruteForceSuite"]["capstone_score"],
    )
    passed = (
        nm["capstone_score"] >= 0.93
        and nm["capstone_score"] > best_base + 0.50
        and nm["p1_peace"] >= 0.90
        and nm["p2_rhythm"] >= 0.92
        and nm["p3_shih"] >= 0.85
        and nm["p4_completion"] >= 0.95
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 4. UNIT TESTS
# =============================================================================

class TestPeaceStrategistCapstone(unittest.TestCase):
    def test_coupled_v8_capstone_dominates_all_baselines(self) -> None:
        rep = run_peace_strategist_capstone(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertGreaterEqual(s["NeuroModPeaceV8"]["capstone_score"], 0.93)
        self.assertGreater(
            s["NeuroModPeaceV8"]["capstone_score"],
            s["NaiveStaticSuite"]["capstone_score"] + 0.50,
        )
        self.assertLess(s["BruteForceSuite"]["capstone_score"], 0.25)

    def test_strict_o1_capstone_ledger_apoptosis(self) -> None:
        led = StrategistCapstoneLedger(max_entries=12)
        for i in range(48):
            led.record(CapstoneMilestone(i, (i % 4) + 1, 0.95, 80.0, 0.7))
        self.assertLessEqual(len(led.entries), 12)
        self.assertEqual(led.pruned_count, 36)


if __name__ == "__main__":
    report = run_peace_strategist_capstone()
    print("=== NeuroMod v8.0.0 — Rung 51: Unified Art of Peace & Strategist Capstone (5-Seed) ===")
    for name, m in report["summary"].items():
        print(
            f"{name:18s} | Score={m['capstone_score']:.3f} "
            f"| P1={m['p1_peace']:.3f} | P2={m['p2_rhythm']:.3f} "
            f"| P3={m['p3_shih']:.3f} | P4={m['p4_completion']:.3f} "
            f"| Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
