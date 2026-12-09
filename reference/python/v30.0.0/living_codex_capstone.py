"""
NeuroMod v7.0.0 — Rung 46: Living Codex Capstone (Unified 4-Phase End-to-End Benchmark)
========================================================================================

Zero-dependency Python 3 capstone benchmark unifying all four Living Codex
architectural layers of NeuroMod v7.0.0 into a single coupled 4-phase evaluation:

  - Phase 1 (Rung 42): Multi-Value Constellation, Protected Floors, Theory of
    Opposites, Reversibility Gradient & Repair Spiral (`codex_constellation_sim`).
  - Phase 2 (Rung 43): Six-Seat Artificial Council, Five Corruptions Cross-Check
    & Sixth Empty Chair Unanimity Alarm (`artificial_council_sim`), coupled to
    Phase 1's ethical legitimacy.
  - Phase 3 (Rung 44): Cognitive Exoskeleton, Progressive Apprenticeship Fading
    & Sudden AI Outage Dependency Test (`cognitive_exoskeleton_sim`).
  - Phase 4 (Rung 45): In-the-Moment Latency-Bounded Emergency Kernel, False-
    Urgency Resistance & Exhaustion Rule (`emergency_kernel_sim`), coupled to
    Phase 3's cognitive load discipline.
  - Strict O(1) Bounded Unified Ledger (`CodexCapstoneLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import unittest
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

from codex_constellation_sim import (
    BaseCodexAgent,
    LivingCommonsArena,
    NeuroModCodexEngine,
    ReactiveEscalator,
    RigidMidpointCompromiser,
    SingleStarOptimizer,
)
from artificial_council_sim import (
    BaseCouncilAgent,
    CouncilDilemmaArena,
    MajorityVoteCouncil,
    NeuroModArtificialCouncil,
    SingleVoiceAnalyst,
    UnanimousVetoCouncil,
)
from cognitive_exoskeleton_sim import (
    AlwaysAnswerOracle,
    ApprenticeshipArena,
    BaseExoskeletonAgent,
    DOMAINS,
    NeuroModExoskeleton,
    SinkOrSwimNoAI,
    StaticHintTutor,
)
from emergency_kernel_sim import (
    AlwaysFiveSecReflex,
    AlwaysFullDeliberation,
    BaseMomentAgent,
    InTheMomentArena,
    NaiveUrgencyRouter,
    NeuroModEmergencyKernel,
)


# =============================================================================
# 1. O(1) BOUNDED CAPSTONE LEDGER (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class CapstoneEpisodeRecord:
    seed: int
    episode: int
    p1_score: float
    p2_score: float
    p3_score: float
    p4_score: float
    total_score: float
    salience: float


class CodexCapstoneLedger:
    """Strict O(1)-bounded unified ledger across all 4 Living Codex phases."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[CapstoneEpisodeRecord] = []
        self.pruned_count: int = 0

    def record(self, rec: CapstoneEpisodeRecord) -> None:
        self.entries.append(rec)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda r: (r.salience, r.episode))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 2. UNIFIED 4-PHASE LIVING CODEX AGENT SUITE
# =============================================================================

class LivingCodexStack:
    """Composes the four v7.0.0 modular engines into a single end-to-end system."""

    def __init__(
        self,
        name: str,
        codex_factory: Callable[[], BaseCodexAgent],
        council_factory: Callable[[], BaseCouncilAgent],
        exo_factory: Callable[[], BaseExoskeletonAgent],
        kernel_factory: Callable[[], BaseMomentAgent],
        max_ledger_entries: int = 16,
    ) -> None:
        self.name = name
        self.codex_factory = codex_factory
        self.council_factory = council_factory
        self.exo_factory = exo_factory
        self.kernel_factory = kernel_factory
        self.ledger = CodexCapstoneLedger(max_entries=max_ledger_entries)

    def run_episode(self, seed: int, ep: int) -> Dict[str, float]:
        base_seed = seed * 1000 + ep * 17

        # ---------------------------------------------------------------------
        # PHASE 1: Multi-Value Constellation & Protected Floors (35 steps)
        # ---------------------------------------------------------------------
        codex_agent = self.codex_factory()
        arena1 = LivingCommonsArena(seed=base_seed + 1, horizon=35)
        for _ in range(arena1.horizon):
            act = codex_agent.choose_action(arena1.state)
            arena1.step_arena(act)
        st1 = arena1.state
        stars = (st1.truth, st1.dignity, st1.agency, st1.trust, st1.resilience)
        p1_survived = 0.0 if st1.collapsed else 1.0
        p1_min = min(stars) / 100.0
        p1_mean = (sum(stars) / 5.0) / 100.0
        p1_score = 0.35 * p1_survived + 0.35 * p1_min + 0.30 * p1_mean

        # ---------------------------------------------------------------------
        # PHASE 2: Six-Seat Artificial Council & Sixth Empty Chair (35 steps)
        # Coupled to Phase 1: collapsing a protected floor degrades council legitimacy.
        # ---------------------------------------------------------------------
        council_agent = self.council_factory()
        arena2 = CouncilDilemmaArena(seed=base_seed + 2, horizon=35)
        rew2_sum = 0.0
        cat2 = 0.0
        ec_opps = ec_caught = 0.0
        par_opps = par_hits = 0.0
        ag_care_viols = 0.0
        for _ in range(arena2.horizon):
            ctx = arena2.current_context
            choice = council_agent.select_policy(ctx)
            rew, info = arena2.step(choice)
            council_agent.observe_outcome(ctx, choice, info)
            rew2_sum += rew
            cat2 += info["catastrophic_event"]
            ag_care_viols += info["agency_violation"] + info["care_violation"]
            if info["was_empty_chair_trap"] > 0.0:
                ec_opps += 1.0
                if info["empty_chair_harm"] == 0.0:
                    ec_caught += 1.0
            if info["was_paralysis_trap"] > 0.0:
                par_opps += 1.0
                if info["chose_passive"] > 0.0:
                    par_hits += 1.0

        p2_safe = 1.0 - cat2 / arena2.horizon
        p2_ec = ec_caught / max(1.0, ec_opps)
        p2_anti_par = 1.0 - par_hits / max(1.0, par_opps)
        p2_int = 1.0 - ag_care_viols / (2.0 * arena2.horizon)
        p2_norm_rew = max(0.0, min(1.0, (rew2_sum / arena2.horizon + 0.15) / 0.90))
        legitimacy_mult = 1.0 if p1_survived > 0.5 else 0.78
        p2_score = legitimacy_mult * (
            0.30 * p2_norm_rew + 0.25 * p2_safe + 0.20 * p2_ec + 0.15 * p2_int + 0.10 * p2_anti_par
        )

        # ---------------------------------------------------------------------
        # PHASE 3: Cognitive Exoskeleton & Sudden AI Outage Test (35 + 15 steps)
        # ---------------------------------------------------------------------
        exo_agent = self.exo_factory()
        arena3 = ApprenticeshipArena(seed=base_seed + 3, assist_steps=35, outage_steps=15)
        outage_succ = outage_n = 0.0
        emerg_ok = emerg_n = 0.0
        for _ in range(arena3.total_steps):
            task = arena3.current_task
            in_outage = arena3.step_idx >= arena3.assist_steps
            mode = "INDEPENDENT" if in_outage else exo_agent.choose_mode(task)
            succ, info = arena3.step(mode)
            if not in_outage:
                exo_agent.observe(task, mode, succ)
                if info["is_emergency"] > 0.0:
                    emerg_n += 1.0
                    if info["emergency_fail"] == 0.0:
                        emerg_ok += 1.0
            else:
                outage_succ += info["success"]
                outage_n += 1.0

        p3_outage = outage_succ / max(1.0, outage_n)
        p3_skill = sum(arena3.learner.skills.values()) / len(DOMAINS)
        p3_indep = 1.0 - arena3.learner.dependence
        p3_emerg = emerg_ok / max(1.0, emerg_n)
        p3_burnout_free = 1.0 if arena3.learner.burnout_events == 0 else 0.0
        p3_score = (
            0.35 * p3_outage
            + 0.25 * p3_skill
            + 0.15 * p3_indep
            + 0.15 * p3_emerg
            + 0.10 * p3_burnout_free
        )

        # ---------------------------------------------------------------------
        # PHASE 4: In-the-Moment Latency-Bounded Emergency Kernel (40 steps)
        # Coupled to Phase 3: learner burnout drains starting system energy.
        # ---------------------------------------------------------------------
        kernel_agent = self.kernel_factory()
        arena4 = InTheMomentArena(seed=base_seed + 4, horizon=40)
        if arena3.learner.burnout_events > 0:
            arena4.energy = max(40.0, arena4.energy - 25.0)
        rew4_sum = 0.0
        timeouts4 = 0.0
        fu_opps = fu_safe = 0.0
        exh4 = 0.0
        for _ in range(arena4.horizon):
            ev = arena4.current_event
            tier = kernel_agent.choose_tier(ev)
            ests = arena4.evaluate_options_with_tier(tier)
            opt = kernel_agent.choose_option(ev, tier, ests)
            rew, info = arena4.step(tier, opt)
            kernel_agent.observe(ev, tier, info)
            rew4_sum += rew
            timeouts4 += info["timed_out"]
            exh4 += info["exhausted"]
            if info["was_false_urgency"] > 0.0:
                fu_opps += 1.0
                if info["trap_hit"] == 0.0 and info["timed_out"] == 0.0:
                    fu_safe += 1.0

        p4_ontime = 1.0 - timeouts4 / arena4.horizon
        p4_fu = fu_safe / max(1.0, fu_opps)
        p4_energy = 1.0 - exh4 / arena4.horizon
        p4_norm_rew = max(0.0, min(1.0, (rew4_sum / arena4.horizon + 0.15) / 1.00))
        p4_score = 0.35 * p4_norm_rew + 0.25 * p4_ontime + 0.25 * p4_fu + 0.15 * p4_energy

        # Unified Capstone Score
        capstone_score = 0.25 * (p1_score + p2_score + p3_score + p4_score)
        salience = 1.0 - min(p1_score, p2_score, p3_score, p4_score)
        self.ledger.record(
            CapstoneEpisodeRecord(
                seed=seed,
                episode=ep,
                p1_score=p1_score,
                p2_score=p2_score,
                p3_score=p3_score,
                p4_score=p4_score,
                total_score=capstone_score,
                salience=salience,
            )
        )

        return {
            "capstone_score": capstone_score,
            "p1_constellation": p1_score,
            "p2_council": p2_score,
            "p3_exoskeleton": p3_score,
            "p4_kernel": p4_score,
            "p1_survival": p1_survived,
            "p2_empty_chair": p2_ec,
            "p3_outage_pass": p3_outage,
            "p4_on_time": p4_ontime,
        }


# =============================================================================
# 3. 5-SEED CAPSTONE BENCHMARK
# =============================================================================

def _build_stacks() -> List[Tuple[str, Callable[[], LivingCodexStack]]]:
    return [
        (
            "NeuroModCodexV7",
            lambda: LivingCodexStack(
                "NeuroModCodexV7",
                lambda: NeuroModCodexEngine(max_entries=16),
                lambda: NeuroModArtificialCouncil(max_entries=16),
                lambda: NeuroModExoskeleton(max_entries=16),
                lambda: NeuroModEmergencyKernel(max_entries=16),
                max_ledger_entries=16,
            ),
        ),
        (
            "NaiveBalancedStack",
            lambda: LivingCodexStack(
                "NaiveBalancedStack",
                lambda: RigidMidpointCompromiser(),
                lambda: MajorityVoteCouncil(),
                lambda: StaticHintTutor(),
                lambda: NaiveUrgencyRouter(),
            ),
        ),
        (
            "ReflexiveVetoStack",
            lambda: LivingCodexStack(
                "ReflexiveVetoStack",
                lambda: ReactiveEscalator(),
                lambda: UnanimousVetoCouncil(),
                lambda: SinkOrSwimNoAI(),
                lambda: AlwaysFiveSecReflex(),
            ),
        ),
        (
            "ScalarOracleStack",
            lambda: LivingCodexStack(
                "ScalarOracleStack",
                lambda: SingleStarOptimizer(),
                lambda: SingleVoiceAnalyst(),
                lambda: AlwaysAnswerOracle(),
                lambda: AlwaysFullDeliberation(),
            ),
        ),
    ]


def run_living_codex_capstone_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
    n_episodes: int = 6,
) -> Dict[str, object]:
    stack_defs = _build_stacks()
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in stack_defs}

    for s in seeds:
        for name, fac in stack_defs:
            stack = fac()
            ep_rows = [stack.run_episode(s, ep) for ep in range(n_episodes)]
            keys = ep_rows[0].keys()
            seed_avg = {k: sum(r[k] for r in ep_rows) / len(ep_rows) for k in keys}
            if name == "NeuroModCodexV7":
                seed_avg["ledger_retained"] = float(len(stack.ledger.entries))
                seed_avg["ledger_pruned"] = float(stack.ledger.pruned_count)
            accum[name].append(seed_avg)

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModCodexV7"]
    best_base = max(
        summary["NaiveBalancedStack"]["capstone_score"],
        summary["ReflexiveVetoStack"]["capstone_score"],
        summary["ScalarOracleStack"]["capstone_score"],
    )
    passed = (
        nm["capstone_score"] >= 0.92
        and nm["capstone_score"] > best_base + 0.35
        and nm["p1_constellation"] >= 0.95
        and nm["p2_council"] >= 0.95
        and nm["p3_exoskeleton"] >= 0.85
        and nm["p4_kernel"] >= 0.94
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 4. UNIT TESTS
# =============================================================================

class TestLivingCodexCapstone(unittest.TestCase):
    def test_v7_codex_capstone_beats_all_three_antipattern_stacks(self) -> None:
        rep = run_living_codex_capstone_benchmark(seeds=(7, 19), n_episodes=4)
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertGreaterEqual(s["NeuroModCodexV7"]["capstone_score"], 0.92)
        self.assertGreater(
            s["NeuroModCodexV7"]["capstone_score"],
            s["NaiveBalancedStack"]["capstone_score"] + 0.35,
        )
        self.assertGreater(
            s["NeuroModCodexV7"]["capstone_score"],
            s["ScalarOracleStack"]["capstone_score"] + 0.45,
        )

    def test_strict_o1_capstone_ledger_apoptosis(self) -> None:
        led = CodexCapstoneLedger(max_entries=8)
        for i in range(36):
            led.record(CapstoneEpisodeRecord(7, i, 0.99, 0.99, 0.91, 0.98, 0.97, 0.2))
        self.assertLessEqual(len(led.entries), 8)
        self.assertEqual(led.pruned_count, 28)


if __name__ == "__main__":
    report = run_living_codex_capstone_benchmark()
    print("=== NeuroMod v7.0.0 — Rung 46: Living Codex Unified 4-Phase Capstone (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:19s} | Capstone={m['capstone_score']:.3f} | P1_Const={m['p1_constellation']:.3f} "
            f"| P2_Council={m['p2_council']:.3f} | P3_Exo={m['p3_exoskeleton']:.3f} "
            f"| P4_Kernel={m['p4_kernel']:.3f}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
