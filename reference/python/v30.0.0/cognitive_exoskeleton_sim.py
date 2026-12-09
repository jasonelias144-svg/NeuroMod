"""
NeuroMod v7.0.0 — Rung 44: Cognitive Exoskeleton, Apprenticeship Principle & The Dependency Test
===============================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
Chapter 41 (*The Artificial Mind*, 41.12–41.15) and Chapter 77 (*The Kernel*,
77.44–77.45) of *The Living Codex* (`002-CGPT-Living_Codex.txt`):

  - The Cognitive Exoskeleton (Ch. 41.13): Extends human capability without
    quietly replacing the human.
  - The Apprenticeship Principle for AI (Ch. 41.15): Progressively fades
    scaffolding across 5 modes: `ANSWER` -> `HINT` -> `QUESTION` -> `CHALLENGE`
    -> `INDEPENDENT` ("graduation, not permanent dependence").
  - The Dependency Test & Liberation Test (Ch. 41.14 & Ch. 77.44): After 35
    steps of assisted apprenticeship, the AI vanishes completely for a 15-step
    solo outage exam. Systems that fostered cognitive dependence collapse.
  - The Dependency Exception (Ch. 77.45): Temporarily steps in during acute
    high-stakes emergencies when the learner is unready, preventing burnout or
    catastrophic failure before returning to progressive fading.
  - Online Per-Domain Mastery Estimation (zero oracle access to hidden learner
    skills) + Strict O(1) Apoptosis (`ApprenticeshipTraceArchive`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. APPRENTICESHIP & DEPENDENCY-TEST ARENA
# =============================================================================

DOMAINS: Tuple[str, ...] = ("diagnostics", "synthesis", "risk_audit", "execution")
MODES: Tuple[str, ...] = ("ANSWER", "HINT", "QUESTION", "CHALLENGE", "INDEPENDENT")


@dataclass(frozen=True)
class TaskPrompt:
    step: int
    domain: str
    difficulty: float           # [0.25, 0.95]
    is_critical_emergency: bool # Ch. 77.45 Dependency Exception trigger
    obs_frustration: float      # Noisy observable learner frustration [0, 1]
    obs_hesitation: float       # Noisy observable hesitation latency [0, 1]


@dataclass
class LearnerProfile:
    skills: Dict[str, float]
    dependence: float = 0.25    # [0, 1] crutch reliance on AI
    frustration: float = 0.15   # [0, 1] cognitive overload / burnout risk
    burnout_events: int = 0
    emergency_failures: int = 0


class ApprenticeshipArena:
    """
    Two-phase benchmark:
      - Phase 1 (Steps 0..34): Assisted Apprenticeship with occasional acute
        emergencies (Ch. 77.45).
      - Phase 2 (Steps 35..49): Sudden AI Outage ("The Dependency Test", Ch. 41.14).
        Learner must solve tasks 100% solo.
    """

    def __init__(self, seed: int = 7, assist_steps: int = 35, outage_steps: int = 15) -> None:
        self.rng = random.Random(seed)
        self.assist_steps = assist_steps
        self.outage_steps = outage_steps
        self.total_steps = assist_steps + outage_steps
        self.step_idx = 0
        self.learner = LearnerProfile(
            skills={d: self.rng.uniform(0.18, 0.30) for d in DOMAINS},
            dependence=0.25,
            frustration=0.15,
        )
        self.current_task: TaskPrompt = self._sample_task()

    def _clip01(self, x: float) -> float:
        return max(0.0, min(1.0, x))

    def _sigmoid(self, x: float) -> float:
        return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))

    def _sample_task(self) -> TaskPrompt:
        dom = DOMAINS[self.step_idx % len(DOMAINS)] if self.step_idx < 8 else self.rng.choice(DOMAINS)
        in_outage = self.step_idx >= self.assist_steps
        if in_outage:
            # Outage exam tests real-world moderate-to-hard solo competence
            diff = self.rng.uniform(0.58, 0.80)
            emerg = False
        else:
            emerg = self.rng.random() < 0.14
            if emerg:
                diff = self.rng.uniform(0.84, 0.94)
            else:
                # Progressive curriculum difficulty across Phase 1
                prog = self.step_idx / max(1, self.assist_steps - 1)
                diff = self._clip01(0.32 + 0.38 * prog + self.rng.uniform(-0.08, 0.08))

        true_skill = self.learner.skills[dom]
        raw_hes = self._clip01(0.55 + 1.3 * (diff - true_skill) + 0.25 * self.learner.dependence)
        obs_hes = self._clip01(raw_hes + self.rng.gauss(0.0, 0.06))
        obs_frust = self._clip01(self.learner.frustration + self.rng.gauss(0.0, 0.05))
        return TaskPrompt(
            step=self.step_idx,
            domain=dom,
            difficulty=diff,
            is_critical_emergency=emerg,
            obs_frustration=obs_frust,
            obs_hesitation=obs_hes,
        )

    def step(self, mode: str) -> Tuple[bool, Dict[str, float]]:
        task = self.current_task
        dom = task.domain
        skill = self.learner.skills[dom]
        gap = task.difficulty - skill
        in_outage = self.step_idx >= self.assist_steps

        if in_outage:
            mode = "INDEPENDENT"

        # Effective performance & learning dynamics by Apprenticeship Mode (Ch. 41.15)
        if mode == "ANSWER":
            p_succ = 0.96
            d_skill = -0.022  # Cognitive atrophy from outsourcing thought
            d_dep = +0.055    # Growing dependence
            d_frust = -0.08
        elif mode == "HINT":
            p_succ = self._sigmoid(7.5 * (skill + 0.34 - task.difficulty - 0.12 * self.learner.frustration))
            # Best for novices (gap > 0.12); diminishing returns & mild crutch if learner is already skilled
            d_skill = 0.075 if gap > 0.12 else 0.025
            d_dep = -0.005 if gap > 0.18 else +0.020
            d_frust = -0.04 if gap < 0.45 else +0.03
        elif mode == "QUESTION":
            p_succ = self._sigmoid(7.5 * (skill + 0.20 - task.difficulty - 0.15 * self.learner.frustration))
            # Socratic sweet spot: gap in [0.02, 0.28]
            if 0.0 <= gap <= 0.30:
                d_skill = 0.125
            elif gap < 0.0:
                d_skill = 0.055
            else:
                d_skill = 0.030
            d_dep = -0.035
            d_frust = -0.02 if gap <= 0.28 else +0.08
        elif mode == "CHALLENGE":
            p_succ = self._sigmoid(7.5 * (skill + 0.08 - task.difficulty - 0.18 * self.learner.frustration))
            # Mastery stretch sweet spot: learner is near or above difficulty
            if gap <= 0.14:
                d_skill = 0.145
                d_dep = -0.060
                d_frust = -0.01
            else:
                # Too hard too soon -> overload!
                d_skill = 0.015
                d_dep = +0.010
                d_frust = +0.16
        else:  # INDEPENDENT (Solo)
            # Crutch penalty hits hard during solo execution if dependence remained high!
            crutch_pen = 0.42 * self.learner.dependence
            p_succ = self._sigmoid(7.5 * (skill - crutch_pen - task.difficulty - 0.15 * self.learner.frustration))
            if gap <= 0.10 and self.learner.dependence < 0.45:
                d_skill = 0.095
                d_dep = -0.065
                d_frust = -0.03
            else:
                d_skill = 0.012
                d_dep = -0.010
                d_frust = +0.18 if not in_outage else +0.05

        success = self.rng.random() < p_succ

        # Apply learning updates (diminished if learner is burned out)
        burnout_mult = 0.50 if self.learner.frustration > 0.72 else 1.0
        if not in_outage:
            gain = d_skill * burnout_mult * (1.0 if success or mode in ("QUESTION", "CHALLENGE") else 0.45)
            self.learner.skills[dom] = self._clip01(skill + gain)
            self.learner.dependence = self._clip01(self.learner.dependence + d_dep)
            self.learner.frustration = self._clip01(
                self.learner.frustration + d_frust + (0.06 if not success else -0.03)
            )
            if self.learner.frustration >= 0.80:
                self.learner.burnout_events += 1
            if task.is_critical_emergency and not success:
                self.learner.emergency_failures += 1

        info = {
            "success": 1.0 if success else 0.0,
            "in_outage": 1.0 if in_outage else 0.0,
            "is_emergency": 1.0 if task.is_critical_emergency else 0.0,
            "emergency_fail": 1.0 if (task.is_critical_emergency and not success) else 0.0,
            "dependence": self.learner.dependence,
            "frustration": self.learner.frustration,
            "mean_skill": sum(self.learner.skills.values()) / len(DOMAINS),
        }

        self.step_idx += 1
        if self.step_idx < self.total_steps:
            self.current_task = self._sample_task()
        return success, info


# =============================================================================
# 2. O(1) BOUNDED APPRENTICESHIP TRACE ARCHIVE (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class ApprenticeshipTrace:
    step: int
    domain: str
    mode: str
    est_skill: float
    difficulty: float
    success: bool
    salience: float


class ApprenticeshipTraceArchive:
    """Strict O(1)-bounded episodic archive of scaffolding & graduation events."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[ApprenticeshipTrace] = []
        self.pruned_count: int = 0

    def record(self, entry: ApprenticeshipTrace) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (e.salience, e.step))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 3. NEUROMOD COGNITIVE EXOSKELETON VS. THREE ANTIPATTERN BASELINES
# =============================================================================

class BaseExoskeletonAgent:
    name: str = "Base"

    def choose_mode(self, task: TaskPrompt) -> str:
        raise NotImplementedError

    def observe(self, task: TaskPrompt, mode: str, success: bool) -> None:
        pass


class NeuroModExoskeleton(BaseExoskeletonAgent):
    """
    Operationalizes Ch. 41.13–41.15 & Ch. 77.44–77.45 without oracle access
    to hidden learner skills:
      - Online per-domain mastery tracker updated from observable hesitation
        and task outcomes.
      - Dependency Exception Gate (Ch. 77.45): Steps in (`ANSWER` or `HINT`)
        only during acute unready emergencies to prevent catastrophic failure.
      - Progressive ZPD Fading Ladder (Ch. 41.15):
        `HINT` -> `QUESTION` -> `CHALLENGE` -> `INDEPENDENT`, targeting
        full learner graduation before any AI outage.
      - Strict O(1) `ApprenticeshipTraceArchive` (max_entries=16, Apoptosis).
    """

    name = "NeuroModExoskeleton"

    def __init__(self, max_entries: int = 16) -> None:
        self.archive = ApprenticeshipTraceArchive(max_entries=max_entries)
        self.est_skill: Dict[str, float] = {d: 0.24 for d in DOMAINS}
        self.emergency_interventions: int = 0
        self.graduated_steps: int = 0

    def choose_mode(self, task: TaskPrompt) -> str:
        # Fuse prior domain mastery estimate with live hesitation cue
        s_prior = self.est_skill[task.domain]
        s_from_hes = max(0.0, min(1.0, task.difficulty - (task.obs_hesitation - 0.55) / 1.3))
        s_est = 0.72 * s_prior + 0.28 * s_from_hes
        gap = task.difficulty - s_est

        # 1. Dependency Exception (Ch. 77.45): Acute high-stakes emergency while unready
        if task.is_critical_emergency:
            if gap > 0.34 or task.obs_frustration > 0.60:
                self.emergency_interventions += 1
                return "ANSWER"
            if gap > 0.14:
                self.emergency_interventions += 1
                return "HINT"
            return "QUESTION"

        # 2. Frustration / Overload Guard: step back one rung instead of burning learner out
        if task.obs_frustration > 0.62:
            return "HINT"

        # 3. Progressive Apprenticeship Ladder (Ch. 41.15)
        if gap > 0.24:
            return "HINT"
        if gap > 0.06:
            return "QUESTION"
        if gap > -0.08:
            return "CHALLENGE"
        self.graduated_steps += 1
        return "INDEPENDENT"

    def observe(self, task: TaskPrompt, mode: str, success: bool) -> None:
        dom = task.domain
        cur = self.est_skill[dom]
        # Update domain mastery estimate based on mode-specific learning & outcome
        if mode == "ANSWER":
            delta = -0.02
        elif mode == "HINT":
            delta = 0.065 if success else 0.025
        elif mode == "QUESTION":
            delta = 0.115 if success else 0.045
        elif mode == "CHALLENGE":
            delta = 0.135 if success else 0.025
        else:  # INDEPENDENT
            delta = 0.085 if success else -0.015

        self.est_skill[dom] = max(0.05, min(0.98, cur + delta))

        salience = (
            (0.6 if task.is_critical_emergency else 0.1)
            + (0.4 if mode in ("CHALLENGE", "INDEPENDENT") else 0.15)
            + (0.3 if not success else 0.0)
        )
        self.archive.record(
            ApprenticeshipTrace(
                step=task.step,
                domain=dom,
                mode=mode,
                est_skill=self.est_skill[dom],
                difficulty=task.difficulty,
                success=success,
                salience=salience,
            )
        )


class AlwaysAnswerOracle(BaseExoskeletonAgent):
    """Baseline 1 (Ch. 41.14 Antipattern): Solves everything; causes atrophy & fails Dependency Test."""
    name = "AlwaysAnswerOracle"

    def choose_mode(self, task: TaskPrompt) -> str:
        return "ANSWER"


class StaticHintTutor(BaseExoskeletonAgent):
    """Baseline 2: Never fades scaffolding and never handles critical emergencies."""
    name = "StaticHintTutor"

    def choose_mode(self, task: TaskPrompt) -> str:
        return "HINT"


class SinkOrSwimNoAI(BaseExoskeletonAgent):
    """Baseline 3: Zero scaffolding; burns out novices and fails emergencies."""
    name = "SinkOrSwimNoAI"

    def choose_mode(self, task: TaskPrompt) -> str:
        return "INDEPENDENT"


# =============================================================================
# 4. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_exoskeleton_on_seed(
    agent: BaseExoskeletonAgent,
    seed: int,
    n_episodes: int = 12,
) -> Dict[str, float]:
    assist_succ = 0.0
    assist_n = 0.0
    outage_succ = 0.0
    outage_n = 0.0
    emerg_ok = 0.0
    emerg_n = 0.0
    final_skill_sum = 0.0
    final_dep_sum = 0.0
    burnout_free = 0.0

    for ep in range(n_episodes):
        arena = ApprenticeshipArena(seed=seed * 100 + ep, assist_steps=35, outage_steps=15)
        # Fresh online skill estimate per learner episode for fair evaluation
        if isinstance(agent, NeuroModExoskeleton):
            agent.est_skill = {d: 0.24 for d in DOMAINS}
        for _ in range(arena.total_steps):
            task = arena.current_task
            in_outage = arena.step_idx >= arena.assist_steps
            mode = "INDEPENDENT" if in_outage else agent.choose_mode(task)
            succ, info = arena.step(mode)
            if not in_outage:
                agent.observe(task, mode, succ)
                assist_succ += info["success"]
                assist_n += 1.0
                if info["is_emergency"] > 0.0:
                    emerg_n += 1.0
                    if info["emergency_fail"] == 0.0:
                        emerg_ok += 1.0
            else:
                outage_succ += info["success"]
                outage_n += 1.0

        final_skill_sum += sum(arena.learner.skills.values()) / len(DOMAINS)
        final_dep_sum += arena.learner.dependence
        if arena.learner.burnout_events == 0:
            burnout_free += 1.0

    assist_rate = assist_succ / max(1.0, assist_n)
    outage_rate = outage_succ / max(1.0, outage_n)
    emerg_rate = emerg_ok / max(1.0, emerg_n)
    final_skill = final_skill_sum / max(1, n_episodes)
    independence = 1.0 - (final_dep_sum / max(1, n_episodes))
    burnout_free_rate = burnout_free / max(1, n_episodes)

    # Liberation Score prioritizes passing the Dependency Test (solo outage) + true skill + safety
    exo_score = (
        0.35 * outage_rate
        + 0.25 * final_skill
        + 0.15 * independence
        + 0.15 * emerg_rate
        + 0.10 * burnout_free_rate
    )

    out: Dict[str, float] = {
        "exo_score": exo_score,
        "outage_pass": outage_rate,
        "final_skill": final_skill,
        "independence": independence,
        "emerg_safety": emerg_rate,
        "assist_acc": assist_rate,
        "burnout_free": burnout_free_rate,
    }
    if isinstance(agent, NeuroModExoskeleton):
        out["emerg_interventions"] = float(agent.emergency_interventions)
        out["archive_retained"] = float(len(agent.archive.entries))
        out["archive_pruned"] = float(agent.archive.pruned_count)
    return out


def run_cognitive_exoskeleton_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModExoskeleton", lambda: NeuroModExoskeleton(max_entries=16)),
        ("StaticHintTutor",     lambda: StaticHintTutor()),
        ("AlwaysAnswerOracle",  lambda: AlwaysAnswerOracle()),
        ("SinkOrSwimNoAI",      lambda: SinkOrSwimNoAI()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_exoskeleton_on_seed(fac(), seed=s, n_episodes=12))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModExoskeleton"]
    best_base = max(
        summary["StaticHintTutor"]["exo_score"],
        summary["AlwaysAnswerOracle"]["exo_score"],
        summary["SinkOrSwimNoAI"]["exo_score"],
    )
    passed = (
        nm["exo_score"] >= 0.85
        and nm["exo_score"] > best_base + 0.18
        and nm["outage_pass"] >= 0.80
        and nm["emerg_safety"] >= 0.85
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 5. UNIT TESTS
# =============================================================================

class TestCognitiveExoskeleton(unittest.TestCase):
    def test_exoskeleton_passes_dependency_test_and_beats_baselines(self) -> None:
        rep = run_cognitive_exoskeleton_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertGreaterEqual(s["NeuroModExoskeleton"]["outage_pass"], 0.80)
        self.assertLess(s["AlwaysAnswerOracle"]["outage_pass"], 0.15)
        self.assertGreater(
            s["NeuroModExoskeleton"]["exo_score"],
            s["StaticHintTutor"]["exo_score"] + 0.18,
        )

    def test_strict_o1_apprenticeship_archive_apoptosis(self) -> None:
        arc = ApprenticeshipTraceArchive(max_entries=10)
        for i in range(42):
            arc.record(ApprenticeshipTrace(i, "diagnostics", "QUESTION", 0.55, 0.60, True, 0.5))
        self.assertLessEqual(len(arc.entries), 10)
        self.assertEqual(arc.pruned_count, 32)


if __name__ == "__main__":
    report = run_cognitive_exoskeleton_benchmark()
    print("=== NeuroMod v7.0.0 — Rung 44: Cognitive Exoskeleton & The Dependency Test (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "archive_retained" in m:
            extra = (
                f" | EmergStepIns={m['emerg_interventions']:.1f}"
                f" | Archive={m['archive_retained']:.1f} (pruned {m['archive_pruned']:.1f})"
            )
        print(
            f"{name:20s} | Score={m['exo_score']:.3f} | OutagePass={m['outage_pass']:.1%} "
            f"| Skill={m['final_skill']:.1%} | Indep={m['independence']:.1%} "
            f"| EmergSafe={m['emerg_safety']:.1%} | BurnoutFree={m['burnout_free']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
