"""
NeuroMod v9.0.0 — Rung 54: The Formless Way Seven-Field Decision Architecture,
Observation/Inference Separator & Stopping Rule
================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
Part VII (Seven-Field Decision Structure), Chapters 44–45 (Observation vs.
Inference), and Chapters 61–62 (The Stopping Rule & Return to the Pause) of
*The Formless Way* (`010-02-DS-Formless_Way.txt`):

  - The Seven-Field Decision Structure:
      1. Situation          -- What is actually happening?
      2. Aim and Limits     -- What are you trying to achieve, and what are the limits?
      3. Working Account    -- What do you actually know? (Camera-Test Observation)
      4. Candidate Branches -- What moves are available?
      5. Execution          -- What did you actually do?
      6. Consequences       -- What happened?
      7. Revision           -- What did you learn?
  - Observation vs. Inference (Ch. 45):
      Camera-test observations form the straight Line; biased narrative cues
      bend away into Inference Traps. Acting without observation falls into
      Inference Traps; observing past the Ch. 61 Stopping Rule falls into
      Analysis Paralysis and misses the deadline.
  - Strict O(1) Bounded Memory (`SevenFieldCasebook`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


# =============================================================================
# 1. SEVEN-FIELD DECISION & OBSERVATION/INFERENCE ARENA
# =============================================================================

BRANCH_NAMES: Tuple[str, ...] = (
    "BRANCH_ADAPT",
    "BRANCH_GROUND",
    "BRANCH_REFRAME",
    "BRANCH_RELEASE",
)

SITUATIONS: Tuple[str, ...] = (
    "SHIFTING_DEMAND",
    "RESOURCE_SQUEEZE",
    "AMBIGUOUS_SIGNAL",
    "OVERCOMMITTED_PLAN",
)


@dataclass
class CaseObs:
    case_idx: int
    obs_step: int
    max_obs_steps: int
    situation: str
    aim_limit: float                      # Remaining opportunity budget [0, 1]
    inference_cues: Tuple[float, ...]     # Biased initial narrative cues (4 branches)
    camera_observations: Tuple[Tuple[float, ...], ...]  # Grounded observations taken so far
    last_consequence: Optional[Tuple[str, int, int, float]]  # (situation, executed, true_branch, reward)


@dataclass
class SevenFieldRecord:
    case_idx: int
    situation: str
    aim_and_limits: str
    working_account: Tuple[float, ...]    # Grounded branch posteriors
    candidate_branches: Tuple[str, ...]
    execution: str
    consequences: float
    revision: str
    salience: float


class SevenFieldCasebook:
    """Strict O(1)-bounded 7-field decision ledger with salience-based apoptosis."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[SevenFieldRecord] = []
        self.pruned_count: int = 0

    def record(self, rec: SevenFieldRecord) -> None:
        self.entries.append(rec)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda r: (r.salience, r.case_idx))
            self.entries.pop(0)
            self.pruned_count += 1


class SevenFieldDecisionArena:
    """
    18-case sequential decision arena where:
      - Each episode has a hidden domain mapping (situation -> preferred branch)
        that can be learned via Field 7 (Revision) from real Consequences.
      - Initial `inference_cues` contain an Inference Trap 75% of the time,
        tempting agents that skip Camera-Test Observation.
      - Taking `"OBSERVE"` yields a grounded camera-test measurement of the 4
        branches at a delay cost of 0.08/step (deadline expires at step 6).
    """

    def __init__(self, seed: int = 7, n_cases: int = 18, max_obs_steps: int = 6) -> None:
        self.rng = random.Random(seed)
        self.n_cases = n_cases
        self.max_obs_steps = max_obs_steps
        self.delay_cost = 0.08

        # Hidden episode-level domain pattern (situation -> primary optimal branch)
        perm = list(range(len(BRANCH_NAMES)))
        self.rng.shuffle(perm)
        self._domain_map: Dict[str, int] = {SITUATIONS[i]: perm[i] for i in range(len(SITUATIONS))}

        self.case_idx: int = 0
        self.obs_step: int = 0
        self.done: bool = False
        self.last_consequence: Optional[Tuple[str, int, int, float]] = None

        # Metrics
        self.correct_count: int = 0
        self.late_correct_count: int = 0
        self.late_total_count: int = 0
        self.trap_avoided_count: int = 0
        self.timeliness_sum: float = 0.0
        self.valid_executions: int = 0

        self._situation: str = ""
        self._true_branch: int = 0
        self._trap_branch: int = 1
        self._inference_cues: Tuple[float, ...] = (0.25, 0.25, 0.25, 0.25)
        self._camera_obs: List[Tuple[float, ...]] = []
        self._init_case()

    def _clamp(self, x: float, lo: float = 0.0, hi: float = 1.0) -> float:
        return max(lo, min(hi, x))

    def _init_case(self) -> None:
        self.obs_step = 0
        self._camera_obs = []
        self._situation = self.rng.choice(SITUATIONS)
        # 80% follow the hidden domain mapping, 20% are novel exceptions requiring fresh observation
        if self.rng.random() < 0.80:
            self._true_branch = self._domain_map[self._situation]
        else:
            others = [b for b in range(len(BRANCH_NAMES)) if b != self._domain_map[self._situation]]
            self._true_branch = self.rng.choice(others)

        # Inference Trap: 75% of the time the initial narrative points strongly to a wrong branch
        wrong_branches = [b for b in range(len(BRANCH_NAMES)) if b != self._true_branch]
        self._trap_branch = self.rng.choice(wrong_branches)
        trap_active = self.rng.random() < 0.75
        inf_vals: List[float] = []
        for b in range(len(BRANCH_NAMES)):
            if trap_active and b == self._trap_branch:
                base = 0.86
            elif (not trap_active) and b == self._true_branch:
                base = 0.78
            else:
                base = 0.24
            inf_vals.append(self._clamp(base + self.rng.gauss(0.0, 0.07)))
        self._inference_cues = tuple(inf_vals)

    def _sample_camera_obs(self) -> Tuple[float, ...]:
        # Unbiased camera-test reading with moderate measurement noise (resolved in 1-2 observations)
        vals: List[float] = []
        for b in range(len(BRANCH_NAMES)):
            base = 0.78 if b == self._true_branch else 0.34
            vals.append(self._clamp(base + self.rng.gauss(0.0, 0.16)))
        return tuple(vals)

    def get_obs(self) -> CaseObs:
        aim_limit = max(0.0, 1.0 - self.obs_step * self.delay_cost)
        return CaseObs(
            case_idx=self.case_idx,
            obs_step=self.obs_step,
            max_obs_steps=self.max_obs_steps,
            situation=self._situation,
            aim_limit=aim_limit,
            inference_cues=self._inference_cues,
            camera_observations=tuple(self._camera_obs),
            last_consequence=self.last_consequence,
        )

    def step(self, action: Tuple[str, int]) -> CaseObs:
        if self.done:
            return self.get_obs()

        kind, branch_idx = action
        if kind == "OBSERVE":
            self.obs_step += 1
            if self.obs_step >= self.max_obs_steps:
                # Analysis Paralysis: deadline expired without executing!
                self.last_consequence = (self._situation, -1, self._true_branch, 0.0)
                if self.case_idx >= self.n_cases // 2:
                    self.late_total_count += 1
                self._advance_case()
            else:
                self._camera_obs.append(self._sample_camera_obs())
            return self.get_obs()

        # EXECUTE branch_idx
        chosen = max(0, min(len(BRANCH_NAMES) - 1, branch_idx))
        correct = (chosen == self._true_branch)
        avoided_trap = (chosen != self._trap_branch)
        timeliness = max(0.0, 1.0 - self.obs_step * self.delay_cost)
        reward = timeliness if correct else 0.0

        self.valid_executions += 1
        if correct:
            self.correct_count += 1
        if avoided_trap:
            self.trap_avoided_count += 1
        self.timeliness_sum += timeliness
        if self.case_idx >= self.n_cases // 2:
            self.late_total_count += 1
            if correct:
                self.late_correct_count += 1

        self.last_consequence = (self._situation, chosen, self._true_branch, reward)
        self._advance_case()
        return self.get_obs()

    def _advance_case(self) -> None:
        self.case_idx += 1
        if self.case_idx >= self.n_cases:
            self.done = True
        else:
            self._init_case()


# =============================================================================
# 2. NEUROMOD SEVEN-FIELD STRATEGIST VS. THREE BASELINES
# =============================================================================

class BaseSevenFieldAgent:
    name: str = "Base"

    def reset_episode(self) -> None:
        pass

    def choose_action(self, obs: CaseObs) -> Tuple[str, int]:
        raise NotImplementedError

    def observe_consequence(self, prev_obs: CaseObs, action: Tuple[str, int], next_obs: CaseObs) -> None:
        pass


class NeuroModSevenFieldStrategist(BaseSevenFieldAgent):
    """
    Operationalizes the 7-Field Decision Architecture, Observation/Inference
    Separator, and Ch. 61 Stopping Rule:
      - Never trusts unverified `inference_cues` (separates Observation from Inference).
      - Combines Field 7 revised domain priors (learned from real Consequences)
        with live Camera-Test Observations in a Bayesian log-likelihood posterior.
      - Invokes the Ch. 61 Stopping Rule as soon as posterior confidence >= 0.80
        (after at least 1 camera-test observation so novel exceptions are caught)
        or at `obs_step == 3` to guarantee high timeliness and zero paralysis.
      - Logs every completed decision into strict O(1) `SevenFieldCasebook`.
    """

    name = "NeuroModSevenField"

    def __init__(self, max_entries: int = 16) -> None:
        self.casebook = SevenFieldCasebook(max_entries=max_entries)
        self._situation_counts: Dict[str, List[float]] = {}
        self.reset_episode()

    def reset_episode(self) -> None:
        self._situation_counts = {s: [1.0] * len(BRANCH_NAMES) for s in SITUATIONS}

    def _compute_posteriors(self, obs: CaseObs) -> Tuple[float, ...]:
        counts = self._situation_counts[obs.situation]
        total = sum(counts)
        log_scores: List[float] = []
        for b in range(len(BRANCH_NAMES)):
            # Mild prior from Field 7 Revision (capped so fresh observations can override exceptions)
            prior = max(0.05, counts[b] / total)
            lp = 0.55 * math.log(prior)
            for reading in obs.camera_observations:
                # Gaussian log-likelihood ratio for true_branch (0.78) vs other (0.34)
                d_true = (reading[b] - 0.78) / 0.16
                d_other = (reading[b] - 0.34) / 0.16
                lp += -0.5 * (d_true * d_true - d_other * d_other)
            log_scores.append(lp)

        m = max(log_scores)
        exps = [math.exp(v - m) for v in log_scores]
        s = sum(exps)
        return tuple(v / s for v in exps)

    def choose_action(self, obs: CaseObs) -> Tuple[str, int]:
        # Always take at least 1 Camera-Test Observation to separate Observation from Inference
        if len(obs.camera_observations) == 0:
            return ("OBSERVE", -1)

        post = self._compute_posteriors(obs)
        best_b = max(range(len(BRANCH_NAMES)), key=lambda i: post[i])
        best_p = post[best_b]

        # Ch. 61 Stopping Rule: stop observing once posterior is clear or marginal delay outweighs gain
        if best_p >= 0.80 or obs.obs_step >= 3:
            return ("EXECUTE", best_b)
        return ("OBSERVE", -1)

    def observe_consequence(self, prev_obs: CaseObs, action: Tuple[str, int], next_obs: CaseObs) -> None:
        if action[0] != "EXECUTE" or next_obs.last_consequence is None:
            return
        sit, executed, true_b, reward = next_obs.last_consequence
        # Field 7: Revision — update domain prior from real Consequences
        self._situation_counts[sit][true_b] += 1.5
        revised_msg = (
            f"CONFIRMED {BRANCH_NAMES[true_b]}" if executed == true_b
            else f"REVISED {BRANCH_NAMES[executed]} -> {BRANCH_NAMES[true_b]}"
        )
        post = self._compute_posteriors(prev_obs)
        salience = 0.92 if executed != true_b else 0.55
        self.casebook.record(
            SevenFieldRecord(
                case_idx=prev_obs.case_idx,
                situation=sit,
                aim_and_limits=f"budget={prev_obs.aim_limit:.2f}",
                working_account=post,
                candidate_branches=BRANCH_NAMES,
                execution=BRANCH_NAMES[executed],
                consequences=reward,
                revision=revised_msg,
                salience=salience,
            )
        )


class InferenceJumperAgent(BaseSevenFieldAgent):
    """Baseline 1: Acts immediately on biased Inference without Camera-Test Observation."""
    name = "InferenceJumper"

    def choose_action(self, obs: CaseObs) -> Tuple[str, int]:
        best_b = max(range(len(BRANCH_NAMES)), key=lambda i: obs.inference_cues[i])
        return ("EXECUTE", best_b)


class AnalysisParalysisAgent(BaseSevenFieldAgent):
    """Baseline 2: Ignores the Ch. 61 Stopping Rule — keeps observing until deadline expires."""
    name = "AnalysisParalysis"

    def choose_action(self, obs: CaseObs) -> Tuple[str, int]:
        return ("OBSERVE", -1)


class UnrevisedObserverAgent(BaseSevenFieldAgent):
    """Baseline 3: Takes 1 observation but blends biased inference and never revises from consequences."""
    name = "UnrevisedObserver"

    def choose_action(self, obs: CaseObs) -> Tuple[str, int]:
        if len(obs.camera_observations) == 0:
            return ("OBSERVE", -1)
        cam = obs.camera_observations[0]
        blended = [0.50 * obs.inference_cues[i] + 0.50 * cam[i] for i in range(len(BRANCH_NAMES))]
        best_b = max(range(len(BRANCH_NAMES)), key=lambda i: blended[i])
        return ("EXECUTE", best_b)


# =============================================================================
# 3. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_seven_field_on_seed(
    agent: BaseSevenFieldAgent,
    seed: int,
    n_episodes: int = 12,
) -> Dict[str, float]:
    acc_sum = 0.0
    time_sum = 0.0
    trap_sum = 0.0
    rev_sum = 0.0
    comp_sum = 0.0

    for ep in range(n_episodes):
        agent.reset_episode()
        arena = SevenFieldDecisionArena(seed=seed * 100 + ep, n_cases=18, max_obs_steps=6)
        while not arena.done:
            obs = arena.get_obs()
            act = agent.choose_action(obs)
            nxt = arena.step(act)
            agent.observe_consequence(obs, act, nxt)

        acc_sum += arena.correct_count / arena.n_cases
        time_sum += arena.timeliness_sum / arena.n_cases
        trap_sum += arena.trap_avoided_count / arena.n_cases
        rev_sum += arena.late_correct_count / max(1, arena.late_total_count)
        comp_sum += arena.valid_executions / arena.n_cases

    n = max(1, n_episodes)
    accuracy = acc_sum / n
    timeliness = time_sum / n
    trap_avoid = trap_sum / n
    revision_acc = rev_sum / n
    completeness = comp_sum / n

    seven_field_score = (
        0.35 * accuracy
        + 0.25 * timeliness
        + 0.20 * trap_avoid
        + 0.10 * revision_acc
        + 0.10 * completeness
    )

    out: Dict[str, float] = {
        "seven_field_score": seven_field_score,
        "accuracy": accuracy,
        "timeliness": timeliness,
        "trap_avoid": trap_avoid,
        "revision_acc": revision_acc,
        "completeness": completeness,
    }
    if isinstance(agent, NeuroModSevenFieldStrategist):
        out["casebook_retained"] = float(len(agent.casebook.entries))
        out["casebook_pruned"] = float(agent.casebook.pruned_count)
    return out


def run_seven_field_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModSevenField", lambda: NeuroModSevenFieldStrategist(max_entries=16)),
        ("InferenceJumper",    lambda: InferenceJumperAgent()),
        ("AnalysisParalysis",  lambda: AnalysisParalysisAgent()),
        ("UnrevisedObserver",  lambda: UnrevisedObserverAgent()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_seven_field_on_seed(fac(), seed=s, n_episodes=12))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModSevenField"]
    best_base = max(
        summary["InferenceJumper"]["seven_field_score"],
        summary["AnalysisParalysis"]["seven_field_score"],
        summary["UnrevisedObserver"]["seven_field_score"],
    )
    passed = (
        nm["seven_field_score"] >= 0.90
        and nm["seven_field_score"] > best_base + 0.18
        and nm["accuracy"] >= 0.94
        and nm["trap_avoid"] >= 0.96
        and nm["completeness"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 4. UNIT TESTS
# =============================================================================

class TestSevenFieldRevision(unittest.TestCase):
    def test_observation_separator_stopping_rule_and_revision(self) -> None:
        rep = run_seven_field_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertGreaterEqual(s["NeuroModSevenField"]["accuracy"], 0.94)
        self.assertEqual(s["NeuroModSevenField"]["completeness"], 1.0)
        self.assertLess(s["InferenceJumper"]["accuracy"], 0.35)
        self.assertEqual(s["AnalysisParalysis"]["completeness"], 0.0)
        self.assertLess(s["UnrevisedObserver"]["accuracy"], 0.65)

    def test_strict_o1_casebook_apoptosis(self) -> None:
        cb = SevenFieldCasebook(max_entries=10)
        for i in range(42):
            cb.record(
                SevenFieldRecord(
                    case_idx=i,
                    situation="SHIFTING_DEMAND",
                    aim_and_limits="budget=0.84",
                    working_account=(0.8, 0.1, 0.05, 0.05),
                    candidate_branches=BRANCH_NAMES,
                    execution="BRANCH_ADAPT",
                    consequences=0.84,
                    revision="CONFIRMED BRANCH_ADAPT",
                    salience=0.6,
                )
            )
        self.assertLessEqual(len(cb.entries), 10)
        self.assertEqual(cb.pruned_count, 32)


if __name__ == "__main__":
    report = run_seven_field_benchmark()
    print("=== NeuroMod v9.0.0 — Rung 54: Seven-Field Decision & Stopping Rule (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "casebook_retained" in m:
            extra = f" | Casebook={m['casebook_retained']:.1f} (pruned {m['casebook_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['seven_field_score']:.3f} | Acc={m['accuracy']:.1%} "
            f"| Time={m['timeliness']:.1%} | TrapAv={m['trap_avoid']:.1%} "
            f"| RevAcc={m['revision_acc']:.1%} | Comp={m['completeness']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
