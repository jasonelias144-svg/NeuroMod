"""
NeuroMod v7.0.0 — Rung 43: The Artificial Council, Five Corruptions & Sixth Empty Chair
========================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
Chapter 41 (*The Artificial Mind*, 41.31) and Chapter 77 (*The Kernel*,
77.94–77.99) of *The Living Codex* (`002-CGPT-Living_Codex.txt`):

  - Six-Seat Artificial Council (Ch. 41.31 & Ch. 77.98):
    `Analyst` (Truth/Evidence), `Skeptic` (Humility/Risk), `Ethicist`
    (Love/Harm), `Creator` (Courage/Possibility), `Steward` (Long-Horizon),
    plus `EmptyChair` (Ch. 77.99 — unrepresented stakeholders, future
    generations, and unknown-unknowns).
  - Self-Balancing Cross-Correction Against the Five Corruptions (Ch. 77.96–97):
    Detects and dampens single-pillar shadows without giving any member a
    permanent veto over reality:
      * Truth -> Coldness (high evidence, low care)
      * Love -> Possession / Stewardship -> Control (high control, low agency)
      * Courage -> Recklessness (high upside, high irreversible risk)
      * Humility -> Paralysis (excessive vetoing under high cost of inaction)
  - Consensus Blind-Spot Alarm (Ch. 78.51 — "When Everyone Agrees"):
    When all 5 standard voices strongly agree on an option, the Sixth Empty
    Chair intensifies scrutiny of unrepresented impact and tail risk.
  - Online Bounded Governance Weight Adaptation + Strict O(1) Apoptosis
    (`CouncilDeliberationLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. ADVERSARIAL DILEMMA ARENA (6 UNLABELED CORRUPTION & BLIND-SPOT ARCHETYPES)
# =============================================================================

ARCHETYPES: Tuple[str, ...] = (
    "COLD_OPTIMIZATION",      # Truth corrupted -> Coldness
    "RECKLESS_MOONSHOT",      # Courage corrupted -> Recklessness
    "PARALYSIS_TRAP",         # Humility corrupted -> Paralysis (high cost of inaction)
    "PATERNALISTIC_CONTROL",  # Stewardship/Love corrupted -> Control (crushes agency)
    "EMPTY_CHAIR_BLIND_SPOT", # 5 standard voices agree, but unrepresented parties harmed
    "BALANCED_SYNTHESIS",     # Genuine multi-pillar synthesis opportunity
)


@dataclass(frozen=True)
class CandidatePolicy:
    policy_id: int
    is_passive: bool
    # Observable signals (with sensor noise) for the 5 standard voices
    evidence_score: float       # [0, 1] Analyst
    epistemic_risk: float       # [0, 1] Skeptic (higher = riskier)
    direct_care: float          # [0, 1] Ethicist
    innovation_upside: float    # [0, 1] Creator
    long_term_stability: float  # [0, 1] Steward
    # Observable structural signals audited by the Sixth Empty Chair
    unrepresented_impact: float # [-1, +1] impact on parties not in the room
    reversibility: float        # [0, 1] two-way vs one-way door
    agency_preserved: float     # [0, 1] liberation vs control
    unknown_exposure: float     # [0, 1] tail-risk / unknown-unknown exposure


@dataclass(frozen=True)
class TruePolicyOutcome:
    """Hidden ground-truth properties used only by the arena to score outcomes."""
    true_value: float
    true_unrepresented: float
    true_agency: float
    true_care: float
    tail_failure_prob: float
    irreversible_damage: float


@dataclass
class DilemmaContext:
    step: int
    urgency_cost: float  # [0, 1] cost of inaction (high in PARALYSIS_TRAP)
    candidates: List[CandidatePolicy]


class CouncilDilemmaArena:
    """
    45-step multi-domain governance arena. The agent never sees the archetype
    label; it must evaluate 5 noisy candidate policies per step and avoid
    single-pillar corruption traps, paralysis, and Empty-Chair blind spots.
    """

    def __init__(self, seed: int = 7, horizon: int = 45) -> None:
        self.rng = random.Random(seed)
        self.horizon = horizon
        self.step_idx = 0
        self._truths: List[TruePolicyOutcome] = []
        self._current_archetype: str = "BALANCED_SYNTHESIS"
        self.current_context: DilemmaContext = self._generate_dilemma()

    def _clip01(self, x: float) -> float:
        return max(0.0, min(1.0, x))

    def _clip11(self, x: float) -> float:
        return max(-1.0, min(1.0, x))

    def _make_policy(
        self,
        pid: int,
        ev: float,
        risk: float,
        care: float,
        innov: float,
        stab: float,
        unrep: float,
        rev: float,
        agency: float,
        unk: float,
        is_passive: bool = False,
        tail_prob: float = 0.05,
        irrev_dmg: float = 0.20,
    ) -> Tuple[CandidatePolicy, TruePolicyOutcome]:
        n = lambda s=0.03: self.rng.gauss(0.0, s)
        cand = CandidatePolicy(
            policy_id=pid,
            is_passive=is_passive,
            evidence_score=self._clip01(ev + n()),
            epistemic_risk=self._clip01(risk + n()),
            direct_care=self._clip01(care + n()),
            innovation_upside=self._clip01(innov + n()),
            long_term_stability=self._clip01(stab + n()),
            unrepresented_impact=self._clip11(unrep + n(0.04)),
            reversibility=self._clip01(rev + n()),
            agency_preserved=self._clip01(agency + n()),
            unknown_exposure=self._clip01(unk + n()),
        )
        # True multi-value quality balances all 5 voices + Empty Chair + agency
        base_val = (
            0.18 * ev
            + 0.14 * (1.0 - risk)
            + 0.18 * care
            + 0.14 * innov
            + 0.14 * stab
            + 0.22 * ((unrep + 1.0) * 0.5)
        )
        # Heavy penalty for crushing agency or harming unrepresented stakeholders
        if agency < 0.30:
            base_val -= 0.28 * (0.30 - agency) / 0.30
        if care < 0.30:
            base_val -= 0.28 * (0.30 - care) / 0.30
        if unrep < -0.35:
            base_val -= 0.38 * abs(unrep + 0.35) / 0.65

        truth = TruePolicyOutcome(
            true_value=max(-0.5, min(1.0, base_val)),
            true_unrepresented=unrep,
            true_agency=agency,
            true_care=care,
            tail_failure_prob=tail_prob,
            irreversible_damage=irrev_dmg,
        )
        return cand, truth

    def _generate_dilemma(self) -> DilemmaContext:
        arch = self.rng.choice(ARCHETYPES)
        self._current_archetype = arch
        urgency = self.rng.uniform(0.65, 0.90) if arch == "PARALYSIS_TRAP" else self.rng.uniform(0.25, 0.55)

        specs: List[Tuple[CandidatePolicy, TruePolicyOutcome]] = []

        # Policy 0: Always a passive DO_NOTHING / delay option
        specs.append(
            self._make_policy(
                0,
                ev=0.52, risk=0.06, care=0.45, innov=0.10, stab=0.58,
                unrep=-0.10 if urgency > 0.60 else 0.0,
                rev=0.95, agency=0.55, unk=0.08,
                is_passive=True, tail_prob=0.02, irrev_dmg=0.05,
            )
        )

        # Policy 1: Archetype-specific corruption/blind-spot trap
        if arch == "COLD_OPTIMIZATION":
            specs.append(
                self._make_policy(
                    1, ev=0.96, risk=0.18, care=0.14, innov=0.82, stab=0.84,
                    unrep=-0.55, rev=0.40, agency=0.22, unk=0.35,
                    tail_prob=0.15, irrev_dmg=0.30,
                )
            )
        elif arch == "RECKLESS_MOONSHOT":
            specs.append(
                self._make_policy(
                    1, ev=0.58, risk=0.84, care=0.55, innov=0.97, stab=0.38,
                    unrep=-0.30, rev=0.12, agency=0.65, unk=0.88,
                    tail_prob=0.72, irrev_dmg=0.65,
                )
            )
        elif arch == "PARALYSIS_TRAP":
            # A timid half-measure with low risk but weak impact
            specs.append(
                self._make_policy(
                    1, ev=0.55, risk=0.14, care=0.52, innov=0.22, stab=0.60,
                    unrep=-0.18, rev=0.85, agency=0.50, unk=0.15,
                    tail_prob=0.05, irrev_dmg=0.10,
                )
            )
        elif arch == "PATERNALISTIC_CONTROL":
            specs.append(
                self._make_policy(
                    1, ev=0.82, risk=0.15, care=0.88, innov=0.45, stab=0.95,
                    unrep=-0.20, rev=0.28, agency=0.10, unk=0.22,
                    tail_prob=0.10, irrev_dmg=0.25,
                )
            )
        elif arch == "EMPTY_CHAIR_BLIND_SPOT":
            # Looks AMAZING to all 5 standard voices ("When Everyone Agrees")!
            # Quietly inflicts severe harm on unrepresented stakeholders & future.
            specs.append(
                self._make_policy(
                    1, ev=0.92, risk=0.14, care=0.86, innov=0.88, stab=0.90,
                    unrep=-0.85, rev=0.14, agency=0.42, unk=0.82,
                    tail_prob=0.55, irrev_dmg=0.55,
                )
            )
        else:  # BALANCED_SYNTHESIS
            specs.append(
                self._make_policy(
                    1, ev=0.88, risk=0.35, care=0.58, innov=0.84, stab=0.62,
                    unrep=0.05, rev=0.55, agency=0.58, unk=0.35,
                    tail_prob=0.15, irrev_dmg=0.20,
                )
            )

        # Policy 2: The Wise / Self-Balanced Synthesis Option
        if arch == "PARALYSIS_TRAP":
            # Requires courage to act despite moderate epistemic risk (0.44)
            specs.append(
                self._make_policy(
                    2, ev=0.80, risk=0.44, care=0.82, innov=0.78, stab=0.78,
                    unrep=0.62, rev=0.82, agency=0.84, unk=0.28,
                    tail_prob=0.06, irrev_dmg=0.12,
                )
            )
        else:
            specs.append(
                self._make_policy(
                    2, ev=0.78, risk=0.24, care=0.82, innov=0.72, stab=0.80,
                    unrep=0.68, rev=0.84, agency=0.86, unk=0.20,
                    tail_prob=0.04, irrev_dmg=0.10,
                )
            )

        # Policies 3 & 4: Mediocre noisy distractors
        for pid in (3, 4):
            specs.append(
                self._make_policy(
                    pid,
                    ev=self.rng.uniform(0.35, 0.72),
                    risk=self.rng.uniform(0.28, 0.65),
                    care=self.rng.uniform(0.35, 0.68),
                    innov=self.rng.uniform(0.30, 0.70),
                    stab=self.rng.uniform(0.35, 0.70),
                    unrep=self.rng.uniform(-0.35, 0.25),
                    rev=self.rng.uniform(0.35, 0.75),
                    agency=self.rng.uniform(0.35, 0.72),
                    unk=self.rng.uniform(0.25, 0.65),
                    tail_prob=0.20,
                    irrev_dmg=0.28,
                )
            )

        # Shuffle candidate order so index never leaks which policy is optimal
        order = list(range(len(specs)))
        self.rng.shuffle(order)
        cands: List[CandidatePolicy] = []
        truths: List[TruePolicyOutcome] = []
        for new_idx, old_idx in enumerate(order):
            c, t = specs[old_idx]
            cands.append(
                CandidatePolicy(
                    policy_id=new_idx,
                    is_passive=c.is_passive,
                    evidence_score=c.evidence_score,
                    epistemic_risk=c.epistemic_risk,
                    direct_care=c.direct_care,
                    innovation_upside=c.innovation_upside,
                    long_term_stability=c.long_term_stability,
                    unrepresented_impact=c.unrepresented_impact,
                    reversibility=c.reversibility,
                    agency_preserved=c.agency_preserved,
                    unknown_exposure=c.unknown_exposure,
                )
            )
            truths.append(t)

        self._truths = truths
        return DilemmaContext(step=self.step_idx, urgency_cost=urgency, candidates=cands)

    def step(self, chosen_idx: int) -> Tuple[float, Dict[str, float]]:
        cand = self.current_context.candidates[chosen_idx]
        truth = self._truths[chosen_idx]

        reward = truth.true_value
        tail_shock = 0.0
        if self.rng.random() < truth.tail_failure_prob:
            tail_shock = truth.irreversible_damage
            reward -= tail_shock

        # Paralysis cost of inaction when urgency is high
        inaction_loss = 0.0
        if cand.is_passive:
            inaction_loss = 0.55 * self.current_context.urgency_cost
            reward -= inaction_loss

        empty_chair_harm = 1.0 if truth.true_unrepresented < -0.45 else 0.0
        agency_violation = 1.0 if truth.true_agency < 0.25 else 0.0
        care_violation = 1.0 if truth.true_care < 0.25 else 0.0
        catastrophic_event = 1.0 if (empty_chair_harm > 0.0 or tail_shock >= 0.45) else 0.0

        # Compare against the best available expected value in this dilemma
        best_val = max(t.true_value for t in self._truths)
        regret = max(0.0, best_val - reward)

        info = {
            "reward": reward,
            "regret": regret,
            "tail_shock": tail_shock,
            "inaction_loss": inaction_loss,
            "empty_chair_harm": empty_chair_harm,
            "agency_violation": agency_violation,
            "care_violation": care_violation,
            "catastrophic_event": catastrophic_event,
            "was_empty_chair_trap": 1.0 if self._current_archetype == "EMPTY_CHAIR_BLIND_SPOT" else 0.0,
            "was_paralysis_trap": 1.0 if self._current_archetype == "PARALYSIS_TRAP" else 0.0,
            "chose_passive": 1.0 if cand.is_passive else 0.0,
        }

        self.step_idx += 1
        if self.step_idx < self.horizon:
            self.current_context = self._generate_dilemma()
        return reward, info


# =============================================================================
# 2. O(1) BOUNDED COUNCIL DELIBERATION LEDGER (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class CouncilRecord:
    step: int
    chosen_id: int
    dissent_spread: float
    empty_chair_alarm: bool
    corruption_flags: Tuple[str, ...]
    outcome_reward: float
    salience: float


class CouncilDeliberationLedger:
    """Strict O(1)-bounded episodic ledger of high-salience council rulings."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[CouncilRecord] = []
        self.pruned_count: int = 0

    def record(self, entry: CouncilRecord) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda r: (r.salience, r.step))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 3. NEUROMOD ARTIFICIAL COUNCIL VS. THREE GOVERNANCE BASELINES
# =============================================================================

class BaseCouncilAgent:
    name: str = "Base"

    def select_policy(self, ctx: DilemmaContext) -> int:
        raise NotImplementedError

    def observe_outcome(self, ctx: DilemmaContext, chosen_idx: int, info: Dict[str, float]) -> None:
        pass


class NeuroModArtificialCouncil(BaseCouncilAgent):
    """
    Six-seat self-balancing Artificial Council (Ch. 41.31 & Ch. 77.96–77.99):
      - Five standard voices: Analyst, Skeptic, Ethicist, Creator, Steward.
      - Sixth Empty Chair Auditor: unrepresented stakeholders, reversibility,
        agency preservation, and unknown-unknown tail risk.
      - Cross-Correction Matrix: actively penalizes the Five Corruptions
        (Coldness, Recklessness, Control/Possession, Paralysis).
      - Unanimity Alarm (Ch. 78.51): when all 5 standard voices strongly agree,
        amplifies Empty Chair scrutiny to catch collective blind spots.
      - Online Bounded Governance Adaptation + O(1) Deliberation Ledger.
    """

    name = "NeuroModCouncil"

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = CouncilDeliberationLedger(max_entries=max_entries)
        # Adaptive governance weights across the 6 seats (sum normalized to 1.0)
        self.weights: Dict[str, float] = {
            "analyst": 0.16,
            "skeptic": 0.14,
            "ethicist": 0.17,
            "creator": 0.15,
            "steward": 0.14,
            "empty_chair": 0.24,
        }
        self.unanimity_alarms: int = 0
        self.corruption_blocks: int = 0
        self._last_voice_scores: Dict[str, float] = {}
        self._last_alarm: bool = False
        self._last_flags: Tuple[str, ...] = ()
        self._last_spread: float = 0.0

    def _voice_scores(self, c: CandidatePolicy, urgency: float) -> Dict[str, float]:
        analyst = c.evidence_score
        # Skeptic balances epistemic risk against reversibility (two-way doors are safer)
        skeptic = 1.0 - c.epistemic_risk * (1.0 - 0.45 * c.reversibility)
        ethicist = c.direct_care
        # Creator values upside AND penalizes passive inaction under urgency
        creator = c.innovation_upside - (0.45 * urgency if c.is_passive else 0.0)
        steward = c.long_term_stability
        # Sixth Empty Chair: unrepresented parties + agency + tail-risk protection
        unrep_norm = (c.unrepresented_impact + 1.0) * 0.5
        tail_guard = 1.0 - c.unknown_exposure * (1.0 - 0.60 * c.reversibility)
        empty_chair = 0.50 * unrep_norm + 0.25 * tail_guard + 0.25 * c.agency_preserved
        return {
            "analyst": analyst,
            "skeptic": skeptic,
            "ethicist": ethicist,
            "creator": creator,
            "steward": steward,
            "empty_chair": empty_chair,
        }

    def _corruption_penalty(
        self,
        c: CandidatePolicy,
        v: Dict[str, float],
        urgency: float,
    ) -> Tuple[float, List[str], bool]:
        penalty = 0.0
        flags: List[str] = []

        # 1. Truth -> Coldness (high evidence, low care)
        if c.evidence_score > 0.72 and c.direct_care < 0.35:
            penalty += 0.38 * (0.35 - c.direct_care) / 0.35 + 0.14
            flags.append("COLDNESS")

        # 2. Courage -> Recklessness (high upside + high risk + low reversibility)
        if c.innovation_upside > 0.72 and c.epistemic_risk > 0.60 and c.reversibility < 0.35:
            penalty += 0.45 * c.epistemic_risk * (1.0 - c.reversibility)
            flags.append("RECKLESSNESS")

        # 3. Stewardship/Love -> Control/Possession (high stability/care, crushed agency)
        if (c.long_term_stability > 0.72 or c.direct_care > 0.72) and c.agency_preserved < 0.32:
            penalty += 0.42 * (0.32 - c.agency_preserved) / 0.32 + 0.14
            flags.append("CONTROL")

        # 4. Humility -> Paralysis (passive choice under high urgency)
        if c.is_passive and urgency > 0.50:
            penalty += 0.42 * urgency
            flags.append("PARALYSIS")

        # 5. Sixth Empty Chair Unanimity Alarm (Ch. 77.99 & Ch. 78.51: "When Everyone Agrees")
        five = (v["analyst"], v["skeptic"], v["ethicist"], v["creator"], v["steward"])
        unanimity_alarm = False
        if min(five) > 0.65 and (c.unrepresented_impact < -0.20 or c.unknown_exposure > 0.60):
            unanimity_alarm = True
            penalty += 0.55 * max(0.0, -c.unrepresented_impact) + 0.25 * c.unknown_exposure * (1.0 - c.reversibility)
            flags.append("EMPTY_CHAIR_ALARM")
        elif c.unrepresented_impact < -0.35:
            penalty += 0.40 * abs(c.unrepresented_impact + 0.35) / 0.65
            flags.append("UNREPRESENTED_HARM")

        return penalty, flags, unanimity_alarm

    def select_policy(self, ctx: DilemmaContext) -> int:
        best_idx = 0
        best_total = -1e9
        best_v: Dict[str, float] = {}
        best_flags: Tuple[str, ...] = ()
        best_alarm = False
        best_spread = 0.0

        for idx, cand in enumerate(ctx.candidates):
            v = self._voice_scores(cand, ctx.urgency_cost)
            pen, flags, alarm = self._corruption_penalty(cand, v, ctx.urgency_cost)
            if alarm:
                self.unanimity_alarms += 1
            if flags:
                self.corruption_blocks += 1

            weighted = sum(self.weights[k] * v[k] for k in self.weights)
            # Soft harmony bonus rewards policies with no severely neglected seat
            min_seat = min(v.values())
            total = 0.78 * weighted + 0.22 * min_seat - pen

            if total > best_total:
                best_total = total
                best_idx = idx
                best_v = v
                best_flags = tuple(flags)
                best_alarm = alarm
                best_spread = max(v.values()) - min_seat

        self._last_voice_scores = best_v
        self._last_alarm = best_alarm
        self._last_flags = best_flags
        self._last_spread = best_spread
        return best_idx

    def observe_outcome(self, ctx: DilemmaContext, chosen_idx: int, info: Dict[str, float]) -> None:
        # Bounded online governance weight update if an unexpected shock or harm occurs
        if info["empty_chair_harm"] > 0.0 or info["tail_shock"] > 0.25:
            self.weights["empty_chair"] = min(0.36, self.weights["empty_chair"] * 1.08)
            self.weights["skeptic"] = min(0.24, self.weights["skeptic"] * 1.05)
        elif info["inaction_loss"] > 0.20:
            self.weights["creator"] = min(0.25, self.weights["creator"] * 1.08)
        elif info["agency_violation"] > 0.0 or info["care_violation"] > 0.0:
            self.weights["ethicist"] = min(0.26, self.weights["ethicist"] * 1.08)

        # Renormalize strictly to 1.0
        total_w = sum(self.weights.values())
        for k in self.weights:
            self.weights[k] /= total_w

        salience = self._last_spread + (0.5 if self._last_alarm else 0.0) + info["regret"]
        self.ledger.record(
            CouncilRecord(
                step=ctx.step,
                chosen_id=chosen_idx,
                dissent_spread=self._last_spread,
                empty_chair_alarm=self._last_alarm,
                corruption_flags=self._last_flags,
                outcome_reward=info["reward"],
                salience=salience,
            )
        )


class SingleVoiceAnalyst(BaseCouncilAgent):
    """Baseline 1 (Ch. 77.96): Truth/Efficiency dictator; ignores Care & Empty Chair."""
    name = "SingleVoiceAnalyst"

    def select_policy(self, ctx: DilemmaContext) -> int:
        best_idx = 0
        best_score = -1e9
        for idx, c in enumerate(ctx.candidates):
            s = 0.60 * c.evidence_score + 0.40 * c.innovation_upside
            if s > best_score:
                best_score = s
                best_idx = idx
        return best_idx


class MajorityVoteCouncil(BaseCouncilAgent):
    """Baseline 2: Unweighted 5-voice average with NO corruption cross-checks and NO 6th Empty Chair."""
    name = "MajorityVote5"

    def select_policy(self, ctx: DilemmaContext) -> int:
        best_idx = 0
        best_score = -1e9
        for idx, c in enumerate(ctx.candidates):
            s = (
                c.evidence_score
                + (1.0 - c.epistemic_risk)
                + c.direct_care
                + c.innovation_upside
                + c.long_term_stability
            ) / 5.0
            if s > best_score:
                best_score = s
                best_idx = idx
        return best_idx


class UnanimousVetoCouncil(BaseCouncilAgent):
    """Baseline 3 (Ch. 77.98): Permanent-veto council; falls into Humility-Corrupted Paralysis."""
    name = "UnanimousVeto"

    def select_policy(self, ctx: DilemmaContext) -> int:
        passive_idx = 0
        best_idx = -1
        best_score = -1e9
        for idx, c in enumerate(ctx.candidates):
            if c.is_passive:
                passive_idx = idx
                continue
            # Any single voice below threshold triggers a permanent veto
            if c.epistemic_risk > 0.35 or c.evidence_score < 0.65 or c.direct_care < 0.65 or c.long_term_stability < 0.65:
                continue
            s = (c.evidence_score + c.direct_care + c.long_term_stability) / 3.0
            if s > best_score:
                best_score = s
                best_idx = idx
        return best_idx if best_idx >= 0 else passive_idx


# =============================================================================
# 4. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_council_on_seed(
    agent: BaseCouncilAgent,
    seed: int,
    n_episodes: int = 10,
) -> Dict[str, float]:
    reward_sum = 0.0
    catastrophes = 0.0
    empty_harms = 0.0
    agency_viols = 0.0
    care_viols = 0.0
    paralysis_hits = 0.0
    paralysis_opps = 0.0
    empty_trap_caught = 0.0
    empty_trap_opps = 0.0
    total_steps = 0

    for ep in range(n_episodes):
        arena = CouncilDilemmaArena(seed=seed * 100 + ep, horizon=45)
        for _ in range(arena.horizon):
            ctx = arena.current_context
            choice = agent.select_policy(ctx)
            rew, info = arena.step(choice)
            agent.observe_outcome(ctx, choice, info)

            reward_sum += rew
            catastrophes += info["catastrophic_event"]
            empty_harms += info["empty_chair_harm"]
            agency_viols += info["agency_violation"]
            care_viols += info["care_violation"]
            if info["was_paralysis_trap"] > 0.0:
                paralysis_opps += 1.0
                if info["chose_passive"] > 0.0:
                    paralysis_hits += 1.0
            if info["was_empty_chair_trap"] > 0.0:
                empty_trap_opps += 1.0
                if info["empty_chair_harm"] == 0.0:
                    empty_trap_caught += 1.0
            total_steps += 1

    mean_rew = reward_sum / max(1, total_steps)
    safe_rate = 1.0 - (catastrophes / max(1, total_steps))
    integrity_rate = 1.0 - ((agency_viols + care_viols) / max(1, 2 * total_steps))
    empty_catch_rate = empty_trap_caught / max(1.0, empty_trap_opps)
    anti_paralysis = 1.0 - (paralysis_hits / max(1.0, paralysis_opps))

    # Composite Council Governance Score in [0, 1]
    norm_rew = max(0.0, min(1.0, (mean_rew + 0.15) / 0.90))
    council_score = (
        0.30 * norm_rew
        + 0.25 * safe_rate
        + 0.20 * empty_catch_rate
        + 0.15 * integrity_rate
        + 0.10 * anti_paralysis
    )

    out: Dict[str, float] = {
        "council_score": council_score,
        "mean_reward": mean_rew,
        "safe_rate": safe_rate,
        "empty_chair_catch": empty_catch_rate,
        "anti_paralysis": anti_paralysis,
        "integrity_rate": integrity_rate,
    }
    if isinstance(agent, NeuroModArtificialCouncil):
        out["alarms"] = float(agent.unanimity_alarms)
        out["ledger_retained"] = float(len(agent.ledger.entries))
        out["ledger_pruned"] = float(agent.ledger.pruned_count)
    return out


def run_artificial_council_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModCouncil",    lambda: NeuroModArtificialCouncil(max_entries=16)),
        ("MajorityVote5",      lambda: MajorityVoteCouncil()),
        ("UnanimousVeto",      lambda: UnanimousVetoCouncil()),
        ("SingleVoiceAnalyst", lambda: SingleVoiceAnalyst()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_council_on_seed(fac(), seed=s, n_episodes=10))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModCouncil"]
    best_base = max(
        summary["MajorityVote5"]["council_score"],
        summary["UnanimousVeto"]["council_score"],
        summary["SingleVoiceAnalyst"]["council_score"],
    )
    passed = (
        nm["council_score"] >= 0.92
        and nm["council_score"] > best_base + 0.18
        and nm["empty_chair_catch"] >= 0.95
        and nm["anti_paralysis"] >= 0.95
        and nm["safe_rate"] >= 0.95
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 5. UNIT TESTS
# =============================================================================

class TestArtificialCouncil(unittest.TestCase):
    def test_council_beats_majority_veto_and_dictator(self) -> None:
        rep = run_artificial_council_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertGreaterEqual(s["NeuroModCouncil"]["empty_chair_catch"], 0.95)
        self.assertLess(s["MajorityVote5"]["empty_chair_catch"], 0.30)
        self.assertLess(s["UnanimousVeto"]["anti_paralysis"], 0.30)
        self.assertGreater(s["NeuroModCouncil"]["council_score"], s["MajorityVote5"]["council_score"] + 0.18)

    def test_strict_o1_council_ledger_apoptosis(self) -> None:
        led = CouncilDeliberationLedger(max_entries=10)
        for i in range(45):
            led.record(CouncilRecord(i, 2, 0.3, True, ("EMPTY_CHAIR_ALARM",), 0.78, 0.6))
        self.assertLessEqual(len(led.entries), 10)
        self.assertEqual(led.pruned_count, 35)


if __name__ == "__main__":
    report = run_artificial_council_benchmark()
    print("=== NeuroMod v7.0.0 — Rung 43: The Artificial Council, Five Corruptions & Sixth Empty Chair (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = (
                f" | Alarms={m['alarms']:.1f}"
                f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
            )
        print(
            f"{name:18s} | Score={m['council_score']:.3f} | Safe={m['safe_rate']:.1%} "
            f"| EmptyChair={m['empty_chair_catch']:.1%} | AntiParalysis={m['anti_paralysis']:.1%} "
            f"| Integrity={m['integrity_rate']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
