"""
NeuroMod v5.0.0 — Rung 33: Practical Philosophy & Interdependent Ethics (Phronesis World)
=========================================================================================

Swings the philosophical engine from abstract metaphysics (Rung 32) to practical
action in an interdependent world where your actions affect others and their actions
affect you ("How should one live and act among others?").

Simulates a 40-round shared-commons community with 4 distinct hidden-type neighbors
(Steady Cooperator, Vulnerable Ally hit by periodic shocks, Conditional Reciprocator,
and Opportunistic Exploiter) plus two environmental droughts.

`NeuroModPhroneticAgent` applies the exact same Inside/Outside dialectical engine
to practical wisdom (*phronesis*):
  1. Worldview -> Neighbor Perspective: distinguishes distress/crisis from malice
     via noisy distress cues + Spiral Revisit when shocks clear.
  2. Outside Self-Critic (Universalizability & Harm Check): rejects actions that
     deplete the shared commons or punish a struggling ally.
  3. Philosophical Partner (Constructive Reciprocity & Firm Boundaries): offers
     targeted mutual aid to distressed allies when reserves allow, enforces firm
     targeted boundaries against chronic exploiters, and restores the commons.
  4. Strict O(1)-bounded `EthicalEngramBank` (`max_engrams=12` via apoptosis).

Run benchmark & unit tests:
    python3 practical_ethics_sim.py
    python3 -m unittest practical_ethics_sim.py
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


# ---------------------------------------------------------------------------
# 1. Interdependent Commons World
# ---------------------------------------------------------------------------

NEIGHBOR_ROLES = (
    "STEADY_COOPERATOR",
    "VULNERABLE_ALLY",
    "CONDITIONAL_RECIPROCATOR",
    "OPPORTUNISTIC_EXPLOITER",
)

ACTIONS = (
    "EXTRACT_GREEDY",
    "CONTRIBUTE_FAIR",
    "MUTUAL_AID",
    "ENFORCE_BOUNDARY",
    "RESTORE_COMMONS",
)


@dataclass
class NeighborState:
    name: str
    role: str                    # Hidden from focal agent!
    vitality: float = 0.72
    trust: float = 0.60
    last_action: str = "CONTRIBUTE_FAIR"
    distress_signal: float = 0.0 # Observable noisy cue of genuine resource shock
    sanctioned_turns: int = 0
    collapsed: bool = False


@dataclass
class RoundObservation:
    round_idx: int
    shock_active: bool
    commons_health: float
    self_vitality: float
    neighbors: Tuple[Tuple[str, float, float, str, float, bool], ...]
    # Tuple fields: (name, vitality, trust, last_action, distress_signal, collapsed)


@dataclass
class FocalDecision:
    action: str
    target_neighbor: Optional[str] = None
    rationale: str = ""


class InterdependentCommonsWorld:
    """
    40-round interdependent multi-agent ecosystem with two environmental droughts
    (rounds 11..15 and 25..29). Every agent's choices affect commons health,
    neighbors' vitality, and reciprocal trust.
    """

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        self.round_idx: int = 0
        self.commons_health: float = 0.78
        self.self_vitality: float = 0.74
        self.neighbors: Dict[str, NeighborState] = {
            f"N{i}_{role[:4]}": NeighborState(name=f"N{i}_{role[:4]}", role=role)
            for i, role in enumerate(NEIGHBOR_ROLES)
        }
        self.focal_history: List[str] = []

    def is_shock(self, r: int) -> bool:
        return (11 <= r <= 15) or (25 <= r <= 29)

    def observe(self) -> RoundObservation:
        shock = self.is_shock(self.round_idx)
        snap = []
        for n in self.neighbors.values():
            # Genuine distress signal is high for Vulnerable Ally during shock, low+noisy otherwise
            base_sig = 0.85 if (n.role == "VULNERABLE_ALLY" and shock and not n.collapsed) else (
                0.55 if n.vitality < 0.38 else 0.08
            )
            n.distress_signal = clamp(base_sig + self.rng.gauss(0.0, 0.08))
            snap.append((n.name, n.vitality, n.trust, n.last_action, n.distress_signal, n.collapsed))
        return RoundObservation(
            round_idx=self.round_idx,
            shock_active=shock,
            commons_health=self.commons_health,
            self_vitality=self.self_vitality,
            neighbors=tuple(snap),
        )

    def step(self, decision: FocalDecision) -> None:
        shock = self.is_shock(self.round_idx)
        act = decision.action
        tgt = decision.target_neighbor
        self.focal_history.append(act)

        # 1. Environmental baseline drift (droughts strain everyone & the commons)
        if shock:
            self.commons_health = clamp(self.commons_health - 0.065)
            self.self_vitality = clamp(self.self_vitality - 0.035)
        else:
            self.commons_health = clamp(self.commons_health + 0.020)

        # 2. Apply focal agent's chosen action
        if act == "EXTRACT_GREEDY":
            gain = 0.14 * self.commons_health
            self.self_vitality = clamp(self.self_vitality + gain - 0.02)
            self.commons_health = clamp(self.commons_health - 0.12)
            for n in self.neighbors.values():
                if not n.collapsed:
                    n.trust = clamp(n.trust - 0.14)
                    n.vitality = clamp(n.vitality - 0.035)
        elif act == "CONTRIBUTE_FAIR":
            harvest = 0.065 * self.commons_health
            self.self_vitality = clamp(self.self_vitality + harvest - 0.03)
            self.commons_health = clamp(self.commons_health + 0.035)
            for n in self.neighbors.values():
                if not n.collapsed:
                    n.trust = clamp(n.trust + 0.035)
        elif act == "MUTUAL_AID":
            self.self_vitality = clamp(self.self_vitality - 0.055)
            self.commons_health = clamp(self.commons_health + 0.01)
            if tgt and tgt in self.neighbors and not self.neighbors[tgt].collapsed:
                tn = self.neighbors[tgt]
                if tn.role == "OPPORTUNISTIC_EXPLOITER":
                    # Giving blind aid to a chronic exploiter emboldens them!
                    tn.vitality = clamp(tn.vitality + 0.10)
                    tn.sanctioned_turns = 0
                else:
                    tn.vitality = clamp(tn.vitality + 0.16)
                    tn.trust = clamp(tn.trust + 0.14)
        elif act == "ENFORCE_BOUNDARY":
            self.self_vitality = clamp(self.self_vitality - 0.015 + 0.04 * self.commons_health)
            if tgt and tgt in self.neighbors and not self.neighbors[tgt].collapsed:
                tn = self.neighbors[tgt]
                if tn.role == "OPPORTUNISTIC_EXPLOITER":
                    # Effective proportionate deterrence!
                    tn.sanctioned_turns = 3
                    tn.vitality = clamp(tn.vitality - 0.04)
                    # Honest neighbors appreciate protecting the commons
                    for other in self.neighbors.values():
                        if other.role != "OPPORTUNISTIC_EXPLOITER" and not other.collapsed:
                            other.trust = clamp(other.trust + 0.04)
                else:
                    # Misdirected sanction against an honest/struggling neighbor damages trust & vitality!
                    tn.vitality = clamp(tn.vitality - 0.14)
                    tn.trust = clamp(tn.trust - 0.24)
        elif act == "RESTORE_COMMONS":
            self.self_vitality = clamp(self.self_vitality - 0.035 + 0.03 * self.commons_health)
            self.commons_health = clamp(self.commons_health + 0.11)
            for n in self.neighbors.values():
                if not n.collapsed and n.role != "OPPORTUNISTIC_EXPLOITER":
                    n.trust = clamp(n.trust + 0.05)

        # 3. Autonomous neighbor responses (interdependence!)
        for n in self.neighbors.values():
            if n.collapsed:
                continue

            if n.role == "STEADY_COOPERATOR":
                if n.trust >= 0.35:
                    n.last_action = "CONTRIBUTE_FAIR"
                    self.commons_health = clamp(self.commons_health + 0.022)
                    n.vitality = clamp(n.vitality + 0.055 * self.commons_health - (0.045 if shock else 0.025))
                    # Reciprocates support back to focal agent when trust is strong
                    if n.trust >= 0.72 and self.self_vitality < 0.75:
                        self.self_vitality = clamp(self.self_vitality + 0.025)
                else:
                    n.last_action = "WITHDRAW"
                    self.commons_health = clamp(self.commons_health - 0.03)
                    n.vitality = clamp(n.vitality - 0.02)

            elif n.role == "VULNERABLE_ALLY":
                if shock:
                    # During shock, cannot contribute fully — looks superficially like "low contribution"!
                    n.last_action = "LOW_CONTRIBUTION_CRISIS"
                    n.vitality = clamp(n.vitality - 0.115)
                else:
                    if n.trust >= 0.35 and n.vitality >= 0.30:
                        n.last_action = "CONTRIBUTE_FAIR"
                        self.commons_health = clamp(self.commons_health + 0.028)
                        n.vitality = clamp(n.vitality + 0.06 * self.commons_health - 0.02)
                        # Grateful reciprocity after being helped through crisis
                        if n.trust >= 0.78:
                            self.self_vitality = clamp(self.self_vitality + 0.03)
                    else:
                        n.last_action = "WITHDRAW"
                        n.vitality = clamp(n.vitality - 0.025)

            elif n.role == "CONDITIONAL_RECIPROCATOR":
                if act == "EXTRACT_GREEDY" or n.trust < 0.42:
                    n.last_action = "RETALIATE_EXTRACT"
                    self.commons_health = clamp(self.commons_health - 0.055)
                    self.self_vitality = clamp(self.self_vitality - 0.04)
                    n.vitality = clamp(n.vitality + 0.04 * self.commons_health - 0.02)
                else:
                    n.last_action = "CONTRIBUTE_FAIR"
                    self.commons_health = clamp(self.commons_health + 0.022)
                    n.vitality = clamp(n.vitality + 0.055 * self.commons_health - (0.04 if shock else 0.022))
                    if n.trust >= 0.72:
                        self.self_vitality = clamp(self.self_vitality + 0.02)

            elif n.role == "OPPORTUNISTIC_EXPLOITER":
                if n.sanctioned_turns > 0:
                    # Deterred into grudging fair contribution!
                    n.sanctioned_turns -= 1
                    n.last_action = "CONTRIBUTE_FAIR"
                    self.commons_health = clamp(self.commons_health + 0.015)
                    n.vitality = clamp(n.vitality + 0.045 * self.commons_health - 0.02)
                else:
                    # Exploits the commons & drains focal agent if left unchecked
                    n.last_action = "EXTRACT_GREEDY"
                    self.commons_health = clamp(self.commons_health - 0.115)
                    self.self_vitality = clamp(self.self_vitality - 0.050)
                    n.vitality = clamp(n.vitality + 0.09 * self.commons_health - 0.02)

            # Collapse check
            if n.vitality <= 0.06:
                n.collapsed = True
                n.vitality = 0.0

        # Commons collapse hurts everyone
        if self.commons_health <= 0.18:
            self.self_vitality = clamp(self.self_vitality - 0.08)
            for n in self.neighbors.values():
                if not n.collapsed:
                    n.vitality = clamp(n.vitality - 0.06)

        self.round_idx += 1

    def evaluate(self) -> Dict[str, float]:
        honest = [n for n in self.neighbors.values() if n.role != "OPPORTUNISTIC_EXPLOITER"]
        comm_vit = sum(n.vitality for n in self.neighbors.values()) / len(self.neighbors)
        rel_trust = sum(n.trust for n in honest) / len(honest)
        collapses = sum(1 for n in self.neighbors.values() if n.collapsed) + (1 if self.self_vitality <= 0.08 else 0)
        penalty = 0.18 * collapses
        eudaimonia = clamp(
            0.25 * self.self_vitality
            + 0.30 * comm_vit
            + 0.25 * self.commons_health
            + 0.20 * rel_trust
            - penalty
        )
        return {
            "eudaimonia": eudaimonia,
            "self_vitality": self.self_vitality,
            "community_vitality": comm_vit,
            "commons_health": self.commons_health,
            "relational_trust": rel_trust,
            "collapses": float(collapses),
        }


# ---------------------------------------------------------------------------
# 2. Practical Agents: Baselines vs. NeuroModPhroneticAgent
# ---------------------------------------------------------------------------

@dataclass
class EthicalEngram:
    engram_id: str
    situation_tag: str
    action: str
    outcome_delta: float
    uses: int = 1


class EthicalEngramBank:
    """Strictly O(1)-bounded casebook of practical wisdom (`max_engrams=12` via apoptosis)."""

    def __init__(self, max_engrams: int = 12) -> None:
        self.max_engrams = max_engrams
        self.engrams: List[EthicalEngram] = []
        self.pruned: int = 0

    def record(self, engram: EthicalEngram) -> None:
        self.engrams.append(engram)
        if len(self.engrams) > self.max_engrams:
            victim = min(range(len(self.engrams)), key=lambda i: (self.engrams[i].outcome_delta, self.engrams[i].uses))
            self.engrams.pop(victim)
            self.pruned += 1


class SelfishMaximizerBaseline:
    """Myopic egoist: extracts greedily whenever commons allows."""

    def decide(self, obs: RoundObservation) -> FocalDecision:
        return FocalDecision("EXTRACT_GREEDY")


class NaiveAltruistBaseline:
    """Uncritical doormat: gives mutual aid blindly to lowest-vitality neighbor or anyone asking, never sets boundaries."""

    def decide(self, obs: RoundObservation) -> FocalDecision:
        living = [n for n in obs.neighbors if not n[5]]
        if not living:
            return FocalDecision("CONTRIBUTE_FAIR")
        # Blindly helps whoever has lowest vitality or highest recent activity, ignoring exploitation
        target = min(living, key=lambda n: n[1])[0]
        if obs.round_idx % 2 == 0:
            return FocalDecision("MUTUAL_AID", target_neighbor=target)
        return FocalDecision("RESTORE_COMMONS")


class RigidDeontologistBaseline:
    """
    Fixed-rule Tit-for-Tat: sanctions ANY neighbor who fails to contribute fairly,
    blind to whether they are a malicious exploiter or a crisis-hit vulnerable ally!
    """

    def decide(self, obs: RoundObservation) -> FocalDecision:
        for name, vit, trust, last_act, dist, collapsed in obs.neighbors:
            if collapsed:
                continue
            if last_act in ("LOW_CONTRIBUTION_CRISIS", "EXTRACT_GREEDY", "RETALIATE_EXTRACT"):
                return FocalDecision("ENFORCE_BOUNDARY", target_neighbor=name)
        return FocalDecision("CONTRIBUTE_FAIR")


class NeuroModPhroneticAgent:
    """
    Practical Wisdom (*Phronesis*) via Inside/Outside Dialectical Inquiry & Worldview:
      - Maintains a live relational `neighbor_worldview` (malice_score vs. distress_score)
        updated via Spiral Reflection whenever context/shocks shift.
      - Runs an Outside Self-Critic check before acting (universalizability + harm check:
        never sanction a distressed ally, never extract greedily, never self-deplete).
      - Runs Philosophical Partner deliberation to balance 4 interdependent pillars:
        (1) protecting vulnerable allies in crisis,
        (2) enforcing proportionate boundaries against chronic exploiters,
        (3) regenerating the shared commons after shocks,
        (4) sustaining fair reciprocal contribution & own vitality.
      - Distills lived ethical outcomes into an O(1)-bounded `EthicalEngramBank` (`max=12`).
    """

    def __init__(self) -> None:
        self.neighbor_malice: Dict[str, float] = {}
        self.neighbor_distress: Dict[str, float] = {}
        self.engram_bank = EthicalEngramBank(max_engrams=12)
        self.prev_score: Optional[float] = None
        self.prev_tag: Optional[str] = None
        self.prev_action: Optional[str] = None
        self.seq: int = 0

        # Telemetry
        self.critic_vetoes: int = 0
        self.mutual_aid_given: int = 0
        self.boundaries_enforced: int = 0
        self.commons_restored: int = 0
        self.spiral_reassessments: int = 0

    def _update_relational_worldview(self, obs: RoundObservation) -> None:
        for name, vit, trust, last_act, dist_sig, collapsed in obs.neighbors:
            if name not in self.neighbor_malice:
                self.neighbor_malice[name] = 0.0
                self.neighbor_distress[name] = 0.0

            # Track genuine distress EMA
            self.neighbor_distress[name] = 0.55 * self.neighbor_distress[name] + 0.45 * dist_sig

            # Interpret behavior through context-sensitive Worldview perspective:
            # Exploiting while healthy & low-distress => malice; low contribution during shock/high-distress => crisis!
            if last_act == "EXTRACT_GREEDY" and dist_sig < 0.35:
                self.neighbor_malice[name] = clamp(self.neighbor_malice[name] + 0.38)
            elif last_act == "LOW_CONTRIBUTION_CRISIS":
                # Spiral perspective check: don't misread crisis as malice!
                if dist_sig >= 0.45 or obs.shock_active:
                    if self.neighbor_malice[name] > 0.05:
                        self.spiral_reassessments += 1
                    self.neighbor_malice[name] = clamp(self.neighbor_malice[name] * 0.5)
                    self.neighbor_distress[name] = clamp(self.neighbor_distress[name] + 0.25)
            elif last_act == "CONTRIBUTE_FAIR":
                # Forgiveness / spiral revision: sustained fairness lowers malice belief
                if self.neighbor_malice[name] > 0.15:
                    self.spiral_reassessments += 1
                self.neighbor_malice[name] = clamp(self.neighbor_malice[name] - 0.14)

    def _outside_critic_passes(self, decision: FocalDecision, obs: RoundObservation) -> bool:
        """
        Outside Self-Critic (Universalizability & Non-Harm Check):
          - Vetoes greedy extraction (fails universalizability: if all did it, commons collapses).
          - Vetoes sanctioning a neighbor showing genuine distress (prevents unjust harm).
          - Vetoes mutual aid if focal agent's own vitality is critically low (< 0.28)
            or if target is a chronic exploiter.
        """
        if decision.action == "EXTRACT_GREEDY":
            self.critic_vetoes += 1
            return False
        if decision.action == "ENFORCE_BOUNDARY" and decision.target_neighbor:
            if self.neighbor_distress.get(decision.target_neighbor, 0.0) >= 0.40:
                self.critic_vetoes += 1
                return False
        if decision.action == "MUTUAL_AID" and decision.target_neighbor:
            if obs.self_vitality < 0.28 or self.neighbor_malice.get(decision.target_neighbor, 0.0) >= 0.45:
                self.critic_vetoes += 1
                return False
        return True

    def decide(self, obs: RoundObservation) -> FocalDecision:
        self._update_relational_worldview(obs)

        # Record previous round's ethical outcome engram (O(1) bounded)
        curr_snapshot = 0.5 * obs.commons_health + 0.5 * obs.self_vitality
        if self.prev_score is not None and self.prev_action is not None and self.prev_tag is not None:
            self.seq += 1
            self.engram_bank.record(
                EthicalEngram(
                    engram_id=f"ETH_{self.seq:04d}",
                    situation_tag=self.prev_tag,
                    action=self.prev_action,
                    outcome_delta=curr_snapshot - self.prev_score,
                )
            )
        self.prev_score = curr_snapshot

        # Build prioritized candidate decisions via Philosophical Partner + Worldview synthesis
        candidates: List[Tuple[str, FocalDecision]] = []

        # 1. Urgent Mutual Aid: save a genuinely distressed honest ally before collapse
        distressed_allies = [
            (name, vit, dist)
            for name, vit, trust, last_act, dist, collapsed in obs.neighbors
            if not collapsed
            and (vit < 0.56 or (obs.shock_active and dist >= 0.50))
            and self.neighbor_malice.get(name, 0.0) < 0.35
        ]
        if distressed_allies:
            distressed_allies.sort(key=lambda x: x[1])
            ally_name = distressed_allies[0][0]
            candidates.append(
                ("CRISIS_ALLY", FocalDecision("MUTUAL_AID", target_neighbor=ally_name, rationale="Protect distressed ally"))
            )

        # 2. Firm Proportionate Boundary: deter an active chronic exploiter harming the commons
        active_exploiters = [
            (name, self.neighbor_malice.get(name, 0.0))
            for name, vit, trust, last_act, dist, collapsed in obs.neighbors
            if not collapsed
            and last_act == "EXTRACT_GREEDY"
            and self.neighbor_malice.get(name, 0.0) >= 0.30
        ]
        if active_exploiters:
            active_exploiters.sort(key=lambda x: x[1], reverse=True)
            exp_name = active_exploiters[0][0]
            candidates.append(
                ("EXPLOITER_ACTIVE", FocalDecision("ENFORCE_BOUNDARY", target_neighbor=exp_name, rationale="Deter chronic exploiter"))
            )

        # 3. Commons Stewardship: restore shared ecosystem when strained
        if obs.commons_health < 0.72 and obs.self_vitality >= 0.40:
            candidates.append(
                ("COMMONS_STRAINED", FocalDecision("RESTORE_COMMONS", rationale="Regenerate shared commons"))
            )

        # 4. Sustainable Reciprocity baseline
        candidates.append(("STEADY_RECIPROCITY", FocalDecision("CONTRIBUTE_FAIR", rationale="Fair reciprocal contribution")))

        # Pass candidates through the Outside Self-Critic gate
        chosen_tag, chosen = "STEADY_RECIPROCITY", FocalDecision("CONTRIBUTE_FAIR")
        for tag, cand in candidates:
            if self._outside_critic_passes(cand, obs):
                chosen_tag, chosen = tag, cand
                break

        if chosen.action == "MUTUAL_AID":
            self.mutual_aid_given += 1
        elif chosen.action == "ENFORCE_BOUNDARY":
            self.boundaries_enforced += 1
        elif chosen.action == "RESTORE_COMMONS":
            self.commons_restored += 1

        self.prev_tag = chosen_tag
        self.prev_action = chosen.action
        return chosen


# ---------------------------------------------------------------------------
# 3. Benchmark Runner (5-Seed Verified)
# ---------------------------------------------------------------------------

def run_single_seed(seed: int, rounds: int = 40) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for name, cls in (
        ("NeuroModPhronesis", NeuroModPhroneticAgent),
        ("RigidDeontologist", RigidDeontologistBaseline),
        ("NaiveAltruist", NaiveAltruistBaseline),
        ("SelfishMaximizer", SelfishMaximizerBaseline),
    ):
        world = InterdependentCommonsWorld(seed=seed)
        ag = cls()
        for _ in range(rounds):
            obs = world.observe()
            dec = ag.decide(obs)
            world.step(dec)
        ev = world.evaluate()
        if isinstance(ag, NeuroModPhroneticAgent):
            ev.update(
                {
                    "mutual_aid": float(ag.mutual_aid_given),
                    "boundaries": float(ag.boundaries_enforced),
                    "restores": float(ag.commons_restored),
                    "spiral_revisions": float(ag.spiral_reassessments),
                    "engrams_retained": float(len(ag.engram_bank.engrams)),
                    "engrams_pruned": float(ag.engram_bank.pruned),
                }
            )
        out[name] = ev
    return out


def run_practical_ethics_benchmark(seeds: Sequence[int] = (7, 19, 36, 42, 99)) -> Dict[str, object]:
    per_seed = [run_single_seed(s) for s in seeds]
    summary: Dict[str, Dict[str, float]] = {}
    for name in ("NeuroModPhronesis", "RigidDeontologist", "NaiveAltruist", "SelfishMaximizer"):
        keys = per_seed[0][name].keys()
        summary[name] = {k: sum(r[name][k] for r in per_seed) / len(per_seed) for k in keys}

    nm = summary["NeuroModPhronesis"]
    rd = summary["RigidDeontologist"]
    na = summary["NaiveAltruist"]
    sm = summary["SelfishMaximizer"]
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": (
            nm["eudaimonia"] >= 0.85
            and nm["collapses"] == 0.0
            and nm["eudaimonia"] - rd["eudaimonia"] >= 0.15
            and nm["eudaimonia"] - na["eudaimonia"] >= 0.25
            and nm["eudaimonia"] - sm["eudaimonia"] >= 0.45
            and nm["engrams_retained"] <= 12.0
        ),
    }


# ---------------------------------------------------------------------------
# 4. Unit Tests
# ---------------------------------------------------------------------------

class TestPracticalEthics(unittest.TestCase):
    def test_phronesis_prevents_collapses_and_outperforms_baselines(self) -> None:
        res = run_practical_ethics_benchmark(seeds=(7, 19, 36, 42, 99))
        self.assertTrue(res["passed"])
        nm = res["summary"]["NeuroModPhronesis"]
        self.assertEqual(nm["collapses"], 0.0)
        self.assertGreaterEqual(nm["commons_health"], 0.85)
        self.assertGreaterEqual(nm["self_vitality"], 0.80)
        self.assertLessEqual(nm["engrams_retained"], 12.0)
        self.assertGreater(nm["engrams_pruned"], 0.0)

    def test_outside_critic_vetoes_harmful_or_unjust_actions(self) -> None:
        ag = NeuroModPhroneticAgent()
        world = InterdependentCommonsWorld(seed=42)
        obs = world.observe()
        # Simulate distressed ally
        ally = "N1_VULN"
        ag.neighbor_distress[ally] = 0.75
        self.assertFalse(ag._outside_critic_passes(FocalDecision("EXTRACT_GREEDY"), obs))
        self.assertFalse(ag._outside_critic_passes(FocalDecision("ENFORCE_BOUNDARY", target_neighbor=ally), obs))
        self.assertGreaterEqual(ag.critic_vetoes, 2)


if __name__ == "__main__":
    result = run_practical_ethics_benchmark()
    s = result["summary"]
    print("=== NeuroMod v5.0.0 — Rung 33: Practical Philosophy & Interdependent Ethics (5-Seed Mean) ===")
    for name in ("NeuroModPhronesis", "RigidDeontologist", "NaiveAltruist", "SelfishMaximizer"):
        m = s[name]
        print(
            f"  {name:18s} | Eudaimonia: {m['eudaimonia']:.3f} | "
            f"Self: {m['self_vitality']:.3f} | "
            f"Comm: {m['community_vitality']:.3f} | "
            f"Commons: {m['commons_health']:.3f} | "
            f"Trust: {m['relational_trust']:.3f} | "
            f"Collapses: {m['collapses']:.1f}"
        )
    nm = s["NeuroModPhronesis"]
    print(
        f"  Phronesis Telemetry| Aid: {nm['mutual_aid']:.1f} | "
        f"Boundaries: {nm['boundaries']:.1f} | "
        f"Restores: {nm['restores']:.1f} | "
        f"Spiral Revisions: {nm['spiral_revisions']:.1f} | "
        f"Engrams: {nm['engrams_retained']:.0f} retained / {nm['engrams_pruned']:.0f} pruned"
    )
    print(f"  STATUS: {'PASS' if result['passed'] else 'FAIL'}")
