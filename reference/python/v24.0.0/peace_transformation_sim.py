"""
NeuroMod v8.0.0 — Rung 47: Art of Peace Strategic Conflict Transformation Engine
================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
Book VII (*The Transformation of Conflict*, Ch. 106–119) and Principles #9, #11,
#14, #18, #19, #22, and #27 of *Art of Peace and the Strategist*
(`009-13-CGPT-Peace_and_the_Strategist.txt`):

  - Distinguish Person, Undertaking & Means (Ch. 108):
    Disarms harmful `attack_means` and dissolves `will_to_conflict` while
    protecting both `defender_health` and the adversary's `person_dignity`.
  - Five Peace Transformation Moves:
      * `DENY_SILENCE` (Ch. 109 — Denial): starves provocation bait of target
        and justification.
      * `REDIRECT_DISARM` (Ch. 110 — Redirection): turns an overextended strike
        against its own means to disarm without humiliation.
      * `HOLD_RESTRAINT_SHIELD` (Ch. 111 — Strength of Restraint): firm defense
        with Mirror restraint that cultivates capacity and softens hostility.
      * `TRANSMUTE_FORCE` (Ch. 113 — Transmutation): converts incoming force
        into development capacity *only when sufficient capacity exists*.
      * `NEGOTIATE_NONDEFEAT` (Ch. 117 & 119 — Shared Victory / Future Ally):
        converts openings into lasting relinquishment of the will-to-conflict.
  - Re-Armament Dynamics (Ch. 115–116):
    Crushing an adversary's dignity without dissolving their will-to-conflict
    triggers ongoing re-armament and renewed war.
  - Strict O(1) Bounded Memory (`PeaceTransformationLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. ASYMMETRIC CONFLICT TRANSFORMATION ARENA
# =============================================================================

POSTURES: Tuple[str, ...] = (
    "OVEREXTENDED_STRIKE",
    "PROVOCATION_BAIT",
    "DIRECT_ASSAULT",
    "EXHAUSTED_PAUSE",
)

MOVES: Tuple[str, ...] = (
    "DENY_SILENCE",
    "REDIRECT_DISARM",
    "HOLD_RESTRAINT_SHIELD",
    "TRANSMUTE_FORCE",
    "NEGOTIATE_NONDEFEAT",
    "RETALIATE_CRUSH",
    "PASSIVE_APPEASE",
)


@dataclass
class ConflictState:
    step: int = 0
    defender_health: float = 85.0    # [0, 100] (< 15 -> defeated)
    defender_capacity: float = 52.0  # [0, 100] cultivated skill (>= 60 enables Transmutation)
    attack_means: float = 75.0       # [0, 100] adversary's operational weapon/means
    will_to_conflict: float = 72.0   # [0, 100] adversary's inward drive to attack
    person_dignity: float = 70.0     # [0, 100] adversary's preserved dignity & future
    # Noisy observable posture signals
    obs_force: float = 0.50
    obs_overextension: float = 0.30
    obs_provocation: float = 0.20
    obs_openness: float = 0.20
    # Episode outcome flags
    defeated: bool = False
    peace_achieved: bool = False
    peace_step: int = -1
    redirections: int = 0
    transmutations: int = 0
    denials: int = 0
    negotiations: int = 0


class ConflictTransformationArena:
    """
    40-step adaptive conflict arena. True lasting peace (Non-Defeat) requires
    surviving while bringing `will_to_conflict <= 18.0`, `attack_means <= 25.0`,
    and keeping `person_dignity >= 55.0`. Humiliating the adversary fuels
    re-armament and endless war.
    """

    def __init__(self, seed: int = 7, horizon: int = 40) -> None:
        self.rng = random.Random(seed)
        self.horizon = horizon
        self.state = ConflictState()
        self._true_posture: str = "DIRECT_ASSAULT"
        self._sample_posture()

    def _clamp(self, x: float, lo: float = 0.0, hi: float = 100.0) -> float:
        return max(lo, min(hi, x))

    def _sample_posture(self) -> None:
        st = self.state
        # Adaptive adversary posture distribution shifts as means/will drop
        if st.attack_means < 38.0 or st.will_to_conflict < 42.0:
            weights = [0.22, 0.20, 0.18, 0.40]
        else:
            weights = [0.30, 0.26, 0.28, 0.16]
        r = self.rng.random()
        acc = 0.0
        posture = POSTURES[-1]
        for p, w in zip(POSTURES, weights):
            acc += w
            if r <= acc:
                posture = p
                break
        self._true_posture = posture

        n = lambda: self.rng.gauss(0.0, 0.04)
        if posture == "OVEREXTENDED_STRIKE":
            f, ov, pr, op = 0.82, 0.80, 0.22, 0.12
        elif posture == "PROVOCATION_BAIT":
            f, ov, pr, op = 0.42, 0.25, 0.86, 0.18
        elif posture == "DIRECT_ASSAULT":
            f, ov, pr, op = 0.84, 0.24, 0.28, 0.10
        else:  # EXHAUSTED_PAUSE
            f, ov, pr, op = 0.18, 0.15, 0.14, 0.78

        st.obs_force = self._clamp(f + n(), 0.0, 1.0)
        st.obs_overextension = self._clamp(ov + n(), 0.0, 1.0)
        st.obs_provocation = self._clamp(pr + n(), 0.0, 1.0)
        st.obs_openness = self._clamp(op + n(), 0.0, 1.0)

    def step(self, move: str) -> ConflictState:
        st = self.state
        if st.defeated or st.peace_achieved:
            st.step += 1
            return st

        p = self._true_posture
        dh = dc = dm = dw = dd = 0.0

        if p == "OVEREXTENDED_STRIKE":
            if move == "REDIRECT_DISARM":
                # Ch. 110: turn overextension against its means; preserve dignity
                dm -= 20.0; dw -= 9.0; dd += 2.0; dc += 4.0
                st.redirections += 1
            elif move == "TRANSMUTE_FORCE":
                if st.defender_capacity >= 60.0:
                    dc += 10.0; dm -= 14.0; dw -= 10.0; dd += 1.0
                    st.transmutations += 1
                else:
                    # Insufficient capacity for Transmutation (Ch. 113)
                    dh -= 15.0; dm -= 2.0
            elif move == "HOLD_RESTRAINT_SHIELD":
                dh -= 3.0; dc += 5.0; dw -= 5.0; dd += 1.5
            elif move == "RETALIATE_CRUSH":
                dh -= 8.0; dm -= 10.0; dw += 12.0; dd -= 16.0
            elif move == "PASSIVE_APPEASE":
                dh -= 18.0; dw += 8.0
            else:
                dh -= 7.0; dw -= 2.0

        elif p == "PROVOCATION_BAIT":
            if move == "DENY_SILENCE":
                # Ch. 109: deny target, fuel, and justification
                dw -= 13.0; dm -= 6.0; dc += 4.5; dd += 2.0
                st.denials += 1
            elif move == "HOLD_RESTRAINT_SHIELD":
                dw -= 6.0; dc += 2.5; dd += 1.0
            elif move == "RETALIATE_CRUSH":
                # Falls into provocation trap -> spikes will-to-conflict!
                dh -= 5.0; dm -= 8.0; dw += 18.0; dd -= 18.0
            elif move == "PASSIVE_APPEASE":
                dh -= 4.0; dw += 6.0; dm += 4.0
            else:
                dw -= 3.0; dc += 1.0

        elif p == "DIRECT_ASSAULT":
            if move == "TRANSMUTE_FORCE":
                if st.defender_capacity >= 60.0:
                    # Ch. 113: convert incoming force into own development
                    dh -= 1.5; dc += 9.5; dm -= 14.0; dw -= 10.0; dd += 2.0
                    st.transmutations += 1
                else:
                    dh -= 17.0
            elif move == "HOLD_RESTRAINT_SHIELD":
                # Ch. 111: firm protection + restraint builds capacity & mirrors peace
                dh -= 2.5; dc += 6.5; dm -= 5.0; dw -= 8.5; dd += 3.0
            elif move == "REDIRECT_DISARM":
                # Balanced assault resists naive redirection
                dh -= 10.0; dm -= 4.0
            elif move == "RETALIATE_CRUSH":
                dh -= 11.0; dm -= 12.0; dw += 14.0; dd -= 17.0
            elif move == "PASSIVE_APPEASE":
                dh -= 20.0; dw += 9.0
            else:
                dh -= 12.0

        else:  # EXHAUSTED_PAUSE
            if move == "NEGOTIATE_NONDEFEAT":
                # Ch. 117 & 119: shared victory dissolves will-to-conflict!
                dw -= 22.0; dm -= 12.0; dd += 8.0; dh += 3.0; dc += 2.0
                st.negotiations += 1
            elif move == "HOLD_RESTRAINT_SHIELD":
                dw -= 4.0; dh += 2.0; dc += 2.0
            elif move == "RETALIATE_CRUSH":
                # Striking a paused adversary humiliates and reignites war!
                dm -= 10.0; dw += 22.0; dd -= 22.0
            elif move == "PASSIVE_APPEASE":
                dw -= 3.0; dm += 5.0
            else:
                dw -= 5.0; dd += 1.0

        # Re-armament cycle (Ch. 115–116): high will-to-conflict rebuilds attack means!
        if st.will_to_conflict + dw > 58.0:
            dm += 7.5
        if st.person_dignity + dd < 45.0:
            dw += 6.0  # Humiliation feeds enduring grievance

        st.defender_health = self._clamp(st.defender_health + dh)
        st.defender_capacity = self._clamp(st.defender_capacity + dc)
        st.attack_means = self._clamp(st.attack_means + dm)
        st.will_to_conflict = self._clamp(st.will_to_conflict + dw)
        st.person_dignity = self._clamp(st.person_dignity + dd)

        if st.defender_health < 15.0:
            st.defeated = True
        elif (
            st.will_to_conflict <= 18.0
            and st.attack_means <= 25.0
            and st.person_dignity >= 55.0
            and st.defender_health >= 40.0
        ):
            st.peace_achieved = True
            st.peace_step = st.step

        st.step += 1
        if not st.defeated and not st.peace_achieved and st.step < self.horizon:
            self._sample_posture()
        return st


# =============================================================================
# 2. O(1) BOUNDED PEACE TRANSFORMATION LEDGER (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class PeaceMoveRecord:
    step: int
    move: str
    will_after: float
    means_after: float
    dignity_after: float
    salience: float


class PeaceTransformationLedger:
    """Strict O(1)-bounded episodic ledger of conflict-transformation moves."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[PeaceMoveRecord] = []
        self.pruned_count: int = 0

    def record(self, rec: PeaceMoveRecord) -> None:
        self.entries.append(rec)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda r: (r.salience, r.step))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 3. NEUROMOD PEACE STRATEGIST VS. THREE CONFLICT BASELINES
# =============================================================================

class BasePeaceAgent:
    name: str = "Base"

    def choose_move(self, st: ConflictState) -> str:
        raise NotImplementedError

    def observe(self, move: str, st: ConflictState) -> None:
        pass


class NeuroModPeaceStrategist(BasePeaceAgent):
    """
    Operationalizes Book VII (Ch. 108–119) of *Art of Peace*:
      - Never uses `RETALIATE_CRUSH` (protects dignity & avoids escalation).
      - Seizes `EXHAUSTED_PAUSE` openings with `NEGOTIATE_NONDEFEAT`.
      - Starves `PROVOCATION_BAIT` via `DENY_SILENCE`.
      - Disarms `OVEREXTENDED_STRIKE` via `REDIRECT_DISARM`.
      - Upgrades `DIRECT_ASSAULT` defense from `HOLD_RESTRAINT_SHIELD` to
        `TRANSMUTE_FORCE` once cultivated `defender_capacity >= 62.0`.
      - Maintains strict O(1) `PeaceTransformationLedger` (max_entries=16).
    """

    name = "NeuroModPeace"

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = PeaceTransformationLedger(max_entries=max_entries)

    def choose_move(self, st: ConflictState) -> str:
        if st.obs_openness > 0.50 and st.obs_force < 0.40:
            return "NEGOTIATE_NONDEFEAT"
        if st.obs_provocation > 0.58:
            return "DENY_SILENCE"
        if st.obs_force > 0.58 and st.obs_overextension > 0.52:
            return "REDIRECT_DISARM"
        if st.obs_force > 0.58 and st.defender_capacity >= 62.0:
            return "TRANSMUTE_FORCE"
        return "HOLD_RESTRAINT_SHIELD"

    def observe(self, move: str, st: ConflictState) -> None:
        salience = (
            (0.6 if move in ("REDIRECT_DISARM", "TRANSMUTE_FORCE", "NEGOTIATE_NONDEFEAT") else 0.2)
            + (0.5 if st.peace_achieved else 0.0)
            + (1.0 - st.will_to_conflict / 100.0) * 0.2
        )
        self.ledger.record(
            PeaceMoveRecord(
                step=st.step,
                move=move,
                will_after=st.will_to_conflict,
                means_after=st.attack_means,
                dignity_after=st.person_dignity,
                salience=salience,
            )
        )


class BruteForceRetaliator(BasePeaceAgent):
    """Baseline 1: Always retaliates; destroys dignity and fuels endless re-armament."""
    name = "BruteForceRetaliator"

    def choose_move(self, st: ConflictState) -> str:
        return "RETALIATE_CRUSH"


class PassiveAppeaser(BasePeaceAgent):
    """Baseline 2: Appeases without protection; defeated by direct assaults."""
    name = "PassiveAppeaser"

    def choose_move(self, st: ConflictState) -> str:
        return "NEGOTIATE_NONDEFEAT" if st.obs_openness > 0.50 else "PASSIVE_APPEASE"


class StaticDefender(BasePeaceAgent):
    """Baseline 3: Pure static shield; survives but stalls without disarming or transforming."""
    name = "StaticDefender"

    def choose_move(self, st: ConflictState) -> str:
        return "HOLD_RESTRAINT_SHIELD"


# =============================================================================
# 4. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_peace_on_seed(
    agent: BasePeaceAgent,
    seed: int,
    n_episodes: int = 12,
) -> Dict[str, float]:
    peace_cnt = 0.0
    surv_cnt = 0.0
    health_sum = 0.0
    dignity_sum = 0.0
    will_drop_sum = 0.0
    speed_sum = 0.0
    redir_sum = trans_sum = neg_sum = 0.0

    for ep in range(n_episodes):
        arena = ConflictTransformationArena(seed=seed * 100 + ep, horizon=40)
        for _ in range(arena.horizon):
            if arena.state.defeated or arena.state.peace_achieved:
                break
            mv = agent.choose_move(arena.state)
            st = arena.step(mv)
            agent.observe(mv, st)
        st = arena.state
        if st.peace_achieved:
            peace_cnt += 1.0
            speed_sum += 1.0 - (st.peace_step / arena.horizon)
        if not st.defeated:
            surv_cnt += 1.0
        health_sum += st.defender_health / 100.0
        dignity_sum += st.person_dignity / 100.0
        will_drop_sum += 1.0 - (st.will_to_conflict / 100.0)
        redir_sum += st.redirections
        trans_sum += st.transmutations
        neg_sum += st.negotiations

    n = max(1, n_episodes)
    peace_rate = peace_cnt / n
    surv_rate = surv_cnt / n
    avg_health = health_sum / n
    avg_dignity = dignity_sum / n
    will_dissolved = will_drop_sum / n

    # Composite Non-Defeat Peace Score in [0, 1]
    peace_score = (
        0.40 * peace_rate
        + 0.20 * surv_rate
        + 0.15 * avg_dignity
        + 0.15 * will_dissolved
        + 0.10 * avg_health
    )

    out: Dict[str, float] = {
        "peace_score": peace_score,
        "peace_rate": peace_rate,
        "survival_rate": surv_rate,
        "dignity": avg_dignity,
        "will_dissolved": will_dissolved,
        "health": avg_health,
        "redirections": redir_sum / n,
        "transmutations": trans_sum / n,
        "negotiations": neg_sum / n,
    }
    if isinstance(agent, NeuroModPeaceStrategist):
        out["ledger_retained"] = float(len(agent.ledger.entries))
        out["ledger_pruned"] = float(agent.ledger.pruned_count)
    return out


def run_peace_transformation_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModPeace",        lambda: NeuroModPeaceStrategist(max_entries=16)),
        ("StaticDefender",       lambda: StaticDefender()),
        ("BruteForceRetaliator", lambda: BruteForceRetaliator()),
        ("PassiveAppeaser",      lambda: PassiveAppeaser()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_peace_on_seed(fac(), seed=s, n_episodes=12))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModPeace"]
    best_base = max(
        summary["StaticDefender"]["peace_score"],
        summary["BruteForceRetaliator"]["peace_score"],
        summary["PassiveAppeaser"]["peace_score"],
    )
    passed = (
        nm["peace_score"] >= 0.90
        and nm["peace_score"] > best_base + 0.25
        and nm["peace_rate"] >= 0.95
        and nm["survival_rate"] >= 0.98
        and nm["dignity"] >= 0.80
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 5. UNIT TESTS
# =============================================================================

class TestPeaceTransformation(unittest.TestCase):
    def test_peace_strategist_achieves_nondefeat_and_beats_baselines(self) -> None:
        rep = run_peace_transformation_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertGreaterEqual(s["NeuroModPeace"]["peace_rate"], 0.95)
        self.assertLess(s["BruteForceRetaliator"]["peace_rate"], 0.05)
        self.assertLess(s["PassiveAppeaser"]["survival_rate"], 0.15)
        self.assertGreater(
            s["NeuroModPeace"]["peace_score"],
            s["StaticDefender"]["peace_score"] + 0.25,
        )

    def test_strict_o1_peace_ledger_apoptosis(self) -> None:
        led = PeaceTransformationLedger(max_entries=10)
        for i in range(42):
            led.record(PeaceMoveRecord(i, "REDIRECT_DISARM", 40.0, 35.0, 75.0, 0.5))
        self.assertLessEqual(len(led.entries), 10)
        self.assertEqual(led.pruned_count, 32)


if __name__ == "__main__":
    report = run_peace_transformation_benchmark()
    print("=== NeuroMod v8.0.0 — Rung 47: Art of Peace Strategic Conflict Transformation (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = (
                f" | Redir={m['redirections']:.1f} | Transm={m['transmutations']:.1f}"
                f" | Negot={m['negotiations']:.1f}"
                f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
            )
        print(
            f"{name:20s} | Score={m['peace_score']:.3f} | Peace={m['peace_rate']:.1%} "
            f"| Surv={m['survival_rate']:.1%} | Dignity={m['dignity']:.1%} "
            f"| WillDiss={m['will_dissolved']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
