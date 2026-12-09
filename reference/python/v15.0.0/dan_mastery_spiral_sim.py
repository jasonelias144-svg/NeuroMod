"""
NeuroMod v9.0.0 — Rung 55: Shodan-to-Judan (1st–10th Dan) Spiral Mastery &
Virtuous/Vicious Reversal Engine
================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing:
  - The user's Shodan-to-Judan (1st Dan -> 10th Dan) mastery progression model:
      Mastery does not terminate at entry-level competence (Shodan). Each turn
      of the spiral returns to the *same* foundational primitives at a deeper
      level of structural integration so higher Dan ranks remain rooted.
  - Chapters 63–65 & 96–100 of *The Formless Way* (`010-02-DS-Formless_Way.txt`):
      * Circular Repetition vs. Spiral Ascent (Ch. 63)
      * The Two Directions of the Spiral: Virtuous Ascent vs. Vicious Descent
        and deliberate Threshold Reversal (Ch. 64)
      * Return to the Pause at a Higher Level (Ch. 96–100)
  - Strict O(1) Bounded Memory (`MasterySpiralArchive`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence


# =============================================================================
# 1. SHODAN-TO-JUDAN SPIRAL MASTERY ARENA
# =============================================================================

DAN_TITLES: Dict[int, str] = {
    1: "Shodan (1st Dan)",
    2: "Nidan (2nd Dan)",
    3: "Sandan (3rd Dan)",
    4: "Yondan (4th Dan)",
    5: "Godan (5th Dan)",
    6: "Rokudan (6th Dan)",
    7: "Shichidan (7th Dan)",
    8: "Hachidan (8th Dan)",
    9: "Kudan (9th Dan)",
    10: "Judan (10th Dan)",
}


@dataclass
class MasteryObs:
    step: int
    dan_rank: int                # 1 (Shodan) .. 10 (Judan)
    mastery_depth: float         # [0, 100]
    foundation_depth: float      # [1.0, 10.0] depth of core primitives
    spiral_direction: int        # +1 virtuous, -1 vicious
    vicious_momentum: float      # [0, 100]
    coherence: float             # [0, 100]
    collapsed: bool


class DanMasterySpiralArena:
    """
    60-step longitudinal mastery trajectory from Shodan (1st Dan) to Judan (10th Dan).
      - Climbing to rank `k` requires `foundation_depth >= k` (deepening the same
        foundational primitives at every turn of the spiral).
      - Periodic shocks flip `spiral_direction` to `-1` (vicious spiral); pushing
        forward (`ADVANCE_FORM`) during a vicious spiral compounds collapse, whereas
        executing `REVERSE_SPIRAL` at the threshold inverts it back to virtuous ascent.
    """

    def __init__(self, seed: int = 7, horizon: int = 60) -> None:
        self.rng = random.Random(seed)
        self.horizon = horizon
        self.step_idx: int = 0
        self.mastery_depth: float = 10.0      # Starts at Shodan (1st Dan)
        self.foundation_depth: float = 1.0
        self.spiral_direction: int = 1
        self.vicious_momentum: float = 0.0
        self.coherence: float = 88.0
        self.collapsed: bool = False

        self.vicious_events: int = 0
        self.reversals_completed: int = 0
        self._next_shock_step: int = self.rng.randint(8, 12)

    @property
    def dan_rank(self) -> int:
        return max(1, min(10, int(self.mastery_depth // 10.0) + 1 if self.mastery_depth < 100.0 else 10))

    def _clamp(self, x: float, lo: float, hi: float) -> float:
        return max(lo, min(hi, x))

    def get_obs(self) -> MasteryObs:
        return MasteryObs(
            step=self.step_idx,
            dan_rank=self.dan_rank,
            mastery_depth=self.mastery_depth,
            foundation_depth=self.foundation_depth,
            spiral_direction=self.spiral_direction,
            vicious_momentum=self.vicious_momentum,
            coherence=self.coherence,
            collapsed=self.collapsed,
        )

    def step(self, action: str) -> MasteryObs:
        if self.collapsed or self.step_idx >= self.horizon:
            self.step_idx += 1
            return self.get_obs()

        # Trigger scheduled external/ego shocks that invert the spiral downward
        if self.step_idx == self._next_shock_step and self.step_idx < self.horizon - 1:
            self.spiral_direction = -1
            self.vicious_momentum = self._clamp(self.vicious_momentum + 38.0 + 2.0 * self.dan_rank, 0.0, 100.0)
            self.vicious_events += 1
            self._next_shock_step = self.step_idx + self.rng.randint(10, 14)

        rank = self.dan_rank

        if action == "REVERSE_SPIRAL":
            if self.spiral_direction == -1 or self.vicious_momentum > 0.0:
                # Clean Ch. 64 Reversal: invert vicious descent into virtuous ascent
                self.spiral_direction = 1
                self.vicious_momentum = 0.0
                self.coherence = self._clamp(self.coherence + 8.0, 0.0, 100.0)
                self.reversals_completed += 1
            else:
                # Unnecessary reversal when already virtuous wastes a turn
                self.coherence = self._clamp(self.coherence - 1.5, 0.0, 100.0)

        elif action == "DEEPEN_FOUNDATION":
            if self.spiral_direction == 1:
                self.foundation_depth = self._clamp(self.foundation_depth + 0.95, 1.0, 10.5)
                self.coherence = self._clamp(self.coherence + 3.0, 0.0, 100.0)
                self.mastery_depth = self._clamp(self.mastery_depth + 0.5, 0.0, 100.0)
            else:
                # Deepening without reversing first still suffers vicious drag
                self.vicious_momentum = self._clamp(self.vicious_momentum + 8.0, 0.0, 100.0)
                self.coherence = self._clamp(self.coherence - 9.0, 0.0, 100.0)

        elif action == "ADVANCE_FORM":
            if self.spiral_direction == -1:
                # Pushing forward inside a vicious spiral compounds collapse
                self.vicious_momentum = self._clamp(self.vicious_momentum + 18.0, 0.0, 100.0)
                self.coherence = self._clamp(self.coherence - 15.0, 0.0, 100.0)
                self.mastery_depth = self._clamp(self.mastery_depth - 4.0, 0.0, 100.0)
            else:
                if self.foundation_depth >= float(rank):
                    # Rooted spiral ascent: climb smoothly toward the next Dan rank
                    self.mastery_depth = self._clamp(self.mastery_depth + 3.8, 0.0, 100.0)
                    self.coherence = self._clamp(self.coherence + 1.5, 0.0, 100.0)
                else:
                    # Hollow form (Circular Repetition without deepening foundations)
                    self.mastery_depth = self._clamp(self.mastery_depth + 0.25, 0.0, 100.0)
                    self.coherence = self._clamp(self.coherence - 4.5, 0.0, 100.0)

        else:  # COAST_AT_SHODAN (Premature Finality)
            if self.spiral_direction == -1:
                self.coherence = self._clamp(self.coherence - 10.0, 0.0, 100.0)
                self.mastery_depth = self._clamp(self.mastery_depth - 2.0, 0.0, 100.0)
            else:
                # Stagnation: no ascent, slow drift
                self.coherence = self._clamp(self.coherence - 0.5, 0.0, 100.0)

        if self.vicious_momentum >= 75.0:
            self.coherence = self._clamp(self.coherence - 8.0, 0.0, 100.0)

        if self.coherence < 10.0:
            self.collapsed = True

        self.step_idx += 1
        return self.get_obs()


# =============================================================================
# 2. O(1) BOUNDED MASTERY SPIRAL ARCHIVE (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class MasteryTurnRecord:
    step: int
    dan_rank: int
    action: str
    foundation_depth: float
    event_tag: str
    salience: float


class MasterySpiralArchive:
    """Strict O(1)-bounded archive of Dan promotions and spiral reversals."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[MasteryTurnRecord] = []
        self.pruned_count: int = 0

    def record(self, rec: MasteryTurnRecord) -> None:
        self.entries.append(rec)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda r: (r.salience, r.step))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 3. NEUROMOD DAN MASTERY STRATEGIST VS. THREE BASELINES
# =============================================================================

class BaseMasteryAgent:
    name: str = "Base"

    def choose_action(self, obs: MasteryObs) -> str:
        raise NotImplementedError

    def observe(self, prev_obs: MasteryObs, action: str, next_obs: MasteryObs) -> None:
        pass


class NeuroModDanMasteryStrategist(BaseMasteryAgent):
    """
    Climbs the 10-turn Shodan -> Judan spiral:
      1. If `spiral_direction == -1` or `vicious_momentum > 0`: immediately execute
         `REVERSE_SPIRAL` (Ch. 64) to break downward momentum at the threshold.
      2. If `foundation_depth < dan_rank + 0.1` and `dan_rank < 10`: return to
         `DEEPEN_FOUNDATION` so roots deepen before attempting the next Dan rank.
      3. Otherwise execute `ADVANCE_FORM` to integrate mastery upward toward Judan.
      4. Maintains strict O(1) `MasterySpiralArchive` (max_entries=16).
    """

    name = "NeuroModDanSpiral"

    def __init__(self, max_entries: int = 16) -> None:
        self.archive = MasterySpiralArchive(max_entries=max_entries)

    def choose_action(self, obs: MasteryObs) -> str:
        if obs.spiral_direction == -1 or obs.vicious_momentum > 0.0:
            return "REVERSE_SPIRAL"
        if obs.mastery_depth < 100.0 and obs.foundation_depth < float(obs.dan_rank) + 0.05:
            return "DEEPEN_FOUNDATION"
        if obs.mastery_depth < 100.0:
            return "ADVANCE_FORM"
        return "DEEPEN_FOUNDATION"

    def observe(self, prev_obs: MasteryObs, action: str, next_obs: MasteryObs) -> None:
        promoted = next_obs.dan_rank > prev_obs.dan_rank
        reversed_spiral = (action == "REVERSE_SPIRAL" and prev_obs.spiral_direction == -1)
        if promoted or reversed_spiral or action == "DEEPEN_FOUNDATION":
            tag = (
                f"PROMOTED_{DAN_TITLES[next_obs.dan_rank]}" if promoted
                else ("REVERSED_VICIOUS" if reversed_spiral else "DEEPENED_ROOTS")
            )
            salience = 0.95 if (promoted or reversed_spiral) else 0.40
            self.archive.record(
                MasteryTurnRecord(
                    step=next_obs.step,
                    dan_rank=next_obs.dan_rank,
                    action=action,
                    foundation_depth=next_obs.foundation_depth,
                    event_tag=tag,
                    salience=salience,
                )
            )


class CircularRepeaterAgent(BaseMasteryAgent):
    """Baseline 1: Pushes `ADVANCE_FORM` blindly — hits foundation ceiling and collapses on shocks."""
    name = "CircularRepeater"

    def choose_action(self, obs: MasteryObs) -> str:
        return "ADVANCE_FORM"


class PrematureFinalityAgent(BaseMasteryAgent):
    """Baseline 2: Reaches Nidan (2nd Dan) and stops growing — coasts in premature finality."""
    name = "PrematureFinality"

    def choose_action(self, obs: MasteryObs) -> str:
        if obs.spiral_direction == -1:
            return "REVERSE_SPIRAL"
        if obs.dan_rank < 2:
            if obs.foundation_depth < float(obs.dan_rank):
                return "DEEPEN_FOUNDATION"
            return "ADVANCE_FORM"
        return "COAST_AT_SHODAN"


class UnreversedGrinderAgent(BaseMasteryAgent):
    """Baseline 3: Deepens foundations and advances form, but never reverses vicious spirals."""
    name = "UnreversedGrinder"

    def choose_action(self, obs: MasteryObs) -> str:
        if obs.foundation_depth < float(obs.dan_rank) + 0.05:
            return "DEEPEN_FOUNDATION"
        return "ADVANCE_FORM"


# =============================================================================
# 4. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_dan_mastery_on_seed(
    agent: BaseMasteryAgent,
    seed: int,
    n_episodes: int = 12,
) -> Dict[str, float]:
    dan_sum = 0.0
    judan_sum = 0.0
    rev_rate_sum = 0.0
    coh_sum = 0.0
    surv_sum = 0.0

    for ep in range(n_episodes):
        arena = DanMasterySpiralArena(seed=seed * 100 + ep, horizon=60)
        for _ in range(arena.horizon):
            prev = arena.get_obs()
            if prev.collapsed:
                break
            act = agent.choose_action(prev)
            nxt = arena.step(act)
            agent.observe(prev, act, nxt)
        final = arena.get_obs()
        dan_sum += final.dan_rank / 10.0
        judan_sum += 1.0 if final.dan_rank >= 10 else 0.0
        rev_rate = (
            arena.reversals_completed / arena.vicious_events
            if arena.vicious_events > 0 else 1.0
        )
        rev_rate_sum += min(1.0, rev_rate)
        coh_sum += final.coherence / 100.0
        surv_sum += 0.0 if final.collapsed else 1.0

    n = max(1, n_episodes)
    dan_norm = dan_sum / n
    judan_rate = judan_sum / n
    reversal_rate = rev_rate_sum / n
    coherence = coh_sum / n
    survival = surv_sum / n

    mastery_score = (
        0.35 * dan_norm
        + 0.25 * judan_rate
        + 0.20 * reversal_rate
        + 0.10 * coherence
        + 0.10 * survival
    )

    out: Dict[str, float] = {
        "mastery_score": mastery_score,
        "avg_dan": dan_norm * 10.0,
        "judan_rate": judan_rate,
        "reversal_rate": reversal_rate,
        "coherence": coherence,
        "survival": survival,
    }
    if isinstance(agent, NeuroModDanMasteryStrategist):
        out["archive_retained"] = float(len(agent.archive.entries))
        out["archive_pruned"] = float(agent.archive.pruned_count)
    return out


def run_dan_mastery_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModDanSpiral", lambda: NeuroModDanMasteryStrategist(max_entries=16)),
        ("CircularRepeater",  lambda: CircularRepeaterAgent()),
        ("PrematureFinality", lambda: PrematureFinalityAgent()),
        ("UnreversedGrinder", lambda: UnreversedGrinderAgent()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_dan_mastery_on_seed(fac(), seed=s, n_episodes=12))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModDanSpiral"]
    best_base = max(
        summary["CircularRepeater"]["mastery_score"],
        summary["PrematureFinality"]["mastery_score"],
        summary["UnreversedGrinder"]["mastery_score"],
    )
    passed = (
        nm["mastery_score"] >= 0.96
        and nm["mastery_score"] > best_base + 0.40
        and nm["judan_rate"] >= 0.99
        and nm["reversal_rate"] >= 0.99
        and nm["survival"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 5. UNIT TESTS
# =============================================================================

class TestDanMasterySpiral(unittest.TestCase):
    def test_shodan_to_judan_ascent_and_vicious_reversal(self) -> None:
        rep = run_dan_mastery_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModDanSpiral"]["judan_rate"], 1.0)
        self.assertEqual(s["NeuroModDanSpiral"]["reversal_rate"], 1.0)
        self.assertEqual(s["NeuroModDanSpiral"]["survival"], 1.0)
        self.assertLess(s["CircularRepeater"]["avg_dan"], 3.0)
        self.assertLess(s["PrematureFinality"]["avg_dan"], 2.5)
        self.assertLess(s["UnreversedGrinder"]["survival"], 0.25)

    def test_strict_o1_mastery_archive_apoptosis(self) -> None:
        arc = MasterySpiralArchive(max_entries=10)
        for i in range(45):
            arc.record(MasteryTurnRecord(i, 5, "DEEPEN_FOUNDATION", 5.0, "DEEPENED_ROOTS", 0.5))
        self.assertLessEqual(len(arc.entries), 10)
        self.assertEqual(arc.pruned_count, 35)


if __name__ == "__main__":
    report = run_dan_mastery_benchmark()
    print("=== NeuroMod v9.0.0 — Rung 55: Shodan-to-Judan Spiral Mastery & Reversal (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "archive_retained" in m:
            extra = f" | Archive={m['archive_retained']:.1f} (pruned {m['archive_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['mastery_score']:.3f} | AvgDan={m['avg_dan']:.1f}/10 "
            f"| Judan={m['judan_rate']:.1%} | Rev={m['reversal_rate']:.1%} "
            f"| Coh={m['coherence']:.1%} | Surv={m['survival']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
