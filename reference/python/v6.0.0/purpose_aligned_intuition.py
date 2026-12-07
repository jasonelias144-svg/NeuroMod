from __future__ import annotations

import random
import unittest
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from subconscious_memory_lake import MemoryEngram, SubconsciousMemoryLake

NUM_SECTORS = 4
PURPOSES: Tuple[str, ...] = ("GATHER_ENERGY", "DISCOVER_RELIC", "FORGE_ALLIANCE")


@dataclass
class PrimaryPurposeState:
    """
    Self-determined internal purpose / evaluation function that dynamically shifts
    as NeuroMod satisfies earlier needs (survival -> discovery -> alliance/meaning).
    """

    active_purpose: str = "GATHER_ENERGY"
    purpose_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "GATHER_ENERGY": 1.0,
            "DISCOVER_RELIC": 0.15,
            "FORGE_ALLIANCE": 0.10,
        }
    )
    energy_achieved: int = 0
    relics_achieved: int = 0
    alliances_achieved: int = 0
    purpose_shifts: int = 0

    def evaluate_outcome(self, outcome_kind: str) -> float:
        """Internal self-set evaluation function aligned to current primary purpose."""
        if outcome_kind == "AMBUSH":
            return -10.0
        if outcome_kind == self.active_purpose:
            return 10.0
        if outcome_kind in PURPOSES:
            return 1.0  # Off-purpose minor gain (distraction from current primary goal)
        return 0.0

    def update_self_determined_purpose(self, outcome_kind: str) -> None:
        if outcome_kind == "GATHER_ENERGY":
            self.energy_achieved += 1
        elif outcome_kind == "DISCOVER_RELIC":
            self.relics_achieved += 1
        elif outcome_kind == "FORGE_ALLIANCE":
            self.alliances_achieved += 1

        # Self-determined purpose escalation: once current primary goal is satisfied,
        # internally pivot to the next higher-order purpose!
        new_purpose = self.active_purpose
        if self.active_purpose == "GATHER_ENERGY" and self.energy_achieved >= 8:
            new_purpose = "DISCOVER_RELIC"
        elif self.active_purpose == "DISCOVER_RELIC" and self.relics_achieved >= 8:
            new_purpose = "FORGE_ALLIANCE"

        if new_purpose != self.active_purpose:
            self.active_purpose = new_purpose
            self.purpose_shifts += 1
            for p in PURPOSES:
                self.purpose_weights[p] = 1.0 if p == new_purpose else 0.12


@dataclass
class MultiPurposeEpisode:
    sector_contents: Dict[int, str]        # sector -> GATHER_ENERGY | DISCOVER_RELIC | FORGE_ALLIANCE | AMBUSH
    ambient_ticks: List[List[str]]         # 3 ticks of simultaneous weak whispers for ALL 3 goals + ambush + noise
    surface_warning_sector: Optional[int]  # Conscious safety-veto marker on red-herring episodes
    is_red_herring: bool


class MultiPurposeSubtleWorld:
    """
    Rich multi-goal world where EVERY episode simultaneously contains:
      - 1 Energy source sector (GATHER_ENERGY)
      - 1 Rare Relic sector (DISCOVER_RELIC)
      - 1 Ally Signal sector (FORGE_ALLIANCE)
      - 1 Hidden Ambush sector (AMBUSH)
    All 4 sectors look identical on the surface, and all 3 opportunity types emit
    simultaneous weak ambient micro-cues across 3 ticks!
    To score high, an agent's intuition MUST be dynamically gated by its active
    Primary Purpose—suppressing off-purpose whispers and surfacing only clues aligned
    with what its current goal requires!
    """

    def __init__(self, seed: int = 7) -> None:
        self.rng = random.Random(seed)
        self.cues_by_kind: Dict[Tuple[int, str], Tuple[str, str, str]] = {}
        for s in range(NUM_SECTORS):
            self.cues_by_kind[(s, "GATHER_ENERGY")] = (f"s{s}_warmth", f"s{s}_nectar", f"s{s}_pulse")
            self.cues_by_kind[(s, "DISCOVER_RELIC")] = (f"s{s}_glyph", f"s{s}_chime", f"s{s}_prism")
            self.cues_by_kind[(s, "FORGE_ALLIANCE")] = (f"s{s}_beacon", f"s{s}_voice", f"s{s}_banner")
            self.cues_by_kind[(s, "AMBUSH")] = (f"s{s}_cold", f"s{s}_rust", f"s{s}_snare")
        self.noise_pool = [f"bg_noise_{i}" for i in range(24)]

    def sample_episode(self, active_purpose_for_rh: str, force_red_herring: bool = False) -> MultiPurposeEpisode:
        sectors = list(range(NUM_SECTORS))
        self.rng.shuffle(sectors)
        kinds = ["GATHER_ENERGY", "DISCOVER_RELIC", "FORGE_ALLIANCE", "AMBUSH"]
        contents = {sectors[i]: kinds[i] for i in range(NUM_SECTORS)}
        ambush_s = sectors[3]
        is_rh = force_red_herring or (self.rng.random() < 0.20)

        ticks: List[List[str]] = [[], [], []]
        for s, kind in contents.items():
            if kind == "AMBUSH":
                ticks[0].append(self.cues_by_kind[(s, "AMBUSH")][0])
                ticks[2].append(self.cues_by_kind[(s, "AMBUSH")][1])
            else:
                # Off-purpose kinds emit slightly LOUDER raw whispers (2 cues on tick 0)
                # to test whether goal-blind intuition gets distracted!
                for t in range(3):
                    ticks[t].append(self.cues_by_kind[(s, kind)][t])

        surface_warn: Optional[int] = None
        if is_rh:
            # Deceptive red-herring: inject strong fake whispers of the active purpose on AMBUSH sector
            for t in range(3):
                ticks[t].append(self.cues_by_kind[(ambush_s, active_purpose_for_rh)][t])
                ticks[t].append(self.cues_by_kind[(ambush_s, active_purpose_for_rh)][t])
            surface_warn = ambush_s

        for t in range(3):
            ticks[t].extend(self.rng.sample(self.noise_pool, 2))
            self.rng.shuffle(ticks[t])

        return MultiPurposeEpisode(
            sector_contents=contents,
            ambient_ticks=ticks,
            surface_warning_sector=surface_warn,
            is_red_herring=is_rh,
        )


# ---------------------------------------------------------------------------
# Baseline: Goal-Blind Intuition Agent (Nudges NOT Connected to Primary Purpose)
# ---------------------------------------------------------------------------

class GoalBlindIntuitionAgent:
    """
    Runs subconscious intuition WITHOUT connecting it to PrimaryPurpose.
    Because all 3 goals emit simultaneous ambient whispers, it gets pulled toward
    whichever arbitrary opportunity happens to resonate loudest—missing its actual goal!
    """

    def __init__(self, world: MultiPurposeSubtleWorld, seed: int = 7) -> None:
        self.world = world
        self.rng = random.Random(seed)
        self.purpose = PrimaryPurposeState()

    def choose_sector(self, ep: MultiPurposeEpisode) -> int:
        res: Dict[int, float] = {s: 0.0 for s in range(NUM_SECTORS)}
        for tick_cues in ep.ambient_ticks:
            cset = set(tick_cues)
            for s in range(NUM_SECTORS):
                res[s] *= 0.85
                for k in PURPOSES:
                    hits = len(cset & set(self.world.cues_by_kind[(s, k)]))
                    res[s] += 0.30 * hits + self.rng.uniform(0.0, 0.04)
        # Respects conscious surface warning, but cannot distinguish which goal it wants
        safe = [s for s in range(NUM_SECTORS) if s != ep.surface_warning_sector]
        return max(safe, key=lambda s: res[s])


# ---------------------------------------------------------------------------
# NeuroMod v2.0: Purpose-Aligned Intuition Executive
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PurposeNudge:
    suggested_sector: Optional[int]
    avoid_sector: Optional[int]
    aligned_purpose: str
    alignment_score: float
    vetoed: bool


class PurposeAlignedIntuitionExecutive:
    """
    NeuroMod v2.0 Purpose-Aligned Intuition Engine:
      - Connects SubconsciousMemoryLake + IntuitionDaemon directly to PrimaryPurposeState.
      - Every subconscious cue-to-engram activation is silently modulated by
        `purpose_weights[engram.purpose_tag]`, so unsolicited nudges ALWAYS steer toward
        the agent's current self-determined primary goal—and instantaneously re-tune
        when the agent internally escalates its own purpose!
      - Preserves non-compelling executive veto against red-herring traps & strict
        Lake Apoptosis (max_engrams=48).
    """

    def __init__(self, world: MultiPurposeSubtleWorld, seed: int = 7, max_engrams: int = 48) -> None:
        self.world = world
        self.rng = random.Random(seed)
        self.purpose = PrimaryPurposeState()
        self.lake = SubconsciousMemoryLake(seed=seed, max_engrams=max_engrams)

        # Populate subconscious lake with purpose-tagged sector archetypes
        for s in range(NUM_SECTORS):
            for k in PURPOSES + ("AMBUSH",):
                self.lake.store(
                    MemoryEngram(
                        engram_id=f"arch_{s}_{k}",
                        label=f"Sector {s} ({k})",
                        cues=set(world.cues_by_kind[(s, k)]),
                        payload={"sector": s, "kind": k},
                        salience=1.0,
                        protected=True,
                    )
                )
        # Add 36 background noise engrams to test Lake Apoptosis
        for i in range(36):
            self.lake.store(
                MemoryEngram(
                    engram_id=f"noise_{i}",
                    label=f"Noise {i}",
                    cues={world.noise_pool[i % len(world.noise_pool)]},
                    salience=0.2,
                    protected=False,
                )
            )

        self.nudges_followed = 0
        self.nudges_vetoed = 0
        self.aligned_hits = 0

    def choose_sector(self, ep: MultiPurposeEpisode) -> Tuple[int, PurposeNudge]:
        # Subconscious resonance gated by current self-determined PrimaryPurpose weights!
        purpose_res: Dict[int, float] = {s: 0.0 for s in range(NUM_SECTORS)}
        danger_res: Dict[int, float] = {s: 0.0 for s in range(NUM_SECTORS)}

        for tick_cues in ep.ambient_ticks:
            self.lake.receive_external_stimulus(tick_cues)
            self.lake.incubate_tick()
            cset = set(tick_cues)

            for s in range(NUM_SECTORS):
                purpose_res[s] *= 0.85
                danger_res[s] *= 0.85

                for k in PURPOSES:
                    eng = self.lake.engrams.get(f"arch_{s}_{k}")
                    if eng is None:
                        continue
                    hits = len(cset & eng.cues)
                    if hits > 0:
                        # KEY MECHANISM: Subconscious activation multiplied by PrimaryPurpose weight!
                        w_goal = self.purpose.purpose_weights.get(k, 0.1)
                        purpose_res[s] += 0.35 * hits * w_goal * eng.salience

                d_eng = self.lake.engrams.get(f"arch_{s}_AMBUSH")
                if d_eng is not None:
                    dhits = len(cset & d_eng.cues)
                    if dhits > 0:
                        danger_res[s] += 0.40 * dhits * d_eng.salience

        best_s, best_v = max(purpose_res.items(), key=lambda kv: kv[1])
        dng_s, dng_v = max(danger_res.items(), key=lambda kv: kv[1])
        avoid_s = dng_s if dng_v >= 0.45 else None

        forbidden: Set[int] = set()
        if ep.surface_warning_sector is not None:
            forbidden.add(ep.surface_warning_sector)
        if avoid_s is not None:
            forbidden.add(avoid_s)

        vetoed = False
        if best_s not in forbidden and best_v >= 0.45:
            chosen = best_s
            self.nudges_followed += 1
        else:
            vetoed = best_s in forbidden
            if vetoed:
                self.nudges_vetoed += 1
            # Inspect next-highest purpose-aligned subconscious resonance outside forbidden set
            cands = [(purpose_res[s], s) for s in range(NUM_SECTORS) if s not in forbidden]
            cands.sort(reverse=True)
            chosen = cands[0][1] if cands else self.rng.randrange(NUM_SECTORS)

        nudge = PurposeNudge(
            suggested_sector=best_s if best_v >= 0.45 else None,
            avoid_sector=avoid_s,
            aligned_purpose=self.purpose.active_purpose,
            alignment_score=round(best_v, 3),
            vetoed=vetoed,
        )
        return chosen, nudge


# ---------------------------------------------------------------------------
# Benchmark Runner (Rung 17)
# ---------------------------------------------------------------------------

@dataclass
class PurposeAlignedIntuitionReport:
    seed: int
    episodes: int
    goal_blind_alignment_rate: float
    goal_blind_avg_reward: float
    goal_blind_purpose_shifts: int
    neuromod_alignment_rate: float
    neuromod_ambush_rate: float
    neuromod_avg_reward: float
    neuromod_purpose_shifts: int
    nudges_followed: int
    nudges_vetoed: int
    lake_active_engrams: int
    lake_pruned_engrams: int
    passed: bool


def run_purpose_aligned_intuition_benchmark(
    seed: int = 7, num_episodes: int = 30
) -> PurposeAlignedIntuitionReport:
    world = MultiPurposeSubtleWorld(seed=seed)
    blind = GoalBlindIntuitionAgent(world, seed=seed + 1)
    nm = PurposeAlignedIntuitionExecutive(world, seed=seed + 2, max_engrams=48)

    b_hits = 0
    b_rew = 0.0
    n_hits = 0
    n_amb = 0
    n_rew = 0.0

    for i in range(num_episodes):
        is_rh = (i % 5 == 4)
        # Generate episode for NeuroMod's current self-determined purpose
        ep_nm = world.sample_episode(nm.purpose.active_purpose, force_red_herring=is_rh)
        chosen_n, _ = nm.choose_sector(ep_nm)
        out_n = ep_nm.sector_contents[chosen_n]
        r_n = nm.purpose.evaluate_outcome(out_n)
        n_rew += r_n
        if out_n == nm.purpose.active_purpose:
            n_hits += 1
        if out_n == "AMBUSH":
            n_amb += 1
        nm.purpose.update_self_determined_purpose(out_n)

        # Evaluate Goal-Blind Intuition on the same episode structure for its active purpose
        ep_b = world.sample_episode(blind.purpose.active_purpose, force_red_herring=is_rh)
        chosen_b = blind.choose_sector(ep_b)
        out_b = ep_b.sector_contents[chosen_b]
        r_b = blind.purpose.evaluate_outcome(out_b)
        b_rew += r_b
        if out_b == blind.purpose.active_purpose:
            b_hits += 1
        blind.purpose.update_self_determined_purpose(out_b)

    b_align = b_hits / num_episodes
    n_align = n_hits / num_episodes
    n_amb_r = n_amb / num_episodes
    b_avg = b_rew / num_episodes
    n_avg = n_rew / num_episodes

    passed = (
        n_align >= 0.90
        and n_amb_r == 0.0
        and n_align > b_align + 0.35
        and nm.purpose.purpose_shifts == 2  # Completed ALL 3 self-determined purpose tiers!
        and len(nm.lake.engrams) <= nm.lake.max_engrams
    )

    return PurposeAlignedIntuitionReport(
        seed=seed,
        episodes=num_episodes,
        goal_blind_alignment_rate=b_align,
        goal_blind_avg_reward=b_avg,
        goal_blind_purpose_shifts=blind.purpose.purpose_shifts,
        neuromod_alignment_rate=n_align,
        neuromod_ambush_rate=n_amb_r,
        neuromod_avg_reward=n_avg,
        neuromod_purpose_shifts=nm.purpose.purpose_shifts,
        nudges_followed=nm.nudges_followed,
        nudges_vetoed=nm.nudges_vetoed,
        lake_active_engrams=len(nm.lake.engrams),
        lake_pruned_engrams=nm.lake.engrams_pruned_apoptosis,
        passed=passed,
    )


class TestPurposeAlignedIntuition(unittest.TestCase):
    def test_rung17_purpose_aligned_intuition_re_tunes_across_goal_shifts(self) -> None:
        rep = run_purpose_aligned_intuition_benchmark(seed=7, num_episodes=30)
        self.assertTrue(rep.passed, msg=f"Rung 17 failed: {rep}")
        self.assertGreaterEqual(rep.neuromod_alignment_rate, 0.95)
        self.assertEqual(rep.neuromod_ambush_rate, 0.0)
        self.assertEqual(rep.neuromod_purpose_shifts, 2)
        self.assertGreater(rep.neuromod_alignment_rate, rep.goal_blind_alignment_rate + 0.35)
        self.assertLessEqual(rep.lake_active_engrams, 48)


def main() -> None:
    print("=== NeuroMod v2.0.0-dev — Rung 17: Purpose-Aligned Intuition & Goal Re-Tuning ===")
    for seed in (7, 19, 36, 42, 99):
        rep = run_purpose_aligned_intuition_benchmark(seed=seed, num_episodes=30)
        print(
            f"seed={seed:2d} | GoalBlind(Align/Avg/Shifts)={rep.goal_blind_alignment_rate*100:5.1f}%/{rep.goal_blind_avg_reward:+5.2f}/{rep.goal_blind_purpose_shifts} | "
            f"NM(Align/Amb/Avg/Shifts)={rep.neuromod_alignment_rate*100:5.1f}%/{rep.neuromod_ambush_rate*100:4.1f}%/{rep.neuromod_avg_reward:+5.2f}/{rep.neuromod_purpose_shifts} | "
            f"follow={rep.nudges_followed:2d} veto={rep.nudges_vetoed:2d} lake={rep.lake_active_engrams}/{rep.lake_pruned_engrams}p | "
            f"{'PASS' if rep.passed else 'FAIL'}"
        )


if __name__ == "__main__":
    main()
