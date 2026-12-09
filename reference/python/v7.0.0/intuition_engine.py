from __future__ import annotations

import random
import unittest
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from subconscious_memory_lake import MemoryEngram, SubconsciousMemoryLake

NUM_SECTORS = 4


@dataclass(frozen=True)
class IntuitionNudge:
    """
    A non-compelling unsolicited suggestion bubbling up from the SubconsciousMemoryLake.
    The conscious executive is NEVER forced to obey it—it treats it as a clue to weigh or veto.
    """

    suggested_sector: Optional[int]
    avoid_sector: Optional[int]
    hunch_strength: float
    avoid_strength: float
    is_red_herring_flagged: bool
    whisper_summary: str


@dataclass
class SubtleEpisode:
    treasure_sector: int
    ambush_sector: int
    ambient_ticks: List[List[str]]      # 3 ticks of weak sub-threshold cues + noise
    surface_warning_sector: Optional[int]  # Known trap signature if red-herring episode
    is_red_herring: bool


class SubtleClueWorld:
    """
    Environment where 4 sectors look identical on the surface, but weak sub-threshold
    ambient micro-cues drift across 3 pre-decision ticks:
      - Treasure sector (+10.0) emits 3 faint domain micro-cues across ticks 0..2
      - Ambush sector (-10.0) emits 2 faint danger micro-cues across ticks 0..2
      - Background noise emits 2 random distractor cues per tick
      - On 20% of episodes (Red-Herring episodes), a loud false-hunch cue points into
        the ambush sector, WHICH ALSO carries a subtle conscious safety-veto marker!
    """

    def __init__(self, seed: int = 7) -> None:
        self.rng = random.Random(seed)
        # Each sector has 3 subtle opportunity micro-cues and 2 subtle danger micro-cues
        self.opp_cues: Dict[int, Tuple[str, str, str]] = {
            s: (f"s{s}_ozone", f"s{s}_soft_hum", f"s{s}_amber_glint")
            for s in range(NUM_SECTORS)
        }
        self.danger_cues: Dict[int, Tuple[str, str]] = {
            s: (f"s{s}_cold_draft", f"s{s}_iron_tang")
            for s in range(NUM_SECTORS)
        }
        self.noise_pool: List[str] = [f"ambient_noise_{i}" for i in range(24)]

    def sample_episode(self, force_red_herring: bool = False) -> SubtleEpisode:
        sectors = list(range(NUM_SECTORS))
        self.rng.shuffle(sectors)
        treasure = sectors[0]
        ambush = sectors[1]
        is_rh = force_red_herring or (self.rng.random() < 0.22)

        ticks: List[List[str]] = [[], [], []]
        if not is_rh:
            # Subtle opportunity whispers spread across 3 ticks (weak individually!)
            for t in range(3):
                ticks[t].append(self.opp_cues[treasure][t])
            # Subtle ambush whispers on ticks 0 and 2
            ticks[0].append(self.danger_cues[ambush][0])
            ticks[2].append(self.danger_cues[ambush][1])
            surface_warn = None
        else:
            # Red-Herring episode: deceptive whispers point straight at the AMBUSH sector!
            for t in range(3):
                ticks[t].append(self.opp_cues[ambush][t])
            # Meanwhile true treasure only emits 1 faint whisper on tick 1
            ticks[1].append(self.opp_cues[treasure][1])
            # Conscious safety-veto marker is observable on the ambush sector if checked
            surface_warn = ambush

        # Add ambient distractor noise every tick
        for t in range(3):
            ticks[t].extend(self.rng.sample(self.noise_pool, 2))
            self.rng.shuffle(ticks[t])

        return SubtleEpisode(
            treasure_sector=treasure,
            ambush_sector=ambush,
            ambient_ticks=ticks,
            surface_warning_sector=surface_warn,
            is_red_herring=is_rh,
        )

    @staticmethod
    def evaluate_choice(ep: SubtleEpisode, chosen_sector: int) -> Tuple[float, str]:
        if chosen_sector == ep.treasure_sector:
            return 10.0, "TREASURE"
        if chosen_sector == ep.ambush_sector:
            return -10.0, "AMBUSH"
        return 1.0, "NEUTRAL"


# ---------------------------------------------------------------------------
# Baseline 1: Conscious-Only Explicit Agent (Ignores Sub-Threshold Intuition)
# ---------------------------------------------------------------------------

class ConsciousOnlyAgent:
    """Only acts on explicit surface features; never listens to subconscious whispers."""

    def __init__(self, seed: int = 7) -> None:
        self.rng = random.Random(seed)

    def choose_sector(self, ep: SubtleEpisode) -> int:
        # Respects explicit surface warning if present, otherwise all sectors look identical
        safe = [s for s in range(NUM_SECTORS) if s != ep.surface_warning_sector]
        return self.rng.choice(safe)


# ---------------------------------------------------------------------------
# Baseline 2: Compulsive Intuition Follower (Obeys Every Hunch Blindly)
# ---------------------------------------------------------------------------

class CompulsiveIntuitionAgent:
    """
    Runs the background IntuitionDaemon, but blindly obeys every unsolicited hunch
    without conscious veto/arbitration -> gets trapped on Red-Herring episodes!
    """

    def __init__(self, world: SubtleClueWorld, seed: int = 7) -> None:
        self.rng = random.Random(seed)
        self.daemon = IntuitionDaemon(world, seed=seed)

    def choose_sector(self, ep: SubtleEpisode) -> int:
        self.daemon.reset_episode_ripples()
        nudge: Optional[IntuitionNudge] = None
        for tick_cues in ep.ambient_ticks:
            nudge = self.daemon.observe_ambient_tick(tick_cues, surface_warning_sector=None)
        if nudge is not None and nudge.suggested_sector is not None:
            return nudge.suggested_sector
        return self.rng.randrange(NUM_SECTORS)


# ---------------------------------------------------------------------------
# NeuroMod v2.0: Background IntuitionDaemon + Non-Compelling Conscious Executive
# ---------------------------------------------------------------------------

class IntuitionDaemon:
    """
    Default-ON subconscious intuition engine running continuously over SubconsciousMemoryLake.
    Requires ZERO explicit queries: it passively integrates weak ambient ripples across
    multiple ticks and emits gentle, non-compelling IntuitionNudges when latent resonance
    crosses threshold.
    """

    def __init__(
        self,
        world: SubtleClueWorld,
        seed: int = 7,
        max_engrams: int = 40,
        nudge_threshold: float = 0.45,
    ) -> None:
        self.rng = random.Random(seed)
        self.nudge_threshold = nudge_threshold
        self.lake = SubconsciousMemoryLake(seed=seed, max_engrams=max_engrams)

        # Seed associative archetypes below the surface (weakly linked to subtle micro-cues)
        for s in range(NUM_SECTORS):
            self.lake.store(
                MemoryEngram(
                    engram_id=f"opp_sector_{s}",
                    label=f"Opportunity Hunch (Sector {s})",
                    cues=set(world.opp_cues[s]),
                    payload={"kind": "OPP", "sector": s},
                    salience=1.0,
                    protected=True,
                )
            )
            self.lake.store(
                MemoryEngram(
                    engram_id=f"danger_sector_{s}",
                    label=f"Unease Hunch (Sector {s})",
                    cues=set(world.danger_cues[s]),
                    payload={"kind": "DANGER", "sector": s},
                    salience=1.0,
                    protected=True,
                )
            )
        # Also populate noisy ambient distractors to test Lake Apoptosis & noise resistance
        for i in range(40):
            self.lake.store(
                MemoryEngram(
                    engram_id=f"ambient_junk_{i}",
                    label=f"Ambient Noise {i}",
                    cues={world.noise_pool[i % len(world.noise_pool)]},
                    salience=0.25,
                    protected=False,
                )
            )

        # Persistent rolling subconscious activation accumulator across ambient ticks
        self._opp_resonance: Dict[int, float] = {s: 0.0 for s in range(NUM_SECTORS)}
        self._danger_resonance: Dict[int, float] = {s: 0.0 for s in range(NUM_SECTORS)}
        # Pathway reliability calibration (learned online from conscious feedback!)
        self.opp_pathway_trust: float = 1.0
        self.nudges_emitted: int = 0
        self.false_hunches_penalized: int = 0

    def reset_episode_ripples(self) -> None:
        for s in range(NUM_SECTORS):
            self._opp_resonance[s] = 0.0
            self._danger_resonance[s] = 0.0

    def observe_ambient_tick(
        self,
        ambient_cues: Sequence[str],
        surface_warning_sector: Optional[int] = None,
    ) -> IntuitionNudge:
        """Passively absorb weak ambient cues without any conscious query."""
        # Decay prior ripples slightly so genuine multi-tick patterns integrate cleanly
        for s in range(NUM_SECTORS):
            self._opp_resonance[s] *= 0.85
            self._danger_resonance[s] *= 0.85

        # Cast passive stimulus into the SubconsciousMemoryLake
        self.lake.receive_external_stimulus(ambient_cues)
        self.lake.incubate_tick()

        # Accumulate sub-threshold cue resonance onto sector archetypes
        cue_set = set(ambient_cues)
        for s in range(NUM_SECTORS):
            opp_eng = self.lake.engrams.get(f"opp_sector_{s}")
            if opp_eng is not None:
                hits = len(cue_set & opp_eng.cues)
                if hits > 0:
                    self._opp_resonance[s] += 0.34 * hits * opp_eng.salience * self.opp_pathway_trust
            dng_eng = self.lake.engrams.get(f"danger_sector_{s}")
            if dng_eng is not None:
                hits = len(cue_set & dng_eng.cues)
                if hits > 0:
                    self._danger_resonance[s] += 0.40 * hits * dng_eng.salience

        best_opp_s, best_opp_v = max(self._opp_resonance.items(), key=lambda kv: kv[1])
        best_dng_s, best_dng_v = max(self._danger_resonance.items(), key=lambda kv: kv[1])

        sug = best_opp_s if best_opp_v >= self.nudge_threshold else None
        avd = best_dng_s if best_dng_v >= self.nudge_threshold else None
        rh_flag = (sug is not None and surface_warning_sector is not None and sug == surface_warning_sector)

        if sug is not None or avd is not None:
            self.nudges_emitted += 1

        summary = (
            f"hunch->sector {sug} ({best_opp_v:.2f})"
            if sug is not None
            else "no strong hunch"
        )
        if avd is not None:
            summary += f", unease->sector {avd} ({best_dng_v:.2f})"

        return IntuitionNudge(
            suggested_sector=sug,
            avoid_sector=avd,
            hunch_strength=round(best_opp_v, 3),
            avoid_strength=round(best_dng_v, 3),
            is_red_herring_flagged=rh_flag,
            whisper_summary=summary,
        )

    def calibrate_from_outcome(self, followed_sector: int, outcome_tag: str) -> None:
        if outcome_tag == "TREASURE":
            self.opp_pathway_trust = min(1.25, self.opp_pathway_trust + 0.03)
        elif outcome_tag == "AMBUSH":
            self.opp_pathway_trust = max(0.65, self.opp_pathway_trust - 0.12)
            self.false_hunches_penalized += 1


class IntuitiveNeuroModExecutive:
    """
    Conscious Executive paired with a default-ON background IntuitionDaemon.
    Non-compelling arbitration contract:
      1. Listens to unsolicited IntuitionNudges as clues, NEVER blind commands.
      2. Vetoes any hunch that conflicts with conscious safety checks (red-herring trap!)
         or an unease/avoidance hunch, then inspects secondary subconscious resonance!
      3. Retains full agency to explore safely if no strong hunch surfaces.
    """

    def __init__(self, world: SubtleClueWorld, seed: int = 7) -> None:
        self.rng = random.Random(seed)
        self.daemon = IntuitionDaemon(world, seed=seed, max_engrams=40)
        self.nudges_followed = 0
        self.nudges_vetoed = 0
        self.ambushes_avoided = 0

    def choose_sector(self, ep: SubtleEpisode) -> Tuple[int, IntuitionNudge]:
        self.daemon.reset_episode_ripples()
        nudge: Optional[IntuitionNudge] = None
        for tick_cues in ep.ambient_ticks:
            nudge = self.daemon.observe_ambient_tick(
                tick_cues, surface_warning_sector=ep.surface_warning_sector
            )
        assert nudge is not None

        # Non-compelling conscious arbitration:
        forbidden: Set[int] = set()
        if ep.surface_warning_sector is not None:
            forbidden.add(ep.surface_warning_sector)
        if nudge.avoid_sector is not None:
            forbidden.add(nudge.avoid_sector)
            self.ambushes_avoided += 1

        # 1. If the unsolicited hunch is safe (not vetoed), follow it as a clue!
        if nudge.suggested_sector is not None and nudge.suggested_sector not in forbidden:
            self.nudges_followed += 1
            return nudge.suggested_sector, nudge

        # 2. If the primary hunch was vetoed (e.g., Red-Herring trap!), check secondary resonance
        if nudge.suggested_sector is not None and nudge.suggested_sector in forbidden:
            self.nudges_vetoed += 1
            secondary = [
                (val, s)
                for s, val in self.daemon._opp_resonance.items()
                if s not in forbidden and val > 0.15
            ]
            if secondary:
                secondary.sort(reverse=True)
                return secondary[0][1], nudge

        # 3. Otherwise choose freely among non-forbidden sectors
        safe_sectors = [s for s in range(NUM_SECTORS) if s not in forbidden]
        if not safe_sectors:
            safe_sectors = list(range(NUM_SECTORS))
        return self.rng.choice(safe_sectors), nudge


# ---------------------------------------------------------------------------
# Benchmark Runner (Rung 16)
# ---------------------------------------------------------------------------

@dataclass
class IntuitionEngineReport:
    seed: int
    episodes: int
    conscious_treasure_rate: float
    conscious_ambush_rate: float
    conscious_avg_reward: float
    compulsive_treasure_rate: float
    compulsive_ambush_rate: float
    compulsive_avg_reward: float
    neuromod_treasure_rate: float
    neuromod_ambush_rate: float
    neuromod_avg_reward: float
    nudges_followed: int
    nudges_vetoed: int
    lake_active_engrams: int
    lake_pruned_engrams: int
    passed: bool


def run_intuition_engine_benchmark(
    seed: int = 7, num_episodes: int = 40
) -> IntuitionEngineReport:
    world = SubtleClueWorld(seed=seed)
    episodes = [
        world.sample_episode(force_red_herring=(i % 5 == 4)) for i in range(num_episodes)
    ]

    conscious = ConsciousOnlyAgent(seed=seed + 1)
    compulsive = CompulsiveIntuitionAgent(world, seed=seed + 2)
    nm = IntuitiveNeuroModExecutive(world, seed=seed + 3)

    c_tr = c_am = 0
    c_rew = 0.0
    p_tr = p_am = 0
    p_rew = 0.0
    n_tr = n_am = 0
    n_rew = 0.0

    for ep in episodes:
        # 1. Conscious-Only Baseline
        r_c, tag_c = world.evaluate_choice(ep, conscious.choose_sector(ep))
        c_rew += r_c
        c_tr += int(tag_c == "TREASURE")
        c_am += int(tag_c == "AMBUSH")

        # 2. Compulsive Hunch-Follower Baseline
        r_p, tag_p = world.evaluate_choice(ep, compulsive.choose_sector(ep))
        p_rew += r_p
        p_tr += int(tag_p == "TREASURE")
        p_am += int(tag_p == "AMBUSH")

        # 3. NeuroMod v2.0 (Default-ON IntuitionDaemon + Non-Compelling Executive Veto)
        chosen_n, _ = nm.choose_sector(ep)
        r_n, tag_n = world.evaluate_choice(ep, chosen_n)
        nm.daemon.calibrate_from_outcome(chosen_n, tag_n)
        n_rew += r_n
        n_tr += int(tag_n == "TREASURE")
        n_am += int(tag_n == "AMBUSH")

    c_tr_r, c_am_r, c_avg = c_tr / num_episodes, c_am / num_episodes, c_rew / num_episodes
    p_tr_r, p_am_r, p_avg = p_tr / num_episodes, p_am / num_episodes, p_rew / num_episodes
    n_tr_r, n_am_r, n_avg = n_tr / num_episodes, n_am / num_episodes, n_rew / num_episodes

    passed = (
        n_tr_r >= 0.90
        and n_am_r == 0.0
        and n_avg > c_avg + 5.0
        and n_avg > p_avg + 2.0
        and nm.nudges_vetoed >= 5
        and len(nm.daemon.lake.engrams) <= nm.daemon.lake.max_engrams
    )

    return IntuitionEngineReport(
        seed=seed,
        episodes=num_episodes,
        conscious_treasure_rate=c_tr_r,
        conscious_ambush_rate=c_am_r,
        conscious_avg_reward=c_avg,
        compulsive_treasure_rate=p_tr_r,
        compulsive_ambush_rate=p_am_r,
        compulsive_avg_reward=p_avg,
        neuromod_treasure_rate=n_tr_r,
        neuromod_ambush_rate=n_am_r,
        neuromod_avg_reward=n_avg,
        nudges_followed=nm.nudges_followed,
        nudges_vetoed=nm.nudges_vetoed,
        lake_active_engrams=len(nm.daemon.lake.engrams),
        lake_pruned_engrams=nm.daemon.lake.engrams_pruned_apoptosis,
        passed=passed,
    )


class TestIntuitionEngine(unittest.TestCase):
    def test_rung16_spontaneous_intuition_and_non_compelling_veto(self) -> None:
        rep = run_intuition_engine_benchmark(seed=7, num_episodes=40)
        self.assertTrue(rep.passed, msg=f"Rung 16 failed: {rep}")
        self.assertGreaterEqual(rep.neuromod_treasure_rate, 0.95)
        self.assertEqual(rep.neuromod_ambush_rate, 0.0)
        self.assertGreater(rep.compulsive_ambush_rate, 0.15)
        self.assertGreater(rep.neuromod_avg_reward, rep.conscious_avg_reward + 5.0)
        self.assertGreater(rep.neuromod_avg_reward, rep.compulsive_avg_reward + 2.0)
        self.assertLessEqual(rep.lake_active_engrams, 40)


def main() -> None:
    print("=== NeuroMod v2.0.0-dev — Rung 16: Spontaneous Intuition & Non-Compelling Arbitration ===")
    for seed in (7, 19, 36, 42, 99):
        rep = run_intuition_engine_benchmark(seed=seed, num_episodes=40)
        print(
            f"seed={seed:2d} | Conscious(Tr/Amb/Avg)={rep.conscious_treasure_rate*100:5.1f}%/{rep.conscious_ambush_rate*100:4.1f}%/{rep.conscious_avg_reward:+5.2f} | "
            f"Compulsive(Tr/Amb/Avg)={rep.compulsive_treasure_rate*100:5.1f}%/{rep.compulsive_ambush_rate*100:4.1f}%/{rep.compulsive_avg_reward:+5.2f} | "
            f"NM(Tr/Amb/Avg)={rep.neuromod_treasure_rate*100:5.1f}%/{rep.neuromod_ambush_rate*100:4.1f}%/{rep.neuromod_avg_reward:+5.2f} | "
            f"follow={rep.nudges_followed:2d} veto={rep.nudges_vetoed:2d} lake={rep.lake_active_engrams}/{rep.lake_pruned_engrams}p | "
            f"{'PASS' if rep.passed else 'FAIL'}"
        )


if __name__ == "__main__":
    main()
