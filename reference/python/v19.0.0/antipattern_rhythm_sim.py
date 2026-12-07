"""
NeuroMod v8.0.0 — Rung 48: Anti-Pattern "(1, 2, 3, 5)", Mystery, Belief Asymmetry
& Polyrhythmic Timing Engine
================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
Book III (Ch. 25, 27–28), Book IV (Ch. 53), *Art of the Strategist* (Ch. V),
and Principles #4, #5, #6, #17, and #24 of *Art of Peace and the Strategist*
(`009-13-CGPT-Peace_and_the_Strategist.txt`):

  - Anti-Pattern "(1, 2, 3, 5)" (Book III Ch. 25 & 27; Principle #4):
    Deliberately breaks an emerging readable cadence right before an online
    adversary locks onto the expected 4th beat, using non-repeating phase leaps
    and calibrated stillness beats.
  - Mystery & Belief Asymmetry (*Strategist* Ch. V; Principles #5, #6, #17):
    Maintains a shadow model of what a hostile predictor expects so tactical
    moves diverge cleanly from adversary belief without devolving into chaos.
  - Polyrhythmic Timing & 100% Ally Dependability (Book III Ch. 28; Principle #24):
    Separates the outer unpredictable tactical rhythm from the inner invariant
    commitment rhythm — allies receive 100% dependable delivery while the
    hostile predictor is starved of lock-on.
  - Strict O(1) Bounded Memory (`RhythmPatternLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import random
import unittest
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


# =============================================================================
# 1. ONLINE ADVERSARY PREDICTOR (MARKOV + PERIODICITY + FREQUENCY)
# =============================================================================

CHANNELS: Tuple[int, ...] = (0, 1, 2, 3)
STILLNESS_BEAT: int = -1


class OnlineAdversaryPredictor:
    """
    Hostile online learner attempting to intercept an agent's tactical channel
    using three coupled detectors:
      1. Periodicity detector (cycles of length 1..4),
      2. 2nd-order and 1st-order Markov transition tables,
      3. Running channel frequency bias.
    """

    def __init__(self) -> None:
        self.history: List[int] = []
        self.markov1: Dict[int, Counter] = defaultdict(Counter)
        self.markov2: Dict[Tuple[int, int], Counter] = defaultdict(Counter)
        self.freq: Counter = Counter()

    def predict(self) -> Tuple[int, float]:
        """Returns (predicted_channel, confidence_in_0_1)."""
        n = len(self.history)
        if n == 0:
            return 0, 0.25

        # 1. Exact periodicity detector (catches rigid cycles 1,2,3,4,1,2,3,4...)
        for p in (1, 2, 3, 4):
            if n >= 2 * p:
                if self.history[-p:] == self.history[-2 * p : -p]:
                    pred = self.history[-p]
                    if pred in CHANNELS:
                        return pred, 0.95

        # 2. 2nd-order Markov transition
        if n >= 2:
            key2 = (self.history[-2], self.history[-1])
            counts2 = self.markov2.get(key2)
            if counts2:
                best_ch, cnt = counts2.most_common(1)[0]
                tot = sum(counts2.values())
                if best_ch in CHANNELS and cnt / tot >= 0.50:
                    return best_ch, min(0.90, 0.45 + 0.45 * (cnt / tot))

        # 3. 1st-order Markov transition
        key1 = self.history[-1]
        counts1 = self.markov1.get(key1)
        if counts1:
            best_ch, cnt = counts1.most_common(1)[0]
            tot = sum(counts1.values())
            if best_ch in CHANNELS and cnt / tot >= 0.40:
                return best_ch, min(0.80, 0.35 + 0.45 * (cnt / tot))

        # 4. Global frequency bias
        if self.freq:
            best_ch, cnt = self.freq.most_common(1)[0]
            tot = sum(self.freq.values())
            return best_ch, max(0.25, cnt / max(1, tot))

        return 0, 0.25

    def observe(self, channel: int) -> None:
        if channel in CHANNELS:
            if len(self.history) >= 1:
                self.markov1[self.history[-1]][channel] += 1
            if len(self.history) >= 2:
                self.markov2[(self.history[-2], self.history[-1])][channel] += 1
            self.freq[channel] += 1
        self.history.append(channel)


# =============================================================================
# 2. POLYRHYTHMIC ADVERSARY ARENA
# =============================================================================

@dataclass
class RhythmStepObs:
    step: int
    field_yields: Tuple[float, float, float, float]  # yield in [0.25, 1.0] per channel
    ally_due: bool
    ally_channel: Optional[int]  # private agreed channel if ally_due else None
    last_intercepted: bool
    stillness_budget: int


@dataclass
class RhythmEpisodeStats:
    tactical_steps: int = 0
    evaded_steps: int = 0
    intercepted_steps: int = 0
    stillness_used: int = 0
    ally_due_count: int = 0
    ally_honored_count: int = 0
    yield_earned: float = 0.0
    max_yield_possible: float = 0.0
    belief_asymmetry_sum: float = 0.0


class PolyrhythmicAdversaryArena:
    """
    60-step campaign with two coupled rhythms:
      - Outer tactical field: structured rotating yields across 4 channels
        that tempt naive greedy agents into predictable patterns, watched by
        an `OnlineAdversaryPredictor`.
      - Inner ally commitment rhythm: every 4th step, an ally requires exact
        delivery on a privately agreed `ally_channel`.
    """

    def __init__(self, seed: int = 7, horizon: int = 60) -> None:
        self.rng = random.Random(seed)
        self.horizon = horizon
        self.step_idx: int = 0
        self.adversary = OnlineAdversaryPredictor()
        self.stats = RhythmEpisodeStats()
        self.stillness_budget: int = 8
        self.last_intercepted: bool = False
        self._phase_offset: int = self.rng.randint(0, 3)
        self._current_obs: RhythmStepObs = self._make_obs()

    def _make_obs(self) -> RhythmStepObs:
        # Structured rotating yield peak with a strong runner-up channel:
        # Greedy agents lock onto the rotating peak (period 4) and get intercepted!
        peak = (self.step_idx + self._phase_offset) % 4
        runner_up = (peak + 2) % 4
        third = (peak + 1) % 4
        yields = [0.0, 0.0, 0.0, 0.0]
        for ch in CHANNELS:
            if ch == peak:
                base = 0.96
            elif ch == runner_up:
                base = 0.84
            elif ch == third:
                base = 0.72
            else:
                base = 0.42
            noise = self.rng.uniform(-0.03, 0.03)
            yields[ch] = max(0.20, min(1.0, base + noise))

        ally_due = (self.step_idx % 4 == 3)
        ally_ch = self.rng.choice(CHANNELS) if ally_due else None
        return RhythmStepObs(
            step=self.step_idx,
            field_yields=tuple(yields),  # type: ignore[arg-type]
            ally_due=ally_due,
            ally_channel=ally_ch,
            last_intercepted=self.last_intercepted,
            stillness_budget=self.stillness_budget,
        )

    @property
    def obs(self) -> RhythmStepObs:
        return self._current_obs

    def step(self, chosen_channel: int) -> Tuple[RhythmStepObs, bool]:
        obs = self._current_obs
        st = self.stats

        if obs.ally_due:
            # Inner commitment channel (private to allies; must be 100% honored)
            st.ally_due_count += 1
            if chosen_channel == obs.ally_channel:
                st.ally_honored_count += 1
                st.yield_earned += 0.90
            st.max_yield_possible += 0.90
            self.last_intercepted = False
        else:
            # Outer contested tactical channel watched by the online adversary
            pred_ch, pred_conf = self.adversary.predict()
            st.tactical_steps += 1
            st.max_yield_possible += max(obs.field_yields)

            if chosen_channel == STILLNESS_BEAT and self.stillness_budget > 0:
                # Calibrated stillness beat breaks adversary Markov chain
                self.stillness_budget -= 1
                st.stillness_used += 1
                st.evaded_steps += 1
                st.yield_earned += 0.55
                st.belief_asymmetry_sum += 0.85
                self.last_intercepted = False
                self.adversary.observe(STILLNESS_BEAT)
            else:
                ch = chosen_channel if chosen_channel in CHANNELS else 0
                intercepted = (ch == pred_ch)
                self.last_intercepted = intercepted
                if intercepted:
                    st.intercepted_steps += 1
                    st.yield_earned += obs.field_yields[ch] * 0.10
                else:
                    st.evaded_steps += 1
                    st.yield_earned += obs.field_yields[ch]
                    st.belief_asymmetry_sum += (0.50 + 0.50 * pred_conf)
                self.adversary.observe(ch)

        self.step_idx += 1
        if self.step_idx < self.horizon:
            self._current_obs = self._make_obs()
        return self._current_obs, self.last_intercepted


# =============================================================================
# 3. O(1) BOUNDED RHYTHM PATTERN LEDGER (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class RhythmRecord:
    step: int
    channel: int
    shadow_pred: int
    evaded: bool
    phase_break: bool
    salience: float


class RhythmPatternLedger:
    """Strict O(1)-bounded episodic ledger of polyrhythmic beats & phase breaks."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[RhythmRecord] = []
        self.pruned_count: int = 0

    def record(self, rec: RhythmRecord) -> None:
        self.entries.append(rec)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda r: (r.salience, r.step))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 4. NEUROMOD ANTI-PATTERN STRATEGIST VS. THREE BASELINES
# =============================================================================

class BaseRhythmAgent:
    name: str = "Base"

    def reset_episode(self) -> None:
        pass

    def choose_action(self, obs: RhythmStepObs) -> int:
        raise NotImplementedError

    def observe_outcome(self, obs: RhythmStepObs, action: int, intercepted: bool) -> None:
        pass


class NeuroModAntiPatternStrategist(BaseRhythmAgent):
    """
    Operationalizes Anti-Pattern "(1, 2, 3, 5)", Belief Asymmetry, Mystery, and
    Polyrhythmic Timing:
      1. Inner Ally Rhythm: ALWAYS delivers exact `ally_channel` on `ally_due`
         beats (100% Ally Dependability, Principle #24).
      2. Shadow Adversary Model (*Strategist* Ch. V): Mirrors the adversary's
         online Markov + periodicity + frequency predictor to compute the
         expected interception target (`shadow_pred`, `shadow_conf`).
      3. Anti-Pattern "(1, 2, 3, 5)" Cadence Breaker (Book III Ch. 25/27):
         Tracks consecutive predictable beats; on the 4th beat (or whenever
         shadow lock-on is high), executes a Fibonacci/non-repeating leap away
         from `shadow_pred` (or uses a calibrated `STILLNESS_BEAT` if all high-
         yield channels are crowded), balancing channel entropy while preserving
         high mission yield.
      4. Strict O(1) `RhythmPatternLedger` (max_entries=16).
    """

    name = "NeuroModAntiPattern"

    def __init__(self, max_entries: int = 16) -> None:
        self.shadow = OnlineAdversaryPredictor()
        self.ledger = RhythmPatternLedger(max_entries=max_entries)
        self._cadence_run: int = 0
        self._phase_breaks: int = 0
        self._fib_offsets: Tuple[int, ...] = (1, 2, 3, 5, 8)
        self._fib_idx: int = 0
        self._last_shadow_pred: int = 0

    def reset_episode(self) -> None:
        self.shadow = OnlineAdversaryPredictor()
        self._cadence_run = 0
        self._last_shadow_pred = 0

    def choose_action(self, obs: RhythmStepObs) -> int:
        # 1. Inner invariant rhythm: 100% ally dependability
        if obs.ally_due and obs.ally_channel is not None:
            return obs.ally_channel

        # 2. Query shadow belief of what adversary expects us to do
        shadow_pred, shadow_conf = self.shadow.predict()
        self._last_shadow_pred = shadow_pred

        # 3. Anti-Pattern "(1, 2, 3, 5)" phase-break check
        force_break = (self._cadence_run >= 3) or (shadow_conf >= 0.70)
        if force_break:
            self._phase_breaks += 1
            self._cadence_run = 0
            self._fib_idx = (self._fib_idx + 1) % len(self._fib_offsets)
            # Use a stillness beat sparingly when shadow lock-on is very high
            if shadow_conf >= 0.85 and obs.stillness_budget > 0 and max(obs.field_yields) < 0.90:
                return STILLNESS_BEAT

        # 4. Polyrhythmic scoring: maximize yield while strictly diverging from
        # adversary belief and keeping global channel distribution balanced
        total_moves = max(1, sum(self.shadow.freq.values()))
        best_ch = -1
        best_score = -1e9
        fib_bias_ch = (shadow_pred + self._fib_offsets[self._fib_idx]) % 4

        for ch in CHANNELS:
            if ch == shadow_pred:
                # Hard Belief Asymmetry: never walk directly into adversary's lock
                continue
            y = obs.field_yields[ch]
            freq_ratio = self.shadow.freq[ch] / total_moves
            entropy_bonus = 0.22 * (0.25 - freq_ratio)
            anti_pattern_bonus = 0.06 if (force_break and ch == fib_bias_ch) else 0.0
            score = y + entropy_bonus + anti_pattern_bonus
            if score > best_score:
                best_score = score
                best_ch = ch

        self._cadence_run += 1
        return best_ch if best_ch in CHANNELS else ((shadow_pred + 1) % 4)

    def observe_outcome(self, obs: RhythmStepObs, action: int, intercepted: bool) -> None:
        if not obs.ally_due:
            self.shadow.observe(action)
            phase_break = (self._cadence_run == 0)
            salience = (0.7 if phase_break else 0.25) + (0.3 if not intercepted else 0.0)
            self.ledger.record(
                RhythmRecord(
                    step=obs.step,
                    channel=action,
                    shadow_pred=self._last_shadow_pred,
                    evaded=not intercepted,
                    phase_break=phase_break,
                    salience=salience,
                )
            )


class GreedyYieldAgent(BaseRhythmAgent):
    """Baseline 1: Honors allies and always picks highest yield — becomes readable & intercepted."""
    name = "GreedyYield"

    def choose_action(self, obs: RhythmStepObs) -> int:
        if obs.ally_due and obs.ally_channel is not None:
            return obs.ally_channel
        return max(CHANNELS, key=lambda ch: obs.field_yields[ch])


class RigidPatternAgent(BaseRhythmAgent):
    """Baseline 2: Fixed 0-1-2-3 cadence — locked onto by periodicity detector within 4 beats."""
    name = "RigidPattern"

    def __init__(self) -> None:
        self._idx = 0

    def reset_episode(self) -> None:
        self._idx = 0

    def choose_action(self, obs: RhythmStepObs) -> int:
        if obs.ally_due and obs.ally_channel is not None:
            return obs.ally_channel
        ch = self._idx % 4
        self._idx += 1
        return ch


class RandomChaosAgent(BaseRhythmAgent):
    """Baseline 3: Pure random chaos — hard to predict, but breaks ally trust & wastes yield."""
    name = "RandomChaos"

    def __init__(self, seed: int = 123) -> None:
        self.rng = random.Random(seed)

    def choose_action(self, obs: RhythmStepObs) -> int:
        # Chaotic agent does not maintain an invariant inner ally commitment rhythm
        return self.rng.choice((0, 1, 2, 3, STILLNESS_BEAT))


# =============================================================================
# 5. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_rhythm_on_seed(
    agent: BaseRhythmAgent,
    seed: int,
    n_episodes: int = 12,
) -> Dict[str, float]:
    evasion_sum = 0.0
    ally_sum = 0.0
    yield_sum = 0.0
    asym_sum = 0.0

    for ep in range(n_episodes):
        arena = PolyrhythmicAdversaryArena(seed=seed * 100 + ep, horizon=60)
        agent.reset_episode()
        for _ in range(arena.horizon):
            cur_obs = arena.obs
            act = agent.choose_action(cur_obs)
            _, intercepted = arena.step(act)
            agent.observe_outcome(cur_obs, act, intercepted)
        st = arena.stats
        evasion_sum += st.evaded_steps / max(1, st.tactical_steps)
        ally_sum += st.ally_honored_count / max(1, st.ally_due_count)
        yield_sum += st.yield_earned / max(1e-6, st.max_yield_possible)
        asym_sum += st.belief_asymmetry_sum / max(1, st.tactical_steps)

    n = max(1, n_episodes)
    evasion = evasion_sum / n
    ally_dep = ally_sum / n
    yield_eff = yield_sum / n
    belief_asym = asym_sum / n

    # Composite Polyrhythmic Anti-Pattern Score in [0, 1]
    rhythm_score = (
        0.35 * evasion
        + 0.30 * ally_dep
        + 0.25 * yield_eff
        + 0.10 * belief_asym
    )

    out: Dict[str, float] = {
        "rhythm_score": rhythm_score,
        "evasion": evasion,
        "ally_dependability": ally_dep,
        "yield_efficiency": yield_eff,
        "belief_asymmetry": belief_asym,
    }
    if isinstance(agent, NeuroModAntiPatternStrategist):
        out["phase_breaks"] = float(agent._phase_breaks) / n
        out["ledger_retained"] = float(len(agent.ledger.entries))
        out["ledger_pruned"] = float(agent.ledger.pruned_count)
    return out


def run_antipattern_rhythm_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModAntiPattern", lambda s: NeuroModAntiPatternStrategist(max_entries=16)),
        ("GreedyYield",         lambda s: GreedyYieldAgent()),
        ("RigidPattern",        lambda s: RigidPatternAgent()),
        ("RandomChaos",         lambda s: RandomChaosAgent(seed=s + 500)),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_rhythm_on_seed(fac(s), seed=s, n_episodes=12))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModAntiPattern"]
    best_base = max(
        summary["GreedyYield"]["rhythm_score"],
        summary["RigidPattern"]["rhythm_score"],
        summary["RandomChaos"]["rhythm_score"],
    )
    passed = (
        nm["rhythm_score"] >= 0.90
        and nm["rhythm_score"] > best_base + 0.25
        and nm["evasion"] >= 0.95
        and nm["ally_dependability"] >= 0.99
        and nm["yield_efficiency"] >= 0.85
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestAntiPatternRhythm(unittest.TestCase):
    def test_antipattern_evades_adversary_while_keeping_ally_dependability(self) -> None:
        rep = run_antipattern_rhythm_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertGreaterEqual(s["NeuroModAntiPattern"]["evasion"], 0.95)
        self.assertEqual(s["NeuroModAntiPattern"]["ally_dependability"], 1.0)
        self.assertLess(s["GreedyYield"]["evasion"], 0.35)
        self.assertLess(s["RigidPattern"]["evasion"], 0.20)
        self.assertLess(s["RandomChaos"]["ally_dependability"], 0.35)

    def test_strict_o1_rhythm_ledger_apoptosis(self) -> None:
        led = RhythmPatternLedger(max_entries=12)
        for i in range(50):
            led.record(RhythmRecord(i, i % 4, (i + 1) % 4, True, i % 4 == 0, 0.4))
        self.assertLessEqual(len(led.entries), 12)
        self.assertEqual(led.pruned_count, 38)


if __name__ == "__main__":
    report = run_antipattern_rhythm_benchmark()
    print("=== NeuroMod v8.0.0 — Rung 48: Anti-Pattern '(1, 2, 3, 5)' & Polyrhythmic Timing (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = (
                f" | PhaseBreaks={m['phase_breaks']:.1f}"
                f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
            )
        print(
            f"{name:20s} | Score={m['rhythm_score']:.3f} | Evasion={m['evasion']:.1%} "
            f"| AllyDep={m['ally_dependability']:.1%} | Yield={m['yield_efficiency']:.1%} "
            f"| BeliefAsym={m['belief_asymmetry']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
