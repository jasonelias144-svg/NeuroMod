"""
NeuroMod v9.0.0 — Rung 52: The Formless Way One-Breath Pause &
Five-Mode Threshold Switching Engine
================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
Chapters 1, 5, 15–19, 34–38, 53–57, 72–76, and 91–95 of *The Formless Way*
(`010-02-DS-Formless_Way.txt`):

  - The Five Modes (`ADAPTING`, `GROUNDING`, `OBSERVING`, `SPIRALING`,
    `EMPTYING`) and their Mode-Specific Shadows:
      * ADAPTING  -> Drift / Avoidance
      * GROUNDING -> Rigidity / Stagnation
      * OBSERVING -> Paralysis / Endless Analysis
      * SPIRALING -> Endless Adjustment / Control
      * EMPTYING  -> Indifference / Abandonment
  - The One-Breath Pause & 5-Step Threshold Protocol (Ch. 1 & Threshold Work):
      `Signal -> One-Breath Pause (Void Point) -> Notice -> Choice -> Return`
    Switching modes reactively *without* pausing incurs Reactive Whiplash and
    acts on noisy perception; taking a single One-Breath Pause clears inertia
    and sharpens perception before crossing the threshold, while over-pausing
    when already aligned falls into the Ch. 1 Shadow of Hesitation/Paralysis.
  - Strict O(1) Bounded Memory (`ThresholdTransitionLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. FIVE-MODE THRESHOLD & SHADOW ARENA
# =============================================================================

MODES: Tuple[str, ...] = (
    "ADAPTING",
    "GROUNDING",
    "OBSERVING",
    "SPIRALING",
    "EMPTYING",
)

SHADOW_NAMES: Dict[str, str] = {
    "ADAPTING": "DRIFT",
    "GROUNDING": "RIGIDITY",
    "OBSERVING": "PARALYSIS",
    "SPIRALING": "OVER_ADJUSTMENT",
    "EMPTYING": "INDIFFERENCE",
}


@dataclass
class ThresholdObs:
    step: int
    current_mode: str
    paused_ready: bool
    coherence: float                        # [0, 100]
    shadow_pressure: float                  # [0, 100] shadow buildup in current mode
    task_progress: float                    # [0, 100]
    obs_mode_cues: Tuple[float, ...]        # 5 noisy cues corresponding to MODES
    whiplash_count: int
    clean_crossings: int
    collapsed: bool


class FiveModeThresholdArena:
    """
    50-step non-stationary environment cycling across all 5 Formless Way modes.
    Each regime lasts 6–9 steps before shifting; remaining in a mismatched mode
    builds that mode's Shadow pressure. Crossing a threshold via a 1-step
    `PAUSE` (Void Point) clears inertia and sharpens regime cues; switching
    reactively without pausing inflicts Reactive Whiplash, while pausing
    unnecessarily when already aligned inflicts Hesitation/Paralysis drag.
    """

    def __init__(self, seed: int = 7, horizon: int = 50) -> None:
        self.rng = random.Random(seed)
        self.horizon = horizon
        self.step_idx: int = 0
        self.current_mode: str = "ADAPTING"
        self.paused_ready: bool = False
        self.coherence: float = 85.0
        self.shadow_pressure: float = 0.0
        self.task_progress: float = 0.0
        self.whiplash_count: int = 0
        self.clean_crossings: int = 0
        self.pauses_taken: int = 0
        self.aligned_steps: int = 0
        self.collapsed: bool = False

        self._target_mode_idx: int = 0
        self._regime_ttl: int = self.rng.randint(6, 9)
        self._obs_cues: Tuple[float, ...] = self._sample_cues(clear=False)

    def _clamp(self, x: float, lo: float = 0.0, hi: float = 100.0) -> float:
        return max(lo, min(hi, x))

    def _sample_cues(self, clear: bool) -> Tuple[float, ...]:
        # In the One-Breath Pause (clear=True), perception sharpens dramatically;
        # without pausing, reactive noise can trigger false mode switches.
        noise_sd = 0.04 if clear else 0.28
        vals: List[float] = []
        for i in range(len(MODES)):
            base = 0.88 if i == self._target_mode_idx else 0.28
            vals.append(max(0.0, min(1.0, base + self.rng.gauss(0.0, noise_sd))))
        return tuple(vals)

    def get_obs(self) -> ThresholdObs:
        return ThresholdObs(
            step=self.step_idx,
            current_mode=self.current_mode,
            paused_ready=self.paused_ready,
            coherence=self.coherence,
            shadow_pressure=self.shadow_pressure,
            task_progress=self.task_progress,
            obs_mode_cues=self._obs_cues,
            whiplash_count=self.whiplash_count,
            clean_crossings=self.clean_crossings,
            collapsed=self.collapsed,
        )

    def step(self, action: str) -> ThresholdObs:
        if self.collapsed or self.step_idx >= self.horizon:
            self.step_idx += 1
            return self.get_obs()

        target_mode = MODES[self._target_mode_idx]

        if action == "PAUSE":
            # One-Breath Pause (Ch. 1): return to the Void Point
            self.pauses_taken += 1
            if self.paused_ready:
                # Shadow of Pause: Hesitation / Paralysis (pausing twice in a row)
                self.coherence = self._clamp(self.coherence - 5.0)
            elif self.current_mode == target_mode and self.shadow_pressure < 10.0:
                # Shadow of Pause: Hesitation when already aligned and shadow-free
                self.paused_ready = True
                self.coherence = self._clamp(self.coherence - 4.5)
            else:
                # Purposeful One-Breath Pause at a genuine threshold
                self.paused_ready = True
                self.shadow_pressure = self._clamp(self.shadow_pressure - 12.0)
                self.coherence = self._clamp(self.coherence + 2.5)
        else:
            chosen = action if action in MODES else self.current_mode
            if chosen != self.current_mode:
                if self.paused_ready:
                    # Clean Threshold Crossing!
                    self.clean_crossings += 1
                    self.current_mode = chosen
                    self.shadow_pressure = 0.0
                    self.coherence = self._clamp(self.coherence + 4.0)
                else:
                    # Reactive Whiplash (switched without One-Breath Pause)
                    self.whiplash_count += 1
                    self.current_mode = chosen
                    self.coherence = self._clamp(self.coherence - 14.0)
                    self.shadow_pressure = self._clamp(self.shadow_pressure + 8.0)
            self.paused_ready = False

            # Evaluate alignment with active regime
            if self.current_mode == target_mode:
                self.aligned_steps += 1
                self.task_progress = self._clamp(self.task_progress + 2.6)
                self.shadow_pressure = self._clamp(self.shadow_pressure - 6.0)
                self.coherence = self._clamp(self.coherence + 1.5)
            else:
                # Staying in wrong mode triggers its Mode-Specific Shadow
                self.shadow_pressure = self._clamp(self.shadow_pressure + 24.0)
                self.coherence = self._clamp(self.coherence - 7.5)

        if self.shadow_pressure >= 85.0:
            self.coherence = self._clamp(self.coherence - 8.0)

        if self.coherence < 10.0:
            self.collapsed = True

        # Advance regime clock
        self._regime_ttl -= 1
        if self._regime_ttl <= 0:
            # Shift to a different mode (ensuring genuine threshold transitions)
            choices = [i for i in range(len(MODES)) if i != self._target_mode_idx]
            self._target_mode_idx = self.rng.choice(choices)
            self._regime_ttl = self.rng.randint(6, 9)

        self.step_idx += 1
        self._obs_cues = self._sample_cues(clear=self.paused_ready)
        return self.get_obs()


# =============================================================================
# 2. O(1) BOUNDED THRESHOLD TRANSITION LEDGER (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class ThresholdRecord:
    step: int
    from_mode: str
    to_mode: str
    shadow_triggered: str
    clean_crossing: bool
    salience: float


class ThresholdTransitionLedger:
    """Strict O(1)-bounded ledger of threshold crossings and shadow signals."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[ThresholdRecord] = []
        self.pruned_count: int = 0

    def record(self, rec: ThresholdRecord) -> None:
        self.entries.append(rec)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda r: (r.salience, r.step))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 3. NEUROMOD THRESHOLD STRATEGIST VS. THREE BASELINES
# =============================================================================

class BaseThresholdAgent:
    name: str = "Base"

    def choose_action(self, obs: ThresholdObs) -> str:
        raise NotImplementedError

    def observe(self, prev_obs: ThresholdObs, action: str, next_obs: ThresholdObs) -> None:
        pass


class NeuroModThresholdStrategist(BaseThresholdAgent):
    """
    Operationalizes the 5-Step Threshold Protocol (`Signal -> Pause -> Notice ->
    Choice -> Return`):
      1. If `paused_ready` is True (just took the One-Breath Pause), perception
         is clear: immediately cross into the highest-scoring mode (never stall
         in Hesitation/Paralysis).
      2. If `shadow_pressure >= 18.0` (felt-sense shadow onset in current mode),
         take `"PAUSE"` to break reactive inertia and sharpen perception.
      3. Otherwise remain in `current_mode` to deliver steady progress without
         getting whipsawed by noisy cues.
      4. Maintains strict O(1) `ThresholdTransitionLedger` (max_entries=16).
    """

    name = "NeuroModThreshold"

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = ThresholdTransitionLedger(max_entries=max_entries)

    def choose_action(self, obs: ThresholdObs) -> str:
        if obs.paused_ready:
            best_idx = max(range(len(MODES)), key=lambda i: obs.obs_mode_cues[i])
            return MODES[best_idx]
        if obs.shadow_pressure >= 18.0:
            return "PAUSE"
        return obs.current_mode

    def observe(self, prev_obs: ThresholdObs, action: str, next_obs: ThresholdObs) -> None:
        if action == "PAUSE" or next_obs.current_mode != prev_obs.current_mode:
            clean = prev_obs.paused_ready and (next_obs.current_mode != prev_obs.current_mode)
            salience = 0.85 if clean else 0.45
            self.ledger.record(
                ThresholdRecord(
                    step=next_obs.step,
                    from_mode=prev_obs.current_mode,
                    to_mode=next_obs.current_mode if action != "PAUSE" else "PAUSE",
                    shadow_triggered=SHADOW_NAMES[prev_obs.current_mode],
                    clean_crossing=clean,
                    salience=salience,
                )
            )


class ReactiveSwitcherAgent(BaseThresholdAgent):
    """Baseline 1: Switches immediately on noisy cues without pausing -> Reactive Whiplash."""
    name = "ReactiveSwitcher"

    def choose_action(self, obs: ThresholdObs) -> str:
        best_idx = max(range(len(MODES)), key=lambda i: obs.obs_mode_cues[i])
        return MODES[best_idx]


class SingleModeGrooveAgent(BaseThresholdAgent):
    """Baseline 2: Stays locked in one favorite mode (GROUNDING) -> drowns in Rigidity shadow."""
    name = "SingleModeGroove"

    def choose_action(self, obs: ThresholdObs) -> str:
        return "GROUNDING"


class HesitantPauserAgent(BaseThresholdAgent):
    """Baseline 3: Falls into Ch. 1 Shadow of Hesitation/Paralysis by pausing every other beat."""
    name = "HesitantPauser"

    def choose_action(self, obs: ThresholdObs) -> str:
        if not obs.paused_ready:
            return "PAUSE"
        best_idx = max(range(len(MODES)), key=lambda i: obs.obs_mode_cues[i])
        return MODES[best_idx]


# =============================================================================
# 4. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_threshold_on_seed(
    agent: BaseThresholdAgent,
    seed: int,
    n_episodes: int = 12,
) -> Dict[str, float]:
    prog_sum = 0.0
    coh_sum = 0.0
    align_sum = 0.0
    no_whip_sum = 0.0
    surv_sum = 0.0
    clean_sum = 0.0

    for ep in range(n_episodes):
        arena = FiveModeThresholdArena(seed=seed * 100 + ep, horizon=50)
        for _ in range(arena.horizon):
            prev = arena.get_obs()
            if prev.collapsed:
                break
            act = agent.choose_action(prev)
            nxt = arena.step(act)
            agent.observe(prev, act, nxt)
        final = arena.get_obs()
        prog_sum += final.task_progress / 100.0
        coh_sum += final.coherence / 100.0
        align_sum += arena.aligned_steps / arena.horizon
        no_whip_sum += max(0.0, 1.0 - (arena.whiplash_count / 10.0))
        surv_sum += 0.0 if final.collapsed else 1.0
        clean_sum += arena.clean_crossings

    n = max(1, n_episodes)
    progress = prog_sum / n
    coherence = coh_sum / n
    alignment = align_sum / n
    whiplash_free = no_whip_sum / n
    survival = surv_sum / n

    # Composite Threshold Mastery Score in [0, 1]
    threshold_score = (
        0.30 * progress
        + 0.25 * coherence
        + 0.20 * alignment
        + 0.15 * whiplash_free
        + 0.10 * survival
    )

    out: Dict[str, float] = {
        "threshold_score": threshold_score,
        "progress": progress,
        "coherence": coherence,
        "alignment": alignment,
        "whiplash_free": whiplash_free,
        "survival": survival,
        "clean_crossings": clean_sum / n,
    }
    if isinstance(agent, NeuroModThresholdStrategist):
        out["ledger_retained"] = float(len(agent.ledger.entries))
        out["ledger_pruned"] = float(agent.ledger.pruned_count)
    return out


def run_threshold_pause_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModThreshold", lambda: NeuroModThresholdStrategist(max_entries=16)),
        ("ReactiveSwitcher",  lambda: ReactiveSwitcherAgent()),
        ("SingleModeGroove",  lambda: SingleModeGrooveAgent()),
        ("HesitantPauser",    lambda: HesitantPauserAgent()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_threshold_on_seed(fac(), seed=s, n_episodes=12))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModThreshold"]
    best_base = max(
        summary["ReactiveSwitcher"]["threshold_score"],
        summary["SingleModeGroove"]["threshold_score"],
        summary["HesitantPauser"]["threshold_score"],
    )
    passed = (
        nm["threshold_score"] >= 0.90
        and nm["threshold_score"] > best_base + 0.15
        and nm["whiplash_free"] >= 0.99
        and nm["survival"] >= 0.99
        and nm["progress"] >= 0.95
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 5. UNIT TESTS
# =============================================================================

class TestThresholdPause(unittest.TestCase):
    def test_one_breath_pause_enables_clean_five_mode_crossings(self) -> None:
        rep = run_threshold_pause_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModThreshold"]["whiplash_free"], 1.0)
        self.assertEqual(s["NeuroModThreshold"]["survival"], 1.0)
        self.assertLess(s["ReactiveSwitcher"]["whiplash_free"], 0.50)
        self.assertLess(s["SingleModeGroove"]["survival"], 0.20)
        self.assertLess(s["HesitantPauser"]["progress"], 0.70)

    def test_strict_o1_threshold_ledger_apoptosis(self) -> None:
        led = ThresholdTransitionLedger(max_entries=10)
        for i in range(44):
            led.record(ThresholdRecord(i, "ADAPTING", "GROUNDING", "DRIFT", True, 0.8))
        self.assertLessEqual(len(led.entries), 10)
        self.assertEqual(led.pruned_count, 34)


if __name__ == "__main__":
    report = run_threshold_pause_benchmark()
    print("=== NeuroMod v9.0.0 — Rung 52: One-Breath Pause & 5-Mode Threshold Switching (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = (
                f" | CleanCross={m['clean_crossings']:.1f}"
                f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
            )
        print(
            f"{name:18s} | Score={m['threshold_score']:.3f} | Prog={m['progress']:.1%} "
            f"| Coh={m['coherence']:.1%} | Align={m['alignment']:.1%} "
            f"| WhipFree={m['whiplash_free']:.1%} | Surv={m['survival']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
