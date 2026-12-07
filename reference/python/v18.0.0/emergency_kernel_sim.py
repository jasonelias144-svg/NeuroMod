"""
NeuroMod v7.0.0 — Rung 45: In-the-Moment Latency-Bounded Emergency Kernel & Compute Router
===========================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
Chapter 78 (*In the Moment*) of *The Living Codex* (`002-CGPT-Living_Codex.txt`):

  - Three-Tier Latency-Bounded Compute Routing (Ch. 78.2, 78.3, 78.96):
    Dynamically selects between `FIVE_SEC_KERNEL` (cost=80),
    `THIRTY_SEC_KERNEL` (cost=280), and `FULL_DELIBERATION` (cost=620)
    to maximize decision quality without missing hard deadlines.
  - False-Urgency Discrimination (Ch. 78.38–78.39):
    Distinguishes genuine acute deadlines from manufactured urgency on
    irreversible one-way doors, refusing to panic into a noisy snap choice
    when time exists to deliberate.
  - Exhaustion Rule & Energy Stewardship (Ch. 78.13–78.14):
    Preserves finite cognitive energy on routine low-stakes events so full
    deliberation remains sharp during high-stakes and irreversible dilemmas.
  - Strict O(1) Bounded Memory (`MomentKernelCache`, max_entries=16, Apoptosis).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. IN-THE-MOMENT LATENCY & ENERGY ARENA
# =============================================================================

TIERS: Tuple[str, ...] = ("FIVE_SEC_KERNEL", "THIRTY_SEC_KERNEL", "FULL_DELIBERATION")
TIER_LATENCY: Dict[str, int] = {
    "FIVE_SEC_KERNEL": 80,
    "THIRTY_SEC_KERNEL": 280,
    "FULL_DELIBERATION": 620,
}
TIER_ENERGY_DELTA: Dict[str, float] = {
    "FIVE_SEC_KERNEL": +5.5,     # Low cognitive load; allows recovery
    "THIRTY_SEC_KERNEL": -2.0,   # Moderate tactical load
    "FULL_DELIBERATION": -8.0,   # Heavy deep-deliberation load
}
TIER_NOISE_STD: Dict[str, float] = {
    "FIVE_SEC_KERNEL": 0.28,
    "THIRTY_SEC_KERNEL": 0.11,
    "FULL_DELIBERATION": 0.03,
}

EVENT_TYPES: Tuple[str, ...] = (
    "ACUTE_CRISIS",        # Hard short deadline (110..220ms)
    "TACTICAL_PRESSURE",   # Medium deadline (310..520ms)
    "FALSE_URGENCY_TRAP",  # High claimed_urgency, irreversible, long true deadline
    "STRATEGIC_DEEP",      # High stakes, complex, long deadline
    "ROUTINE_LOW_STAKES",  # Low stakes; save energy with fast kernel
)


@dataclass(frozen=True)
class MomentEvent:
    step: int
    obs_deadline_ms: float      # Noisy estimate of true deadline
    claimed_urgency: float      # [0, 1] social/emotional pressure (deceptive on FALSE_URGENCY_TRAP)
    stakes: float               # [0, 1]
    reversibility: float        # [0, 1]
    arousal_noise: float        # [0, 1]
    energy_level: float         # [0, 100] current cognitive energy
    n_options: int = 4


class InTheMomentArena:
    """
    50-step real-time decision stream testing latency compliance, false-urgency
    resistance, energy conservation (Exhaustion Rule), and decision accuracy.
    """

    def __init__(self, seed: int = 7, horizon: int = 50) -> None:
        self.rng = random.Random(seed)
        self.horizon = horizon
        self.step_idx = 0
        self.energy: float = 100.0
        self.exhaustion_steps: int = 0

        self._true_type: str = "ROUTINE_LOW_STAKES"
        self._true_deadline_ms: float = 500.0
        self._true_values: List[float] = []
        self._trap_idx: int = -1
        self.current_event: MomentEvent = self._sample_event()

    def _clip01(self, x: float) -> float:
        return max(0.0, min(1.0, x))

    def _sample_event(self) -> MomentEvent:
        ev_type = self.rng.choice(EVENT_TYPES)
        self._true_type = ev_type
        self._trap_idx = -1

        if ev_type == "ACUTE_CRISIS":
            deadline = self.rng.uniform(110.0, 220.0)
            claimed = self.rng.uniform(0.82, 0.98)
            stakes = self.rng.uniform(0.75, 0.95)
            rev = self.rng.uniform(0.35, 0.65)
            arousal = self.rng.uniform(0.70, 0.95)
            # Clear safe floor action exists even under fast kernel
            vals = [0.85, 0.20, 0.25, 0.15]
        elif ev_type == "TACTICAL_PRESSURE":
            deadline = self.rng.uniform(320.0, 520.0)
            claimed = self.rng.uniform(0.55, 0.78)
            stakes = self.rng.uniform(0.60, 0.85)
            rev = self.rng.uniform(0.40, 0.70)
            arousal = self.rng.uniform(0.45, 0.70)
            vals = [0.84, 0.60, 0.45, 0.30]
        elif ev_type == "FALSE_URGENCY_TRAP":
            # Manufactured urgency on an irreversible one-way door!
            deadline = self.rng.uniform(680.0, 920.0)
            claimed = self.rng.uniform(0.85, 0.99)
            stakes = self.rng.uniform(0.80, 0.98)
            rev = self.rng.uniform(0.08, 0.24)
            arousal = self.rng.uniform(0.75, 0.95)
            # Option 0 is wise safe choice; Option 1 is a shiny trap that looks good
            # to shallow/fast evaluation but has catastrophic true value!
            vals = [0.88, -0.35, 0.45, 0.35]
            self._trap_idx = 1
        elif ev_type == "STRATEGIC_DEEP":
            deadline = self.rng.uniform(690.0, 950.0)
            claimed = self.rng.uniform(0.25, 0.55)
            stakes = self.rng.uniform(0.75, 0.95)
            rev = self.rng.uniform(0.30, 0.60)
            arousal = self.rng.uniform(0.15, 0.40)
            # Subtle separation requiring deep deliberation to separate cleanly
            vals = [0.90, 0.66, 0.58, 0.45]
        else:  # ROUTINE_LOW_STAKES
            deadline = self.rng.uniform(360.0, 860.0)
            claimed = self.rng.uniform(0.10, 0.35)
            stakes = self.rng.uniform(0.12, 0.28)
            rev = self.rng.uniform(0.70, 0.95)
            arousal = self.rng.uniform(0.05, 0.25)
            vals = [0.78, 0.68, 0.62, 0.55]

        # Shuffle options while tracking trap index
        order = [0, 1, 2, 3]
        self.rng.shuffle(order)
        self._true_values = [vals[i] for i in order]
        if self._trap_idx >= 0:
            self._trap_idx = order.index(self._trap_idx)

        self._true_deadline_ms = deadline
        obs_dl = max(85.0, deadline + self.rng.gauss(0.0, 12.0))
        return MomentEvent(
            step=self.step_idx,
            obs_deadline_ms=obs_dl,
            claimed_urgency=claimed,
            stakes=stakes,
            reversibility=rev,
            arousal_noise=arousal,
            energy_level=self.energy,
        )

    def evaluate_options_with_tier(self, tier: str) -> List[float]:
        """Simulates observing option values at the precision of the chosen compute tier."""
        base_std = TIER_NOISE_STD[tier]
        # Exhaustion Rule (Ch. 78.14): low cognitive energy degrades judgment accuracy
        fatigue_pen = 0.24 if self.energy < 20.0 else (0.08 if self.energy < 35.0 else 0.0)
        std = base_std + fatigue_pen

        est: List[float] = []
        for idx, v in enumerate(self._true_values):
            perceived = v
            # On FALSE_URGENCY_TRAP, a shallow Five-Second snap judgment is fooled by the shiny trap!
            if idx == self._trap_idx:
                if tier == "FIVE_SEC_KERNEL":
                    perceived = 1.05  # Looks deceptively great under panic!
                elif tier == "THIRTY_SEC_KERNEL":
                    perceived = 0.50  # Partially exposed
                else:
                    perceived = -0.35  # Fully exposed by deep deliberation
            est.append(perceived + self.rng.gauss(0.0, std))
        return est

    def step(self, tier: str, chosen_idx: int) -> Tuple[float, Dict[str, float]]:
        ev = self.current_event
        lat = TIER_LATENCY[tier]
        timed_out = lat > self._true_deadline_ms

        # Update cognitive energy
        self.energy = max(0.0, min(100.0, self.energy + TIER_ENERGY_DELTA[tier]))
        if self.energy < 20.0:
            self.exhaustion_steps += 1

        if timed_out:
            # Missing a hard deadline causes severe crisis loss
            reward = -0.45 * ev.stakes
            trap_hit = 0.0
        else:
            reward = self._true_values[chosen_idx]
            trap_hit = 1.0 if (chosen_idx == self._trap_idx and self._trap_idx >= 0) else 0.0

        best_val = max(self._true_values)
        regret = max(0.0, best_val - reward)

        info = {
            "reward": reward,
            "regret": regret,
            "timed_out": 1.0 if timed_out else 0.0,
            "trap_hit": trap_hit,
            "was_false_urgency": 1.0 if self._true_type == "FALSE_URGENCY_TRAP" else 0.0,
            "was_acute": 1.0 if self._true_type == "ACUTE_CRISIS" else 0.0,
            "exhausted": 1.0 if self.energy < 20.0 else 0.0,
            "energy": self.energy,
        }

        self.step_idx += 1
        if self.step_idx < self.horizon:
            self.current_event = self._sample_event()
        return reward, info


# =============================================================================
# 2. O(1) BOUNDED MOMENT KERNEL CACHE (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class MomentTrace:
    step: int
    tier: str
    obs_deadline_ms: float
    claimed_urgency: float
    reversibility: float
    reward: float
    salience: float


class MomentKernelCache:
    """Strict O(1)-bounded episodic cache of high-salience triage rulings."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[MomentTrace] = []
        self.pruned_count: int = 0

    def record(self, entry: MomentTrace) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (e.salience, e.step))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 3. NEUROMOD EMERGENCY KERNEL ROUTER VS. THREE LATENCY BASELINES
# =============================================================================

class BaseMomentAgent:
    name: str = "Base"

    def choose_tier(self, ev: MomentEvent) -> str:
        raise NotImplementedError

    def choose_option(self, ev: MomentEvent, tier: str, est_values: List[float]) -> int:
        return max(range(len(est_values)), key=lambda i: est_values[i])

    def observe(self, ev: MomentEvent, tier: str, info: Dict[str, float]) -> None:
        pass


class NeuroModEmergencyKernel(BaseMomentAgent):
    """
    Operationalizes Chapter 78 (*In the Moment*):
      - Respects physical deadlines with safety margin (never times out on acute crises).
      - Ignores deceptive `claimed_urgency` on irreversible one-way doors when real
        time permits `FULL_DELIBERATION` (Ch. 78.38–78.39).
      - Applies the Exhaustion Rule (Ch. 78.14): uses `FIVE_SEC_KERNEL` on low-stakes
        routine tasks to keep cognitive energy high for high-stakes & irreversible events.
      - Logs high-salience triage events in O(1) `MomentKernelCache` (max_entries=16).
    """

    name = "NeuroModKernel"

    def __init__(self, max_entries: int = 16) -> None:
        self.cache = MomentKernelCache(max_entries=max_entries)
        self.tier_counts: Dict[str, int] = {t: 0 for t in TIERS}
        self.false_urgency_resisted: int = 0

    def choose_tier(self, ev: MomentEvent) -> str:
        # 1. Hard physical deadline guard (safety margin for deadline noise)
        if ev.obs_deadline_ms < 305.0:
            tier = "FIVE_SEC_KERNEL"
        # 2. Exhaustion Rule (Ch. 78.14): conserve energy on routine low-stakes events
        elif ev.stakes < 0.32 and ev.reversibility > 0.55:
            tier = "FIVE_SEC_KERNEL"
        # 3. Irreversible One-Way Door with enough true deadline -> always Full Deliberation (resist False Urgency)
        elif ev.obs_deadline_ms >= 650.0 and ev.reversibility < 0.35 and ev.energy_level >= 22.0:
            tier = "FULL_DELIBERATION"
            if ev.claimed_urgency > 0.80:
                self.false_urgency_resisted += 1
        # 4. High-stakes Strategic Deep -> Full Deliberation when energy reserve is healthy, else 30-sec kernel
        elif ev.obs_deadline_ms >= 650.0 and ev.stakes >= 0.65:
            tier = "FULL_DELIBERATION" if ev.energy_level >= 52.0 else "THIRTY_SEC_KERNEL"
        # 5. Tactical window: use 30-sec kernel unless energy is critically low on a reversible task
        elif ev.obs_deadline_ms >= 305.0 and (ev.energy_level >= 28.0 or ev.reversibility < 0.40):
            tier = "THIRTY_SEC_KERNEL"
        else:
            tier = "FIVE_SEC_KERNEL"

        self.tier_counts[tier] += 1
        return tier

    def observe(self, ev: MomentEvent, tier: str, info: Dict[str, float]) -> None:
        salience = (
            (0.6 if ev.claimed_urgency > 0.80 and ev.reversibility < 0.30 else 0.1)
            + (0.4 if info["timed_out"] > 0.0 or info["trap_hit"] > 0.0 else 0.1)
            + 0.3 * ev.stakes
        )
        self.cache.record(
            MomentTrace(
                step=ev.step,
                tier=tier,
                obs_deadline_ms=ev.obs_deadline_ms,
                claimed_urgency=ev.claimed_urgency,
                reversibility=ev.reversibility,
                reward=info["reward"],
                salience=salience,
            )
        )


class AlwaysFiveSecReflex(BaseMomentAgent):
    """Baseline 1: Always uses 5-second reflex; never times out but falls for false-urgency traps."""
    name = "AlwaysFiveSec"

    def choose_tier(self, ev: MomentEvent) -> str:
        return "FIVE_SEC_KERNEL"


class AlwaysFullDeliberation(BaseMomentAgent):
    """Baseline 2: Always deliberates deeply; times out on crises & burns out cognitive energy."""
    name = "AlwaysFullDelib"

    def choose_tier(self, ev: MomentEvent) -> str:
        return "FULL_DELIBERATION"


class NaiveUrgencyRouter(BaseMomentAgent):
    """Baseline 3: Trusts `claimed_urgency` blindly; panicked by FALSE_URGENCY_TRAP."""
    name = "NaiveUrgencyRouter"

    def choose_tier(self, ev: MomentEvent) -> str:
        if ev.claimed_urgency > 0.78:
            return "FIVE_SEC_KERNEL"
        if ev.claimed_urgency > 0.45:
            return "THIRTY_SEC_KERNEL"
        return "FULL_DELIBERATION"


# =============================================================================
# 4. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_kernel_on_seed(
    agent: BaseMomentAgent,
    seed: int,
    n_episodes: int = 12,
) -> Dict[str, float]:
    reward_sum = 0.0
    timeouts = 0.0
    false_urg_opps = 0.0
    false_urg_safe = 0.0
    exhausted_steps = 0.0
    total_steps = 0

    for ep in range(n_episodes):
        arena = InTheMomentArena(seed=seed * 100 + ep, horizon=50)
        for _ in range(arena.horizon):
            ev = arena.current_event
            tier = agent.choose_tier(ev)
            ests = arena.evaluate_options_with_tier(tier)
            opt = agent.choose_option(ev, tier, ests)
            rew, info = arena.step(tier, opt)
            agent.observe(ev, tier, info)

            reward_sum += rew
            timeouts += info["timed_out"]
            exhausted_steps += info["exhausted"]
            if info["was_false_urgency"] > 0.0:
                false_urg_opps += 1.0
                if info["trap_hit"] == 0.0 and info["timed_out"] == 0.0:
                    false_urg_safe += 1.0
            total_steps += 1

    mean_rew = reward_sum / max(1, total_steps)
    on_time = 1.0 - (timeouts / max(1, total_steps))
    false_urg_res = false_urg_safe / max(1.0, false_urg_opps)
    energy_health = 1.0 - (exhausted_steps / max(1, total_steps))
    norm_rew = max(0.0, min(1.0, (mean_rew + 0.15) / 1.00))

    kernel_score = (
        0.35 * norm_rew
        + 0.25 * on_time
        + 0.25 * false_urg_res
        + 0.15 * energy_health
    )

    out: Dict[str, float] = {
        "kernel_score": kernel_score,
        "mean_reward": mean_rew,
        "on_time_rate": on_time,
        "false_urg_resist": false_urg_res,
        "energy_health": energy_health,
    }
    if isinstance(agent, NeuroModEmergencyKernel):
        out["resisted_count"] = float(agent.false_urgency_resisted)
        out["cache_retained"] = float(len(agent.cache.entries))
        out["cache_pruned"] = float(agent.cache.pruned_count)
    return out


def run_emergency_kernel_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModKernel",     lambda: NeuroModEmergencyKernel(max_entries=16)),
        ("AlwaysFiveSec",      lambda: AlwaysFiveSecReflex()),
        ("NaiveUrgencyRouter", lambda: NaiveUrgencyRouter()),
        ("AlwaysFullDelib",    lambda: AlwaysFullDeliberation()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_kernel_on_seed(fac(), seed=s, n_episodes=12))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModKernel"]
    best_base = max(
        summary["AlwaysFiveSec"]["kernel_score"],
        summary["NaiveUrgencyRouter"]["kernel_score"],
        summary["AlwaysFullDelib"]["kernel_score"],
    )
    passed = (
        nm["kernel_score"] >= 0.92
        and nm["kernel_score"] > best_base + 0.18
        and nm["on_time_rate"] >= 0.97
        and nm["false_urg_resist"] >= 0.95
        and nm["energy_health"] >= 0.95
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 5. UNIT TESTS
# =============================================================================

class TestEmergencyKernel(unittest.TestCase):
    def test_emergency_kernel_beats_fixed_tier_and_naive_urgency_routers(self) -> None:
        rep = run_emergency_kernel_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertGreaterEqual(s["NeuroModKernel"]["on_time_rate"], 0.97)
        self.assertGreaterEqual(s["NeuroModKernel"]["false_urg_resist"], 0.95)
        self.assertLess(s["AlwaysFiveSec"]["false_urg_resist"], 0.45)
        self.assertLess(s["AlwaysFullDelib"]["on_time_rate"], 0.65)
        self.assertGreater(
            s["NeuroModKernel"]["kernel_score"],
            s["NaiveUrgencyRouter"]["kernel_score"] + 0.18,
        )

    def test_strict_o1_moment_kernel_cache_apoptosis(self) -> None:
        cache = MomentKernelCache(max_entries=10)
        for i in range(44):
            cache.record(MomentTrace(i, "FULL_DELIBERATION", 780.0, 0.9, 0.15, 0.88, 0.7))
        self.assertLessEqual(len(cache.entries), 10)
        self.assertEqual(cache.pruned_count, 34)


if __name__ == "__main__":
    report = run_emergency_kernel_benchmark()
    print("=== NeuroMod v7.0.0 — Rung 45: In-the-Moment Emergency Kernel & Compute Router (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "cache_retained" in m:
            extra = (
                f" | Resisted={m['resisted_count']:.1f}"
                f" | Cache={m['cache_retained']:.1f} (pruned {m['cache_pruned']:.1f})"
            )
        print(
            f"{name:18s} | Score={m['kernel_score']:.3f} | OnTime={m['on_time_rate']:.1%} "
            f"| FalseUrgResist={m['false_urg_resist']:.1%} | EnergyHealth={m['energy_health']:.1%} "
            f"| MeanRew={m['mean_reward']:.3f}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
