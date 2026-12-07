from __future__ import annotations

import unittest
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from continuous_pomdp_cartpole import (
    ContinuousRBFNeurogenicBackend,
    PartiallyObservableCartPoleEnv,
    TemporalWorkingMemoryOrder2,
)
from fractal_hardened import ThreadSafeScratchpad
from fractal_ummi_v2 import Budget, DownwardPriors, Manifest, Request, Response, UMMIModule
from order1_substrate import SwappableOrder1Module


# =============================================================================
# 1. NON-STATIONARY CONTINUOUS CART-POLE (Sudden Actuator Polarity Inversion)
# =============================================================================

class RegimeShiftCartPoleEnv(PartiallyObservableCartPoleEnv):
    """
    Continuous-state POMDP Cart-Pole (velocities hidden) with switchable physics regimes:
      - `actuator_polarity = +1.0` (Regime A: normal controls)
      - `actuator_polarity = -1.0` (Regime B: inverted controls)
    Tests continual learning and catastrophic forgetting in continuous control.
    """

    def __init__(
        self,
        hide_velocities: bool = True,
        max_steps: int = 200,
        actuator_polarity: float = 1.0,
        seed: int = 19,
    ) -> None:
        super().__init__(hide_velocities=hide_velocities, max_steps=max_steps, seed=seed)
        self.actuator_polarity = actuator_polarity

    def step(self, action_idx: int) -> Tuple[Tuple[float, ...], float, bool, Dict[str, Any]]:
        effective_action = action_idx if self.actuator_polarity > 0 else (1 - action_idx)
        return super().step(effective_action)


# =============================================================================
# 2. ORDER-3 NEUROMODULATORY MOTOR-COLONY CONTROLLER (Zero Catastrophic Forgetting)
# =============================================================================

@dataclass
class MotorColony:
    colony_id: str
    o2_module: TemporalWorkingMemoryOrder2
    policy: ContinuousRBFNeurogenicBackend
    frozen: bool = False
    peak_mean_steps: float = 0.0
    pruned_neurons: int = 0


class Order3MotorColonyController(UMMIModule):
    """
    Order-3 Neuromodulatory Executive Controller over continuous Order-2/Order-1 motor colonies:
      - Starts with a single motor colony (`colony-0`, grown from 1 RBF stem cell).
      - Mastery-Triggered Auto-Consolidation: once a learning colony achieves sustained
        mastery (8-episode rolling mean >= `mastery_threshold`), Order-3 automatically
        prunes dead RBF neurons (apoptosis) and freezes its weights, preventing both
        late-stage SARSA drift and unrestricted neuron growth.
      - Regime-Shift Detection & Reuse-Before-Spawn: when a consolidated (frozen) colony
        suffers an abrupt collapse (2 consecutive episodes < 45 steps):
          1. Probes all other frozen colonies first (reuse-before-spawn prevents colony bloat).
          2. Only spawns a new Order-2/Order-1 stem colony if no existing colony handles the regime.
    """

    def __init__(
        self,
        module_id: str,
        scratchpad: ThreadSafeScratchpad,
        max_colonies: int = 4,
        mastery_threshold: float = 190.0,
        prune_threshold: float = 15.0,
        seed: int = 19,
    ) -> None:
        manifest = Manifest(
            id=module_id,
            order=3,
            capabilities=["continuous_working_memory", "regime_shift_adaptation", "order3_motor_colony"],
            median_ms=4,
            relative_cost=0.2,
        )
        super().__init__(manifest, scratchpad)
        self.max_colonies = max_colonies
        self.mastery_threshold = mastery_threshold
        self.prune_threshold = prune_threshold
        self._seed = seed
        self.colonies: List[MotorColony] = []
        self.active_idx: int = 0
        self._recent_steps: List[int] = []
        self._probe_queue: List[int] = []
        self._probing_idx: Optional[int] = None
        self.spawn_events: int = 0
        self.reuse_events: int = 0
        self.consolidation_events: int = 0
        self._spawn_colony()

    def _spawn_colony(self) -> MotorColony:
        idx = len(self.colonies)
        policy = ContinuousRBFNeurogenicBackend(
            scales=(1.5, 1.5, 0.10, 1.0),
            sigma=0.55,
            spawn_threshold=0.58,
            alpha=0.25,
            lam=0.80,
            max_neurons=100,
            seed=self._seed + idx * 17,
        )
        o1 = SwappableOrder1Module(f"rbf-o1-{idx}", ["cartpole"], self.scratchpad, policy)
        o2 = TemporalWorkingMemoryOrder2(f"temporal-wm-o2-{idx}", o1, self.scratchpad)
        colony = MotorColony(colony_id=f"colony-{idx}", o2_module=o2, policy=policy)
        self.colonies.append(colony)
        self.active_idx = idx
        self._recent_steps.clear()
        return colony

    @property
    def active_colony(self) -> MotorColony:
        return self.colonies[self.active_idx]

    def consolidate_active_colony(self, prune_threshold: Optional[float] = None) -> int:
        c = self.active_colony
        if c.frozen:
            return 0
        thr = self.prune_threshold if prune_threshold is None else prune_threshold
        pruned = c.policy.prune_dead_neurons(min_total_activation=thr)
        c.pruned_neurons += pruned
        c.frozen = True
        self.consolidation_events += 1
        return pruned

    def observe_episode_steps(self, steps: int) -> str:
        """
        Upward performance signal after each episode. Returns one of:
          "ok", "consolidated", "probing", "reused", "spawned"
        """
        # 1. If probing a previously frozen colony, check if it masters this regime
        if self._probing_idx is not None:
            if steps >= 150:
                self.active_idx = self._probing_idx
                self._probing_idx = None
                self._probe_queue.clear()
                self._recent_steps = [steps]
                self.reuse_events += 1
                return "reused"
            # Probe failed -> try next frozen colony, or spawn a fresh one
            if self._probe_queue:
                self._probing_idx = self._probe_queue.pop(0)
                self.active_idx = self._probing_idx
                return "probing"
            self._probing_idx = None
            if len(self.colonies) < self.max_colonies:
                self._spawn_colony()
                self.spawn_events += 1
                return "spawned"
            return "ok"

        self._recent_steps.append(steps)
        if len(self._recent_steps) > 8:
            self._recent_steps.pop(0)
        mean_recent = sum(self._recent_steps) / len(self._recent_steps)
        if mean_recent > self.active_colony.peak_mean_steps:
            self.active_colony.peak_mean_steps = mean_recent

        # 2. Mastery-triggered auto-consolidation (locks peak weights + prunes dead RBF units)
        if (
            not self.active_colony.frozen
            and len(self._recent_steps) >= 8
            and mean_recent >= self.mastery_threshold
        ):
            self.consolidate_active_colony()
            return "consolidated"

        # 3. Regime-shift detection ONLY on consolidated (frozen) colonies
        if (
            self.active_colony.frozen
            and len(self._recent_steps) >= 2
            and sum(self._recent_steps[-2:]) / 2.0 < 45.0
        ):
            # Reuse-before-spawn: probe all other frozen colonies first
            candidates = [i for i in range(len(self.colonies)) if i != self.active_idx]
            if candidates:
                self._probe_queue = candidates[1:]
                self._probing_idx = candidates[0]
                self.active_idx = self._probing_idx
                return "probing"
            if len(self.colonies) < self.max_colonies:
                self._spawn_colony()
                self.spawn_events += 1
                return "spawned"
        return "ok"

    def invoke(self, req: Request) -> Response:
        return self.active_colony.o2_module.invoke(
            Request(
                req.task,
                req.payload,
                req.scratchpad_ref,
                req.budget.slice_for_child(0.95),
                req.priors.for_child(temp_decay=1.0),
            )
        )


# =============================================================================
# 3. CONTINUAL-LEARNING BENCHMARK (Single Colony vs. Order-3 Motor Colony Pool)
# =============================================================================

@dataclass(frozen=True)
class RegimeShiftReport:
    name: str
    regime_a_mastery: int
    regime_b_shock: float
    regime_b_recovery: int
    regime_a_retention_after_b: int
    colonies_total: int
    spawn_events: int
    reuse_events: int
    total_neurons_active: int
    total_neurons_pruned: int


def _run_episode(
    agent: UMMIModule,
    policy: Optional[ContinuousRBFNeurogenicBackend],
    env: RegimeShiftCartPoleEnv,
    sb: ThreadSafeScratchpad,
    eps: float,
    learn: bool,
    deterministic: bool = False,
) -> int:
    obs = env.reset(deterministic=deterministic)
    ep_ref = sb.create()
    if policy is not None:
        policy.reset_episode()

    def _sel(o: Tuple[float, ...]) -> Tuple[int, Tuple[float, ...]]:
        res = agent.invoke(
            Request(
                "choose_action",
                {"state": o},
                ep_ref,
                Budget(agent.manifest.order, 4000, 200),
                DownwardPriors(exploration_temp=eps),
            )
        )
        return int(res.output["action_idx"]), tuple(res.output.get("effective_state", o))

    a, eff = _sel(obs)
    done = False
    steps = 0
    while not done:
        nobs, r, done, info = env.step(a)
        steps = int(info["steps"])
        if done:
            if learn and policy is not None:
                policy.observe_transition(eff, a, r, eff, None, True)
        else:
            na, neff = _sel(nobs)
            if learn and policy is not None:
                policy.observe_transition(eff, a, r, neff, na, False)
            a, eff = na, neff
    return steps


def run_single_colony_forgetting_baseline(episodes_per_phase: int = 240, seed: int = 19) -> RegimeShiftReport:
    sb = ThreadSafeScratchpad()
    env = RegimeShiftCartPoleEnv(hide_velocities=True, max_steps=200, actuator_polarity=1.0, seed=seed)
    policy = ContinuousRBFNeurogenicBackend(
        scales=(1.5, 1.5, 0.10, 1.0), sigma=0.55, spawn_threshold=0.58, alpha=0.25, lam=0.80, max_neurons=100, seed=seed
    )
    o2 = TemporalWorkingMemoryOrder2("single-o2", SwappableOrder1Module("o1", ["cartpole"], sb, policy), sb)

    # Phase 1: Regime A (+1.0)
    for ep in range(episodes_per_phase):
        frac = ep / max(1, episodes_per_phase - 1)
        eps = max(0.02, 0.35 * (1.0 - frac / 0.75)) if frac < 0.75 else 0.02
        _run_episode(o2, policy, env, sb, eps=eps, learn=True)
    mastery_a = _run_episode(o2, policy, env, sb, eps=0.0, learn=False, deterministic=True)

    # Phase 2: Regime B (-1.0 inverted controls) -> overwrites single colony's weights!
    env.actuator_polarity = -1.0
    shock_scores: List[int] = []
    for ep in range(episodes_per_phase):
        frac = ep / max(1, episodes_per_phase - 1)
        eps = max(0.02, 0.35 * (1.0 - frac / 0.75)) if frac < 0.75 else 0.02
        st = _run_episode(o2, policy, env, sb, eps=eps, learn=True)
        if ep < 5:
            shock_scores.append(st)
    recovery_b = _run_episode(o2, policy, env, sb, eps=0.0, learn=False, deterministic=True)

    # Phase 3: Return to Regime A (+1.0) -> catastrophic forgetting check (zero-shot)!
    env.actuator_polarity = 1.0
    retention_a = _run_episode(o2, policy, env, sb, eps=0.0, learn=False, deterministic=True)

    return RegimeShiftReport(
        name="Single Colony O2+O1",
        regime_a_mastery=mastery_a,
        regime_b_shock=round(sum(shock_scores) / max(1, len(shock_scores)), 1),
        regime_b_recovery=recovery_b,
        regime_a_retention_after_b=retention_a,
        colonies_total=1,
        spawn_events=0,
        reuse_events=0,
        total_neurons_active=len(policy.neurons),
        total_neurons_pruned=0,
    )


def run_order3_continual_control(episodes_per_phase: int = 240, seed: int = 19) -> RegimeShiftReport:
    sb = ThreadSafeScratchpad()
    env = RegimeShiftCartPoleEnv(hide_velocities=True, max_steps=200, actuator_polarity=1.0, seed=seed)
    o3 = Order3MotorColonyController("o3-motor-pool", sb, max_colonies=4, seed=seed)

    # Phase 1: Regime A (+1.0) -> learns and auto-consolidates on sustained mastery
    for ep in range(episodes_per_phase):
        c = o3.active_colony
        if c.frozen:
            eps = 0.0
        else:
            frac = ep / max(1, episodes_per_phase - 1)
            eps = max(0.02, 0.35 * (1.0 - frac / 0.75)) if frac < 0.75 else 0.02
        st = _run_episode(o3, c.policy, env, sb, eps=eps, learn=(not c.frozen))
        o3.observe_episode_steps(st)
    o3.consolidate_active_colony()
    mastery_a = _run_episode(o3, o3.active_colony.policy, env, sb, eps=0.0, learn=False, deterministic=True)

    # Phase 2: Regime B (-1.0 inverted controls) -> detects shift, spawns colony-1, auto-consolidates
    env.actuator_polarity = -1.0
    shock_scores: List[int] = []
    phase2_ep = 0
    for ep in range(episodes_per_phase + 5):
        c = o3.active_colony
        if c.frozen:
            eps = 0.0
        else:
            frac = phase2_ep / max(1, episodes_per_phase - 1)
            eps = max(0.02, 0.35 * (1.0 - frac / 0.75)) if frac < 0.75 else 0.02
            phase2_ep += 1
        st = _run_episode(o3, c.policy, env, sb, eps=eps, learn=(not c.frozen))
        if ep < 5:
            shock_scores.append(st)
        o3.observe_episode_steps(st)
    o3.consolidate_active_colony()
    recovery_b = _run_episode(o3, o3.active_colony.policy, env, sb, eps=0.0, learn=False, deterministic=True)

    # Phase 3: Return to Regime A (+1.0) -> Order-3 probes & reuses frozen colony-0 with ZERO training!
    env.actuator_polarity = 1.0
    for _ in range(4):
        st = _run_episode(o3, o3.active_colony.policy, env, sb, eps=0.0, learn=False, deterministic=True)
        ev = o3.observe_episode_steps(st)
        if ev == "reused":
            break
    retention_a = _run_episode(o3, o3.active_colony.policy, env, sb, eps=0.0, learn=False, deterministic=True)

    return RegimeShiftReport(
        name="Order-3 Motor Colony Pool",
        regime_a_mastery=mastery_a,
        regime_b_shock=round(sum(shock_scores) / max(1, len(shock_scores)), 1),
        regime_b_recovery=recovery_b,
        regime_a_retention_after_b=retention_a,
        colonies_total=len(o3.colonies),
        spawn_events=o3.spawn_events,
        reuse_events=o3.reuse_events,
        total_neurons_active=sum(len(c.policy.neurons) for c in o3.colonies),
        total_neurons_pruned=sum(c.pruned_neurons for c in o3.colonies),
    )


# =============================================================================
# 4. UNIT TESTS: SINGLE COLONY FORGETS; ORDER-3 ADAPTS, PRUNES & REUSES ZERO-SHOT
# =============================================================================

class TestContinuousRegimeShift(unittest.TestCase):
    def test_single_colony_suffers_catastrophic_forgetting_on_regime_return(self) -> None:
        rep = run_single_colony_forgetting_baseline(episodes_per_phase=240, seed=19)
        self.assertEqual(rep.regime_a_mastery, 200)
        self.assertLess(rep.regime_a_retention_after_b, 50)

    def test_order3_colony_controller_adapts_prunes_and_reuses_without_forgetting(self) -> None:
        rep = run_order3_continual_control(episodes_per_phase=240, seed=19)
        self.assertEqual(rep.regime_a_mastery, 200)
        self.assertLess(rep.regime_b_shock, 50.0)
        self.assertGreaterEqual(rep.regime_b_recovery, 150)
        self.assertEqual(rep.regime_a_retention_after_b, rep.regime_a_mastery)
        # Spawned 1 new colony for Regime B, then REUSED colony-0 on return to Regime A (no unrestricted growth!)
        self.assertEqual(rep.colonies_total, 2)
        self.assertEqual(rep.spawn_events, 1)
        self.assertEqual(rep.reuse_events, 1)
        self.assertGreater(rep.total_neurons_pruned, 0)


if __name__ == "__main__":
    r_single = run_single_colony_forgetting_baseline(episodes_per_phase=240, seed=19)
    r_o3 = run_order3_continual_control(episodes_per_phase=240, seed=19)

    print("=== Rung 7: Continuous Physics Shift (Regime A -> Inverted Regime B -> Return to A) ===")
    for r in (r_single, r_o3):
        print(
            f"{r.name:26s} | A={r.regime_a_mastery:3d} -> B_shock={r.regime_b_shock:4.1f} -> "
            f"B_rec={r.regime_b_recovery:3d} -> A_retain={r.regime_a_retention_after_b:3d} | "
            f"colonies={r.colonies_total} (spawn={r.spawn_events}, reuse={r.reuse_events}) | "
            f"neurons={r.total_neurons_active} (pruned={r.total_neurons_pruned})"
        )
