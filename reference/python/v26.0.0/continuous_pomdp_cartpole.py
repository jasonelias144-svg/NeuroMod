from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from fractal_hardened import ThreadSafeScratchpad
from fractal_ummi_v2 import Budget, DownwardPriors, Manifest, Request, Response, UMMIModule
from order1_substrate import BackendProfile, BackendResult, SwappableOrder1Module


# =============================================================================
# 1. PARTIALLY OBSERVABLE CONTINUOUS CART-POLE (Barto, Sutton & Anderson Physics)
# =============================================================================

class PartiallyObservableCartPoleEnv:
    """
    Standard continuous-physics Cart-Pole (tau=0.02s, max_steps=200), made harder
    by masking velocities (`hide_velocities=True`) so only `(x, theta)` are observed:
      - True state: (x, x_dot, theta, theta_dot)
      - Masked obs: (x, theta)  [non-Markovian continuous POMDP]
      - Actions: 0 = PUSH_LEFT (-10N), 1 = PUSH_RIGHT (+10N)
      - Mastery: balancing the pole upright for 200 consecutive steps.
    """

    GRAVITY = 9.8
    MASSCART = 1.0
    MASSPOLE = 0.1
    TOTAL_MASS = MASSCART + MASSPOLE
    LENGTH = 0.5  # half-pole length
    POLEMASS_LENGTH = MASSPOLE * LENGTH
    FORCE_MAG = 10.0
    TAU = 0.02
    THETA_THRESHOLD = 12.0 * 2.0 * math.pi / 360.0  # ~0.20944 rad
    X_THRESHOLD = 2.4

    def __init__(self, hide_velocities: bool = True, max_steps: int = 200, seed: int = 42) -> None:
        self.hide_velocities = hide_velocities
        self.max_steps = max_steps
        self._rng = random.Random(seed)
        self.state: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self.steps = 0

    def _obs(self) -> Tuple[float, ...]:
        x, x_dot, theta, theta_dot = self.state
        if self.hide_velocities:
            return (x, theta)
        return (x, x_dot, theta, theta_dot)

    def reset(self, deterministic: bool = False) -> Tuple[float, ...]:
        self.steps = 0
        if deterministic:
            self.state = (0.0, 0.0, 0.03, 0.0)
        else:
            self.state = (
                self._rng.uniform(-0.05, 0.05),
                self._rng.uniform(-0.05, 0.05),
                self._rng.uniform(-0.05, 0.05),
                self._rng.uniform(-0.05, 0.05),
            )
        return self._obs()

    def step(self, action_idx: int) -> Tuple[Tuple[float, ...], float, bool, Dict[str, Any]]:
        x, x_dot, theta, theta_dot = self.state
        force = self.FORCE_MAG if action_idx == 1 else -self.FORCE_MAG
        costheta = math.cos(theta)
        sintheta = math.sin(theta)

        temp = (force + self.POLEMASS_LENGTH * theta_dot * theta_dot * sintheta) / self.TOTAL_MASS
        thetaacc = (self.GRAVITY * sintheta - costheta * temp) / (
            self.LENGTH * (4.0 / 3.0 - self.MASSPOLE * costheta * costheta / self.TOTAL_MASS)
        )
        xacc = temp - self.POLEMASS_LENGTH * thetaacc * costheta / self.TOTAL_MASS

        x = x + self.TAU * x_dot
        x_dot = x_dot + self.TAU * xacc
        theta = theta + self.TAU * theta_dot
        theta_dot = theta_dot + self.TAU * thetaacc
        self.state = (x, x_dot, theta, theta_dot)
        self.steps += 1

        failed = abs(x) > self.X_THRESHOLD or abs(theta) > self.THETA_THRESHOLD
        done = failed or self.steps >= self.max_steps
        reward = -5.0 if failed else 1.0
        return self._obs(), reward, done, {"failed": failed, "steps": self.steps}


# =============================================================================
# 2. ORDER-1 CONTINUOUS RBF NEUROGENIC NETWORK (Growing & Pruning Receptive Fields)
# =============================================================================

@dataclass
class RBFNeuron:
    neuron_id: str
    center: Tuple[float, ...]
    weights: List[float] = field(default_factory=lambda: [0.0, 0.0])
    traces: List[float] = field(default_factory=lambda: [0.0, 0.0])
    total_activation: float = 0.0
    is_stem: bool = False


class ContinuousRBFNeurogenicBackend:
    """
    Zero-dependency Continuous-State Neurogenic RL Network (Order-1):
      - Starts from a single neural stem cell at the normalized origin.
      - Computes Gaussian radial basis activations phi_i(s) over continuous inputs.
      - Differentiates (spawns) new RBF neurons whenever max_i phi_i(s) < spawn_threshold.
      - Trains online via Semi-Gradient SARSA(lambda) with replacing traces.
      - Supports activity-dependent apoptosis (`prune_dead_neurons`) to strip low-use
        peripheral neurons without degrading control performance.
    """

    def __init__(
        self,
        scales: Tuple[float, ...],
        sigma: float = 0.55,
        spawn_threshold: float = 0.58,
        alpha: float = 0.25,
        gamma: float = 0.98,
        lam: float = 0.80,
        max_neurons: int = 100,
        seed: int = 42,
    ) -> None:
        self.profile = BackendProfile(
            provider="neurogenic_rbf",
            model_name="continuous-rbf-sarsa",
            tier="lightweight",
            median_ms=2,
            relative_cost=0.1,
        )
        self.scales = scales
        self.sigma = sigma
        self._two_sigma_sq = 2.0 * sigma * sigma
        self.spawn_threshold = spawn_threshold
        self.alpha = alpha
        self.gamma = gamma
        self.lam = lam
        self.max_neurons = max_neurons
        self._rng = random.Random(seed)
        self._next_id = 1
        self.neurons: List[RBFNeuron] = [
            RBFNeuron(
                neuron_id="rbf-stem-0",
                center=tuple(0.0 for _ in scales),
                weights=[0.0, 0.0],
                traces=[0.0, 0.0],
                is_stem=True,
            )
        ]

    def _normalize(self, state: Tuple[float, ...]) -> Tuple[float, ...]:
        return tuple(max(-3.0, min(3.0, v / s)) for v, s in zip(state, self.scales))

    def _activations(self, norm_s: Tuple[float, ...], allow_spawn: bool = True) -> List[float]:
        acts: List[float] = []
        max_act = 0.0
        for n in self.neurons:
            d2 = sum((a - b) * (a - b) for a, b in zip(norm_s, n.center))
            phi = math.exp(-d2 / self._two_sigma_sq)
            acts.append(phi)
            if phi > max_act:
                max_act = phi

        if allow_spawn and max_act < self.spawn_threshold and len(self.neurons) < self.max_neurons:
            new_n = RBFNeuron(
                neuron_id=f"rbf-{self._next_id}",
                center=norm_s,
                weights=[0.0, 0.0],
                traces=[0.0, 0.0],
            )
            self._next_id += 1
            self.neurons.append(new_n)
            acts.append(1.0)

        total = sum(acts) + 1e-8
        return [a / total for a in acts]

    def q_values(self, state: Tuple[float, ...], allow_spawn: bool = False) -> Tuple[List[float], List[float]]:
        norm_s = self._normalize(state)
        phi = self._activations(norm_s, allow_spawn=allow_spawn)
        q0 = 0.0
        q1 = 0.0
        for p, n in zip(phi, self.neurons):
            q0 += p * n.weights[0]
            q1 += p * n.weights[1]
        return [q0, q1], phi

    def reset_episode(self) -> None:
        for n in self.neurons:
            n.traces[0] = 0.0
            n.traces[1] = 0.0

    def observe_transition(
        self,
        state: Tuple[float, ...],
        action: int,
        reward: float,
        next_state: Tuple[float, ...],
        next_action: Optional[int],
        done: bool,
    ) -> None:
        q_cur, phi_cur = self.q_values(state, allow_spawn=True)
        for p, n in zip(phi_cur, self.neurons):
            n.total_activation += p
            n.traces[0] *= self.gamma * self.lam
            n.traces[1] *= self.gamma * self.lam
            if p > 0.01:
                n.traces[action] = min(1.0, n.traces[action] + p)

        if done or next_action is None:
            target = reward
        else:
            q_next, _ = self.q_values(next_state, allow_spawn=False)
            target = reward + self.gamma * q_next[next_action]

        td_err = target - q_cur[action]
        for n in self.neurons:
            if n.traces[0] > 1e-4:
                n.weights[0] += self.alpha * td_err * n.traces[0]
            if n.traces[1] > 1e-4:
                n.weights[1] += self.alpha * td_err * n.traces[1]

    def prune_dead_neurons(self, min_total_activation: float = 15.0) -> int:
        before = len(self.neurons)
        self.neurons = [
            n for n in self.neurons if n.is_stem or n.total_activation >= min_total_activation
        ]
        return before - len(self.neurons)

    def generate(self, req: Request, scratchpad: ThreadSafeScratchpad) -> BackendResult:
        state = tuple(float(v) for v in req.payload["state"])
        eps = float(req.priors.exploration_temp)
        q, _ = self.q_values(state, allow_spawn=(eps > 0.0))
        if self._rng.random() < eps:
            action = self._rng.choice([0, 1])
            conf = 0.5
        else:
            if abs(q[1] - q[0]) < 1e-9:
                action = self._rng.choice([0, 1])
            else:
                action = 1 if q[1] > q[0] else 0
            conf = min(0.99, max(0.5, 0.5 + 0.1 * abs(q[1] - q[0])))
        return BackendResult({"action_idx": action, "q_values": q}, conf, 1)


# =============================================================================
# 3. ORDER-2 TEMPORAL WORKING-MEMORY LAYER (Continuous Velocity Inference)
# =============================================================================

class TemporalWorkingMemoryOrder2(UMMIModule):
    """
    Order-2 continuous working-memory module:
      - Receives masked 2D observations `(x, theta)` with hidden velocities.
      - Stores `(x_{t-1}, theta_{t-1})` in the per-episode scratchpad and infers
        continuous velocities `(x_dot_hat, theta_dot_hat) = (obs_t - obs_{t-1}) / tau`.
      - Passes the reconstructed 4D Markov state `(x, x_dot_hat, theta, theta_dot_hat)`
        down to Order-1's Continuous RBF Neurogenic Network.
    """

    def __init__(
        self,
        module_id: str,
        child: UMMIModule,
        scratchpad: ThreadSafeScratchpad,
        tau: float = 0.02,
    ) -> None:
        manifest = Manifest(
            id=module_id,
            order=child.manifest.order + 1,
            capabilities=sorted(set(child.manifest.capabilities) | {"continuous_working_memory", "velocity_inference"}),
            median_ms=child.manifest.median_ms + 1,
            relative_cost=child.manifest.relative_cost,
        )
        super().__init__(manifest, scratchpad)
        self._child = child
        self.tau = tau

    def reconstruct_state(self, raw_obs: Tuple[float, ...], scratchpad_ref: str) -> Tuple[float, float, float, float]:
        x, theta = raw_obs[0], raw_obs[1]
        prev = self.scratchpad.read(scratchpad_ref, "prev_pos_obs")
        if prev is None:
            x_dot_hat, theta_dot_hat = 0.0, 0.0
        else:
            x_dot_hat = (x - prev[0]) / self.tau
            theta_dot_hat = (theta - prev[1]) / self.tau
        self.scratchpad.write(scratchpad_ref, "prev_pos_obs", (x, theta))
        return (x, x_dot_hat, theta, theta_dot_hat)

    def invoke(self, req: Request) -> Response:
        raw_obs = tuple(float(v) for v in req.payload["state"])
        aug_state = self.reconstruct_state(raw_obs, req.scratchpad_ref)
        child_payload = {**req.payload, "state": aug_state}
        res = self._child.invoke(
            Request(
                req.task,
                child_payload,
                req.scratchpad_ref,
                req.budget.slice_for_child(0.9),
                req.priors.for_child(),
            )
        )
        res.output["effective_state"] = aug_state
        return res


# =============================================================================
# 4. BENCHMARK RUNNER (Stateless O1 vs. Order-2 Temporal WM + Continuous RBF O1)
# =============================================================================

@dataclass(frozen=True)
class ContinuousCartPoleReport:
    name: str
    late_mean_steps: float
    greedy_steps: int
    neurons_grown: int
    neurons_pruned: int
    post_prune_greedy_steps: int


def run_cartpole_pomdp(
    name: str,
    agent: UMMIModule,
    policy: ContinuousRBFNeurogenicBackend,
    sb: ThreadSafeScratchpad,
    episodes: int = 240,
    prune_threshold: float = 15.0,
    seed: int = 19,
) -> ContinuousCartPoleReport:
    env = PartiallyObservableCartPoleEnv(hide_velocities=True, max_steps=200, seed=seed)
    episode_steps: List[int] = []

    def _select(obs: Tuple[float, ...], ep_ref: str, eps: float) -> Tuple[int, Tuple[float, ...]]:
        res = agent.invoke(
            Request(
                "choose_action",
                {"state": obs},
                ep_ref,
                Budget(agent.manifest.order, 4000, 200),
                DownwardPriors(exploration_temp=eps),
            )
        )
        eff = tuple(res.output.get("effective_state", obs))
        return int(res.output["action_idx"]), eff

    for ep in range(episodes):
        obs = env.reset(deterministic=False)
        ep_ref = sb.create()
        policy.reset_episode()
        frac = ep / max(1, episodes - 1)
        eps = max(0.02, 0.35 * (1.0 - frac / 0.75)) if frac < 0.75 else 0.02

        action, eff = _select(obs, ep_ref, eps)
        done = False
        while not done:
            next_obs, reward, done, info = env.step(action)
            if done:
                policy.observe_transition(eff, action, reward, eff, None, True)
            else:
                next_action, next_eff = _select(next_obs, ep_ref, eps)
                policy.observe_transition(eff, action, reward, next_eff, next_action, False)
                action, eff = next_action, next_eff
        episode_steps.append(int(info["steps"]))

    def _eval_greedy() -> int:
        obs = env.reset(deterministic=True)
        ep_ref = sb.create()
        done = False
        steps = 0
        while not done:
            a, _ = _select(obs, ep_ref, 0.0)
            obs, _, done, info = env.step(a)
            steps = int(info["steps"])
        return steps

    greedy_before = _eval_greedy()
    neurons_before = len(policy.neurons)
    pruned = policy.prune_dead_neurons(min_total_activation=prune_threshold)
    greedy_after = _eval_greedy()

    tail = episode_steps[-40:]
    return ContinuousCartPoleReport(
        name=name,
        late_mean_steps=round(sum(tail) / max(1, len(tail)), 1),
        greedy_steps=greedy_before,
        neurons_grown=neurons_before,
        neurons_pruned=pruned,
        post_prune_greedy_steps=greedy_after,
    )


# =============================================================================
# 5. UNIT TESTS: STATELESS O1 FAILS MASKED CART-POLE; O2+RBF O1 MASTERS IT
# =============================================================================

class TestContinuousPOMDPCartPole(unittest.TestCase):
    def test_stateless_order1_struggles_with_hidden_velocities(self) -> None:
        sb = ThreadSafeScratchpad()
        policy = ContinuousRBFNeurogenicBackend(scales=(1.2, 0.12), sigma=0.45, max_neurons=80, seed=19)
        o1 = SwappableOrder1Module("stateless-rbf-o1", ["cartpole"], sb, policy)
        rep = run_cartpole_pomdp("Stateless RBF Order-1", o1, policy, sb, episodes=160, seed=19)
        self.assertLess(rep.late_mean_steps, 100.0)

    def test_order2_temporal_wm_with_continuous_rbf_neurogenesis_masters_pomdp_cartpole(self) -> None:
        sb = ThreadSafeScratchpad()
        policy = ContinuousRBFNeurogenicBackend(
            scales=(1.5, 1.5, 0.10, 1.0), sigma=0.55, spawn_threshold=0.58, alpha=0.25, lam=0.80, max_neurons=100, seed=19
        )
        o2 = TemporalWorkingMemoryOrder2(
            "temporal-wm-o2", SwappableOrder1Module("rbf-o1", ["cartpole"], sb, policy), sb
        )
        rep = run_cartpole_pomdp("Order-2 Temporal WM + RBF O1", o2, policy, sb, episodes=240, seed=19)

        self.assertGreaterEqual(rep.late_mean_steps, 170.0)
        self.assertEqual(rep.greedy_steps, 200)
        self.assertEqual(rep.post_prune_greedy_steps, 200)
        self.assertGreater(rep.neurons_grown, 15)
        self.assertGreater(rep.neurons_pruned, 0)


if __name__ == "__main__":
    sb1 = ThreadSafeScratchpad()
    p1 = ContinuousRBFNeurogenicBackend(scales=(1.2, 0.12), sigma=0.45, max_neurons=80, seed=19)
    r1 = run_cartpole_pomdp(
        "Stateless RBF Order-1", SwappableOrder1Module("o1", ["cartpole"], sb1, p1), p1, sb1, episodes=160, seed=19
    )

    sb2 = ThreadSafeScratchpad()
    p2 = ContinuousRBFNeurogenicBackend(
        scales=(1.5, 1.5, 0.10, 1.0), sigma=0.55, spawn_threshold=0.58, alpha=0.25, lam=0.80, max_neurons=100, seed=19
    )
    r2 = run_cartpole_pomdp(
        "Order-2 Temporal WM + RBF O1",
        TemporalWorkingMemoryOrder2("temporal-wm-o2", SwappableOrder1Module("o1", ["cartpole"], sb2, p2), sb2),
        p2,
        sb2,
        episodes=240,
        seed=19,
    )

    print("=== Rung 6: Continuous-State POMDP Cart-Pole (Velocities Hidden) ===")
    for r in (r1, r2):
        print(
            f"{r.name:28s} | late_steps={r.late_mean_steps:5.1f}/200 | greedy={r.greedy_steps:3d} | "
            f"post_prune={r.post_prune_greedy_steps:3d} | neurons={r.neurons_grown} (pruned={r.neurons_pruned})"
        )
