from __future__ import annotations

import json
import math
import random
import unittest
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from fractal_hardened import ThreadSafeScratchpad
from fractal_ummi_v2 import Budget, DownwardPriors, Request, UMMIModule
from order1_substrate import BackendProfile, BackendResult, ModelBackend, SwappableOrder1Module
from order_promotion import PipelineKernel, promote_order


# =============================================================================
# 1. INTERACTIVE STATEFUL ENVIRONMENT (Multi-Step Grid Process Simulator)
# =============================================================================

ACTIONS = ["U", "D", "L", "R"]
DELTAS = [(0, 1), (0, -1), (-1, 0), (1, 0)]


class GridProcessEnv:
    """
    Stateful 3x3 navigation/process environment with obstacles:
      Start: (0, 0)  |  Goal: (2, 2)  |  Walls: {(1, 0), (1, 1)}
    Shortest valid path requires navigating up around the wall: U, U, R, R (4 steps).
    """

    def __init__(
        self,
        width: int = 3,
        height: int = 3,
        start: Tuple[int, int] = (0, 0),
        goal: Tuple[int, int] = (2, 2),
        walls: Optional[set[Tuple[int, int]]] = None,
        max_steps: int = 16,
    ) -> None:
        self.width = width
        self.height = height
        self.start = start
        self.goal = goal
        self.walls = walls if walls is not None else {(1, 0), (1, 1)}
        self.max_steps = max_steps
        self.pos = start
        self.steps = 0

    def reset(self) -> Tuple[int, int]:
        self.pos = self.start
        self.steps = 0
        return self.pos

    def step(self, action_idx: int) -> Tuple[Tuple[int, int], float, bool, Dict[str, Any]]:
        self.steps += 1
        dx, dy = DELTAS[action_idx]
        nx, ny = self.pos[0] + dx, self.pos[1] + dy

        hit_wall = (
            nx < 0 or nx >= self.width or ny < 0 or ny >= self.height or (nx, ny) in self.walls
        )
        if hit_wall:
            reward = -0.25
        else:
            self.pos = (nx, ny)
            reward = -0.04

        reached_goal = self.pos == self.goal
        if reached_goal:
            reward = 1.0

        done = reached_goal or self.steps >= self.max_steps
        return self.pos, reward, done, {"reached_goal": reached_goal, "hit_wall": hit_wall}


# =============================================================================
# 2. ORDER-1 NEUROGENIC RL POLICY (Grows & Prunes Hidden Neurons via TD Error)
# =============================================================================

@dataclass
class PolicyNeuron:
    neuron_id: str
    center: Tuple[int, int]  # Differentiated state center (or (-1, -1) for pluripotent stem)
    q_weights: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    activations: int = 0
    is_stem: bool = False


class NeurogenicPolicyBackend(ModelBackend):
    """
    Order-1 ModelBackend driven by an internal TD(0) reinforcement learning
    engine with micro-neurogenesis:
      - Begins with 1 pluripotent stem neuron.
      - Differentiates new state-specialized neurons when high TD surprise
        occurs at an unrepresented state (up to `max_neurons`).
      - Uses UMMI's downward `req.priors.exploration_temp` as its epsilon-greedy
        exploration rate.
      - Prunes low-activity/dead neurons via `prune_dead_neurons()`.
    """

    def __init__(
        self,
        name: str = "neurogenic-rl-policy",
        alpha: float = 0.45,
        gamma: float = 0.92,
        growth_td_threshold: float = 0.12,
        max_neurons: int = 16,
        seed: int = 42,
    ) -> None:
        self.profile = BackendProfile("neurogenic_rl", name, "lightweight", median_ms=1, relative_cost=0.01)
        self.alpha = alpha
        self.gamma = gamma
        self.growth_td_threshold = growth_td_threshold
        self.max_neurons = max_neurons
        self._rng = random.Random(seed)
        self._counter = 0

        # Start from a single pluripotent neural stem cell
        self.neurons: List[PolicyNeuron] = [
            PolicyNeuron("stem-0", center=(-1, -1), q_weights=[0.0, 0.0, 0.0, 0.0], is_stem=True)
        ]
        self.neurons_grown = 0
        self.neurons_pruned = 0

    def _match_neuron(self, state: Tuple[int, int]) -> PolicyNeuron:
        for n in self.neurons:
            if not n.is_stem and n.center == state:
                return n
        return self.neurons[0]  # Fallback to pluripotent stem neuron

    def generate(self, req: Request, scratchpad: Any) -> BackendResult:
        state = tuple(req.payload["state"])
        neuron = self._match_neuron(state)
        neuron.activations += 1

        eps = max(0.0, min(1.0, float(req.priors.exploration_temp)))
        if self._rng.random() < eps:
            action_idx = self._rng.randrange(len(ACTIONS))
        else:
            max_q = max(neuron.q_weights)
            best_actions = [i for i, q in enumerate(neuron.q_weights) if abs(q - max_q) < 1e-9]
            action_idx = self._rng.choice(best_actions)

        # Confidence reflects Q-value separation between best and worst action
        spread = max(neuron.q_weights) - min(neuron.q_weights)
        conf = round(min(0.99, 0.50 + 0.45 * math.tanh(spread)), 3)
        return BackendResult(
            {"action": ACTIONS[action_idx], "action_idx": action_idx, "neuron_id": neuron.neuron_id},
            conf,
            1,
        )

    def observe_transition(
        self,
        state: Tuple[int, int],
        action_idx: int,
        reward: float,
        next_state: Tuple[int, int],
        done: bool,
    ) -> float:
        curr_n = self._match_neuron(state)
        next_n = self._match_neuron(next_state)
        target = reward if done else reward + self.gamma * max(next_n.q_weights)
        td_error = target - curr_n.q_weights[action_idx]
        curr_n.q_weights[action_idx] += self.alpha * td_error

        # Micro-neurogenesis: if stem cell felt high TD surprise, differentiate a dedicated neuron
        if curr_n.is_stem and abs(td_error) >= self.growth_td_threshold and len(self.neurons) < self.max_neurons:
            self._counter += 1
            new_q = list(curr_n.q_weights)
            new_q[action_idx] = target
            self.neurons.append(
                PolicyNeuron(f"n-{self._counter}", center=state, q_weights=new_q, activations=1, is_stem=False)
            )
            self.neurons_grown += 1

        return td_error

    def prune_dead_neurons(self, min_activations: int = 2) -> int:
        kept: List[PolicyNeuron] = []
        pruned = 0
        for n in self.neurons:
            if n.is_stem or n.activations >= min_activations:
                kept.append(n)
            else:
                pruned += 1
        self.neurons = kept
        self.neurons_pruned += pruned
        return pruned

    def export_state(self) -> Dict[str, Any]:
        return {
            "neurons": [asdict(n) for n in self.neurons],
            "neurons_grown": self.neurons_grown,
            "neurons_pruned": self.neurons_pruned,
        }

    def load_state(self, state_dict: Dict[str, Any]) -> None:
        self.neurons = [
            PolicyNeuron(
                neuron_id=n["neuron_id"],
                center=tuple(n["center"]),
                q_weights=list(n["q_weights"]),
                activations=int(n["activations"]),
                is_stem=bool(n["is_stem"]),
            )
            for n in state_dict["neurons"]
        ]
        self.neurons_grown = int(state_dict.get("neurons_grown", 0))
        self.neurons_pruned = int(state_dict.get("neurons_pruned", 0))


# =============================================================================
# 3. INTERACTIVE RL TRAINING LOOP (Drives Any Order-N UMMIModule)
# =============================================================================

@dataclass(frozen=True)
class RLTrainingReport:
    episodes: int
    early_success_rate: float
    late_success_rate: float
    greedy_solved: bool
    greedy_steps: int
    neurons_grown: int
    neurons_pruned: int
    final_neurons: int


def run_rl_training_loop(
    agent: UMMIModule,
    policy_backend: NeurogenicPolicyBackend,
    env: GridProcessEnv,
    scratchpad: ThreadSafeScratchpad,
    episodes: int = 80,
    start_eps: float = 0.65,
    end_eps: float = 0.05,
) -> RLTrainingReport:
    successes: List[int] = []

    for ep in range(episodes):
        state = env.reset()
        frac = ep / max(1, episodes - 1)
        eps = start_eps + frac * (end_eps - start_eps)
        done = False
        reached = False

        while not done:
            req = Request(
                task="choose_action",
                payload={"state": state},
                scratchpad_ref=scratchpad.create(),
                budget=Budget(agent.manifest.order, 1000, 50),
                priors=DownwardPriors(exploration_temp=eps),
            )
            res = agent.invoke(req)
            action_idx = int(res.output["action_idx"])
            next_state, reward, done, info = env.step(action_idx)
            policy_backend.observe_transition(state, action_idx, reward, next_state, done)
            state = next_state
            reached = bool(info["reached_goal"])

        successes.append(1 if reached else 0)

    policy_backend.prune_dead_neurons(min_activations=2)

    # Greedy evaluation (exploration_temp = 0.0)
    state = env.reset()
    done = False
    greedy_solved = False
    while not done:
        req = Request(
            task="choose_action",
            payload={"state": state},
            scratchpad_ref=scratchpad.create(),
            budget=Budget(agent.manifest.order, 1000, 50),
            priors=DownwardPriors(exploration_temp=0.0),
        )
        res = agent.invoke(req)
        state, _, done, info = env.step(int(res.output["action_idx"]))
        greedy_solved = bool(info["reached_goal"])

    window = min(20, max(1, episodes // 4))
    return RLTrainingReport(
        episodes=episodes,
        early_success_rate=round(sum(successes[:window]) / window, 3),
        late_success_rate=round(sum(successes[-window:]) / window, 3),
        greedy_solved=greedy_solved,
        greedy_steps=env.steps,
        neurons_grown=policy_backend.neurons_grown,
        neurons_pruned=policy_backend.neurons_pruned,
        final_neurons=len(policy_backend.neurons),
    )


# =============================================================================
# 4. UNIT TESTS: RL CONVERGENCE, NEURON GROWTH/PRUNING, AND ORDER-2 WRAPPING
# =============================================================================

class TestInteractiveRLGym(unittest.TestCase):
    def test_neurogenic_policy_learns_grid_process_from_scratch_via_td_rl(self) -> None:
        sb = ThreadSafeScratchpad()
        policy = NeurogenicPolicyBackend(seed=42)
        agent = SwappableOrder1Module("rl-cell-o1", ["navigation"], sb, policy)
        env = GridProcessEnv()

        report = run_rl_training_loop(agent, policy, env, sb, episodes=80)
        self.assertGreaterEqual(report.late_success_rate, 0.90)
        self.assertTrue(report.greedy_solved)
        self.assertLessEqual(report.greedy_steps, 6)
        self.assertGreaterEqual(report.neurons_grown, 4)

    def test_micro_apoptosis_prunes_dead_neurons_and_state_round_trips(self) -> None:
        sb = ThreadSafeScratchpad()
        policy = NeurogenicPolicyBackend(seed=7)
        agent = SwappableOrder1Module("rl-cell-o1", ["navigation"], sb, policy)
        env = GridProcessEnv()
        run_rl_training_loop(agent, policy, env, sb, episodes=70)

        # Inject a dead neuron and verify pruning removes it
        policy.neurons.append(PolicyNeuron("dead-99", center=(9, 9), activations=0, is_stem=False))
        pruned = policy.prune_dead_neurons(min_activations=2)
        self.assertEqual(pruned, 1)

        # Round-trip JSON state into a fresh policy and confirm immediate greedy mastery
        serialized = json.dumps(policy.export_state())
        restored = NeurogenicPolicyBackend(seed=99)
        restored.load_state(json.loads(serialized))
        restored_agent = SwappableOrder1Module("rl-restored-o1", ["navigation"], sb, restored)

        state = env.reset()
        done = False
        solved = False
        while not done:
            res = restored_agent.invoke(
                Request("choose_action", {"state": state}, sb.create(), Budget(1, 500, 50), DownwardPriors(exploration_temp=0.0))
            )
            state, _, done, info = env.step(int(res.output["action_idx"]))
            solved = bool(info["reached_goal"])
        self.assertTrue(solved)
        self.assertEqual(env.steps, 4)  # Optimal shortest path: U, U, R, R

    def test_interactive_rl_policy_runs_inside_order2_ummi_module(self) -> None:
        sb = ThreadSafeScratchpad()
        policy = NeurogenicPolicyBackend(seed=11)
        leaf = SwappableOrder1Module("rl-leaf-o1", ["navigation"], sb, policy)
        o2_agent = promote_order("rl-agent-o2", [leaf], PipelineKernel(), sb, emergent_capabilities=["process_rl"])

        report = run_rl_training_loop(o2_agent, policy, GridProcessEnv(), sb, episodes=80)
        self.assertEqual(o2_agent.manifest.order, 2)
        self.assertTrue(report.greedy_solved)
        self.assertEqual(report.greedy_steps, 4)


if __name__ == "__main__":
    sb = ThreadSafeScratchpad()
    policy = NeurogenicPolicyBackend(seed=42)
    agent = SwappableOrder1Module("rl-cell-o1", ["navigation"], sb, policy)
    rep = run_rl_training_loop(agent, policy, GridProcessEnv(), sb, episodes=80)
    print(
        f"RL Training Complete ({rep.episodes} episodes) | "
        f"early_acc={rep.early_success_rate:.1%} -> late_acc={rep.late_success_rate:.1%} | "
        f"greedy_solved={rep.greedy_solved} ({rep.greedy_steps} steps) | "
        f"neurons: 1 stem -> {rep.final_neurons} active (grown={rep.neurons_grown}, pruned={rep.neurons_pruned})"
    )
