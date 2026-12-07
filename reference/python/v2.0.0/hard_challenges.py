from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from fractal_hardened import ThreadSafeScratchpad
from fractal_ummi_v2 import Budget, DownwardPriors, Manifest, Request, Response, UMMIModule, UpwardErrorSignals
from order1_substrate import BackendProfile, BackendResult, ModelBackend, SwappableOrder1Module


# =============================================================================
# 1. HARD CHALLENGE ENV: 5x5 SPARSE-REWARD KEY-DOOR-GOAL + NON-STATIONARY SHIFT
# =============================================================================

ACTIONS = ["U", "D", "L", "R"]
DELTAS = [(0, 1), (0, -1), (-1, 0), (1, 0)]


class KeyDoorMazeEnv:
    """
    Genuinely hard 5x5 sparse-reward multi-stage environment (50 discrete states):
      - Start: (0, 0)
      - Key:   (0, 4)  (zero shaping reward for pickup; must carry key to goal!)
      - Goal:  (4, 4)  (locked until has_key == True; +1.0 only on unlocked entry)
      - Dividing wall at x=2 with a single doorway:
          * Phase A (default): doorway open at (2, 2)  -> optimal path = 12 steps
          * Phase B (after shift_world()): (2, 2) closes and (2, 0) opens -> 16 steps
    """

    def __init__(self, max_steps: int = 45) -> None:
        self.width = 5
        self.height = 5
        self.start = (0, 0)
        self.key_pos = (0, 4)
        self.goal_pos = (4, 4)
        self.max_steps = max_steps
        self.phase = "A"
        self.walls: set[Tuple[int, int]] = {(2, 0), (2, 1), (2, 3), (2, 4)}  # Door at (2, 2)
        self.pos = self.start
        self.has_key = False
        self.steps = 0

    def shift_world(self) -> None:
        """Non-stationary drift: seal doorway (2, 2) and open new doorway at (2, 0)."""
        self.phase = "B"
        self.walls = {(2, 1), (2, 2), (2, 3), (2, 4)}

    def reset(self) -> Tuple[int, int, int]:
        self.pos = self.start
        self.has_key = False
        self.steps = 0
        return (self.pos[0], self.pos[1], 0)

    def step(self, action_idx: int) -> Tuple[Tuple[int, int, int], float, bool, Dict[str, Any]]:
        self.steps += 1
        dx, dy = DELTAS[action_idx]
        nx, ny = self.pos[0] + dx, self.pos[1] + dy

        hit_wall = (
            nx < 0 or nx >= self.width or ny < 0 or ny >= self.height or (nx, ny) in self.walls
        )
        if hit_wall:
            reward = -0.15
        else:
            self.pos = (nx, ny)
            reward = -0.02

        if self.pos == self.key_pos:
            self.has_key = True

        reached_goal = self.pos == self.goal_pos and self.has_key
        if reached_goal:
            reward = 1.0

        done = reached_goal or self.steps >= self.max_steps
        state = (self.pos[0], self.pos[1], 1 if self.has_key else 0)
        return state, reward, done, {"reached_goal": reached_goal, "has_key": self.has_key, "hit_wall": hit_wall}


# =============================================================================
# 2. ORDER-1 NEUROGENIC POLICY (Curiosity + Hippocampal Reverse Replay + Surprise)
# =============================================================================

@dataclass
class TraceNeuron:
    neuron_id: str
    center: Tuple[int, ...]
    q_weights: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    visit_counts: List[int] = field(default_factory=lambda: [0, 0, 0, 0])
    activations: int = 0
    is_stem: bool = False


class TraceNeurogenicPolicyBackend(ModelBackend):
    """
    Order-1 neurogenic RL policy built to solve sparse-reward, delayed-credit,
    and non-stationary challenges:
      1. Micro-neurogenesis: differentiates state-specialized neurons from a
         single pluripotent stem cell on first encounter.
      2. Count-based intrinsic curiosity: adds optimism bonus beta / sqrt(N(s,a)+1)
         scaled by downward `exploration_temp` so the agent systematically
         explores unvisited rooms instead of wandering randomly.
      3. Hippocampal Reverse Replay (CLS): replays successful trajectories
         backward from terminal reward to start so sparse +1.0 credit
         propagates cleanly across 12-16 steps without reward shaping.
      4. Upward surprise signaling: emits `novelty_score` when a previously
         confident action suffers a sharp negative TD shock (wall shift),
         and resets local visit counts so curiosity re-explores new doorways.
    """

    def __init__(
        self,
        name: str = "cls-neurogenic-rl",
        alpha: float = 0.40,
        gamma: float = 0.95,
        curiosity_beta: float = 0.35,
        replay_sweeps: int = 6,
        max_neurons: int = 64,
        seed: int = 42,
    ) -> None:
        self.profile = BackendProfile("neurogenic_cls_rl", name, "lightweight", median_ms=1, relative_cost=0.02)
        self.alpha = alpha
        self.gamma = gamma
        self.curiosity_beta = curiosity_beta
        self.replay_sweeps = replay_sweeps
        self.max_neurons = max_neurons
        self._rng = random.Random(seed)
        self._counter = 0

        self.neurons: Dict[Tuple[int, ...], TraceNeuron] = {
            (-1,): TraceNeuron("stem-0", center=(-1,), is_stem=True)
        }
        self._episode_buffer: List[Tuple[Tuple[int, ...], int, float, Tuple[int, ...], bool]] = []
        self.last_surprise: float = 0.0
        self.neurons_grown = 0
        self.replay_events = 0

    def reset_episode(self) -> None:
        self._episode_buffer.clear()

    def _match_neuron(self, state: Tuple[int, ...]) -> TraceNeuron:
        return self.neurons.get(state, self.neurons[(-1,)])

    def _ensure_neuron(self, state: Tuple[int, ...]) -> TraceNeuron:
        n = self.neurons.get(state)
        if n is not None:
            return n
        if len(self.neurons) < self.max_neurons:
            self._counter += 1
            n = TraceNeuron(f"n-{self._counter}", center=state, is_stem=False)
            self.neurons[state] = n
            self.neurons_grown += 1
            return n
        return self.neurons[(-1,)]

    def generate(self, req: Request, scratchpad: Any) -> BackendResult:
        state = tuple(req.payload["state"])
        neuron = self._match_neuron(state)
        neuron.activations += 1

        eps = max(0.0, min(1.0, float(req.priors.exploration_temp)))
        if self._rng.random() < eps * 0.4:
            action_idx = self._rng.randrange(len(ACTIONS))
        else:
            # Optimism-under-uncertainty: curiosity bonus scales with downward exploration_temp
            scored = [
                q + (eps * self.curiosity_beta / math.sqrt(v + 1.0))
                for q, v in zip(neuron.q_weights, neuron.visit_counts)
            ]
            max_s = max(scored)
            best = [i for i, s in enumerate(scored) if abs(s - max_s) < 1e-9]
            action_idx = self._rng.choice(best)

        spread = max(neuron.q_weights) - min(neuron.q_weights)
        conf = round(min(0.99, 0.50 + 0.45 * math.tanh(spread)), 3)
        err = UpwardErrorSignals(novelty_score=round(min(1.0, self.last_surprise), 3))
        return BackendResult(
            {"action": ACTIONS[action_idx], "action_idx": action_idx, "neuron_id": neuron.neuron_id},
            conf,
            1,
            error_signals=err,
        )

    def _q_update(
        self,
        state: Tuple[int, ...],
        action_idx: int,
        reward: float,
        next_state: Tuple[int, ...],
        done: bool,
    ) -> Tuple[float, float]:
        curr_n = self._ensure_neuron(state)
        next_n = self._ensure_neuron(next_state)
        old_q = curr_n.q_weights[action_idx]
        target = reward if done else reward + self.gamma * max(next_n.q_weights)
        td_error = target - old_q
        curr_n.q_weights[action_idx] += self.alpha * td_error
        return old_q, td_error

    def observe_transition(
        self,
        state: Tuple[int, ...],
        action_idx: int,
        reward: float,
        next_state: Tuple[int, ...],
        done: bool,
    ) -> float:
        curr_n = self._ensure_neuron(state)
        curr_n.visit_counts[action_idx] += 1
        old_q, td_error = self._q_update(state, action_idx, reward, next_state, done)

        # Upward surprise spike on unexpected negative shock (e.g. doorway sealed!)
        if old_q > 0.15 and td_error < -0.15:
            self.last_surprise = min(1.0, abs(td_error))
            # Soft-reset visit counts globally so curiosity re-explores alternative passages
            for n in self.neurons.values():
                n.visit_counts = [v // 4 for v in n.visit_counts]
        else:
            self.last_surprise *= 0.85

        self._episode_buffer.append((state, action_idx, reward, next_state, done))

        if done:
            # Hippocampal Reverse Replay on successful episodes (propagates sparse +1.0 backward)
            if reward > 0.5:
                self.replay_events += 1
                for _ in range(self.replay_sweeps):
                    for s, a, r, ns, d in reversed(self._episode_buffer):
                        self._q_update(s, a, r, ns, d)
            self.reset_episode()

        return td_error


# =============================================================================
# 3. ORDER-2 ADAPTIVE META-CONTROLLER (Bidirectional Causation on World Drift)
# =============================================================================

class AdaptiveMetaControllerOrder2(UMMIModule):
    """
    Order-2 controller wrapping an Order-1 RL policy:
      - Reads upward `res.error_signals.novelty_score`.
      - When novelty spikes (non-stationary environment shift!), automatically
        boosts downward `exploration_temp` so Order-1 breaks out of stale habits
        and re-learns the new world, then decays exploration back down.
    """

    def __init__(
        self,
        module_id: str,
        child: UMMIModule,
        scratchpad: ThreadSafeScratchpad,
        base_temp: float = 0.03,
        surprise_threshold: float = 0.18,
        boost_temp: float = 0.70,
    ) -> None:
        manifest = Manifest(
            id=module_id,
            order=child.manifest.order + 1,
            capabilities=sorted(set(child.manifest.capabilities) | {"non_stationary_adaptation"}),
            median_ms=child.manifest.median_ms + 1,
            relative_cost=child.manifest.relative_cost,
        )
        super().__init__(manifest, scratchpad)
        self._child = child
        self.base_temp = base_temp
        self.surprise_threshold = surprise_threshold
        self.boost_temp = boost_temp
        self.current_temp = base_temp
        self.boost_events = 0

    def invoke(self, req: Request) -> Response:
        effective_temp = max(req.priors.exploration_temp, self.current_temp)
        child_priors = DownwardPriors(
            risk_posture=req.priors.risk_posture,
            min_confidence=req.priors.min_confidence,
            assumptions=req.priors.assumptions,
            exploration_temp=effective_temp,
        )
        res = self._child.invoke(
            Request(req.task, req.payload, req.scratchpad_ref, req.budget.slice_for_child(0.9), child_priors)
        )

        # Bidirectional causation: upward surprise -> downward exploration boost
        if res.error_signals.novelty_score >= self.surprise_threshold:
            if self.current_temp < self.boost_temp * 0.7:
                self.boost_events += 1
            self.current_temp = self.boost_temp
        else:
            self.current_temp = max(self.base_temp, self.current_temp * 0.996)

        return res


# =============================================================================
# 4. CHALLENGE RUNNER & COMPARATIVE BENCHMARK
# =============================================================================

@dataclass(frozen=True)
class HardChallengeReport:
    episodes: int
    early_success_rate: float
    late_success_rate: float
    greedy_solved: bool
    greedy_steps: int
    neurons_grown: int
    replay_events: int


def run_key_door_episodes(
    agent: UMMIModule,
    policy: Optional[TraceNeurogenicPolicyBackend],
    env: KeyDoorMazeEnv,
    sb: ThreadSafeScratchpad,
    episodes: int = 220,
    start_eps: float = 0.70,
    end_eps: float = 0.03,
) -> HardChallengeReport:
    successes: List[int] = []

    for ep in range(episodes):
        state = env.reset()
        if policy is not None:
            policy.reset_episode()
        frac = ep / max(1, episodes - 1)
        eps = start_eps + frac * (end_eps - start_eps)
        done = False
        reached = False

        while not done:
            res = agent.invoke(
                Request(
                    "choose_action",
                    {"state": state},
                    sb.create(),
                    Budget(agent.manifest.order, 1000, 50),
                    DownwardPriors(exploration_temp=eps),
                )
            )
            a_idx = int(res.output["action_idx"])
            next_state, reward, done, info = env.step(a_idx)
            if policy is not None:
                policy.observe_transition(state, a_idx, reward, next_state, done)
            state = next_state
            reached = bool(info["reached_goal"])

        successes.append(1 if reached else 0)

    # Greedy evaluation (eps=0.0)
    state = env.reset()
    done = False
    greedy_solved = False
    saved_temp = None
    if isinstance(agent, AdaptiveMetaControllerOrder2):
        saved_temp = agent.current_temp
        agent.current_temp = 0.0

    while not done:
        res = agent.invoke(
            Request(
                "choose_action",
                {"state": state},
                sb.create(),
                Budget(agent.manifest.order, 1000, 50),
                DownwardPriors(exploration_temp=0.0),
            )
        )
        state, _, done, info = env.step(int(res.output["action_idx"]))
        greedy_solved = bool(info["reached_goal"])

    if isinstance(agent, AdaptiveMetaControllerOrder2) and saved_temp is not None:
        agent.current_temp = saved_temp

    early_window = min(5, max(1, episodes))
    late_window = min(30, max(1, episodes // 5))
    return HardChallengeReport(
        episodes=episodes,
        early_success_rate=round(sum(successes[:early_window]) / early_window, 3),
        late_success_rate=round(sum(successes[-late_window:]) / late_window, 3),
        greedy_solved=greedy_solved,
        greedy_steps=env.steps,
        neurons_grown=policy.neurons_grown if policy else 0,
        replay_events=policy.replay_events if policy else 0,
    )


# =============================================================================
# 5. HARD STRESS-TEST SUITE
# =============================================================================

class TestHardChallenges(unittest.TestCase):
    def test_key_door_maze_has_genuine_learning_curve_from_near_zero_to_mastery(self) -> None:
        sb = ThreadSafeScratchpad()
        policy = TraceNeurogenicPolicyBackend(seed=42)
        agent = SwappableOrder1Module("cls-rl-o1", ["key_door"], sb, policy)
        env = KeyDoorMazeEnv(max_steps=45)

        rep = run_key_door_episodes(agent, policy, env, sb, episodes=180)
        # Genuine difficulty: early episodes struggle, late episodes master sparse key->door->goal
        self.assertLessEqual(rep.early_success_rate, 0.50)
        self.assertGreaterEqual(rep.late_success_rate, 0.85)
        self.assertTrue(rep.greedy_solved)
        self.assertLessEqual(rep.greedy_steps, 14)
        self.assertGreaterEqual(rep.neurons_grown, 15)

    def test_non_stationary_wall_shift_triggers_upward_novelty_and_recovery(self) -> None:
        sb = ThreadSafeScratchpad()
        policy = TraceNeurogenicPolicyBackend(seed=17)
        leaf = SwappableOrder1Module("cls-rl-o1", ["key_door"], sb, policy)
        meta_o2 = AdaptiveMetaControllerOrder2("meta-adapt-o2", leaf, sb, base_temp=0.03, boost_temp=0.75)
        env = KeyDoorMazeEnv(max_steps=45)

        # Phase A: master original maze (door at (2, 2))
        rep_a = run_key_door_episodes(meta_o2, policy, env, sb, episodes=160, start_eps=0.70, end_eps=0.03)
        self.assertTrue(rep_a.greedy_solved)

        # Phase B: non-stationary world shift! Door (2, 2) seals, (2, 0) opens.
        env.shift_world()
        boosts_before = meta_o2.boost_events
        # External eps stays low (0.03); recovery relies on upward novelty -> downward temp boost!
        rep_b = run_key_door_episodes(meta_o2, policy, env, sb, episodes=180, start_eps=0.03, end_eps=0.03)

        self.assertGreater(meta_o2.boost_events, boosts_before)
        self.assertTrue(rep_b.greedy_solved)
        self.assertGreaterEqual(rep_b.late_success_rate, 0.80)

    def test_cls_neurogenic_rl_beats_naive_random_baseline_decisively(self) -> None:
        sb = ThreadSafeScratchpad()
        env = KeyDoorMazeEnv(max_steps=45)
        rng = random.Random(123)
        random_wins = 0
        for _ in range(100):
            env.reset()
            done = False
            while not done:
                _, _, done, info = env.step(rng.randrange(4))
                if info["reached_goal"]:
                    random_wins += 1
        random_rate = random_wins / 100.0

        policy = TraceNeurogenicPolicyBackend(seed=42)
        agent = SwappableOrder1Module("cls-rl-o1", ["key_door"], sb, policy)
        rep = run_key_door_episodes(agent, policy, KeyDoorMazeEnv(max_steps=45), sb, episodes=180)
        self.assertLess(random_rate, 0.15)
        self.assertGreater(rep.late_success_rate, random_rate + 0.70)


if __name__ == "__main__":
    sb = ThreadSafeScratchpad()
    env = KeyDoorMazeEnv(max_steps=45)
    policy = TraceNeurogenicPolicyBackend(seed=17)
    leaf = SwappableOrder1Module("cls-rl-o1", ["key_door"], sb, policy)
    meta = AdaptiveMetaControllerOrder2("meta-adapt-o2", leaf, sb, base_temp=0.03, boost_temp=0.75)

    rep_a = run_key_door_episodes(meta, policy, env, sb, episodes=160, start_eps=0.70, end_eps=0.03)
    print(
        f"Phase A (Door at 2,2)  | early={rep_a.early_success_rate:.1%} -> late={rep_a.late_success_rate:.1%} | "
        f"greedy={rep_a.greedy_solved} ({rep_a.greedy_steps} steps) | neurons={rep_a.neurons_grown} | replays={rep_a.replay_events}"
    )

    env.shift_world()
    rep_b = run_key_door_episodes(meta, policy, env, sb, episodes=180, start_eps=0.03, end_eps=0.03)
    print(
        f"Phase B (World Shift!) | early={rep_b.early_success_rate:.1%} -> late={rep_b.late_success_rate:.1%} | "
        f"greedy={rep_b.greedy_solved} ({rep_b.greedy_steps} steps) | novelty_boosts={meta.boost_events}"
    )
