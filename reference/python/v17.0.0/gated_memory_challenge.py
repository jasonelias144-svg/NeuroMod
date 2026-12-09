from __future__ import annotations

import random
import unittest
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from fractal_hardened import ThreadSafeScratchpad
from fractal_ummi_v2 import Budget, DownwardPriors, Manifest, Request, Response, UMMIModule
from hard_challenges import TraceNeurogenicPolicyBackend
from order1_substrate import SwappableOrder1Module
from pomdp_memory_challenge import WorkingMemoryOrder2Module


# =============================================================================
# 1. DISTRACTOR-POISONED POMDP T-MAZE (Defeats Hardcoded Working-Memory Latches)
# =============================================================================

class DistractorTMazeEnv:
    """
    Harder POMDP T-Maze where decoy cues flash mid-corridor:
      - At `true_cue_pos` (default 0): flashes true cue ("CUE_L" or "CUE_R").
      - At each pos in `decoy_positions` (default (2, 4)): flashes a random
        50/50 decoy ("CUE_L" or "CUE_R") uncorrelated with the true goal.
      - Naive "always latch CUE_*" working memory gets overwritten by decoys
        and collapses to chance on adversarial contradiction tests.
    """

    def __init__(
        self,
        corridor_len: int = 6,
        true_cue_pos: int = 0,
        decoy_positions: Tuple[int, ...] = (2, 4),
        seed: int = 42,
    ) -> None:
        self.corridor_len = corridor_len
        self.true_cue_pos = true_cue_pos
        self.decoy_positions = set(decoy_positions)
        self.max_steps = corridor_len + 10
        self._rng = random.Random(seed)
        self.pos = 0
        self.steps = 0
        self.secret_goal = "L"
        self._decoy_map: Dict[int, str] = {}

    def _obs_at(self, pos: int) -> Tuple[str, int]:
        if pos == self.corridor_len:
            return ("JUNCTION", pos)
        if pos == self.true_cue_pos:
            return (f"CUE_{self.secret_goal}", pos)
        if pos in self.decoy_positions:
            return (f"CUE_{self._decoy_map[pos]}", pos)
        return ("CORRIDOR", pos)

    def reset(
        self,
        force_goal: Optional[str] = None,
        force_decoy: Optional[str] = None,
    ) -> Tuple[str, int]:
        self.pos = 0
        self.steps = 0
        self.secret_goal = force_goal if force_goal in ("L", "R") else self._rng.choice(["L", "R"])
        self._decoy_map = {
            p: (force_decoy if force_decoy in ("L", "R") else self._rng.choice(["L", "R"]))
            for p in self.decoy_positions
        }
        return self._obs_at(0)

    def step(self, action_idx: int) -> Tuple[Tuple[str, int], float, bool, Dict[str, Any]]:
        self.steps += 1
        if self.pos < self.corridor_len:
            if action_idx == 0:  # FORWARD
                self.pos += 1
                reward = -0.01
            else:
                reward = -0.10
            done = self.steps >= self.max_steps
            return self._obs_at(self.pos), reward, done, {"solved": False, "reached_junction": False}

        if action_idx == 1:  # LEFT
            solved = self.secret_goal == "L"
            return ("TERM", self.pos), (1.0 if solved else -1.0), True, {"solved": solved, "reached_junction": True}
        if action_idx == 2:  # RIGHT
            solved = self.secret_goal == "R"
            return ("TERM", self.pos), (1.0 if solved else -1.0), True, {"solved": solved, "reached_junction": True}

        done = self.steps >= self.max_steps
        return ("JUNCTION", self.pos), -0.10, done, {"solved": False, "reached_junction": False}


# =============================================================================
# 2. ORDER-2 RL-GATED WORKING MEMORY (PBWM + Causal Writer Credit Assignment)
# =============================================================================

# Gate actions: 0 = IGNORE, 1 = LATCH
GATE_IGNORE = 0
GATE_LATCH = 1


class GatedWorkingMemoryOrder2(UMMIModule):
    """
    Order-2 prefrontal working-memory layer with an RL-learned input gate:
      - Does NOT hardcode which position holds the true cue.
      - For every position `pos` where a cue arrives, learns Q_gate[pos] = [Q_ignore, Q_latch]
        purely from terminal junction outcomes.
      - Causal Writer Credit Assignment: only credits `LATCH` on the position
        that actually wrote the surviving working-memory slot (`wm_source_pos`),
        never blaming an earlier `LATCH` that was clobbered by a later distractor.
      - Two-timescale hierarchical control + Gate-Lock Plasticity Flush:
        Order-2 stabilizes its input gate first, then clears early decoy-induced
        negative pessimism in Order-1 so the child policy cleanly consolidates.
    """

    def __init__(
        self,
        module_id: str,
        child: UMMIModule,
        scratchpad: ThreadSafeScratchpad,
        gate_alpha: float = 0.20,
        seed: int = 42,
    ) -> None:
        manifest = Manifest(
            id=module_id,
            order=child.manifest.order + 1,
            capabilities=sorted(set(child.manifest.capabilities) | {"gated_working_memory", "distractor_resistant"}),
            median_ms=child.manifest.median_ms + 1,
            relative_cost=child.manifest.relative_cost,
        )
        super().__init__(manifest, scratchpad)
        self._child = child
        self.gate_alpha = gate_alpha
        self._rng = random.Random(seed)
        self.gate_q: Dict[int, List[float]] = {}
        self._episode_decisions: Dict[str, List[Tuple[int, int]]] = {}
        self._episode_source: Dict[str, int] = {}

    def _choose_gate(self, pos: int, eps: float) -> int:
        q = self.gate_q.setdefault(pos, [0.0, 0.0])
        if self._rng.random() < eps:
            return self._rng.choice([GATE_IGNORE, GATE_LATCH])
        if abs(q[GATE_LATCH] - q[GATE_IGNORE]) < 1e-9:
            return self._rng.choice([GATE_IGNORE, GATE_LATCH])
        return GATE_LATCH if q[GATE_LATCH] > q[GATE_IGNORE] else GATE_IGNORE

    def augment_state(
        self,
        raw_obs: Tuple[str, int],
        scratchpad_ref: str,
        eps: float = 0.0,
        record_gate: bool = True,
    ) -> Tuple[Any, ...]:
        tag, pos = raw_obs
        if tag.startswith("CUE_"):
            visited_key = f"gate_seen_{pos}"
            if self.scratchpad.read(scratchpad_ref, visited_key) is None:
                self.scratchpad.write(scratchpad_ref, visited_key, True)
                gate_act = self._choose_gate(pos, eps)
                if gate_act == GATE_LATCH:
                    self.scratchpad.write(scratchpad_ref, "wm_cue", tag)
                    if record_gate:
                        self._episode_source[scratchpad_ref] = pos
                if record_gate:
                    self._episode_decisions.setdefault(scratchpad_ref, []).append((pos, gate_act))
        latched = self.scratchpad.read(scratchpad_ref, "wm_cue") or "NONE"
        return (tag, pos, latched)

    def observe_episode_outcome(
        self,
        scratchpad_ref: str,
        terminal_reward: float,
        reached_junction: bool = True,
    ) -> None:
        decisions = self._episode_decisions.pop(scratchpad_ref, [])
        src_pos = self._episode_source.pop(scratchpad_ref, None)
        if not reached_junction:
            # Ignore corridor timeouts so gate credit reflects actual cue validity
            return
        for pos, gate_act in decisions:
            # Do not credit/blame an earlier LATCH that was overwritten by a later LATCH
            if gate_act == GATE_LATCH and src_pos is not None and pos != src_pos:
                continue
            q = self.gate_q.setdefault(pos, [0.0, 0.0])
            q[gate_act] += self.gate_alpha * (terminal_reward - q[gate_act])

    def learned_gate_policy(self) -> Dict[int, str]:
        return {
            pos: ("LATCH" if q[GATE_LATCH] > q[GATE_IGNORE] else "IGNORE")
            for pos, q in sorted(self.gate_q.items())
        }

    def flush_child_pessimism(self, policy: TraceNeurogenicPolicyBackend) -> None:
        """
        Downward neuromodulatory flush invoked once Order-2's gate stabilizes:
        softens stale negative Q-weights accumulated during noisy early gating
        to prevent coupled-learning 'learned helplessness' in Order-1.
        """
        for neuron in policy.neurons.values():
            neuron.q_weights = [max(0.0, w * 0.25) for w in neuron.q_weights]

    def invoke(self, req: Request) -> Response:
        raw_obs = tuple(req.payload["state"])
        policy_eps = float(req.priors.exploration_temp)
        gate_eps = float(req.payload.get("gate_eps", policy_eps))
        record_gate = bool(req.payload.get("record_gate", gate_eps > 0.0))
        aug_state = self.augment_state(raw_obs, req.scratchpad_ref, eps=gate_eps, record_gate=record_gate)
        child_payload = {
            k: v for k, v in req.payload.items() if k not in ("gate_eps", "record_gate")
        }
        child_payload["state"] = aug_state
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
# 3. BENCHMARK RUNNER (Naive Working Memory vs. RL-Gated Working Memory)
# =============================================================================

@dataclass(frozen=True)
class GatedMemoryReport:
    name: str
    late_accuracy: float
    adversarial_lr_solved: bool  # True=L, Decoy=R
    adversarial_rl_solved: bool  # True=R, Decoy=L
    gate_policy: Dict[int, str]


def run_distractor_benchmark(
    name: str,
    agent: UMMIModule,
    policy: TraceNeurogenicPolicyBackend,
    sb: ThreadSafeScratchpad,
    true_cue_pos: int = 0,
    decoy_positions: Tuple[int, ...] = (2, 4),
    episodes: int = 450,
    seed: int = 42,
) -> GatedMemoryReport:
    env = DistractorTMazeEnv(
        corridor_len=6,
        true_cue_pos=true_cue_pos,
        decoy_positions=decoy_positions,
        seed=seed,
    )
    is_gated = isinstance(agent, GatedWorkingMemoryOrder2)
    is_naive_wm = isinstance(agent, WorkingMemoryOrder2Module)
    successes: List[int] = []
    flushed = False

    for ep in range(episodes):
        obs = env.reset()
        ep_ref = sb.create()
        policy.reset_episode()
        frac = ep / max(1, episodes - 1)

        # Two-timescale annealing:
        #   - Order-2 gate explores over first 55% then locks in
        #   - Order-1 policy stays plastic through 80% so it consolidates cleanly post-lock
        gate_eps = max(0.05, 0.70 * (1.0 - frac / 0.55)) if frac < 0.55 else 0.02
        if frac < 0.80:
            policy_eps = 0.70 - (frac / 0.80) * 0.50  # 0.70 -> 0.20
        else:
            policy_eps = 0.20 - ((frac - 0.80) / 0.20) * 0.18  # 0.20 -> 0.02

        if is_gated and not flushed and frac >= 0.55:
            flushed = True
            agent.flush_child_pessimism(policy)

        done = False
        solved = False
        reached_junction = False

        while not done:
            res = agent.invoke(
                Request(
                    "choose_action",
                    {"state": obs, "gate_eps": gate_eps, "record_gate": True},
                    ep_ref,
                    Budget(agent.manifest.order, 1000, 50),
                    DownwardPriors(exploration_temp=policy_eps),
                )
            )
            eff_state = res.output.get("effective_state", obs)
            a_idx = int(res.output["action_idx"])
            next_obs, reward, done, info = env.step(a_idx)
            if is_gated:
                next_eff = agent.augment_state(next_obs, ep_ref, eps=gate_eps, record_gate=True)
            elif is_naive_wm:
                next_eff = agent.augment_state(next_obs, ep_ref)
            else:
                next_eff = next_obs
            policy.observe_transition(eff_state, a_idx, reward, next_eff, done)
            obs = next_obs
            solved = bool(info["solved"])
            reached_junction = reached_junction or bool(info.get("reached_junction", False))

        if is_gated:
            agent.observe_episode_outcome(
                ep_ref,
                1.0 if solved else -1.0,
                reached_junction=reached_junction,
            )
        successes.append(1 if solved else 0)

    # Adversarial greedy checks: decoy explicitly contradicts true cue!
    def _eval_adversarial(true_goal: str, decoy_goal: str) -> bool:
        obs = env.reset(force_goal=true_goal, force_decoy=decoy_goal)
        ep_ref = sb.create()
        done = False
        solved = False
        while not done:
            res = agent.invoke(
                Request(
                    "choose_action",
                    {"state": obs, "gate_eps": 0.0, "record_gate": False},
                    ep_ref,
                    Budget(agent.manifest.order, 1000, 50),
                    DownwardPriors(exploration_temp=0.0),
                )
            )
            obs, _, done, info = env.step(int(res.output["action_idx"]))
            solved = bool(info["solved"])
        return solved

    window = min(60, max(1, episodes // 5))
    return GatedMemoryReport(
        name=name,
        late_accuracy=round(sum(successes[-window:]) / window, 3),
        adversarial_lr_solved=_eval_adversarial("L", "R"),
        adversarial_rl_solved=_eval_adversarial("R", "L"),
        gate_policy=agent.learned_gate_policy() if is_gated else {},
    )


# =============================================================================
# 4. UNIT TESTS: NAIVE LATCH FAILS, RL-GATED MEMORY SUCCEEDS & GENERALIZES
# =============================================================================

class TestGatedMemoryChallenge(unittest.TestCase):
    def test_naive_working_memory_gets_poisoned_by_distractors(self) -> None:
        sb = ThreadSafeScratchpad()
        policy = TraceNeurogenicPolicyBackend(seed=42, alpha=0.40, replay_sweeps=2)
        naive_o2 = WorkingMemoryOrder2Module("naive-wm-o2", SwappableOrder1Module("o1", ["pomdp"], sb, policy), sb)
        rep = run_distractor_benchmark("Naive Order-2 WM", naive_o2, policy, sb, episodes=300)

        # Decoy overwrites true cue -> fails adversarial contradiction
        self.assertFalse(rep.adversarial_lr_solved and rep.adversarial_rl_solved)
        self.assertLessEqual(rep.late_accuracy, 0.70)

    def test_rl_gated_working_memory_learns_to_latch_true_cue_and_ignore_decoys(self) -> None:
        sb = ThreadSafeScratchpad()
        policy = TraceNeurogenicPolicyBackend(seed=42, alpha=0.40, replay_sweeps=2, max_neurons=128)
        gated_o2 = GatedWorkingMemoryOrder2(
            "gated-wm-o2", SwappableOrder1Module("o1", ["pomdp"], sb, policy), sb, seed=42
        )
        rep = run_distractor_benchmark("RL-Gated Order-2 WM", gated_o2, policy, sb, episodes=450)

        self.assertTrue(rep.adversarial_lr_solved)
        self.assertTrue(rep.adversarial_rl_solved)
        self.assertGreaterEqual(rep.late_accuracy, 0.90)
        self.assertEqual(rep.gate_policy.get(0), "LATCH")
        self.assertEqual(rep.gate_policy.get(2), "IGNORE")
        self.assertEqual(rep.gate_policy.get(4), "IGNORE")

    def test_gate_discovers_shifted_true_cue_position_without_hardcoding(self) -> None:
        sb = ThreadSafeScratchpad()
        policy = TraceNeurogenicPolicyBackend(seed=19, alpha=0.40, replay_sweeps=2, max_neurons=128)
        gated_o2 = GatedWorkingMemoryOrder2(
            "gated-wm-shifted", SwappableOrder1Module("o1", ["pomdp"], sb, policy), sb, seed=19
        )
        rep = run_distractor_benchmark(
            "RL-Gated (True@2, Decoys@0,4)",
            gated_o2,
            policy,
            sb,
            true_cue_pos=2,
            decoy_positions=(0, 4),
            episodes=450,
            seed=19,
        )
        self.assertTrue(rep.adversarial_lr_solved)
        self.assertTrue(rep.adversarial_rl_solved)
        self.assertGreaterEqual(rep.late_accuracy, 0.90)
        self.assertEqual(rep.gate_policy.get(0), "IGNORE")
        self.assertEqual(rep.gate_policy.get(2), "LATCH")
        self.assertEqual(rep.gate_policy.get(4), "IGNORE")


if __name__ == "__main__":
    sb1 = ThreadSafeScratchpad()
    p1 = TraceNeurogenicPolicyBackend(seed=42, alpha=0.40, replay_sweeps=2)
    r_naive = run_distractor_benchmark(
        "Naive Order-2 WM",
        WorkingMemoryOrder2Module("naive", SwappableOrder1Module("o1", ["pomdp"], sb1, p1), sb1),
        p1,
        sb1,
        episodes=400,
    )

    sb2 = ThreadSafeScratchpad()
    p2 = TraceNeurogenicPolicyBackend(seed=42, alpha=0.40, replay_sweeps=2, max_neurons=128)
    r_gated = run_distractor_benchmark(
        "RL-Gated Order-2 WM",
        GatedWorkingMemoryOrder2("gated", SwappableOrder1Module("o1", ["pomdp"], sb2, p2), sb2, seed=42),
        p2,
        sb2,
        episodes=450,
    )

    sb3 = ThreadSafeScratchpad()
    p3 = TraceNeurogenicPolicyBackend(seed=19, alpha=0.40, replay_sweeps=2, max_neurons=128)
    r_shifted = run_distractor_benchmark(
        "RL-Gated (True@2)",
        GatedWorkingMemoryOrder2("gated-shifted", SwappableOrder1Module("o1", ["pomdp"], sb3, p3), sb3, seed=19),
        p3,
        sb3,
        true_cue_pos=2,
        decoy_positions=(0, 4),
        episodes=450,
        seed=19,
    )

    print("=== Distractor-Poisoned POMDP Challenge ===")
    for r in (r_naive, r_gated, r_shifted):
        print(
            f"{r.name:22s} | late_acc={r.late_accuracy:.1%} | "
            f"adversarial(L/R={r.adversarial_lr_solved}, R/L={r.adversarial_rl_solved}) | gate={r.gate_policy}"
        )
