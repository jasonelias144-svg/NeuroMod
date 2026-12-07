from __future__ import annotations

import random
import unittest
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from fractal_hardened import ThreadSafeScratchpad
from fractal_ummi_v2 import Budget, DownwardPriors, Manifest, Request, Response, UMMIModule
from hard_challenges import TraceNeurogenicPolicyBackend
from order1_substrate import SwappableOrder1Module


# =============================================================================
# 1. POMDP T-MAZE ENVIRONMENT (Mathematically Unsolvable >50% Without Memory)
# =============================================================================

# Actions: 0 = FORWARD, 1 = TURN_LEFT, 2 = TURN_RIGHT, 3 = WAIT
TM_ACTIONS = ["FWD", "LEFT", "RIGHT", "WAIT"]


class POMDPTMazeEnv:
    """
    Classic Partially Observable Markov Decision Process (POMDP) T-Maze:
      - At pos=0: reveals cue ("CUE_L", 0) or ("CUE_R", 0).
      - At pos=1..corridor_len-1: blind corridor -> observation is ("CORRIDOR", pos).
      - At pos=corridor_len: T-junction -> observation is ("JUNCTION", corridor_len).
          * Choosing the arm matching the vanished cue -> +1.0 (success)
          * Choosing the opposite arm -> -1.0 (failure)
    Any memoryless Order-1 policy is mathematically capped at ~50% accuracy.
    """

    def __init__(self, corridor_len: int = 8, seed: int = 42) -> None:
        self.corridor_len = corridor_len
        self.max_steps = corridor_len + 10
        self._rng = random.Random(seed)
        self.pos = 0
        self.steps = 0
        self.secret_goal = "L"

    def reset(self, force_goal: Optional[str] = None) -> Tuple[str, int]:
        self.pos = 0
        self.steps = 0
        self.secret_goal = force_goal if force_goal in ("L", "R") else self._rng.choice(["L", "R"])
        return (f"CUE_{self.secret_goal}", 0)

    def step(self, action_idx: int) -> Tuple[Tuple[str, int], float, bool, Dict[str, Any]]:
        self.steps += 1

        if self.pos < self.corridor_len:
            if action_idx == 0:  # FORWARD
                self.pos += 1
                reward = -0.01
            else:
                reward = -0.10  # Wall bump in corridor
            obs = ("JUNCTION", self.pos) if self.pos == self.corridor_len else ("CORRIDOR", self.pos)
            done = self.steps >= self.max_steps
            return obs, reward, done, {"solved": False, "secret_goal": self.secret_goal}

        # At T-junction (pos == corridor_len)
        if action_idx == 1:  # LEFT
            solved = self.secret_goal == "L"
            return ("TERM", self.pos), (1.0 if solved else -1.0), True, {"solved": solved, "secret_goal": self.secret_goal}
        if action_idx == 2:  # RIGHT
            solved = self.secret_goal == "R"
            return ("TERM", self.pos), (1.0 if solved else -1.0), True, {"solved": solved, "secret_goal": self.secret_goal}

        # Non-branching action at junction
        done = self.steps >= self.max_steps
        return ("JUNCTION", self.pos), -0.10, done, {"solved": False, "secret_goal": self.secret_goal}


# =============================================================================
# 2. ORDER-2 WORKING-MEMORY MODULE (Latches Vanished Cues in UMMI Scratchpad)
# =============================================================================

class WorkingMemoryOrder2Module(UMMIModule):
    """
    Order-2 prefrontal working-memory layer wrapping an unmodified Order-1 policy:
      - Monitors incoming sensory observations for salient cues ("CUE_*").
      - Latches the cue into the episode's isolated UMMI Scratchpad (`wm_cue`).
      - Augments the Order-1 child's state with the latched working memory so
        the Order-1 neurogenic policy can differentiate distinct junction neurons
        for ("JUNCTION", L, "CUE_L") vs. ("JUNCTION", L, "CUE_R").
    """

    def __init__(self, module_id: str, child: UMMIModule, scratchpad: ThreadSafeScratchpad) -> None:
        manifest = Manifest(
            id=module_id,
            order=child.manifest.order + 1,
            capabilities=sorted(set(child.manifest.capabilities) | {"working_memory", "pomdp"}),
            median_ms=child.manifest.median_ms + 1,
            relative_cost=child.manifest.relative_cost,
        )
        super().__init__(manifest, scratchpad)
        self._child = child

    def augment_state(self, raw_obs: Tuple[str, int], scratchpad_ref: str) -> Tuple[Any, ...]:
        tag, pos = raw_obs
        if tag.startswith("CUE_"):
            self.scratchpad.write(scratchpad_ref, "wm_cue", tag)
        latched = self.scratchpad.read(scratchpad_ref, "wm_cue") or "NONE"
        return (tag, pos, latched)

    def invoke(self, req: Request) -> Response:
        raw_obs = tuple(req.payload["state"])
        aug_state = self.augment_state(raw_obs, req.scratchpad_ref)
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
# 3. POMDP EVALUATION & HEAD-TO-HEAD BENCHMARK
# =============================================================================

@dataclass(frozen=True)
class POMDPBenchmarkResult:
    name: str
    corridor_len: int
    episodes: int
    late_accuracy: float
    greedy_left_solved: bool
    greedy_right_solved: bool
    neurons_grown: int


def run_pomdp_experiment(
    name: str,
    agent: UMMIModule,
    policy: TraceNeurogenicPolicyBackend,
    sb: ThreadSafeScratchpad,
    corridor_len: int = 8,
    episodes: int = 160,
    seed: int = 42,
) -> POMDPBenchmarkResult:
    env = POMDPTMazeEnv(corridor_len=corridor_len, seed=seed)
    successes: List[int] = []
    has_wm = isinstance(agent, WorkingMemoryOrder2Module)

    for ep in range(episodes):
        obs = env.reset()
        ep_ref = sb.create()  # Episode-scoped working memory scratchpad
        policy.reset_episode()
        frac = ep / max(1, episodes - 1)
        eps = 0.70 + frac * (0.03 - 0.70)
        done = False
        solved = False

        while not done:
            res = agent.invoke(
                Request(
                    "choose_action",
                    {"state": obs},
                    ep_ref,
                    Budget(agent.manifest.order, 1000, 50),
                    DownwardPriors(exploration_temp=eps),
                )
            )
            eff_state = res.output.get("effective_state", obs)
            a_idx = int(res.output["action_idx"])
            next_obs, reward, done, info = env.step(a_idx)
            next_eff = agent.augment_state(next_obs, ep_ref) if has_wm else next_obs
            policy.observe_transition(eff_state, a_idx, reward, next_eff, done)
            obs = next_obs
            solved = bool(info["solved"])

        successes.append(1 if solved else 0)

    # Deterministic greedy check on BOTH Left and Right cues
    def _eval_greedy(goal: str) -> bool:
        obs = env.reset(force_goal=goal)
        ep_ref = sb.create()
        done = False
        solved = False
        while not done:
            res = agent.invoke(
                Request(
                    "choose_action",
                    {"state": obs},
                    ep_ref,
                    Budget(agent.manifest.order, 1000, 50),
                    DownwardPriors(exploration_temp=0.0),
                )
            )
            obs, _, done, info = env.step(int(res.output["action_idx"]))
            solved = bool(info["solved"])
        return solved

    window = min(40, max(1, episodes // 4))
    return POMDPBenchmarkResult(
        name=name,
        corridor_len=corridor_len,
        episodes=episodes,
        late_accuracy=round(sum(successes[-window:]) / window, 3),
        greedy_left_solved=_eval_greedy("L"),
        greedy_right_solved=_eval_greedy("R"),
        neurons_grown=policy.neurons_grown,
    )


# =============================================================================
# 4. UNIT TESTS: PROVING ORDER-1 CEILING (~50%) VS ORDER-2 MASTERY (100%)
# =============================================================================

class TestPOMDPMemoryChallenge(unittest.TestCase):
    def test_stateless_order1_hits_50_percent_pomdp_ceiling(self) -> None:
        sb = ThreadSafeScratchpad()
        policy = TraceNeurogenicPolicyBackend(seed=42)
        o1 = SwappableOrder1Module("stateless-o1", ["pomdp"], sb, policy)
        res = run_pomdp_experiment("Stateless Order-1", o1, policy, sb, corridor_len=8, episodes=160)

        # Cannot solve BOTH left and right deterministically without memory
        self.assertFalse(res.greedy_left_solved and res.greedy_right_solved)
        self.assertLessEqual(res.late_accuracy, 0.70)

    def test_order2_working_memory_breaks_ceiling_to_100_percent(self) -> None:
        sb = ThreadSafeScratchpad()
        policy = TraceNeurogenicPolicyBackend(seed=42)
        o1 = SwappableOrder1Module("leaf-o1", ["pomdp"], sb, policy)
        o2_wm = WorkingMemoryOrder2Module("wm-o2", o1, sb)
        res = run_pomdp_experiment("Order-2 Working Memory", o2_wm, policy, sb, corridor_len=8, episodes=160)

        self.assertTrue(res.greedy_left_solved)
        self.assertTrue(res.greedy_right_solved)
        self.assertGreaterEqual(res.late_accuracy, 0.90)

    def test_long_blind_corridor_15_steps_retains_cue_without_decay(self) -> None:
        sb = ThreadSafeScratchpad()
        policy = TraceNeurogenicPolicyBackend(seed=7, max_neurons=128)
        o1 = SwappableOrder1Module("leaf-o1", ["pomdp"], sb, policy)
        o2_wm = WorkingMemoryOrder2Module("wm-o2", o1, sb)
        res = run_pomdp_experiment("Order-2 Long Corridor (L=15)", o2_wm, policy, sb, corridor_len=15, episodes=220)

        self.assertTrue(res.greedy_left_solved)
        self.assertTrue(res.greedy_right_solved)
        self.assertGreaterEqual(res.late_accuracy, 0.90)


if __name__ == "__main__":
    sb1 = ThreadSafeScratchpad()
    p1 = TraceNeurogenicPolicyBackend(seed=42)
    r_o1 = run_pomdp_experiment("Stateless Order-1", SwappableOrder1Module("o1", ["pomdp"], sb1, p1), p1, sb1, corridor_len=8)

    sb2 = ThreadSafeScratchpad()
    p2 = TraceNeurogenicPolicyBackend(seed=42)
    r_o2 = run_pomdp_experiment(
        "Order-2 Working Memory",
        WorkingMemoryOrder2Module("wm-o2", SwappableOrder1Module("o1", ["pomdp"], sb2, p2), sb2),
        p2,
        sb2,
        corridor_len=8,
    )

    print("=== POMDP T-Maze Memory Challenge (Corridor L=8) ===")
    for r in (r_o1, r_o2):
        print(
            f"{r.name:24s} | late_acc={r.late_accuracy:.1%} | "
            f"greedy(L={r.greedy_left_solved}, R={r.greedy_right_solved}) | neurons={r.neurons_grown}"
        )
