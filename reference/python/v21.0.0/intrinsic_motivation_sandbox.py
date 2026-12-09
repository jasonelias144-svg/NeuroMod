from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from fractal_hardened import ThreadSafeScratchpad
from fractal_ummi_v2 import Budget, DownwardPriors, Manifest, Request, Response, UMMIModule
from order1_substrate import BackendProfile, BackendResult, ModelBackend, SwappableOrder1Module


# =============================================================================
# 1. ZERO-EXTRINSIC-REWARD OPEN-ENDED SANDBOX (With Noisy TV Trap & Causal Chain)
# =============================================================================

ACTIONS = ("UP", "DOWN", "LEFT", "RIGHT", "INTERACT")
ACTION_DELTAS = {
    0: (-1, 0),  # UP
    1: (1, 0),   # DOWN
    2: (0, -1),  # LEFT
    3: (0, 1),   # RIGHT
    4: (0, 0),   # INTERACT
}


class OpenEndedSandboxEnv:
    """
    A 5x5 reward-free open-ended sandbox (extrinsic reward is ALWAYS 0.0 during free play).

    Interactive affordances:
      - Noisy TV at (0, 4): INTERACT flips `tv_channel` to a fresh random integer (0..9999).
        Unlearnable stochasticity -> traps naive novelty / raw prediction-error agents!
      - Tool Bench at (4, 0): INTERACT picks up the tool (`has_tool = 1`).
      - Power Switch at (4, 4): INTERACT toggles `power_on = 1`.
      - Synthesis Vault at (0, 0): INTERACT while `has_tool == 1` AND `power_on == 1`
        crafts the artifact (`crafted = 1`) -- a 3-stage causal chain with ZERO external reward!
    """

    NOISY_TV_POS = (0, 4)
    TOOL_POS = (4, 0)
    SWITCH_POS = (4, 4)
    VAULT_POS = (0, 0)

    def __init__(self, size: int = 5, max_steps: int = 35, seed: int = 19) -> None:
        self.size = size
        self.max_steps = max_steps
        self._rng = random.Random(seed)
        self.pos: Tuple[int, int] = (2, 2)
        self.has_tool: int = 0
        self.power_on: int = 0
        self.crafted: int = 0
        self.tv_channel: int = 0
        self.steps: int = 0
        self.noisy_tv_interactions: int = 0

    def reset(self) -> Dict[str, Any]:
        self.pos = (2, 2)
        self.has_tool = 0
        self.power_on = 0
        self.crafted = 0
        self.tv_channel = 0
        self.steps = 0
        return self._obs()

    def _obs(self) -> Dict[str, Any]:
        return {
            "pos": self.pos,
            "has_tool": self.has_tool,
            "power_on": self.power_on,
            "crafted": self.crafted,
            "tv_channel": self.tv_channel,
        }

    def step(self, action_idx: int) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        self.steps += 1
        r, c = self.pos
        if action_idx in (0, 1, 2, 3):
            dr, dc = ACTION_DELTAS[action_idx]
            nr = max(0, min(self.size - 1, r + dr))
            nc = max(0, min(self.size - 1, c + dc))
            self.pos = (nr, nc)
        elif action_idx == 4:  # INTERACT
            if self.pos == self.NOISY_TV_POS:
                self.tv_channel = self._rng.randint(1, 9999)
                self.noisy_tv_interactions += 1
            elif self.pos == self.TOOL_POS:
                self.has_tool = 1
            elif self.pos == self.SWITCH_POS:
                self.power_on = 1
            elif self.pos == self.VAULT_POS and self.has_tool == 1 and self.power_on == 1:
                self.crafted = 1

        done = self.steps >= self.max_steps
        # Strict zero external reward during open-ended free play!
        return self._obs(), 0.0, done, {"steps": self.steps}


# =============================================================================
# 2. ORDER-1 GOAL-CONDITIONED NEUROGENIC POLICY (With Bounded Growth & Pruning)
# =============================================================================

@dataclass
class GoalNeuron:
    key: Tuple[Any, ...]  # (goal_id, pos, has_tool, power_on, crafted)
    q_values: List[float] = field(default_factory=lambda: [0.0] * len(ACTIONS))
    hits: int = 0


class GoalConditionedNeurogenicBackend(ModelBackend):
    """
    Order-1 goal-conditioned neurogenic Q-learner:
      - Grows neurons on demand for `(goal_id, state_features)` pairs (capped at `max_neurons`).
      - Supports apoptosis pruning of dead/low-hit neurons to keep memory strictly bounded.
      - Accepts ANY internally generated reward signal `r_internal` from Order-3!
    """

    def __init__(
        self,
        alpha: float = 0.40,
        gamma: float = 0.94,
        max_neurons: int = 3000,
        seed: int = 19,
    ) -> None:
        self._profile = BackendProfile("neurogenic", "goal-conditioned-o1", "micro", 1, 0.02)
        self.alpha = alpha
        self.gamma = gamma
        self.max_neurons = max_neurons
        self._rng = random.Random(seed)
        self.neurons: Dict[Tuple[Any, ...], GoalNeuron] = {}
        self.pruned_neurons: int = 0

    @property
    def profile(self) -> BackendProfile:
        return self._profile

    @staticmethod
    def state_features(obs: Dict[str, Any]) -> Tuple[Any, ...]:
        return (obs["pos"], obs["has_tool"], obs["power_on"], obs["crafted"])

    def _get_or_grow(self, goal_id: str, obs: Dict[str, Any]) -> Optional[GoalNeuron]:
        key = (goal_id,) + self.state_features(obs)
        n = self.neurons.get(key)
        if n is not None:
            return n
        if len(self.neurons) < self.max_neurons:
            n = GoalNeuron(key=key)
            self.neurons[key] = n
            return n
        return None

    def choose_action(self, goal_id: str, obs: Dict[str, Any], eps: float) -> int:
        if self._rng.random() < eps:
            return self._rng.randrange(len(ACTIONS))
        n = self._get_or_grow(goal_id, obs)
        if n is None:
            return self._rng.randrange(len(ACTIONS))
        n.hits += 1
        max_q = max(n.q_values)
        best = [i for i, q in enumerate(n.q_values) if abs(q - max_q) < 1e-9]
        return self._rng.choice(best)

    def update(
        self,
        goal_id: str,
        obs: Dict[str, Any],
        action: int,
        r_internal: float,
        next_obs: Dict[str, Any],
        done: bool,
    ) -> None:
        n = self._get_or_grow(goal_id, obs)
        if n is None:
            return
        n.hits += 1
        if done:
            target = r_internal
        else:
            nn = self._get_or_grow(goal_id, next_obs)
            next_max = max(nn.q_values) if nn is not None else 0.0
            target = r_internal + self.gamma * next_max
        n.q_values[action] += self.alpha * (target - n.q_values[action])

    def prune_dead_neurons(self, min_hits: int = 3, retired_goals: Optional[Set[str]] = None) -> int:
        retired = retired_goals or set()
        before = len(self.neurons)
        self.neurons = {
            k: v
            for k, v in self.neurons.items()
            if (k[0] not in retired) and (v.hits >= min_hits)
        }
        pruned = before - len(self.neurons)
        self.pruned_neurons += pruned
        return pruned

    def generate(self, req: Request, scratchpad: Any) -> BackendResult:
        obs = req.payload["obs"]
        goal_id = str(req.payload.get("goal_id", "explore"))
        eps = float(req.priors.exploration_temp)
        a = self.choose_action(goal_id, obs, eps)
        return BackendResult(output={"action_idx": a, "goal_id": goal_id}, raw_confidence=0.9, tokens_used=1)


# =============================================================================
# 3. INTERNAL GOAL & SELF-CHANGING REWARD ENGINE (Order-3 Intrinsic Executive)
# =============================================================================

@dataclass
class InternalGoal:
    """
    An internally authored goal + self-generated reward/evaluation function.
    May also carry a `subgoal_plan` (a sequence of already-mastered primitive skills)
    so Order-3 can compose learned skills to test imagined hypotheses without
    forcing Order-1 to relearn prerequisites from scratch!
    """
    goal_id: str
    description: str
    origin: str  # "discovered", "imagined_composite", "frontier_probe"
    evaluator: Callable[[Dict[str, Any], int, Dict[str, Any]], bool]
    subgoal_plan: Tuple[Tuple[str, Callable[[Dict[str, Any]], bool]], ...] = ()
    attempts: int = 0
    history: List[float] = field(default_factory=list)
    active: bool = True
    mastered: bool = False
    pruned_reason: Optional[str] = None

    def record_outcome(self, achieved: bool) -> None:
        self.attempts += 1
        self.history.append(1.0 if achieved else 0.0)
        if len(self.history) > 20:
            self.history.pop(0)
        if len(self.history) >= 8 and self.recent_success_rate >= 0.85:
            self.mastered = True

    @property
    def recent_success_rate(self) -> float:
        if not self.history:
            return 0.0
        window = self.history[-8:]
        return sum(window) / len(window)

    @property
    def learning_progress(self) -> float:
        """
        Competence Learning Progress (Zone of Proximal Development):
          - Untried / fresh goals get strong initial curiosity drive.
          - Imagined composite hypotheses get top priority when newly spawned.
          - Mastered goals (rate >= 0.85) -> LP drops near 0 (boredom -> switch goal!).
          - Unlearnable goals (0% after >= 12 attempts) -> LP = 0 (prune!).
        """
        if not self.active:
            return 0.0
        if self.attempts < 5:
            return 1.00 if self.origin == "imagined_composite" else 0.75
        if self.mastered:
            return 0.01
        if self.attempts >= 12 and self.recent_success_rate == 0.0:
            return 0.0
        half = max(1, len(self.history) // 2)
        past = sum(self.history[:half]) / half
        recent = sum(self.history[half:]) / max(1, len(self.history) - half)
        delta = abs(recent - past)
        zpd_bonus = 0.35 if (0.05 <= self.recent_success_rate < 0.85) else 0.05
        return delta + zpd_bonus


class IntrinsicExecutiveOrder3(UMMIModule):
    """
    Order-3 Intrinsically Motivated Executive (Self-Setting & Self-Changing Rewards):
      1. Forward Model & Predictability Filter (Noisy TV Immunity):
         Tracks outcome predictability for each `(pos, INTERACT)`. Repeated unpredictable
         outcomes (prediction accuracy < 15% -> zero Learning Progress) are classified
         as noise traps and pruned/suppressed.
      2. Autonomous Goal Discovery & Compositional Imagination:
         - Discovers repeatable state-predicate changes (`has_tool=1`, `power_on=1`,
           `crafted=1`) and authors internal goals + self-generated reward functions.
         - Imagination Engine: once 2+ distinct predicate skills are mastered, Order-3
           *imagines* composing them (`acquire_tool -> enable_power`) and then *imagines*
           testing that combined state at remaining unprobed, non-noisy corners
           (`acquire_tool -> enable_power -> visit_{r}_{c}`), discovering the 3-stage
           synthesis vault with ZERO external reward and ZERO hardcoded vault coordinates!
      3. Hierarchical Skill Composition + Hindsight Relabeling (HER) + Bounded Apoptosis:
         - Routes composite goals by dynamically chaining already-mastered primitive skills.
         - Replays transitions across active primitive goals via HER.
         - Retires noise traps / unlearnable goals and prunes dead Order-1 neurons.
    """

    CORNERS = ((0, 0), (0, 4), (4, 0), (4, 4))

    def __init__(
        self,
        module_id: str,
        o1_module: SwappableOrder1Module,
        policy: GoalConditionedNeurogenicBackend,
        scratchpad: ThreadSafeScratchpad,
        max_goals: int = 16,
        seed: int = 19,
    ) -> None:
        manifest = Manifest(
            id=module_id,
            order=3,
            capabilities=["intrinsic_motivation", "self_goal_setting", "imagination"],
            median_ms=3,
            relative_cost=0.15,
        )
        super().__init__(manifest, scratchpad)
        self.o1_module = o1_module
        self.policy = policy
        self.max_goals = max_goals
        self._rng = random.Random(seed)

        self.goals: Dict[str, InternalGoal] = {}
        self.active_goal_id: str = ""
        self.goal_switches: int = 0
        self.imagined_goals_created: int = 0
        self.goals_pruned: int = 0
        self.noisy_sites_rejected: Set[Tuple[int, int]] = set()
        self.known_effect_cells: Set[Tuple[int, int]] = set()

        self._interact_predictions: Dict[Tuple[int, int], Tuple[Any, ...]] = {}
        self._interact_accuracy_hist: Dict[Tuple[int, int], List[float]] = {}
        self._visited_cells: Dict[Tuple[int, int], int] = {}

        # Bootstrap: 4 spatial frontier probes so the agent starts moving on its own
        for corner in self.CORNERS:
            gid = f"visit_{corner[0]}_{corner[1]}"
            self._register_goal(
                InternalGoal(
                    goal_id=gid,
                    description=f"Reach & probe corner {corner}",
                    origin="frontier_probe",
                    evaluator=lambda prev, act, nxt, target=corner: prev["pos"] == target and act == 4,
                )
            )
        self._select_next_goal()

    def _register_goal(self, goal: InternalGoal) -> bool:
        if goal.goal_id in self.goals:
            return False
        active_goals = [g for g in self.goals.values() if g.active]
        if len(active_goals) >= self.max_goals:
            victims = sorted(active_goals, key=lambda g: (g.learning_progress, -g.attempts))
            if victims:
                victims[0].active = False
                victims[0].pruned_reason = "capacity_bound"
                self.goals_pruned += 1
        self.goals[goal.goal_id] = goal
        return True

    def _observe_predictability_and_discover(
        self, prev_obs: Dict[str, Any], action: int, next_obs: Dict[str, Any]
    ) -> None:
        self._visited_cells[next_obs["pos"]] = self._visited_cells.get(next_obs["pos"], 0) + 1

        # 1. Forward-model predictability check for INTERACT (Noisy TV detector)
        if action == 4:
            pos = prev_obs["pos"]
            effect_sig = (
                next_obs["has_tool"] - prev_obs["has_tool"],
                next_obs["power_on"] - prev_obs["power_on"],
                next_obs["crafted"] - prev_obs["crafted"],
                next_obs["tv_channel"],
            )
            hist = self._interact_accuracy_hist.setdefault(pos, [])
            if pos in self._interact_predictions:
                predicted = self._interact_predictions[pos]
                hist.append(1.0 if effect_sig == predicted else 0.0)
                if len(hist) > 10:
                    hist.pop(0)
            self._interact_predictions[pos] = effect_sig

            # Repeated 0% predictability -> zero Learning Progress -> prune Noisy TV trap!
            if len(hist) >= 3 and (sum(hist) / len(hist)) < 0.15:
                if pos not in self.noisy_sites_rejected:
                    self.noisy_sites_rejected.add(pos)
                    noisy_gid = f"visit_{pos[0]}_{pos[1]}"
                    if noisy_gid in self.goals and self.goals[noisy_gid].active:
                        self.goals[noisy_gid].active = False
                        self.goals[noisy_gid].pruned_reason = "unlearnable_noise_trap"
                        self.goals_pruned += 1

        # 2. Autonomous discovery of repeatable causal predicates
        if prev_obs["has_tool"] == 0 and next_obs["has_tool"] == 1:
            self.known_effect_cells.add(prev_obs["pos"])
            self._register_goal(
                InternalGoal(
                    goal_id="acquire_tool",
                    description="Self-discovered: set has_tool=1",
                    origin="discovered",
                    evaluator=lambda p, a, n: n["has_tool"] == 1,
                )
            )
        if prev_obs["power_on"] == 0 and next_obs["power_on"] == 1:
            self.known_effect_cells.add(prev_obs["pos"])
            self._register_goal(
                InternalGoal(
                    goal_id="enable_power",
                    description="Self-discovered: set power_on=1",
                    origin="discovered",
                    evaluator=lambda p, a, n: n["power_on"] == 1,
                )
            )
        if prev_obs["crafted"] == 0 and next_obs["crafted"] == 1:
            craft_pos = prev_obs["pos"]
            visit_gid = f"visit_{craft_pos[0]}_{craft_pos[1]}"
            self._register_goal(
                InternalGoal(
                    goal_id="synthesize_artifact",
                    description=f"Self-discovered 3-stage causal skill at {craft_pos}",
                    origin="discovered",
                    evaluator=lambda p, a, n: n["crafted"] == 1,
                    subgoal_plan=(
                        ("acquire_tool", lambda o: o["has_tool"] == 1),
                        ("enable_power", lambda o: o["power_on"] == 1),
                        (visit_gid, lambda o: o["crafted"] == 1),
                    ),
                )
            )

        # 3. Compositional Imagination Engine (ZERO hardcoded vault coordinates!):
        #    (a) Once tool & power are discovered, IMAGINE composing them sequentially.
        if (
            "acquire_tool" in self.goals
            and "enable_power" in self.goals
            and self.goals["acquire_tool"].recent_success_rate >= 0.60
            and self.goals["enable_power"].recent_success_rate >= 0.60
        ):
            created = self._register_goal(
                InternalGoal(
                    goal_id="imagine_tool_and_power",
                    description="Imagined composite: chain acquire_tool -> enable_power",
                    origin="imagined_composite",
                    evaluator=lambda p, a, n: n["has_tool"] == 1 and n["power_on"] == 1,
                    subgoal_plan=(
                        ("acquire_tool", lambda o: o["has_tool"] == 1),
                        ("enable_power", lambda o: o["power_on"] == 1),
                    ),
                )
            )
            if created:
                self.imagined_goals_created += 1

        #    (b) Once the agent verifies it can compose (tool & power), IMAGINE bringing
        #        that combined state to any remaining unprobed, non-noisy corner!
        if (
            "imagine_tool_and_power" in self.goals
            and self.goals["imagine_tool_and_power"].recent_success_rate >= 0.60
        ):
            for corner in self.CORNERS:
                if corner in self.known_effect_cells or corner in self.noisy_sites_rejected:
                    continue
                visit_gid = f"visit_{corner[0]}_{corner[1]}"
                gid = f"imagine_composite_at_{corner[0]}_{corner[1]}"
                created = self._register_goal(
                    InternalGoal(
                        goal_id=gid,
                        description=f"Imagined hypothesis: chain (tool -> power -> probe {corner})",
                        origin="imagined_composite",
                        evaluator=lambda p, a, n, tgt=corner: (
                            p["has_tool"] == 1 and p["power_on"] == 1 and p["pos"] == tgt and a == 4
                        ),
                        subgoal_plan=(
                            ("acquire_tool", lambda o: o["has_tool"] == 1),
                            ("enable_power", lambda o: o["power_on"] == 1),
                            (visit_gid, lambda o, tgt=corner: False),
                        ),
                    )
                )
                if created:
                    self.imagined_goals_created += 1

    def _resolve_routed_skill(self, goal_id: str, obs: Dict[str, Any]) -> str:
        """
        Fractal skill composition: if the active Order-3 goal has a `subgoal_plan`,
        route downward to the first unsatisfied primitive skill!
        """
        goal = self.goals[goal_id]
        if not goal.subgoal_plan:
            return goal_id
        for sub_gid, satisfied_fn in goal.subgoal_plan:
            if not satisfied_fn(obs):
                return sub_gid
        return goal.subgoal_plan[-1][0]

    def _reward_for_goal(
        self, goal: InternalGoal, prev_obs: Dict[str, Any], action: int, next_obs: Dict[str, Any]
    ) -> Tuple[float, bool]:
        achieved = goal.evaluator(prev_obs, action, next_obs)
        noise_penalty = -0.35 if (action == 4 and prev_obs["pos"] in self.noisy_sites_rejected) else 0.0
        if achieved:
            return 1.5 + noise_penalty, True
        return -0.02 + noise_penalty, False

    def observe_and_learn_transition(
        self, prev_obs: Dict[str, Any], action: int, next_obs: Dict[str, Any], env_done: bool
    ) -> bool:
        """
        Updates forward-model predictability, discovers/imagines new goals, and applies
        Hindsight Experience Relabeling (HER) across primitive skills.
        """
        self._observe_predictability_and_discover(prev_obs, action, next_obs)

        # HER update across all active primitive (non-composite) skills
        for gid, goal in list(self.goals.items()):
            if goal.subgoal_plan or not goal.active:
                continue
            r_int, hit = self._reward_for_goal(goal, prev_obs, action, next_obs)
            self.policy.update(gid, prev_obs, action, r_int, next_obs, env_done or hit)

        active_goal = self.goals[self.active_goal_id]
        return active_goal.evaluator(prev_obs, action, next_obs)

    def _select_next_goal(self) -> str:
        active = [g for g in self.goals.values() if g.active]
        if not active:
            return self.active_goal_id
        weights = [max(0.01, g.learning_progress) ** 2 for g in active]
        total = sum(weights)
        r = self._rng.random() * total
        acc = 0.0
        chosen = active[0]
        for g, w in zip(active, weights):
            acc += w
            if r <= acc:
                chosen = g
                break
        if chosen.goal_id != self.active_goal_id:
            if self.active_goal_id:
                self.goal_switches += 1
            self.active_goal_id = chosen.goal_id
        return self.active_goal_id

    def end_episode(self, achieved: bool) -> None:
        self.goals[self.active_goal_id].record_outcome(achieved)
        retired: Set[str] = set()
        for g in self.goals.values():
            if g.active and g.attempts >= 12 and g.recent_success_rate == 0.0:
                g.active = False
                g.pruned_reason = "zero_learning_progress"
                self.goals_pruned += 1
                retired.add(g.goal_id)
        if retired:
            self.policy.prune_dead_neurons(min_hits=2, retired_goals=retired)
        self._select_next_goal()

    def set_external_goal_for_transfer(self, goal_id: str) -> None:
        """Used ONLY during the post-free-play downstream transfer evaluation."""
        if goal_id in self.goals:
            self.active_goal_id = goal_id

    def invoke(self, req: Request) -> Response:
        obs = req.payload["obs"]
        routed_skill = self._resolve_routed_skill(self.active_goal_id, obs)
        payload = dict(req.payload)
        payload["goal_id"] = routed_skill
        return self.o1_module.invoke(
            Request(
                req.task,
                payload,
                req.scratchpad_ref,
                req.budget.slice_for_child(0.95),
                req.priors.for_child(temp_decay=1.0),
            )
        )


# =============================================================================
# 4. BENCHMARK: EXTRINSIC-ONLY vs. NAIVE CURIOSITY vs. ORDER-3 INTRINSIC EXECUTIVE
# =============================================================================

@dataclass(frozen=True)
class IntrinsicMotivationReport:
    name: str
    milestones_discovered: int          # out of 3 causal milestones: tool, power, craft
    crafted_discovered_free_play: int   # free-play episodes where artifact was crafted
    noisy_tv_interactions: int          # lower = resisted Noisy TV trap
    internal_goals_authored: int
    imagined_goals: int
    goal_switches: int
    goals_pruned: int
    neurons_active: int
    neurons_pruned: int
    downstream_craft_transfer_rate: float  # post-free-play zero-shot transfer on external craft task


def run_extrinsic_only_baseline(free_play_episodes: int = 200, seed: int = 19) -> IntrinsicMotivationReport:
    """Agent with NO inner drive (r_ext = 0.0 everywhere)."""
    env = OpenEndedSandboxEnv(seed=seed)
    policy = GoalConditionedNeurogenicBackend(seed=seed)
    discovered: Set[str] = set()
    crafted_eps = 0

    for _ in range(free_play_episodes):
        obs = env.reset()
        done = False
        ep_crafted = False
        while not done:
            a = policy.choose_action("extrinsic_only", obs, eps=0.25)
            nobs, r_ext, done, _ = env.step(a)
            policy.update("extrinsic_only", obs, a, r_ext, nobs, done)
            if nobs["has_tool"]:
                discovered.add("tool")
            if nobs["power_on"]:
                discovered.add("power")
            if nobs["crafted"]:
                discovered.add("craft")
                ep_crafted = True
            obs = nobs
        if ep_crafted:
            crafted_eps += 1

    transfer_hits = 0
    for _ in range(20):
        obs = env.reset()
        done = False
        while not done:
            a = policy.choose_action("extrinsic_only", obs, eps=0.05)
            obs, _, done, _ = env.step(a)
            if obs["crafted"]:
                transfer_hits += 1
                break

    return IntrinsicMotivationReport(
        name="Extrinsic-Only (No Drive)",
        milestones_discovered=len(discovered),
        crafted_discovered_free_play=crafted_eps,
        noisy_tv_interactions=env.noisy_tv_interactions,
        internal_goals_authored=0,
        imagined_goals=0,
        goal_switches=0,
        goals_pruned=0,
        neurons_active=len(policy.neurons),
        neurons_pruned=0,
        downstream_craft_transfer_rate=round(transfer_hits / 20.0, 3),
    )


def run_naive_novelty_curiosity_baseline(free_play_episodes: int = 200, seed: int = 19) -> IntrinsicMotivationReport:
    """
    Naive novelty / raw prediction-error curiosity agent:
      Rewards `1 / sqrt(visit_count(full_obs))` INCLUDING raw `tv_channel`.
      Because the Noisy TV generates a brand-new `tv_channel` on every press,
      raw novelty stays permanently at +1.0 -> classic Noisy TV addiction trap!
    """
    env = OpenEndedSandboxEnv(seed=seed)
    policy = GoalConditionedNeurogenicBackend(seed=seed)
    raw_visits: Dict[Tuple[Any, ...], int] = {}
    discovered: Set[str] = set()
    crafted_eps = 0

    for _ in range(free_play_episodes):
        obs = env.reset()
        done = False
        ep_crafted = False
        while not done:
            a = policy.choose_action("raw_novelty", obs, eps=0.15)
            nobs, _, done, _ = env.step(a)
            raw_sig = (nobs["pos"], nobs["has_tool"], nobs["power_on"], nobs["crafted"], nobs["tv_channel"])
            raw_visits[raw_sig] = raw_visits.get(raw_sig, 0) + 1
            r_novelty = 1.0 / math.sqrt(raw_visits[raw_sig])
            policy.update("raw_novelty", obs, a, r_novelty, nobs, done)
            if nobs["has_tool"]:
                discovered.add("tool")
            if nobs["power_on"]:
                discovered.add("power")
            if nobs["crafted"]:
                discovered.add("craft")
                ep_crafted = True
            obs = nobs
        if ep_crafted:
            crafted_eps += 1

    transfer_hits = 0
    for _ in range(20):
        obs = env.reset()
        done = False
        while not done:
            a = policy.choose_action("raw_novelty", obs, eps=0.05)
            obs, _, done, _ = env.step(a)
            if obs["crafted"]:
                transfer_hits += 1
                break

    return IntrinsicMotivationReport(
        name="Naive Curiosity (Noisy TV)",
        milestones_discovered=len(discovered),
        crafted_discovered_free_play=crafted_eps,
        noisy_tv_interactions=env.noisy_tv_interactions,
        internal_goals_authored=1,
        imagined_goals=0,
        goal_switches=0,
        goals_pruned=0,
        neurons_active=len(policy.neurons),
        neurons_pruned=0,
        downstream_craft_transfer_rate=round(transfer_hits / 20.0, 3),
    )


def run_order3_intrinsic_executive(free_play_episodes: int = 200, seed: int = 19) -> IntrinsicMotivationReport:
    """
    NeuroMod Order-3 Intrinsic Executive:
      - ZERO external reward during all `free_play_episodes`.
      - Internally discovers goals, rejects the Noisy TV via Learning Progress,
        imagines composite skill chains, switches its own reward function on boredom,
        replays experience via HER, and prunes dead goals & neurons.
    """
    sb = ThreadSafeScratchpad()
    env = OpenEndedSandboxEnv(seed=seed)
    policy = GoalConditionedNeurogenicBackend(seed=seed)
    o1 = SwappableOrder1Module("goal-o1", ["sandbox"], sb, policy)
    o3 = IntrinsicExecutiveOrder3("intrinsic-o3", o1, policy, sb, max_goals=16, seed=seed)

    discovered: Set[str] = set()
    crafted_eps = 0

    for ep in range(free_play_episodes):
        obs = env.reset()
        ep_ref = sb.create()
        done = False
        goal_achieved = False
        ep_crafted = False
        eps = 0.25 if ep < 40 else 0.10

        while not done:
            res = o3.invoke(
                Request(
                    "act",
                    {"obs": obs},
                    ep_ref,
                    Budget(3, 1000, 100),
                    DownwardPriors(exploration_temp=eps),
                )
            )
            a = int(res.output["action_idx"])
            nobs, r_ext, done, _ = env.step(a)
            assert r_ext == 0.0  # Guaranteed zero external reward!

            hit = o3.observe_and_learn_transition(obs, a, nobs, done)
            if hit:
                goal_achieved = True

            if nobs["has_tool"]:
                discovered.add("tool")
            if nobs["power_on"]:
                discovered.add("power")
            if nobs["crafted"]:
                discovered.add("craft")
                ep_crafted = True

            obs = nobs
            if goal_achieved:
                break

        if ep_crafted:
            crafted_eps += 1
        o3.end_episode(goal_achieved)

    # Consolidation apoptosis pass on low-hit neurons
    policy.prune_dead_neurons(min_hits=5)

    # Downstream zero-shot transfer test: ask Order-3 to execute its self-discovered `synthesize_artifact` skill!
    transfer_hits = 0
    if "synthesize_artifact" in o3.goals:
        o3.set_external_goal_for_transfer("synthesize_artifact")
        for _ in range(20):
            obs = env.reset()
            ep_ref = sb.create()
            done = False
            while not done:
                res = o3.invoke(
                    Request("act", {"obs": obs}, ep_ref, Budget(3, 1000, 100), DownwardPriors(exploration_temp=0.02))
                )
                a = int(res.output["action_idx"])
                obs, _, done, _ = env.step(a)
                if obs["crafted"]:
                    transfer_hits += 1
                    break

    return IntrinsicMotivationReport(
        name="Order-3 Intrinsic Executive",
        milestones_discovered=len(discovered),
        crafted_discovered_free_play=crafted_eps,
        noisy_tv_interactions=env.noisy_tv_interactions,
        internal_goals_authored=len(o3.goals),
        imagined_goals=o3.imagined_goals_created,
        goal_switches=o3.goal_switches,
        goals_pruned=o3.goals_pruned,
        neurons_active=len(policy.neurons),
        neurons_pruned=policy.pruned_neurons,
        downstream_craft_transfer_rate=round(transfer_hits / 20.0, 3),
    )


# =============================================================================
# 5. UNIT TESTS
# =============================================================================

class TestIntrinsicMotivationSandbox(unittest.TestCase):
    def test_naive_curiosity_gets_trapped_by_noisy_tv_and_extrinsic_only_fails_transfer(self) -> None:
        r_ext = run_extrinsic_only_baseline(free_play_episodes=200, seed=19)
        r_cur = run_naive_novelty_curiosity_baseline(free_play_episodes=200, seed=19)
        self.assertLess(r_ext.downstream_craft_transfer_rate, 0.25)
        self.assertGreater(r_cur.noisy_tv_interactions, 200)
        self.assertLess(r_cur.downstream_craft_transfer_rate, 0.25)

    def test_order3_intrinsic_executive_self_sets_goals_rejects_noisy_tv_and_transfers_zero_shot(self) -> None:
        r_o3 = run_order3_intrinsic_executive(free_play_episodes=200, seed=19)
        # Discovers all 3 causal milestones (tool, power, craft) with ZERO external reward!
        self.assertEqual(r_o3.milestones_discovered, 3)
        self.assertGreater(r_o3.crafted_discovered_free_play, 10)
        # Resists the Noisy TV trap via Learning Progress predictability filter
        self.assertLess(r_o3.noisy_tv_interactions, 60)
        # Authors internal goals, imagines composite goals, switches rewards, and prunes dead units
        self.assertGreaterEqual(r_o3.imagined_goals, 2)
        self.assertGreater(r_o3.goal_switches, 20)
        self.assertGreater(r_o3.goals_pruned, 0)
        self.assertGreater(r_o3.neurons_pruned, 0)
        # High zero-shot transfer on the 3-step causal chain after reward-free play!
        self.assertGreaterEqual(r_o3.downstream_craft_transfer_rate, 0.85)


if __name__ == "__main__":
    reports = [
        run_extrinsic_only_baseline(free_play_episodes=200, seed=19),
        run_naive_novelty_curiosity_baseline(free_play_episodes=200, seed=19),
        run_order3_intrinsic_executive(free_play_episodes=200, seed=19),
    ]
    print("=== Rung 8: Reward-Free Open-Ended Sandbox (Zero External Reward + Noisy TV Trap) ===")
    for r in reports:
        print(
            f"{r.name:27s} | milestones={r.milestones_discovered}/3 | crafted_eps={r.crafted_discovered_free_play:3d} | "
            f"noisy_tv={r.noisy_tv_interactions:4d} | goals={r.internal_goals_authored:2d} "
            f"(img={r.imagined_goals}, sw={r.goal_switches:3d}, pr={r.goals_pruned}) | "
            f"neurons={r.neurons_active:3d} (pr={r.neurons_pruned:3d}) | "
            f"zero_shot_transfer={r.downstream_craft_transfer_rate*100:5.1f}%"
        )
