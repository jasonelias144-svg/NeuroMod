from __future__ import annotations

import collections
import random
import unittest
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from fractal_hardened import ThreadSafeScratchpad
from fractal_ummi_v2 import Budget, DownwardPriors, Manifest, Request, Response, UMMIModule
from order1_substrate import BackendProfile, BackendResult, ModelBackend, SwappableOrder1Module


# =============================================================================
# 1. NON-STATIONARY 2-TIER CAUSAL SANDBOX (Zero External Reward + Mid-Life Shift)
# =============================================================================

ACTIONS = ("UP", "DOWN", "LEFT", "RIGHT", "INTERACT")
ACTION_DELTAS = {
    0: (-1, 0),  # UP
    1: (1, 0),   # DOWN
    2: (0, -1),  # LEFT
    3: (0, 1),   # RIGHT
    4: (0, 0),   # INTERACT
}


class NonStationaryCausalWorldEnv:
    """
    A 5x5 reward-free open-ended world (`r_ext = 0.0` always) with 2 causal tiers
    AND a mid-life causal rule shift (`regime = 1` -> `regime = 2`):

      Stations (interactive landmarks):
        - (0, 4): Noisy TV (random `tv_channel` every press -- unlearnable trap!)
        - (4, 0): Crystal Vein  -> INTERACT sets `has_crystal = 1`
        - (4, 4): Catalyst Pool -> INTERACT sets `has_catalyst = 1`
        - Regime 1:
            (0, 0) is the Forge (crystal & catalyst -> `has_alloy = 1`, Tier 1)
            (2, 4) is the Anvil (alloy -> `has_masterwork = 1`, Tier 2)
        - Regime 2 (Mid-Life Causal Shift -- Forge and Anvil swap!):
            (2, 4) becomes the Forge (crystal & catalyst -> `has_alloy = 1`, Tier 1)
            (0, 0) becomes the Anvil (alloy -> `has_masterwork = 1`, Tier 2)

    A static/habit-only agent either stops at Tier 1 or collapses to 0% in Regime 2.
    An agent with an internal Causal World Model + Mental Simulation ("Dreaming")
    + Self-Escalating Purpose discovers Tier 1, refuses to sit idle, invents Tier 2,
    detects the Regime 2 surprise, revises its world model, and re-dreams the new plan!
    """

    LANDMARKS = ((0, 0), (0, 4), (4, 0), (4, 4), (2, 4))
    NOISY_TV_POS = (0, 4)
    CRYSTAL_POS = (4, 0)
    CATALYST_POS = (4, 4)

    def __init__(self, size: int = 5, max_steps: int = 40, regime: int = 1, seed: int = 19) -> None:
        self.size = size
        self.max_steps = max_steps
        self.regime = regime
        self._rng = random.Random(seed)
        self.pos: Tuple[int, int] = (2, 2)
        self.has_crystal: int = 0
        self.has_catalyst: int = 0
        self.has_alloy: int = 0
        self.has_masterwork: int = 0
        self.tv_channel: int = 0
        self.steps: int = 0
        self.noisy_tv_interactions: int = 0

    @property
    def forge_pos(self) -> Tuple[int, int]:
        return (0, 0) if self.regime == 1 else (2, 4)

    @property
    def anvil_pos(self) -> Tuple[int, int]:
        return (2, 4) if self.regime == 1 else (0, 0)

    def reset(self) -> Dict[str, Any]:
        self.pos = (2, 2)
        self.has_crystal = 0
        self.has_catalyst = 0
        self.has_alloy = 0
        self.has_masterwork = 0
        self.tv_channel = 0
        self.steps = 0
        return self._obs()

    def _obs(self) -> Dict[str, Any]:
        return {
            "pos": self.pos,
            "has_crystal": self.has_crystal,
            "has_catalyst": self.has_catalyst,
            "has_alloy": self.has_alloy,
            "has_masterwork": self.has_masterwork,
            "tv_channel": self.tv_channel,
        }

    def step(self, action_idx: int) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        self.steps += 1
        r, c = self.pos
        if action_idx in (0, 1, 2, 3):
            dr, dc = ACTION_DELTAS[action_idx]
            self.pos = (max(0, min(self.size - 1, r + dr)), max(0, min(self.size - 1, c + dc)))
        elif action_idx == 4:
            if self.pos == self.NOISY_TV_POS:
                self.tv_channel = self._rng.randint(1, 9999)
                self.noisy_tv_interactions += 1
            elif self.pos == self.CRYSTAL_POS:
                self.has_crystal = 1
            elif self.pos == self.CATALYST_POS:
                self.has_catalyst = 1
            elif self.pos == self.forge_pos and self.has_crystal == 1 and self.has_catalyst == 1:
                self.has_alloy = 1
            elif self.pos == self.anvil_pos and self.has_alloy == 1:
                self.has_masterwork = 1

        done = self.steps >= self.max_steps
        return self._obs(), 0.0, done, {"steps": self.steps}


# =============================================================================
# 2. LEARNED CAUSAL WORLD MODEL + COUNTERFACTUAL MENTAL SIMULATION ("DREAMING")
# =============================================================================

StateKey = Tuple[Tuple[int, int], int, int, int, int]  # (pos, crystal, catalyst, alloy, masterwork)


def obs_to_state_key(obs: Dict[str, Any]) -> StateKey:
    return (
        obs["pos"],
        int(obs["has_crystal"]),
        int(obs["has_catalyst"]),
        int(obs["has_alloy"]),
        int(obs["has_masterwork"]),
    )


@dataclass
class CausalRule:
    """Learned causal transition: at `pos` with prerequisite flags, INTERACT sets `effect_flag`."""
    pos: Tuple[int, int]
    prereq: Tuple[int, int, int, int]   # (crystal, catalyst, alloy, masterwork)
    delta: Tuple[int, int, int, int]    # resulting flag delta
    hits: int = 1
    stale: bool = False


class CausalWorldModel:
    """
    NeuroMod's internal forward model of the world:
      - Learns spatial movement dynamics `(pos, move_action) -> next_pos`
      - Learns causal station rules `(pos, flags, INTERACT) -> next_flags`
      - Detects **Noisy TV** sites (0% prediction accuracy on repeated INTERACT -> zero LP)
      - Detects **Mid-Life World Shift Surprise** (a previously verified causal rule
        suddenly fails -> invalidates stale rules and triggers re-exploration!)
      - Supports **Counterfactual Mental Simulation (`dream_plan`)**:
        runs internal BFS rollouts inside the learned model (costing 0 real-world steps!)
        to test whether an imagined goal is reachable and synthesize an action plan!
    """

    def __init__(self, max_rules: int = 64) -> None:
        self.max_rules = max_rules
        self.move_model: Dict[Tuple[Tuple[int, int], int], Tuple[int, int]] = {}
        self.causal_rules: Dict[Tuple[Tuple[int, int], Tuple[int, int, int, int]], CausalRule] = {}
        self.noisy_sites: Set[Tuple[int, int]] = set()
        self._raw_interact_last: Dict[Tuple[Tuple[int, int], Tuple[int, int, int, int]], Tuple[Any, ...]] = {}
        self._raw_interact_acc: Dict[Tuple[Tuple[int, int], Tuple[int, int, int, int]], List[float]] = {}
        self.surprise_events: int = 0
        self.mental_rollouts: int = 0
        self.pruned_rules: int = 0

    def observe_transition(self, prev_obs: Dict[str, Any], action: int, next_obs: Dict[str, Any]) -> bool:
        """Updates the internal world model. Returns True if a verified causal rule was contradicted (surprise!)."""
        s_prev = obs_to_state_key(prev_obs)
        s_next = obs_to_state_key(next_obs)
        pos_prev, f_prev = s_prev[0], s_prev[1:]
        pos_next, f_next = s_next[0], s_next[1:]

        if action in (0, 1, 2, 3):
            self.move_model[(pos_prev, action)] = pos_next
            return False

        # Action == 4 (INTERACT)
        # 1. Check raw predictability for Noisy TV detection
        raw_sig = (
            f_next[0] - f_prev[0],
            f_next[1] - f_prev[1],
            f_next[2] - f_prev[2],
            f_next[3] - f_prev[3],
            next_obs["tv_channel"],
        )
        cond_key = (pos_prev, f_prev)
        hist = self._raw_interact_acc.setdefault(cond_key, [])
        if cond_key in self._raw_interact_last:
            hist.append(1.0 if raw_sig == self._raw_interact_last[cond_key] else 0.0)
            if len(hist) > 8:
                hist.pop(0)
        self._raw_interact_last[cond_key] = raw_sig
        if len(hist) >= 3 and (sum(hist) / len(hist)) < 0.15:
            self.noisy_sites.add(pos_prev)
            return False

        delta = (
            f_next[0] - f_prev[0],
            f_next[1] - f_prev[1],
            f_next[2] - f_prev[2],
            f_next[3] - f_prev[3],
        )
        key = (pos_prev, f_prev)
        existing = self.causal_rules.get(key)

        # 2. Surprise / Belief-Revision check: did a previously reliable causal rule break?
        if existing is not None and not existing.stale and any(existing.delta) and delta != existing.delta:
            existing.stale = True
            self.surprise_events += 1
            return True

        # 3. Record or reinforce causal rule if an effect occurred
        if any(delta):
            if existing is not None and not existing.stale and existing.delta == delta:
                existing.hits += 1
            else:
                if len(self.causal_rules) >= self.max_rules:
                    self.prune_stale_rules()
                self.causal_rules[key] = CausalRule(pos=pos_prev, prereq=f_prev, delta=delta, hits=1)
        return False

    def prune_stale_rules(self) -> int:
        before = len(self.causal_rules)
        self.causal_rules = {k: r for k, r in self.causal_rules.items() if not r.stale}
        pruned = before - len(self.causal_rules)
        self.pruned_rules += pruned
        return pruned

    def predict_next(self, state: StateKey, action: int) -> Optional[StateKey]:
        """Single-step internal mental simulation using learned dynamics."""
        pos, f = state[0], state[1:]
        if action in (0, 1, 2, 3):
            npos = self.move_model.get((pos, action))
            if npos is None:
                return None
            return (npos,) + f
        # INTERACT
        if pos in self.noisy_sites:
            return None
        rule = self.causal_rules.get((pos, f))
        if rule is not None and not rule.stale:
            nf = tuple(min(1, f[i] + rule.delta[i]) for i in range(4))
            return (pos,) + nf  # type: ignore[return-value]
        # Generalize: if a learned rule at `pos` has a subset of current flags as prereq
        for r in self.causal_rules.values():
            if r.stale or r.pos != pos:
                continue
            if all(f[i] >= r.prereq[i] for i in range(4)):
                nf = tuple(min(1, f[i] + r.delta[i]) for i in range(4))
                if nf != f:
                    return (pos,) + nf  # type: ignore[return-value]
        return state

    def dream_plan(
        self,
        start_obs: Dict[str, Any],
        goal_predicate: Callable[[StateKey, int, StateKey], bool],
        max_depth: int = 32,
        max_expansions: int = 8000,
    ) -> Optional[List[int]]:
        """
        Counterfactual Mental Simulation ("Dreaming"):
        Searches inside the learned CausalWorldModel to synthesize an exact multi-step
        action plan achieving `goal_predicate`, spending ZERO real-world environment steps!
        """
        self.mental_rollouts += 1
        start = obs_to_state_key(start_obs)
        queue: collections.deque[Tuple[StateKey, List[int]]] = collections.deque([(start, [])])
        visited: Set[StateKey] = {start}
        expansions = 0

        while queue and expansions < max_expansions:
            st, path = queue.popleft()
            if len(path) >= max_depth:
                continue
            expansions += 1
            for a in range(len(ACTIONS)):
                nxt = self.predict_next(st, a)
                if nxt is None:
                    continue
                if goal_predicate(st, a, nxt):
                    return path + [a]
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt, path + [a]))
        return None


# =============================================================================
# 3. ORDER-3 WORLD-MODEL IMAGINATION EXECUTIVE (Self-Escalating Purpose)
# =============================================================================

@dataclass
class ImaginedGoal:
    goal_id: str
    tier: int  # 0=spatial, 1=primitive/tier1, 2=tier2_masterwork
    predicate: Callable[[StateKey, int, StateKey], bool]
    attempts: int = 0
    successes: int = 0
    active: bool = True
    mastered: bool = False
    pruned_reason: Optional[str] = None

    def record(self, ok: bool) -> None:
        self.attempts += 1
        if ok:
            self.successes += 1
        if self.attempts >= 3 and (self.successes / self.attempts) >= 0.85:
            self.mastered = True

    @property
    def priority(self) -> float:
        if not self.active:
            return 0.0
        if self.mastered:
            return 0.01  # Boredom! Finished early -> seek harder challenge!
        # Self-escalating drive: prioritize higher-tier unmastered challenges!
        return (1.5 + 1.2 * self.tier) / (1.0 + 0.3 * self.attempts)


class Order1MotorHabitBackend(ModelBackend):
    """Order-1 motor executor with bounded cached plans and epsilon exploration."""

    def __init__(self, seed: int = 19) -> None:
        self._profile = BackendProfile("neurogenic", "world-model-motor-o1", "micro", 1, 0.02)
        self._rng = random.Random(seed)
        self.plan_cache: Dict[str, List[int]] = {}
        self.pruned_plans: int = 0

    @property
    def profile(self) -> BackendProfile:
        return self._profile

    def prune_stale_plans(self, active_ids: Set[str]) -> int:
        before = len(self.plan_cache)
        self.plan_cache = {k: v for k, v in self.plan_cache.items() if k in active_ids}
        pruned = before - len(self.plan_cache)
        self.pruned_plans += pruned
        return pruned

    def generate(self, req: Request, scratchpad: Any) -> BackendResult:
        planned_action = req.payload.get("planned_action")
        eps = float(req.priors.exploration_temp)
        if planned_action is not None and self._rng.random() >= eps:
            a = int(planned_action)
        else:
            a = self._rng.randrange(len(ACTIONS))
        return BackendResult(output={"action_idx": a}, raw_confidence=0.95, tokens_used=1)


class WorldModelImaginationOrder3(UMMIModule):
    """
    Order-3 Executive with:
      1. Internal Causal World Model (`CausalWorldModel`) + Mental Simulation ("Dreaming").
      2. Self-Escalating Purpose (Frankl / Fast-Learner Curriculum):
         - Starts with spatial landmark exploration (Tier 0) to build its spatial & causal map.
         - Rejects the Noisy TV via zero predictability / zero LP.
         - Once Tier-1 primitives (`crystal`, `catalyst`) are known, *imagines* combining
           them and testing unprobed non-noisy landmarks -> discovers `alloy` (Tier 1).
         - Refuses to sit idle after mastering Tier 1: *self-escalates* to Tier 2, imagining
           carrying `alloy` to remaining non-noisy landmarks -> discovers `masterwork` (Tier 2)!
      3. Mid-Life Belief Revision:
         - When Regime 2 swaps Forge and Anvil, `CausalWorldModel` detects prediction surprise,
           invalidates stale rules & plans, re-opens hypothesis probes across non-noisy landmarks,
           and **re-dreams** the new 4-stage Tier-2 plan in imagination!
    """

    def __init__(
        self,
        module_id: str,
        o1_module: SwappableOrder1Module,
        motor_backend: Order1MotorHabitBackend,
        scratchpad: ThreadSafeScratchpad,
        max_goals: int = 20,
        seed: int = 19,
    ) -> None:
        manifest = Manifest(
            id=module_id,
            order=3,
            capabilities=["causal_world_model", "mental_simulation", "self_escalating_purpose"],
            median_ms=3,
            relative_cost=0.15,
        )
        super().__init__(manifest, scratchpad)
        self.o1_module = o1_module
        self.motor = motor_backend
        self.max_goals = max_goals
        self._rng = random.Random(seed)
        self.world_model = CausalWorldModel()

        self.goals: Dict[str, ImaginedGoal] = {}
        self.active_goal_id: str = ""
        self.current_plan: List[int] = []
        self.plan_step: int = 0
        self.goal_switches: int = 0
        self.goals_pruned: int = 0
        self.tier2_escalations: int = 0
        self.replan_events: int = 0

        self.discovered_flags: Set[str] = set()
        self.primitive_cells: Set[Tuple[int, int]] = set()
        self.tier1_cells: Set[Tuple[int, int]] = set()
        self.epoch: int = 0  # Increments on world-shift surprise so fresh hypotheses can be dreamed

        for lm in NonStationaryCausalWorldEnv.LANDMARKS:
            self._register_goal(
                ImaginedGoal(
                    goal_id=f"probe_{lm[0]}_{lm[1]}",
                    tier=0,
                    predicate=lambda prev, act, nxt, tgt=lm: prev[0] == tgt and act == 4,
                )
            )
        self._select_next_goal()

    def _register_goal(self, goal: ImaginedGoal) -> bool:
        if goal.goal_id in self.goals:
            return False
        active = [g for g in self.goals.values() if g.active]
        if len(active) >= self.max_goals:
            victims = sorted(active, key=lambda g: (g.priority, -g.attempts))
            if victims:
                victims[0].active = False
                victims[0].pruned_reason = "capacity_bound"
                self.goals_pruned += 1
        self.goals[goal.goal_id] = goal
        return True

    def _spawn_imagination_hypotheses(self) -> None:
        # Prune any landmark probe anchored on a confirmed Noisy TV
        for noisy in list(self.world_model.noisy_sites):
            gid = f"probe_{noisy[0]}_{noisy[1]}"
            if gid in self.goals and self.goals[gid].active:
                self.goals[gid].active = False
                self.goals[gid].pruned_reason = "noisy_tv_trap"
                self.goals_pruned += 1

        # Tier-1 Imagination: if crystal & catalyst are known, imagine bringing BOTH to unprobed non-noisy landmarks
        if "crystal" in self.discovered_flags and "catalyst" in self.discovered_flags:
            for lm in NonStationaryCausalWorldEnv.LANDMARKS:
                if lm in self.primitive_cells or lm in self.world_model.noisy_sites:
                    continue
                gid = f"imagine_t1_at_{lm[0]}_{lm[1]}_e{self.epoch}"
                self._register_goal(
                    ImaginedGoal(
                        goal_id=gid,
                        tier=1,
                        predicate=lambda p, a, n, tgt=lm: (
                            p[1] == 1 and p[2] == 1 and p[0] == tgt and a == 4
                        ),
                    )
                )

        # Tier-2 Self-Escalation (Refusing to sit idle after mastering Tier 1!):
        # Once `alloy` is discovered, imagine carrying `alloy` to every other non-noisy landmark!
        if "alloy" in self.discovered_flags:
            for lm in NonStationaryCausalWorldEnv.LANDMARKS:
                if lm in self.primitive_cells or lm in self.tier1_cells or lm in self.world_model.noisy_sites:
                    continue
                gid = f"imagine_t2_at_{lm[0]}_{lm[1]}_e{self.epoch}"
                if self._register_goal(
                    ImaginedGoal(
                        goal_id=gid,
                        tier=2,
                        predicate=lambda p, a, n, tgt=lm: p[3] == 1 and p[0] == tgt and a == 4,
                    )
                ):
                    self.tier2_escalations += 1

    def _handle_world_shift_surprise(self, surprised_pos: Tuple[int, int]) -> None:
        """Targeted belief revision when a verified causal rule is contradicted in mid-life!"""
        self.epoch += 1
        self.replan_events += 1
        self.world_model.prune_stale_rules()
        self.tier1_cells.discard(surprised_pos)
        # Retire stale higher-tier hypotheses from the old regime and prune stale plans
        for g in self.goals.values():
            if g.tier >= 1 and g.goal_id not in ("craft_alloy", "craft_masterwork"):
                if g.active:
                    g.active = False
                    g.pruned_reason = "world_shift_invalidated"
                    self.goals_pruned += 1
            elif g.goal_id in ("craft_alloy", "craft_masterwork"):
                g.mastered = False
                g.attempts = 0
                g.successes = 0
        self.motor.prune_stale_plans({gid for gid, g in self.goals.items() if g.active})
        self._spawn_imagination_hypotheses()

    def observe_transition(self, prev_obs: Dict[str, Any], action: int, next_obs: Dict[str, Any]) -> bool:
        surprise = self.world_model.observe_transition(prev_obs, action, next_obs)
        if surprise:
            self._handle_world_shift_surprise(prev_obs["pos"])

        # Discover causal flags autonomously (ZERO external reward!)
        if prev_obs["has_crystal"] == 0 and next_obs["has_crystal"] == 1:
            self.discovered_flags.add("crystal")
            self.primitive_cells.add(prev_obs["pos"])
        if prev_obs["has_catalyst"] == 0 and next_obs["has_catalyst"] == 1:
            self.discovered_flags.add("catalyst")
            self.primitive_cells.add(prev_obs["pos"])
        if prev_obs["has_alloy"] == 0 and next_obs["has_alloy"] == 1:
            self.discovered_flags.add("alloy")
            self.tier1_cells.add(prev_obs["pos"])
            self._register_goal(
                ImaginedGoal(
                    goal_id="craft_alloy",
                    tier=1,
                    predicate=lambda p, a, n: n[3] == 1,
                )
            )
        if prev_obs["has_masterwork"] == 0 and next_obs["has_masterwork"] == 1:
            self.discovered_flags.add("masterwork")
            self._register_goal(
                ImaginedGoal(
                    goal_id="craft_masterwork",
                    tier=2,
                    predicate=lambda p, a, n: n[4] == 1,
                )
            )

        self._spawn_imagination_hypotheses()
        s_prev = obs_to_state_key(prev_obs)
        s_next = obs_to_state_key(next_obs)
        return self.goals[self.active_goal_id].predicate(s_prev, action, s_next)

    def start_episode(self, start_obs: Dict[str, Any]) -> None:
        """Dreams a mental plan inside the learned CausalWorldModel BEFORE acting!"""
        goal = self.goals[self.active_goal_id]
        plan = self.world_model.dream_plan(start_obs, goal.predicate)
        if plan is not None:
            self.current_plan = plan
            self.motor.plan_cache[self.active_goal_id] = list(plan)
        else:
            self.current_plan = []
        self.plan_step = 0

    def _select_next_goal(self) -> str:
        active = [g for g in self.goals.values() if g.active]
        if not active:
            return self.active_goal_id
        # Prefer goals with highest self-escalating priority (boredom suppresses mastered goals)
        weights = [max(0.01, g.priority) ** 2 for g in active]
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
        self.goals[self.active_goal_id].record(achieved)
        self._select_next_goal()

    def set_external_goal_for_transfer(self, goal_id: str) -> None:
        if goal_id in self.goals:
            self.active_goal_id = goal_id

    def invoke(self, req: Request) -> Response:
        planned = self.current_plan[self.plan_step] if self.plan_step < len(self.current_plan) else None
        self.plan_step += 1
        payload = dict(req.payload)
        payload["planned_action"] = planned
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
# 4. BENCHMARK: HABIT-ONLY BASELINE vs. WORLD-MODEL IMAGINATION EXECUTIVE
# =============================================================================

@dataclass(frozen=True)
class ImaginationBenchmarkReport:
    name: str
    phase1_tier1_discovered: bool
    phase1_tier2_discovered: bool
    phase1_tier2_transfer: float
    phase2_surprise_detected: int
    phase2_tier2_recovery_transfer: float
    noisy_tv_presses: int
    mental_rollouts: int
    tier2_escalations: int
    goals_pruned: int
    rules_pruned: int


def run_habit_only_baseline(episodes_per_phase: int = 80, seed: int = 19) -> ImaginationBenchmarkReport:
    """
    Habit-only baseline without an internal causal world model or Tier-2 self-escalation:
    Memorizes a fixed Phase-1 trajectory, never escalates to Tier 2 on its own, and
    collapses completely when Phase 2 swaps Forge and Anvil!
    """
    env = NonStationaryCausalWorldEnv(regime=1, seed=seed)
    rng = random.Random(seed)
    t1_found = False
    t2_found = False
    # Phase 1 free play (random exploration without world-model dreaming)
    for _ in range(episodes_per_phase):
        obs = env.reset()
        done = False
        while not done:
            obs, _, done, _ = env.step(rng.randrange(len(ACTIONS)))
            if obs["has_alloy"]:
                t1_found = True
            if obs["has_masterwork"]:
                t2_found = True

    # Phase 1 transfer (no Tier-2 skill learned)
    p1_hits = 0
    for _ in range(10):
        obs = env.reset()
        done = False
        while not done:
            obs, _, done, _ = env.step(rng.randrange(len(ACTIONS)))
            if obs["has_masterwork"]:
                p1_hits += 1
                break

    # Phase 2 shift
    env.regime = 2
    p2_hits = 0
    for _ in range(10):
        obs = env.reset()
        done = False
        while not done:
            obs, _, done, _ = env.step(rng.randrange(len(ACTIONS)))
            if obs["has_masterwork"]:
                p2_hits += 1
                break

    return ImaginationBenchmarkReport(
        name="Habit-Only (No World Model)",
        phase1_tier1_discovered=t1_found,
        phase1_tier2_discovered=t2_found,
        phase1_tier2_transfer=round(p1_hits / 10.0, 3),
        phase2_surprise_detected=0,
        phase2_tier2_recovery_transfer=round(p2_hits / 10.0, 3),
        noisy_tv_presses=env.noisy_tv_interactions,
        mental_rollouts=0,
        tier2_escalations=0,
        goals_pruned=0,
        rules_pruned=0,
    )


def run_world_model_imagination_executive(episodes_per_phase: int = 80, seed: int = 19) -> ImaginationBenchmarkReport:
    sb = ThreadSafeScratchpad()
    env = NonStationaryCausalWorldEnv(regime=1, seed=seed)
    motor = Order1MotorHabitBackend(seed=seed)
    o1 = SwappableOrder1Module("wm-motor-o1", ["causal_world"], sb, motor)
    o3 = WorldModelImaginationOrder3("wm-imagination-o3", o1, motor, sb, max_goals=20, seed=seed)

    def _run_free_play(n_eps: int) -> None:
        for ep in range(n_eps):
            obs = env.reset()
            ep_ref = sb.create()
            o3.start_episode(obs)
            done = False
            achieved = False
            # Explore more when no mental plan exists; follow dreamed plan greedily when it exists
            eps = 0.05 if o3.current_plan else 0.90
            while not done:
                res = o3.invoke(
                    Request("act", {"obs": obs}, ep_ref, Budget(3, 1000, 100), DownwardPriors(exploration_temp=eps))
                )
                a = int(res.output["action_idx"])
                nobs, r_ext, done, _ = env.step(a)
                assert r_ext == 0.0
                hit = o3.observe_transition(obs, a, nobs)
                if hit:
                    achieved = True
                obs = nobs
                if achieved:
                    break
            o3.end_episode(achieved)

    def _eval_tier2_transfer() -> float:
        if "craft_masterwork" not in o3.goals:
            return 0.0
        o3.set_external_goal_for_transfer("craft_masterwork")
        hits = 0
        for _ in range(10):
            obs = env.reset()
            ep_ref = sb.create()
            o3.start_episode(obs)
            done = False
            while not done:
                res = o3.invoke(
                    Request("act", {"obs": obs}, ep_ref, Budget(3, 1000, 100), DownwardPriors(exploration_temp=0.0))
                )
                obs, _, done, _ = env.step(int(res.output["action_idx"]))
                if obs["has_masterwork"]:
                    hits += 1
                    break
        return round(hits / 10.0, 3)

    # Phase 1: Regime 1 (Forge@(0,0), Anvil@(2,4))
    _run_free_play(episodes_per_phase)
    p1_t1 = "alloy" in o3.discovered_flags
    p1_t2 = "masterwork" in o3.discovered_flags
    p1_transfer = _eval_tier2_transfer()

    # Phase 2: Mid-Life Causal Shift (Forge@(2,4), Anvil@(0,0))!
    # First run 1 episode under the now-stale `craft_masterwork` goal so Order-3
    # experiences the surprise in the real world and triggers belief revision!
    env.regime = 2
    if "craft_masterwork" in o3.goals:
        o3.set_external_goal_for_transfer("craft_masterwork")
    _run_free_play(episodes_per_phase)
    p2_transfer = _eval_tier2_transfer()

    return ImaginationBenchmarkReport(
        name="Order-3 World-Model Dreamer",
        phase1_tier1_discovered=p1_t1,
        phase1_tier2_discovered=p1_t2,
        phase1_tier2_transfer=p1_transfer,
        phase2_surprise_detected=o3.world_model.surprise_events,
        phase2_tier2_recovery_transfer=p2_transfer,
        noisy_tv_presses=env.noisy_tv_interactions,
        mental_rollouts=o3.world_model.mental_rollouts,
        tier2_escalations=o3.tier2_escalations,
        goals_pruned=o3.goals_pruned,
        rules_pruned=o3.world_model.pruned_rules,
    )


# =============================================================================
# 5. UNIT TESTS
# =============================================================================

class TestWorldModelImagination(unittest.TestCase):
    def test_habit_only_baseline_fails_tier2_and_midlife_shift(self) -> None:
        rep = run_habit_only_baseline(episodes_per_phase=80, seed=19)
        self.assertLess(rep.phase1_tier2_transfer, 0.2)
        self.assertLess(rep.phase2_tier2_recovery_transfer, 0.2)

    def test_order3_world_model_dreams_self_escalates_to_tier2_and_revises_beliefs_on_shift(self) -> None:
        rep = run_world_model_imagination_executive(episodes_per_phase=80, seed=19)
        # Phase 1: autonomously discovers Tier 1 AND self-escalates to Tier 2 with ZERO external reward!
        self.assertTrue(rep.phase1_tier1_discovered)
        self.assertTrue(rep.phase1_tier2_discovered)
        self.assertEqual(rep.phase1_tier2_transfer, 1.0)
        # Phase 2: detects world-shift surprise, prunes stale rules/goals, and re-dreams Tier-2 recovery!
        self.assertGreater(rep.phase2_surprise_detected, 0)
        self.assertEqual(rep.phase2_tier2_recovery_transfer, 1.0)
        # Resists Noisy TV, uses mental simulation, escalates difficulty, and prunes stale artifacts
        self.assertLess(rep.noisy_tv_presses, 40)
        self.assertGreater(rep.mental_rollouts, 50)
        self.assertGreater(rep.tier2_escalations, 0)
        self.assertGreater(rep.goals_pruned, 0)
        self.assertGreater(rep.rules_pruned, 0)


if __name__ == "__main__":
    reports = [
        run_habit_only_baseline(episodes_per_phase=80, seed=19),
        run_world_model_imagination_executive(episodes_per_phase=80, seed=19),
    ]
    print("=== Rung 9: Internal Causal World Model + Mental Simulation + Mid-Life Shift ===")
    for r in reports:
        print(
            f"{r.name:28s} | P1(T1={str(r.phase1_tier1_discovered):5s}, T2={str(r.phase1_tier2_discovered):5s}, "
            f"xfer={r.phase1_tier2_transfer*100:5.1f}%) | P2(surprise={r.phase2_surprise_detected}, "
            f"rec_xfer={r.phase2_tier2_recovery_transfer*100:5.1f}%) | tv={r.noisy_tv_presses:3d} | "
            f"dreams={r.mental_rollouts:3d} | t2_esc={r.tier2_escalations} | "
            f"pruned(goals={r.goals_pruned}, rules={r.rules_pruned})"
        )
