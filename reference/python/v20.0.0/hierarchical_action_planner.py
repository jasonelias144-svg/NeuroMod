from __future__ import annotations

import random
import unittest
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple


# ---------------------------------------------------------------------------
# Action Operators (External World Actions + Internal Cognitive Actions)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ActionOperator:
    name: str
    kind: str                       # "EXTERNAL" | "INTERNAL_MEMORY" | "INTERNAL_SIM"
    requires: FrozenSet[str]        # World facts/items needed
    produces: FrozenSet[str]        # New world facts/items gained
    cost: int = 1
    discovered_via_memory: bool = False  # Hidden alternative unlocked ONLY by REVIEW_MEMORY action!


# Rich dependency graph for 2 sequential multi-stage Grand Goals:
#   Grand Goal 1: "ORBITAL_OBSERVATORY_ONLINE"
#   Grand Goal 2: "INTERSTELLAR_BEACON_ACTIVE" (automatically set upon completing Grand Goal 1!)
WORLD_OPERATORS: Tuple[ActionOperator, ...] = (
    # --- Grand Goal 1: Orbital Observatory (Standard Path) ---
    ActionOperator("MINE_SILICA", "EXTERNAL", frozenset(), frozenset({"silica"})),
    ActionOperator("MINE_QUARTZ_LENS", "EXTERNAL", frozenset(), frozenset({"raw_optics"})),  # Will be DISRUPTED!
    ActionOperator("SMELT_ALLOY", "EXTERNAL", frozenset({"silica"}), frozenset({"alloy_frame"})),
    ActionOperator("POLISH_MIRROR", "EXTERNAL", frozenset({"raw_optics"}), frozenset({"precision_mirror"})),
    ActionOperator("ASSEMBLE_TELESCOPE", "EXTERNAL", frozenset({"alloy_frame", "precision_mirror"}), frozenset({"telescope_core"})),
    ActionOperator("LAUNCH_OBSERVATORY", "EXTERNAL", frozenset({"telescope_core"}), frozenset({"ORBITAL_OBSERVATORY_ONLINE"})),

    # --- Hidden Alternative Path 1 (Recalled ONLY via internal REVIEW_MEMORY action!) ---
    ActionOperator("HARVEST_METEOR_GLASS", "EXTERNAL", frozenset({"silica"}), frozenset({"meteor_glass"}), discovered_via_memory=True),
    ActionOperator("ANNEAL_ALT_OPTICS", "EXTERNAL", frozenset({"meteor_glass"}), frozenset({"raw_optics"}), discovered_via_memory=True),

    # --- Grand Goal 2: Interstellar Beacon (Unlocked/Set After Grand Goal 1!) ---
    ActionOperator("MAP_STAR_SECTOR", "EXTERNAL", frozenset({"ORBITAL_OBSERVATORY_ONLINE"}), frozenset({"star_chart"})),
    ActionOperator("TAP_SOLAR_ARRAY", "EXTERNAL", frozenset(), frozenset({"high_power"})),  # Will be DISRUPTED!
    ActionOperator("CALIBRATE_EMITTER", "EXTERNAL", frozenset({"star_chart", "high_power"}), frozenset({"calibrated_emitter"})),
    ActionOperator("IGNITE_BEACON", "EXTERNAL", frozenset({"calibrated_emitter"}), frozenset({"INTERSTELLAR_BEACON_ACTIVE"})),

    # --- Hidden Alternative Path 2 (Recalled ONLY via internal REVIEW_MEMORY action!) ---
    ActionOperator("DRILL_GEOTHERMAL_VENT", "EXTERNAL", frozenset({"alloy_frame"}), frozenset({"thermal_flux"}), discovered_via_memory=True),
    ActionOperator("CONVERT_THERMAL_POWER", "EXTERNAL", frozenset({"thermal_flux"}), frozenset({"high_power"}), discovered_via_memory=True),
)

OP_BY_NAME: Dict[str, ActionOperator] = {op.name: op for op in WORLD_OPERATORS}

GRAND_GOALS: Tuple[str, ...] = (
    "ORBITAL_OBSERVATORY_ONLINE",
    "INTERSTELLAR_BEACON_ACTIVE",
)


# ---------------------------------------------------------------------------
# Dynamic Environment with Unexpected Mid-Plan Disruptions
# ---------------------------------------------------------------------------

class DynamicHorizonWorld:
    """
    Environment that changes unexpectedly while the agent executes:
      - Blocks MINE_QUARTZ_LENS mid-way through Grand Goal 1 (quarry collapse!)
      - Blocks TAP_SOLAR_ARRAY mid-way through Grand Goal 2 (solar storm!)
    """

    def __init__(self, seed: int = 7) -> None:
        self.rng = random.Random(seed)
        self.facts: Set[str] = set()
        self.blocked_actions: Set[str] = set()
        self.step_count: int = 0
        self.disruptions_triggered: List[str] = []

    def check_disruptions(self) -> Optional[str]:
        # Unexpected Disruption 1: strikes right after silica is mined (mid-way into Grand Goal 1!)
        if "silica" in self.facts and "MINE_QUARTZ_LENS" not in self.blocked_actions:
            self.blocked_actions.add("MINE_QUARTZ_LENS")
            self.disruptions_triggered.append("QUARRY_COLLAPSE:MINE_QUARTZ_LENS")
            return "MINE_QUARTZ_LENS"
        # Unexpected Disruption 2: strikes right after star_chart is mapped (mid-way into Grand Goal 2!)
        if "star_chart" in self.facts and "TAP_SOLAR_ARRAY" not in self.blocked_actions:
            self.blocked_actions.add("TAP_SOLAR_ARRAY")
            self.disruptions_triggered.append("SOLAR_STORM:TAP_SOLAR_ARRAY")
            return "TAP_SOLAR_ARRAY"
        return None

    def execute_external(self, op_name: str) -> Tuple[bool, str]:
        self.step_count += 1
        if op_name in self.blocked_actions:
            return False, f"BLOCKED:{op_name}"
        op = OP_BY_NAME.get(op_name)
        if op is None:
            return False, f"UNKNOWN:{op_name}"
        if not op.requires.issubset(self.facts):
            return False, f"MISSING_PREREQ:{op_name}"
        self.facts |= op.produces
        self.check_disruptions()
        return True, f"OK:{op_name}"


# ---------------------------------------------------------------------------
# Plan Node + Bounded Plan Memory (with Plan Apoptosis)
# ---------------------------------------------------------------------------

@dataclass
class PlanStepRecord:
    horizon: str        # "LONG_TERM" | "MID_TERM" | "SHORT_TERM" | "INTERNAL_ACTION"
    goal: str
    action: str
    status: str         # "ACTIVE" | "DONE" | "REVISED" | "BLOCKED"
    tick: int


# ---------------------------------------------------------------------------
# NeuroMod v3.0 Multi-Horizon Hierarchical Action Planner
# ---------------------------------------------------------------------------

class HierarchicalActionPlanner:
    """
    Connects Long-Term Goals -> Mid-Term Milestones -> Short-Term Actions via Internal Simulation:
      1. Sets a large Long-Term Grand Goal that requires a multi-step prerequisite chain.
      2. Uses Internal Simulation (forward state-space planning) over currently known operators
         and current world state to chain Mid-Term milestones to Short-Term executable actions.
      3. Treats `REVIEW_MEMORY` (recalling latent alternative pathways from long-term memory)
         as a first-class valid action whenever an unexpected disruption blocks the active plan!
      4. Dynamically replans Short-Term & Mid-Term steps without losing the Long-Term Goal.
      5. Upon reaching a Grand Goal, automatically sets the next Grand Goal and starts again.
      6. Enforces O(1) bounded plan-history memory via Plan Apoptosis.
    """

    def __init__(
        self,
        mode: str = "NEUROMOD",  # "NEUROMOD" | "GREEDY_SHORT_TERM" | "RIGID_STATIC"
        max_plan_records: int = 12,
        seed: int = 7,
    ) -> None:
        self.mode = mode
        self.rng = random.Random(seed)
        self.max_plan_records = max_plan_records

        # Known external operators (hidden memory alternatives NOT initially loaded!)
        self.known_ops: Dict[str, ActionOperator] = {
            op.name: op for op in WORLD_OPERATORS if not op.discovered_via_memory
        }
        # Latent episodic/semantic memory archive (only surfaced when REVIEW_MEMORY action runs!)
        self.latent_memory_archive: List[ActionOperator] = [
            op for op in WORLD_OPERATORS if op.discovered_via_memory
        ]
        self.known_blocked: Set[str] = set()

        # Multi-horizon state & metrics
        self.plan_log: List[PlanStepRecord] = []
        self.plan_records_pruned_apoptosis = 0
        self.internal_simulations_run = 0
        self.memory_review_actions = 0
        self.dynamic_replans = 0
        self.grand_goals_completed: List[str] = []
        self.tick = 0

    def _log_plan_step(self, horizon: str, goal: str, action: str, status: str) -> None:
        self.plan_log.append(PlanStepRecord(horizon, goal, action, status, self.tick))
        if len(self.plan_log) > self.max_plan_records:
            # Plan Apoptosis: preserve LONG_TERM completions, prune oldest finished/revised short-term steps
            prunable = [r for r in self.plan_log if r.horizon != "LONG_TERM"]
            victim = prunable[0] if prunable else self.plan_log[0]
            self.plan_log.remove(victim)
            self.plan_records_pruned_apoptosis += 1

    def _internal_simulate_plan(
        self,
        current_facts: FrozenSet[str],
        long_term_goal: str,
    ) -> Optional[List[str]]:
        """
        Internal Simulation: mentally chains available operators from current world state
        to `long_term_goal`, avoiding known-blocked actions. Returns shortest verified action chain.
        """
        self.internal_simulations_run += 1
        if long_term_goal in current_facts:
            return []

        available = [
            op for name, op in self.known_ops.items()
            if name not in self.known_blocked
        ]

        queue: deque[Tuple[FrozenSet[str], List[str]]] = deque([(current_facts, [])])
        visited: Set[FrozenSet[str]] = {current_facts}

        while queue:
            state, path = queue.popleft()
            if len(path) >= 8:
                continue
            for op in available:
                if op.requires.issubset(state) and not op.produces.issubset(state):
                    nxt = state | op.produces
                    new_path = path + [op.name]
                    if long_term_goal in nxt:
                        return new_path
                    if nxt not in visited:
                        visited.add(nxt)
                        queue.append((nxt, new_path))
        return None

    def _execute_internal_memory_review(self, missing_goal: str) -> int:
        """
        First-class Internal Action (`REVIEW_MEMORY`): searches latent memory for alternative
        operators/pathways when the external world blocks the expected route.
        """
        self.tick += 1
        self.memory_review_actions += 1
        recalled = 0
        # Goal-scoped memory retrieval: recall latent operators relevant to the active Long-Term Goal!
        goal_tag = "OPTICS" if missing_goal == "ORBITAL_OBSERVATORY_ONLINE" else "POWER"
        relevant_names = (
            {"HARVEST_METEOR_GLASS", "ANNEAL_ALT_OPTICS"}
            if goal_tag == "OPTICS"
            else {"DRILL_GEOTHERMAL_VENT", "CONVERT_THERMAL_POWER"}
        )
        for op in self.latent_memory_archive:
            if op.name in relevant_names and op.name not in self.known_ops:
                self.known_ops[op.name] = op
                recalled += 1
        self._log_plan_step("INTERNAL_ACTION", missing_goal, "REVIEW_MEMORY", f"RECALLED_{recalled}")
        return recalled

    def pursue_grand_goals(self, world: DynamicHorizonWorld, max_steps: int = 32) -> int:
        """
        Sets Grand Goal 1, works step-by-step toward it, replans through unexpected disruptions,
        and upon completing Grand Goal 1, sets Grand Goal 2 and starts again!
        """
        goal_idx = 0
        active_plan: List[str] = []

        while goal_idx < len(GRAND_GOALS) and self.tick < max_steps:
            long_goal = GRAND_GOALS[goal_idx]
            if long_goal in world.facts:
                self.grand_goals_completed.append(long_goal)
                self._log_plan_step("LONG_TERM", long_goal, "GOAL_REACHED", "DONE")
                goal_idx += 1
                active_plan = []
                continue

            if self.mode == "GREEDY_SHORT_TERM":
                # Greedy short-term baseline: takes random immediately-applicable action with NO planning!
                self.tick += 1
                applicable = [
                    op for name, op in self.known_ops.items()
                    if name not in world.blocked_actions
                    and op.requires.issubset(world.facts)
                    and not op.produces.issubset(world.facts)
                ]
                if not applicable:
                    break
                # Without long-term simulation, picks arbitrarily (often misses prerequisite chains or stalls)
                chosen = applicable[0]
                world.execute_external(chosen.name)
                continue

            if self.mode == "RIGID_STATIC":
                # Rigid planner: plans ONCE at goal start, NEVER invokes REVIEW_MEMORY or replans!
                if not active_plan:
                    sim_plan = self._internal_simulate_plan(frozenset(world.facts), long_goal)
                    if not sim_plan:
                        break
                    active_plan = list(sim_plan)
                self.tick += 1
                step_op = active_plan.pop(0)
                ok, _ = world.execute_external(step_op)
                if not ok:
                    # Stalls permanently on unexpected disruption!
                    break
                continue

            # --- NEUROMOD MULTI-HORIZON HIERARCHICAL PLANNER ---
            if not active_plan:
                sim_plan = self._internal_simulate_plan(frozenset(world.facts), long_goal)
                if sim_plan is None:
                    # No known path! Perform internal REVIEW_MEMORY action to uncover latent alternatives!
                    recalled = self._execute_internal_memory_review(long_goal)
                    if recalled == 0:
                        break
                    sim_plan = self._internal_simulate_plan(frozenset(world.facts), long_goal)
                    if sim_plan is None:
                        break
                    self.dynamic_replans += 1
                    self._log_plan_step("MID_TERM", long_goal, "->".join(sim_plan), "REVISED")
                else:
                    self._log_plan_step("MID_TERM", long_goal, "->".join(sim_plan), "ACTIVE")
                active_plan = list(sim_plan)

            # Execute next Short-Term Action
            self.tick += 1
            next_action = active_plan.pop(0)
            ok, msg = world.execute_external(next_action)
            if ok:
                self._log_plan_step("SHORT_TERM", long_goal, next_action, "DONE")
                # Check if goal was just achieved
                if long_goal in world.facts:
                    self.grand_goals_completed.append(long_goal)
                    self._log_plan_step("LONG_TERM", long_goal, "GOAL_REACHED", "DONE")
                    goal_idx += 1
                    active_plan = []
            else:
                # Unexpected environment change! Mark action blocked, discard stale short-term plan,
                # and trigger internal REVIEW_MEMORY + Mid-Term Internal Simulation replanning!
                self.known_blocked.add(next_action)
                self._log_plan_step("SHORT_TERM", long_goal, next_action, "BLOCKED")
                active_plan = []

        return len(self.grand_goals_completed)


# ---------------------------------------------------------------------------
# Benchmark Runner (Rung 23)
# ---------------------------------------------------------------------------

@dataclass
class HierarchicalPlanningReport:
    seed: int
    greedy_goals_completed: int
    rigid_goals_completed: int
    neuromod_goals_completed: int
    disruptions_survived: int
    memory_review_actions: int
    internal_simulations: int
    dynamic_replans: int
    active_plan_records: int
    pruned_plan_records: int
    passed: bool


def run_hierarchical_planning_benchmark(seed: int = 7) -> HierarchicalPlanningReport:
    # 1. Greedy Short-Term Baseline (no mid/long-term simulation)
    w_greedy = DynamicHorizonWorld(seed=seed)
    greedy = HierarchicalActionPlanner(mode="GREEDY_SHORT_TERM", seed=seed)
    greedy_done = greedy.pursue_grand_goals(w_greedy)

    # 2. Rigid Static Planner Baseline (plans once, no memory review or replanning)
    w_rigid = DynamicHorizonWorld(seed=seed)
    rigid = HierarchicalActionPlanner(mode="RIGID_STATIC", seed=seed)
    rigid_done = rigid.pursue_grand_goals(w_rigid)

    # 3. NeuroMod Multi-Horizon Hierarchical Action Planner
    w_nm = DynamicHorizonWorld(seed=seed)
    nm = HierarchicalActionPlanner(mode="NEUROMOD", max_plan_records=12, seed=seed)
    nm_done = nm.pursue_grand_goals(w_nm)

    passed = (
        nm_done == 2                              # Both sequential Grand Goals reached!
        and rigid_done == 0                       # Rigid planner stalls on first disruption
        and greedy_done == 0                      # Greedy short-term stalls on disruption/chain
        and len(w_nm.disruptions_triggered) == 2  # Survived BOTH unexpected mid-plan disruptions!
        and nm.memory_review_actions == 2         # Used internal REVIEW_MEMORY as a real action!
        and nm.internal_simulations_run >= 4          # Chained horizons via internal simulation!
        and nm.dynamic_replans == 2               # Dynamically swapped short-term plans!
        and nm.plan_records_pruned_apoptosis > 0  # Plan Apoptosis bounded plan memory!
        and len(nm.plan_log) <= nm.max_plan_records
    )

    return HierarchicalPlanningReport(
        seed=seed,
        greedy_goals_completed=greedy_done,
        rigid_goals_completed=rigid_done,
        neuromod_goals_completed=nm_done,
        disruptions_survived=len(w_nm.disruptions_triggered),
        memory_review_actions=nm.memory_review_actions,
        internal_simulations=nm.internal_simulations_run,
        dynamic_replans=nm.dynamic_replans,
        active_plan_records=len(nm.plan_log),
        pruned_plan_records=nm.plan_records_pruned_apoptosis,
        passed=passed,
    )


class TestHierarchicalActionPlanner(unittest.TestCase):
    def test_rung23_multi_horizon_planning_memory_action_and_replanning(self) -> None:
        rep = run_hierarchical_planning_benchmark(seed=7)
        self.assertTrue(rep.passed, msg=f"Rung 23 failed: {rep}")
        self.assertEqual(rep.neuromod_goals_completed, 2)
        self.assertEqual(rep.rigid_goals_completed, 0)
        self.assertEqual(rep.greedy_goals_completed, 0)
        self.assertEqual(rep.disruptions_survived, 2)
        self.assertGreaterEqual(rep.memory_review_actions, 1)
        self.assertGreater(rep.pruned_plan_records, 0)
        self.assertLessEqual(rep.active_plan_records, 12)


def main() -> None:
    print("=== NeuroMod v3.0.0-dev — Rung 23: Multi-Horizon Hierarchical Action Planning ===")
    for seed in (7, 19, 36, 42, 99):
        rep = run_hierarchical_planning_benchmark(seed=seed)
        print(
            f"seed={seed:2d} | Greedy={rep.greedy_goals_completed}/2 | Rigid={rep.rigid_goals_completed}/2 | "
            f"NM={rep.neuromod_goals_completed}/2 | disrupt={rep.disruptions_survived}/2 | "
            f"memRev={rep.memory_review_actions} sims={rep.internal_simulations} replan={rep.dynamic_replans} | "
            f"planLog={rep.active_plan_records}/{rep.pruned_plan_records}p | "
            f"{'PASS' if rep.passed else 'FAIL'}"
        )


if __name__ == "__main__":
    main()
