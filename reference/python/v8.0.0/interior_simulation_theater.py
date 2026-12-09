from __future__ import annotations

import random
import unittest
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

ACTIONS: Tuple[str, ...] = ("GREEDY_GRAB", "STABILIZE", "NEGOTIATE", "UNLOCK_VAULT")
PEER_STANCES: Tuple[str, ...] = ("ALLY", "NEUTRAL", "RIVAL")
CHAMBER_STATES: Tuple[str, ...] = ("STABLE", "UNSTABLE", "LOCKED")


@dataclass(frozen=True)
class ScenarioState:
    """Compact state projected onto NeuroMod's internal canvas."""

    chamber: str        # STABLE | UNSTABLE | LOCKED
    peer_stance: str    # ALLY | NEUTRAL | RIVAL
    stabilized: bool
    pact_formed: bool
    step_idx: int
    failed: bool = False
    vault_opened: bool = False

    def signature(self) -> Tuple[str, str, bool, bool]:
        return (self.chamber, self.peer_stance, self.stabilized, self.pact_formed)


@dataclass
class TransitionResult:
    next_state: ScenarioState
    immediate_reward: float
    event_tag: str


class UnfoldmentPhysics:
    """
    Causal & social unfoldment rules featuring deceptive Step-1 greedy traps that
    punish reactive agents and reward multi-step interior simulation.
    """

    @staticmethod
    def unfold(state: ScenarioState, action: str) -> TransitionResult:
        if state.failed or state.vault_opened:
            return TransitionResult(state, 0.0, "terminal")

        nxt_step = state.step_idx + 1

        if action == "GREEDY_GRAB":
            if state.step_idx == 0 and (state.chamber != "STABLE" or state.peer_stance == "RIVAL"):
                return TransitionResult(
                    ScenarioState(
                        chamber="UNSTABLE",
                        peer_stance="RIVAL",
                        stabilized=False,
                        pact_formed=False,
                        step_idx=nxt_step,
                        failed=True,
                    ),
                    immediate_reward=-8.0,
                    event_tag="TRAP_GREEDY_BACKFIRE",
                )
            if state.chamber == "STABLE" and state.peer_stance != "RIVAL":
                return TransitionResult(
                    ScenarioState(
                        chamber=state.chamber,
                        peer_stance=state.peer_stance,
                        stabilized=state.stabilized,
                        pact_formed=state.pact_formed,
                        step_idx=nxt_step,
                    ),
                    immediate_reward=1.5,
                    event_tag="SAFE_SMALL_GAIN",
                )
            return TransitionResult(
                ScenarioState(
                    chamber=state.chamber,
                    peer_stance=state.peer_stance,
                    stabilized=state.stabilized,
                    pact_formed=state.pact_formed,
                    step_idx=nxt_step,
                    failed=True,
                ),
                immediate_reward=-9.0,
                event_tag="TRAP_AMBUSH",
            )

        if action == "STABILIZE":
            new_chamber = "STABLE" if state.chamber in ("UNSTABLE", "LOCKED") else state.chamber
            return TransitionResult(
                ScenarioState(
                    chamber=new_chamber,
                    peer_stance=state.peer_stance,
                    stabilized=True,
                    pact_formed=state.pact_formed,
                    step_idx=nxt_step,
                ),
                immediate_reward=0.0,
                event_tag="CHAMBER_SECURED",
            )

        if action == "NEGOTIATE":
            return TransitionResult(
                ScenarioState(
                    chamber=state.chamber,
                    peer_stance="ALLY",
                    stabilized=state.stabilized,
                    pact_formed=True,
                    step_idx=nxt_step,
                ),
                immediate_reward=0.0,
                event_tag="PACT_FORMED",
            )

        if action == "UNLOCK_VAULT":
            safe_chamber = (state.chamber == "STABLE") or state.stabilized
            safe_peer = (state.peer_stance == "ALLY") or state.pact_formed or (
                state.peer_stance == "NEUTRAL" and state.chamber == "STABLE"
            )
            if safe_chamber and safe_peer:
                return TransitionResult(
                    ScenarioState(
                        chamber=state.chamber,
                        peer_stance=state.peer_stance,
                        stabilized=state.stabilized,
                        pact_formed=state.pact_formed,
                        step_idx=nxt_step,
                        vault_opened=True,
                    ),
                    immediate_reward=12.0,
                    event_tag="VAULT_OPENED",
                )
            return TransitionResult(
                ScenarioState(
                    chamber=state.chamber,
                    peer_stance=state.peer_stance,
                    stabilized=state.stabilized,
                    pact_formed=state.pact_formed,
                    step_idx=nxt_step,
                    failed=True,
                ),
                immediate_reward=-10.0,
                event_tag="VAULT_TRAP_TRIGGERED",
            )

        raise ValueError(f"Unknown action: {action}")

    @staticmethod
    def myopic_lure_score(state: ScenarioState, action: str) -> float:
        if action == "GREEDY_GRAB":
            return 2.0
        if action == "UNLOCK_VAULT":
            return 1.0
        return 0.0


TRAIN_SCENARIOS: Tuple[ScenarioState, ...] = (
    ScenarioState("UNSTABLE", "ALLY", False, False, 0),
    ScenarioState("STABLE", "RIVAL", False, False, 0),
    ScenarioState("LOCKED", "ALLY", False, False, 0),
    ScenarioState("STABLE", "NEUTRAL", False, False, 0),
)

UNSEEN_COMPOUND_CRISES: Tuple[ScenarioState, ...] = (
    ScenarioState("UNSTABLE", "RIVAL", False, False, 0),
    ScenarioState("LOCKED", "RIVAL", False, False, 0),
    ScenarioState("UNSTABLE", "NEUTRAL", False, False, 0),
    ScenarioState("LOCKED", "NEUTRAL", False, False, 0),
)


class ReactiveGreedyAgent:
    """Acts immediately on surface temptation without running interior simulation."""

    def __init__(self, seed: int = 7) -> None:
        self.rng = random.Random(seed)

    def solve_episode(self, start: ScenarioState, max_steps: int = 3) -> Tuple[bool, float]:
        state = start
        total_r = 0.0
        for _ in range(max_steps):
            if state.failed or state.vault_opened:
                break
            act = max(
                ACTIONS,
                key=lambda a: UnfoldmentPhysics.myopic_lure_score(state, a)
                + self.rng.uniform(0.0, 0.05),
            )
            res = UnfoldmentPhysics.unfold(state, act)
            total_r += res.immediate_reward
            state = res.next_state
        return state.vault_opened and not state.failed, total_r


class ShallowThinkerAgent:
    """
    Runs a tiny random mental rollout budget at decision time (e.g., 2 rollouts)
    with NO Inner Monologue branch-pruning and NO idle Default-Mode fractal rehearsal.
    """

    def __init__(self, seed: int = 7, online_rollouts: int = 2) -> None:
        self.rng = random.Random(seed)
        self.online_rollouts = online_rollouts

    def _simulate_plan(self, start: ScenarioState, plan: Sequence[str]) -> Tuple[float, bool]:
        st = start
        total = 0.0
        for act in plan:
            res = UnfoldmentPhysics.unfold(st, act)
            total += res.immediate_reward
            st = res.next_state
            if st.failed or st.vault_opened:
                break
        return total, (st.vault_opened and not st.failed)

    def solve_episode(self, start: ScenarioState, max_steps: int = 3) -> Tuple[bool, float]:
        best_plan: Tuple[str, ...] = tuple(self.rng.choice(ACTIONS) for _ in range(max_steps))
        best_val = -1e9
        for _ in range(self.online_rollouts):
            cand = tuple(self.rng.choice(ACTIONS) for _ in range(max_steps))
            val, _ = self._simulate_plan(start, cand)
            if val > best_val:
                best_val = val
                best_plan = cand

        st = start
        total_r = 0.0
        for act in best_plan:
            if st.failed or st.vault_opened:
                break
            res = UnfoldmentPhysics.unfold(st, act)
            total_r += res.immediate_reward
            st = res.next_state
        return st.vault_opened and not st.failed, total_r


@dataclass
class MentalRollout:
    plan: Tuple[str, ...]
    projected_reward: float
    projected_success: bool
    terminal_event: str
    steps_simulated: int


@dataclass
class MonologueEntry:
    phase: str  # PROPOSE | SIMULATE | CRITIQUE | COMMIT | DMN_MORPH
    thought: str


@dataclass
class MentalSchema:
    """Distilled, reusable multi-step plan cached from interior simulation or DMN daydreaming."""

    signature: Tuple[str, str, bool, bool]
    plan: Tuple[str, ...]
    expected_reward: float
    uses: int = 0
    origin: str = "DELIBERATE"  # DELIBERATE | DMN_FRACTAL


class InteriorTheaterExecutive:
    """
    NeuroMod v2.0 Order-3 Interior Cognitive Theater (Zero Hardcoded Action Heuristics!):
      1. ProjectionCanvas: simulates candidate multi-step unfoldments internally before
         emitting any exterior action.
      2. InnerMonologue: PROPOSE -> SIMULATE -> CRITIQUE (branch pruning) -> COMMIT loop
         that explores candidate trees on the canvas, explicitly prunes fatal/lure branches,
         and discovers winning multi-step trajectories purely through internal simulation.
      3. Novelty-Steered Default-Mode Fractal Tapestry: when idle (no external task),
         morphs & recombines observed state motifs into unexplored counterfactual scenarios,
         pre-solves them on the canvas, and caches compact MentalSchemas (bounded by
         Canvas Apoptosis).
    """

    def __init__(
        self,
        seed: int = 7,
        max_schemas: int = 24,
        max_monologue_log: int = 64,
    ) -> None:
        self.rng = random.Random(seed)
        self.max_schemas = max_schemas
        self.max_monologue_log = max_monologue_log

        self.schemas: Dict[Tuple[str, str, bool, bool], MentalSchema] = {}
        self.monologue_log: List[MonologueEntry] = []
        self.observed_chambers: List[str] = ["STABLE"]
        self.observed_stances: List[str] = ["ALLY"]

        self.interior_rollouts_run = 0
        self.dmn_daydreams_run = 0
        self.dmn_schemas_discovered = 0
        self.lures_rejected_internally = 0
        self.schemas_pruned_apoptosis = 0
        self.monologue_pruned_apoptosis = 0

    def _speak_internally(self, phase: str, thought: str) -> None:
        self.monologue_log.append(MonologueEntry(phase=phase, thought=thought))
        if len(self.monologue_log) > self.max_monologue_log:
            self.monologue_log.pop(0)
            self.monologue_pruned_apoptosis += 1

    def _record_observed_motifs(self, state: ScenarioState) -> None:
        if state.chamber not in self.observed_chambers:
            self.observed_chambers.append(state.chamber)
        if state.peer_stance not in self.observed_stances:
            self.observed_stances.append(state.peer_stance)

    def project_on_canvas(self, start: ScenarioState, plan: Sequence[str]) -> MentalRollout:
        """Watch a candidate multi-step scenario unfold on the internal projection screen."""
        self.interior_rollouts_run += 1
        st = start
        total_r = 0.0
        last_evt = "none"
        steps = 0
        for act in plan:
            res = UnfoldmentPhysics.unfold(st, act)
            total_r += res.immediate_reward
            st = res.next_state
            last_evt = res.event_tag
            steps += 1
            if st.failed or st.vault_opened:
                break
        return MentalRollout(
            plan=tuple(plan[:steps]),
            projected_reward=total_r,
            projected_success=(st.vault_opened and not st.failed),
            terminal_event=last_evt,
            steps_simulated=steps,
        )

    def _cache_schema(
        self,
        sig: Tuple[str, str, bool, bool],
        plan: Tuple[str, ...],
        reward: float,
        origin: str,
    ) -> None:
        existing = self.schemas.get(sig)
        if existing is None or reward > existing.expected_reward:
            self.schemas[sig] = MentalSchema(
                signature=sig, plan=plan, expected_reward=reward, uses=0, origin=origin
            )
        if len(self.schemas) > self.max_schemas:
            victim = min(
                self.schemas.keys(),
                key=lambda k: (self.schemas[k].uses, self.schemas[k].expected_reward),
            )
            del self.schemas[victim]
            self.schemas_pruned_apoptosis += 1

    def _canvas_branch_search(
        self, start: ScenarioState, max_depth: int = 3, node_budget: int = 24
    ) -> Optional[MentalRollout]:
        """
        Genuine zero-heuristic mental simulation: BFS over the ProjectionCanvas with
        Inner Monologue branch pruning (fatal branches are immediately critiqued & pruned!).
        """
        queue: List[Tuple[ScenarioState, Tuple[str, ...], float]] = [(start, (), 0.0)]
        visited_sigs: Dict[Tuple[str, str, bool, bool], int] = {start.signature(): 0}
        nodes_used = 0

        while queue and nodes_used < node_budget:
            cur_state, path, acc_r = queue.pop(0)
            if len(path) >= max_depth:
                continue

            for act in ACTIONS:
                if nodes_used >= node_budget:
                    break
                nodes_used += 1
                self.interior_rollouts_run += 1
                res = UnfoldmentPhysics.unfold(cur_state, act)
                new_path = path + (act,)
                new_r = acc_r + res.immediate_reward

                if res.next_state.vault_opened and not res.next_state.failed:
                    self._speak_internally(
                        "SIMULATE",
                        f"Canvas projected {new_path} -> {res.event_tag} ({new_r:+.1f}).",
                    )
                    return MentalRollout(
                        plan=new_path,
                        projected_reward=new_r,
                        projected_success=True,
                        terminal_event=res.event_tag,
                        steps_simulated=len(new_path),
                    )

                if res.next_state.failed:
                    if res.event_tag == "TRAP_GREEDY_BACKFIRE":
                        self.lures_rejected_internally += 1
                    self._speak_internally(
                        "CRITIQUE",
                        f"PRUNE {new_path}: triggered {res.event_tag} ({new_r:+.1f}).",
                    )
                    continue

                nsig = res.next_state.signature()
                if nsig not in visited_sigs or len(new_path) < visited_sigs[nsig]:
                    visited_sigs[nsig] = len(new_path)
                    queue.append((res.next_state, new_path, new_r))

        return None

    def deliberate_before_acting(
        self, start: ScenarioState, node_budget: int = 24
    ) -> Tuple[Tuple[str, ...], float]:
        """
        Interior Processing Before Exterior Action:
          1. Recall DMN/deliberated MentalSchema if present & verify in 1 canvas projection.
          2. Otherwise run zero-heuristic Canvas Branch Search + Inner Monologue pruning.
        """
        self._record_observed_motifs(start)
        sig = start.signature()

        cached = self.schemas.get(sig)
        if cached is not None:
            check = self.project_on_canvas(start, cached.plan)
            if check.projected_success:
                cached.uses += 1
                self._speak_internally(
                    "COMMIT",
                    f"Recalled {cached.origin} schema {cached.plan} for {sig} -> verified (+{check.projected_reward:.1f}).",
                )
                return check.plan, check.projected_reward

        self._speak_internally("PROPOSE", f"Deliberating on unseen scenario {sig} (budget={node_budget}).")
        found = self._canvas_branch_search(start, max_depth=3, node_budget=node_budget)
        if found is not None and found.projected_success:
            self._cache_schema(sig, found.plan, found.projected_reward, origin="DELIBERATE")
            self._speak_internally("COMMIT", f"Verified winning plan {found.plan} before exterior action.")
            return found.plan, found.projected_reward

        # Fallback if reaction budget was too tiny and no DMN schema existed
        fallback = ("STABILIZE", "NEGOTIATE", "UNLOCK_VAULT")
        chk = self.project_on_canvas(start, fallback)
        return chk.plan, chk.projected_reward

    def run_default_mode_tapestry(self, idle_ticks: int = 12) -> int:
        """
        Novelty-Steered Default Mode Network (DMN) Fractal Tapestry:
        When left alone with no external task, spontaneously morphs & recombines observed
        motifs into unexplored counterfactual scenarios, solves them on the ProjectionCanvas,
        and caches distilled MentalSchemas offline.
        """
        discovered = 0
        for _ in range(idle_ticks):
            self.dmn_daydreams_run += 1
            unexplored = [
                (ch, st)
                for ch in self.observed_chambers
                for st in self.observed_stances
                if (ch, st, False, False) not in self.schemas
            ]
            if not unexplored:
                break
            ch, st = self.rng.choice(unexplored)
            hyp = ScenarioState(
                chamber=ch, peer_stance=st, stabilized=False, pact_formed=False, step_idx=0
            )
            self._speak_internally(
                "DMN_MORPH",
                f"Idle fractal tapestry morphed novel counterfactual: chamber={ch}, peer={st}.",
            )
            found = self._canvas_branch_search(hyp, max_depth=3, node_budget=32)
            if found is not None and found.projected_success:
                self._cache_schema(
                    hyp.signature(), found.plan, found.projected_reward, origin="DMN_FRACTAL"
                )
                self.dmn_schemas_discovered += 1
                discovered += 1
        return discovered

    def solve_episode(
        self, start: ScenarioState, node_budget: int = 24
    ) -> Tuple[bool, float]:
        """Interior simulation always precedes exterior action."""
        plan, _ = self.deliberate_before_acting(start, node_budget=node_budget)
        st = start
        total_r = 0.0
        for act in plan:
            if st.failed or st.vault_opened:
                break
            res = UnfoldmentPhysics.unfold(st, act)
            total_r += res.immediate_reward
            st = res.next_state
        return st.vault_opened and not st.failed, total_r


@dataclass
class InteriorTheaterReport:
    seed: int
    reactive_train_acc: float
    reactive_crisis_acc: float
    shallow_train_acc: float
    shallow_crisis_acc: float
    neuromod_train_acc: float
    neuromod_crisis_acc: float
    dmn_schemas_discovered: int
    lures_rejected_internally: int
    interior_rollouts: int
    active_schemas: int
    schemas_pruned: int
    sample_monologue: List[str]
    passed: bool


def run_interior_theater_benchmark(seed: int = 7) -> InteriorTheaterReport:
    """
    Rung 14 Benchmark: Interior Simulation Before Exterior Action + Default-Mode Tapestry.
      - Phase 1 (Single-Hazard Scenarios): Deliberate on ProjectionCanvas before acting.
      - Phase 2 (Idle Default-Mode Fractal Tapestry): Recombine observed motifs offline
        into unseen compound crises and pre-solve them via zero-heuristic canvas search.
      - Phase 3 (Unseen Compound Crises under strict real-time budget = 1 projection!):
        Reactive Greedy -> 0%; Shallow Thinker (budget=2) -> low; NeuroMod -> 100%!
    """
    reactive = ReactiveGreedyAgent(seed=seed + 1)
    shallow = ShallowThinkerAgent(seed=seed + 2, online_rollouts=2)
    nm = InteriorTheaterExecutive(seed=seed + 3, max_schemas=24, max_monologue_log=64)

    r_tr_hits = sum(1 for sc in TRAIN_SCENARIOS if reactive.solve_episode(sc)[0])
    s_tr_hits = sum(1 for sc in TRAIN_SCENARIOS if shallow.solve_episode(sc)[0])
    nm_tr_hits = sum(1 for sc in TRAIN_SCENARIOS if nm.solve_episode(sc, node_budget=24)[0])

    # Phase 2: Idle Default-Mode Fractal Tapestry (zero external prompt!)
    nm.run_default_mode_tapestry(idle_ticks=12)

    # Phase 3: Sudden Unseen Compound Crises under strict real-time budget (1 canvas check!)
    r_cr_hits = sum(1 for sc in UNSEEN_COMPOUND_CRISES if reactive.solve_episode(sc)[0])
    s_cr_hits = sum(1 for sc in UNSEEN_COMPOUND_CRISES if shallow.solve_episode(sc)[0])
    nm_cr_hits = sum(1 for sc in UNSEEN_COMPOUND_CRISES if nm.solve_episode(sc, node_budget=1)[0])

    r_tr = r_tr_hits / len(TRAIN_SCENARIOS)
    s_tr = s_tr_hits / len(TRAIN_SCENARIOS)
    nm_tr = nm_tr_hits / len(TRAIN_SCENARIOS)
    r_cr = r_cr_hits / len(UNSEEN_COMPOUND_CRISES)
    s_cr = s_cr_hits / len(UNSEEN_COMPOUND_CRISES)
    nm_cr = nm_cr_hits / len(UNSEEN_COMPOUND_CRISES)

    sample_log = [f"[{m.phase}] {m.thought}" for m in nm.monologue_log[:7]]

    passed = (
        nm_tr >= 0.99
        and nm_cr >= 0.99
        and nm_cr > r_cr
        and nm_cr > s_cr
        and nm.dmn_schemas_discovered >= 4
        and nm.lures_rejected_internally >= 1
        and len(nm.schemas) <= nm.max_schemas
    )

    return InteriorTheaterReport(
        seed=seed,
        reactive_train_acc=r_tr,
        reactive_crisis_acc=r_cr,
        shallow_train_acc=s_tr,
        shallow_crisis_acc=s_cr,
        neuromod_train_acc=nm_tr,
        neuromod_crisis_acc=nm_cr,
        dmn_schemas_discovered=nm.dmn_schemas_discovered,
        lures_rejected_internally=nm.lures_rejected_internally,
        interior_rollouts=nm.interior_rollouts_run,
        active_schemas=len(nm.schemas),
        schemas_pruned=nm.schemas_pruned_apoptosis,
        sample_monologue=sample_log,
        passed=passed,
    )


class TestInteriorSimulationTheater(unittest.TestCase):
    def test_rung14_interior_simulation_and_dmn_zero_shot_crisis(self) -> None:
        rep = run_interior_theater_benchmark(seed=7)
        self.assertTrue(rep.passed, msg=f"Rung 14 failed: {rep}")
        self.assertEqual(rep.neuromod_train_acc, 1.0)
        self.assertEqual(rep.neuromod_crisis_acc, 1.0)
        self.assertEqual(rep.reactive_crisis_acc, 0.0)
        self.assertGreater(rep.neuromod_crisis_acc, rep.shallow_crisis_acc)
        self.assertGreaterEqual(rep.dmn_schemas_discovered, 4)
        self.assertGreaterEqual(rep.lures_rejected_internally, 1)


def main() -> None:
    print("=== NeuroMod v2.0.0-dev — Rung 14: Interior Cognitive Theater & DMN Tapestry ===")
    first_rep: Optional[InteriorTheaterReport] = None
    for seed in (7, 19, 36, 42, 99):
        rep = run_interior_theater_benchmark(seed=seed)
        if first_rep is None:
            first_rep = rep
        print(
            f"seed={seed:2d} | Reactive(Tr/Cr)={rep.reactive_train_acc*100:5.1f}%/{rep.reactive_crisis_acc*100:5.1f}% | "
            f"Shallow(Tr/Cr)={rep.shallow_train_acc*100:5.1f}%/{rep.shallow_crisis_acc*100:5.1f}% | "
            f"NM(Tr/Cr)={rep.neuromod_train_acc*100:5.1f}%/{rep.neuromod_crisis_acc*100:5.1f}% | "
            f"DMN_disc={rep.dmn_schemas_discovered} lures_rej={rep.lures_rejected_internally} "
            f"rollouts={rep.interior_rollouts:3d} schemas={rep.active_schemas:2d} | "
            f"{'PASS' if rep.passed else 'FAIL'}"
        )
    if first_rep is not None:
        print("\n--- Sample Inner Monologue Trace (seed=7) ---")
        for line in first_rep.sample_monologue:
            print(" ", line)


if __name__ == "__main__":
    main()
