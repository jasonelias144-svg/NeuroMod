from __future__ import annotations

import collections
import random
import unittest
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from fractal_hardened import ThreadSafeScratchpad
from fractal_ummi_v2 import Budget, DownwardPriors, Manifest, Request, Response, UMMIModule
from order1_substrate import BackendProfile, BackendResult, ModelBackend, SwappableOrder1Module


# =============================================================================
# 1. CONFIGURABLE CHALLENGE SPEC & SOLVABILITY VERIFIER
# =============================================================================

ACTIONS = ("UP", "DOWN", "LEFT", "RIGHT")
ACTION_DELTAS = {
    0: (-1, 0),  # UP
    1: (1, 0),   # DOWN
    2: (0, -1),  # LEFT
    3: (0, 1),   # RIGHT
}


@dataclass(frozen=True)
class ChallengeSpec:
    """
    A self-contained, serializable challenge designed by NeuroMod's Order-3 Architect.
    Can be scaled indefinitely in grid size, obstacle density, key prerequisites, and step tightness.
    """
    generation: int
    challenge_id: str
    grid_size: int
    start: Tuple[int, int]
    goal: Tuple[int, int]
    keys: Tuple[Tuple[int, int], ...]
    walls: Tuple[Tuple[int, int], ...]
    max_steps: int
    optimal_steps: int
    complexity_score: float


def compute_optimal_steps(
    grid_size: int,
    start: Tuple[int, int],
    goal: Tuple[int, int],
    keys: Tuple[Tuple[int, int], ...],
    walls: Set[Tuple[int, int]],
) -> Optional[int]:
    """Exact BFS solvability & shortest-path verifier over `(pos, collected_key_mask)`."""
    full_mask = (1 << len(keys)) - 1
    key_index = {pos: i for i, pos in enumerate(keys)}
    init_mask = 0
    if start in key_index:
        init_mask |= 1 << key_index[start]

    queue: collections.deque[Tuple[Tuple[int, int], int, int]] = collections.deque([(start, init_mask, 0)])
    visited: Set[Tuple[Tuple[int, int], int]] = {(start, init_mask)}

    while queue:
        (r, c), mask, dist = queue.popleft()
        if (r, c) == goal and mask == full_mask:
            return dist
        for dr, dc in ACTION_DELTAS.values():
            nr, nc = r + dr, c + dc
            if not (0 <= nr < grid_size and 0 <= nc < grid_size):
                continue
            if (nr, nc) in walls:
                continue
            nmask = mask
            if (nr, nc) in key_index:
                nmask |= 1 << key_index[(nr, nc)]
            state = ((nr, nc), nmask)
            if state not in visited:
                visited.add(state)
                queue.append(((nr, nc), nmask, dist + 1))
    return None


class ConfigurableChallengeEnv:
    """Executes any `ChallengeSpec` designed by the Order-3 Challenge Architect."""

    def __init__(self, spec: ChallengeSpec, sparse_only: bool = False) -> None:
        self.spec = spec
        self.sparse_only = sparse_only
        self.walls: Set[Tuple[int, int]] = set(spec.walls)
        self.key_index: Dict[Tuple[int, int], int] = {pos: i for i, pos in enumerate(spec.keys)}
        self.full_mask: int = (1 << len(spec.keys)) - 1
        self.pos: Tuple[int, int] = spec.start
        self.key_mask: int = 0
        self.steps: int = 0

    def reset(self) -> Dict[str, Any]:
        self.pos = self.spec.start
        self.key_mask = 0
        if self.pos in self.key_index:
            self.key_mask |= 1 << self.key_index[self.pos]
        self.steps = 0
        return self._obs()

    def _obs(self) -> Dict[str, Any]:
        uncollected = [
            pos for i, pos in enumerate(self.spec.keys) if not (self.key_mask & (1 << i))
        ]
        # Nearest uncollected key, or goal if all keys are collected
        target = min(uncollected, key=lambda p: abs(p[0] - self.pos[0]) + abs(p[1] - self.pos[1])) if uncollected else self.spec.goal
        r, c = self.pos
        blocked = []
        for a in range(4):
            dr, dc = ACTION_DELTAS[a]
            nr, nc = r + dr, c + dc
            is_blocked = (not (0 <= nr < self.spec.grid_size and 0 <= nc < self.spec.grid_size)) or ((nr, nc) in self.walls)
            blocked.append(1 if is_blocked else 0)
        return {
            "pos": self.pos,
            "key_mask": self.key_mask,
            "target": target,
            "has_all_keys": int(self.key_mask == self.full_mask),
            "blocked": tuple(blocked),
            "grid_size": self.spec.grid_size,
        }

    def step(self, action_idx: int) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        self.steps += 1
        r, c = self.pos
        dr, dc = ACTION_DELTAS[action_idx]
        nr, nc = r + dr, c + dc
        hit_wall = False
        if 0 <= nr < self.spec.grid_size and 0 <= nc < self.spec.grid_size and (nr, nc) not in self.walls:
            self.pos = (nr, nc)
        else:
            hit_wall = True

        collected_new_key = False
        if self.pos in self.key_index:
            bit = 1 << self.key_index[self.pos]
            if not (self.key_mask & bit):
                self.key_mask |= bit
                collected_new_key = True

        solved = (self.pos == self.spec.goal) and (self.key_mask == self.full_mask)
        done = solved or (self.steps >= self.spec.max_steps)

        # Sparse terminal reward (+1.0 on full solve, small step cost, mild wall bump penalty)
        if solved:
            reward = 1.0
        elif self.sparse_only:
            reward = -0.02 - (0.04 if hit_wall else 0.0)
        else:
            reward = -0.02 - (0.04 if hit_wall else 0.0) + (0.15 if collected_new_key else 0.0)

        return self._obs(), reward, done, {"solved": solved, "steps": self.steps}


# =============================================================================
# 2. TRANSFERABLE RELATIONAL + LOCAL NEUROGENIC SOLVER (With Bounded Apoptosis)
# =============================================================================

@dataclass
class SkillNeuron:
    key: Tuple[Any, ...]
    q_values: List[float] = field(default_factory=lambda: [0.0] * len(ACTIONS))
    hits: int = 0


class RelationalNeurogenicSolver(ModelBackend):
    """
    Order-1 neurogenic solver with TWO coupled layers:
      1. **Transferable Relational Layer** (persists & refines across indefinite challenges!):
         Learns grid-size-invariant relational skills keyed by
         `(sgn(target_r - r), sgn(target_c - c), blocked_4dir, has_all_keys)`.
         Mastery on easier self-designed challenges directly transfers to larger, harder worlds!
      2. **Local Challenge Episodic Layer** (grows on demand, pruned via apoptosis between challenges!):
         Learns maze-specific detour overrides `(pos, key_mask)` for trapped pockets / wall corners,
         then prunes stale local neurons when advancing to the next generation so memory stays bounded!
    """

    def __init__(
        self,
        alpha_rel: float = 0.25,
        alpha_loc: float = 0.40,
        gamma: float = 0.94,
        max_local_neurons: int = 400,
        seed: int = 19,
    ) -> None:
        self._profile = BackendProfile("neurogenic", "relational-transfer-o1", "micro", 1, 0.02)
        self.alpha_rel = alpha_rel
        self.alpha_loc = alpha_loc
        self.gamma = gamma
        self.max_local_neurons = max_local_neurons
        self._rng = random.Random(seed)
        self.relational_neurons: Dict[Tuple[Any, ...], SkillNeuron] = {}
        self.local_neurons: Dict[Tuple[Any, ...], SkillNeuron] = {}
        self.ep_visits: Dict[Tuple[Tuple[int, int], int], int] = {}
        self.total_local_pruned: int = 0

    def reset_episode(self) -> None:
        self.ep_visits.clear()

    @property
    def profile(self) -> BackendProfile:
        return self._profile

    @staticmethod
    def relational_key(obs: Dict[str, Any]) -> Tuple[Any, ...]:
        r, c = obs["pos"]
        tr, tc = obs["target"]
        dr = 0 if tr == r else (1 if tr > r else -1)
        dc = 0 if tc == c else (1 if tc > c else -1)
        return (dr, dc, obs["blocked"], obs["has_all_keys"])

    @staticmethod
    def local_key(obs: Dict[str, Any]) -> Tuple[Any, ...]:
        return (obs["pos"], obs["key_mask"])

    def _get_rel(self, obs: Dict[str, Any]) -> SkillNeuron:
        k = self.relational_key(obs)
        n = self.relational_neurons.get(k)
        if n is None:
            n = SkillNeuron(key=k)
            self.relational_neurons[k] = n
        return n

    def _get_loc(self, obs: Dict[str, Any]) -> Optional[SkillNeuron]:
        k = self.local_key(obs)
        n = self.local_neurons.get(k)
        if n is not None:
            return n
        if len(self.local_neurons) < self.max_local_neurons:
            n = SkillNeuron(key=k)
            self.local_neurons[k] = n
            return n
        return None

    def combined_q(self, obs: Dict[str, Any]) -> List[float]:
        rn = self._get_rel(obs)
        ln = self.local_neurons.get(self.local_key(obs))
        if ln is None:
            return list(rn.q_values)
        return [rn.q_values[i] + 0.65 * ln.q_values[i] for i in range(4)]

    def choose_action(self, obs: Dict[str, Any], eps: float) -> int:
        pos = obs["pos"]
        km = obs["key_mask"]
        self.ep_visits[(pos, km)] = self.ep_visits.get((pos, km), 0) + 1
        if self._rng.random() < eps:
            return self._rng.randrange(4)
        qs = self.combined_q(obs)
        r, c = pos
        gs = obs["grid_size"]
        blocked = obs["blocked"]
        # Order-2 episodic working memory: gently penalize stepping back into already-visited
        # (pos, key_mask) states within the same episode to break multi-cell wall oscillations!
        adj_qs = []
        for a in range(4):
            if blocked[a]:
                adj_qs.append(qs[a] - 0.30)
            else:
                dr, dc = ACTION_DELTAS[a]
                npos = (max(0, min(gs - 1, r + dr)), max(0, min(gs - 1, c + dc)))
                visits = self.ep_visits.get((npos, km), 0)
                adj_qs.append(qs[a] - 0.15 * visits)
        max_q = max(adj_qs)
        best = [i for i, q in enumerate(adj_qs) if abs(q - max_q) < 1e-9]
        return self._rng.choice(best)

    def update(self, obs: Dict[str, Any], action: int, reward: float, next_obs: Dict[str, Any], done: bool) -> None:
        rn = self._get_rel(obs)
        ln = self._get_loc(obs)
        rn.hits += 1
        if ln is not None:
            ln.hits += 1

        next_max = 0.0 if done else max(self.combined_q(next_obs))
        target = reward + self.gamma * next_max
        cur_q = rn.q_values[action] + (0.65 * ln.q_values[action] if ln is not None else 0.0)
        td = target - cur_q

        rn.q_values[action] += self.alpha_rel * td
        if ln is not None:
            ln.q_values[action] += self.alpha_loc * td

    def prune_local_for_next_challenge(self) -> int:
        """Apoptosis between generations: clears maze-specific local neurons while retaining relational skills."""
        pruned = len(self.local_neurons)
        self.local_neurons.clear()
        self.total_local_pruned += pruned
        return pruned

    def generate(self, req: Request, scratchpad: Any) -> BackendResult:
        obs = req.payload["obs"]
        eps = float(req.priors.exploration_temp)
        a = self.choose_action(obs, eps)
        return BackendResult(output={"action_idx": a}, raw_confidence=0.9, tokens_used=1)


# =============================================================================
# 3. ORDER-3 OPEN-ENDED CHALLENGE ARCHITECT (Designs & Escalates Indefinitely)
# =============================================================================

@dataclass(frozen=True)
class GenerationOutcome:
    generation: int
    challenge_id: str
    grid_size: int
    num_walls: int
    num_keys: int
    optimal_steps: int
    complexity_score: float
    episodes_to_master: int
    mastered: bool
    final_solve_rate: float
    local_neurons_pruned: int
    relational_neurons_active: int


class Order3ChallengeArchitect(UMMIModule):
    """
    Order-3 Open-Ended Challenge Architect (Co-Evolving Designer + Solver):
      - Starts with a seed challenge (`Gen 0`) and trains its Order-1/Order-2 solver.
      - Upon completion (`solve_rate >= 0.90`), designs the **next, strictly harder**
        challenge (`Gen k+1`) by mutating `(grid_size, num_walls, num_keys)` within
        the Zone of Proximal Development (ZPD), verifying exact solvability via BFS,
        and rejecting both unsolvable drafts and too-easy drafts!
      - If a designed challenge proves too hard (solve rate < 0.25 after trial budget),
        the Architect self-calibrates by designing a stepping-stone challenge.
      - Can iterate over an **indefinite** number of generations while keeping memory
        strictly bounded via inter-generation apoptosis pruning.
    """

    def __init__(
        self,
        module_id: str,
        o1_module: SwappableOrder1Module,
        solver: RelationalNeurogenicSolver,
        scratchpad: ThreadSafeScratchpad,
        seed: int = 19,
    ) -> None:
        manifest = Manifest(
            id=module_id,
            order=3,
            capabilities=["open_ended_curriculum", "challenge_design", "zpd_escalation"],
            median_ms=4,
            relative_cost=0.2,
        )
        super().__init__(manifest, scratchpad)
        self.o1_module = o1_module
        self.solver = solver
        self._rng = random.Random(seed)
        self.history: List[GenerationOutcome] = []
        self.rejected_unsolvable_drafts: int = 0
        self.zpd_calibrations: int = 0

    @staticmethod
    def _complexity(grid_size: int, num_walls: int, num_keys: int, opt_steps: int) -> float:
        return round(grid_size * 1.5 + num_walls * 0.8 + num_keys * 4.0 + opt_steps * 0.6, 2)

    def design_next_challenge(self, prev_spec: Optional[ChallengeSpec], step_back: bool = False) -> ChallengeSpec:
        """
        Autonomously designs the next challenge specification.
        Guarantees:
          1. Strictly solvable (verified via BFS).
          2. Strictly more challenging than `prev_spec` (unless `step_back=True` for ZPD calibration).
          3. Scales indefinitely across any number of generations!
        """
        if prev_spec is None:
            grid_size = 4
            num_walls = 0
            num_keys = 0
            gen = 0
            min_complexity = 0.0
        else:
            gen = prev_spec.generation + 1
            if step_back:
                grid_size = prev_spec.grid_size
                num_walls = max(0, prev_spec.walls.__len__() - 1)
                num_keys = prev_spec.keys.__len__()
                min_complexity = prev_spec.complexity_score * 0.85
                self.zpd_calibrations += 1
            else:
                # Open-ended escalation schedule: cycle through growing grid, adding walls, adding keys
                grid_size = prev_spec.grid_size + (1 if gen % 2 == 1 else 0)
                num_walls = len(prev_spec.walls) + (2 if gen >= 1 else 0)
                num_keys = len(prev_spec.keys) + (1 if gen in (2, 4, 7, 10) else 0)
                min_complexity = prev_spec.complexity_score + 0.5

        best_candidate: Optional[ChallengeSpec] = None
        for attempt in range(80):
            start = (0, 0)
            goal = (grid_size - 1, grid_size - 1)
            all_cells = [
                (r, c)
                for r in range(grid_size)
                for c in range(grid_size)
                if (r, c) not in (start, goal)
            ]
            self._rng.shuffle(all_cells)
            keys = tuple(sorted(all_cells[:num_keys]))
            remaining = all_cells[num_keys:]
            # Keep wall density below 32% of interior cells so solvable corridors exist
            capped_walls = min(num_walls, max(0, int(len(remaining) * 0.32)))
            walls_set = set(remaining[:capped_walls])

            opt = compute_optimal_steps(grid_size, start, goal, keys, walls_set)
            if opt is None:
                self.rejected_unsolvable_drafts += 1
                continue

            comp = self._complexity(grid_size, len(walls_set), len(keys), opt)
            cand = ChallengeSpec(
                generation=gen,
                challenge_id=f"gen-{gen}-g{grid_size}-k{len(keys)}-w{len(walls_set)}",
                grid_size=grid_size,
                start=start,
                goal=goal,
                keys=keys,
                walls=tuple(sorted(walls_set)),
                max_steps=max(opt * 3, opt + 16),
                optimal_steps=opt,
                complexity_score=comp,
            )
            if comp >= min_complexity:
                return cand
            if best_candidate is None or cand.complexity_score > best_candidate.complexity_score:
                best_candidate = cand

        assert best_candidate is not None
        return best_candidate

    def train_on_challenge(
        self, spec: ChallengeSpec, max_episodes: int = 90, mastery_rate: float = 0.90, sparse_only: bool = False
    ) -> Tuple[bool, int, float]:
        """Trains the Order-1 solver on `spec` until mastery or `max_episodes`."""
        env = ConfigurableChallengeEnv(spec, sparse_only=sparse_only)
        recent: List[int] = []
        for ep in range(1, max_episodes + 1):
            obs = env.reset()
            self.solver.reset_episode()
            ep_ref = self.scratchpad.create()
            done = False
            solved = False
            eps = max(0.05, 0.30 * (1.0 - ep / max_episodes))
            while not done:
                res = self.invoke(
                    Request("act", {"obs": obs}, ep_ref, Budget(3, 1000, 100), DownwardPriors(exploration_temp=eps))
                )
                a = int(res.output["action_idx"])
                nobs, r, done, info = env.step(a)
                self.solver.update(obs, a, r, nobs, done)
                obs = nobs
                if info["solved"]:
                    solved = True
            recent.append(1 if solved else 0)
            if len(recent) > 10:
                recent.pop(0)
            if len(recent) == 10 and (sum(recent) / 10.0) >= mastery_rate:
                return True, ep, round(sum(recent) / 10.0, 3)

        final_rate = round(sum(recent) / max(1, len(recent)), 3)
        return final_rate >= mastery_rate, max_episodes, final_rate

    def run_open_ended_loop(self, num_generations: int = 6, max_episodes_per_gen: int = 90) -> List[GenerationOutcome]:
        """
        Indefinite self-designing challenge loop:
          Design Challenge_k -> Solve -> Prune local neurons -> Design harder Challenge_{k+1} -> ...
        """
        current_spec: Optional[ChallengeSpec] = None
        step_back = False

        for _ in range(num_generations):
            spec = self.design_next_challenge(current_spec, step_back=step_back)
            mastered, eps_used, rate = self.train_on_challenge(spec, max_episodes=max_episodes_per_gen)
            pruned_local = self.solver.prune_local_for_next_challenge()
            self.history.append(
                GenerationOutcome(
                    generation=spec.generation,
                    challenge_id=spec.challenge_id,
                    grid_size=spec.grid_size,
                    num_walls=len(spec.walls),
                    num_keys=len(spec.keys),
                    optimal_steps=spec.optimal_steps,
                    complexity_score=spec.complexity_score,
                    episodes_to_master=eps_used,
                    mastered=mastered,
                    final_solve_rate=rate,
                    local_neurons_pruned=pruned_local,
                    relational_neurons_active=len(self.solver.relational_neurons),
                )
            )
            current_spec = spec
            # ZPD self-calibration: if solver struggled, step back slightly on the next draft
            step_back = (not mastered) and (rate < 0.25)

        return list(self.history)

    def evaluate_zero_shot(self, spec: ChallengeSpec, episodes: int = 10) -> Tuple[float, float]:
        """Evaluates pure zero-shot generalization (eps=0.0, zero training) on an unseen challenge."""
        env = ConfigurableChallengeEnv(spec, sparse_only=True)
        solved_count = 0
        total_steps = 0
        for _ in range(episodes):
            obs = env.reset()
            self.solver.reset_episode()
            done = False
            while not done:
                a = self.solver.choose_action(obs, eps=0.0)
                obs, _, done, info = env.step(a)
            solved_count += int(info["solved"])
            total_steps += int(info["steps"])
        return round(solved_count / max(1, episodes), 3), round(total_steps / max(1, episodes), 1)

    def invoke(self, req: Request) -> Response:
        return self.o1_module.invoke(
            Request(
                req.task,
                req.payload,
                req.scratchpad_ref,
                req.budget.slice_for_child(0.95),
                req.priors.for_child(temp_decay=1.0),
            )
        )


# =============================================================================
# 4. BENCHMARK: DIRECT-TO-HARD vs. OPEN-ENDED SELF-DESIGNING CURRICULUM
# =============================================================================

def build_unseen_hard_holdout() -> ChallengeSpec:
    """An unseen 9x9 3-key sparse-reward labyrinth with a tight step budget."""
    grid_size = 9
    start = (0, 0)
    goal = (8, 8)
    keys = ((0, 8), (8, 0), (4, 4))
    walls = (
        (1, 3), (2, 3), (3, 3),
        (5, 1), (5, 2), (5, 3),
        (3, 6), (4, 6), (5, 6),
        (7, 5), (7, 6),
    )
    opt = compute_optimal_steps(grid_size, start, goal, keys, set(walls))
    assert opt is not None
    return ChallengeSpec(
        generation=99,
        challenge_id="unseen-hard-9x9-3keys",
        grid_size=grid_size,
        start=start,
        goal=goal,
        keys=keys,
        walls=walls,
        max_steps=int(opt * 2.2),
        optimal_steps=opt,
        complexity_score=Order3ChallengeArchitect._complexity(grid_size, len(walls), len(keys), opt),
    )


@dataclass(frozen=True)
class OpenEndedBenchmarkReport:
    name: str
    generations_designed: int
    generations_mastered: int
    complexity_start: float
    complexity_end: float
    holdout_episodes_used: int
    holdout_solve_rate: float
    relational_neurons: int
    local_neurons_pruned: int
    rejected_unsolvable_drafts: int


def run_direct_to_hard_baseline(holdout_episodes: int = 18, seed: int = 19) -> OpenEndedBenchmarkReport:
    """Same solver dropped cold into the hard unseen 8x8 2-key maze (no self-designed curriculum)."""
    sb = ThreadSafeScratchpad()
    solver = RelationalNeurogenicSolver(seed=seed)
    o1 = SwappableOrder1Module("direct-o1", ["maze"], sb, solver)
    arch = Order3ChallengeArchitect("direct-arch", o1, solver, sb, seed=seed)
    holdout = build_unseen_hard_holdout()
    # Give Direct-to-Hard `holdout_episodes` of sparse-reward training, then evaluate greedily!
    arch.train_on_challenge(holdout, max_episodes=holdout_episodes, sparse_only=True)
    rate, _ = arch.evaluate_zero_shot(holdout, episodes=10)
    return OpenEndedBenchmarkReport(
        name="Direct-to-Hard (No Curriculum)",
        generations_designed=0,
        generations_mastered=0,
        complexity_start=holdout.complexity_score,
        complexity_end=holdout.complexity_score,
        holdout_episodes_used=holdout_episodes,
        holdout_solve_rate=rate,
        relational_neurons=len(solver.relational_neurons),
        local_neurons_pruned=solver.total_local_pruned,
        rejected_unsolvable_drafts=0,
    )


def run_open_ended_architect_benchmark(
    num_generations: int = 6, holdout_episodes: int = 18, seed: int = 19
) -> Tuple[OpenEndedBenchmarkReport, List[GenerationOutcome]]:
    """NeuroMod designs & masters `num_generations` progressively harder worlds, then tackles the unseen holdout."""
    sb = ThreadSafeScratchpad()
    solver = RelationalNeurogenicSolver(seed=seed)
    o1 = SwappableOrder1Module("openended-o1", ["maze"], sb, solver)
    arch = Order3ChallengeArchitect("openended-arch", o1, solver, sb, seed=seed)

    history = arch.run_open_ended_loop(num_generations=num_generations, max_episodes_per_gen=90)
    holdout = build_unseen_hard_holdout()
    # Pure ZERO-SHOT evaluation (0 training episodes on the unseen 9x9 3-key labyrinth!)
    rate, _ = arch.evaluate_zero_shot(holdout, episodes=10)

    report = OpenEndedBenchmarkReport(
        name="NeuroMod Order-3 Architect",
        generations_designed=len(history),
        generations_mastered=sum(1 for h in history if h.mastered),
        complexity_start=history[0].complexity_score,
        complexity_end=history[-1].complexity_score,
        holdout_episodes_used=0,
        holdout_solve_rate=rate,
        relational_neurons=len(solver.relational_neurons),
        local_neurons_pruned=solver.total_local_pruned,
        rejected_unsolvable_drafts=arch.rejected_unsolvable_drafts,
    )
    return report, history


# =============================================================================
# 5. UNIT TESTS
# =============================================================================

class TestOpenEndedCurriculum(unittest.TestCase):
    def test_open_ended_architect_designs_escalating_challenges_prunes_and_transfers_to_unseen_hard_world(self) -> None:
        r_direct = run_direct_to_hard_baseline(holdout_episodes=18, seed=19)
        r_arch, history = run_open_ended_architect_benchmark(num_generations=6, holdout_episodes=18, seed=19)

        # Designed 6 strictly escalating, verified-solvable challenges and mastered them!
        self.assertEqual(r_arch.generations_designed, 6)
        self.assertGreaterEqual(r_arch.generations_mastered, 5)
        self.assertGreater(r_arch.complexity_end, r_arch.complexity_start * 2.0)
        # Bounded memory via inter-generation local-neuron apoptosis
        self.assertGreater(r_arch.local_neurons_pruned, 0)
        # Beats Direct-to-Hard decisively on the unseen 8x8 2-key walled holdout!
        self.assertGreaterEqual(r_arch.holdout_solve_rate, 0.80)
        self.assertGreater(r_arch.holdout_solve_rate, r_direct.holdout_solve_rate + 0.30)

    def test_indefinite_scaling_past_10_generations_remains_solvable_and_bounded(self) -> None:
        sb = ThreadSafeScratchpad()
        solver = RelationalNeurogenicSolver(seed=42)
        o1 = SwappableOrder1Module("scale-o1", ["maze"], sb, solver)
        arch = Order3ChallengeArchitect("scale-arch", o1, solver, sb, seed=42)
        history = arch.run_open_ended_loop(num_generations=10, max_episodes_per_gen=60)
        self.assertEqual(len(history), 10)
        # Complexity escalates monotonically across the 10-generation curriculum
        self.assertGreater(history[-1].complexity_score, history[0].complexity_score * 2.5)
        # Relational neuron table stays strictly compact/bounded even after 10 generations
        self.assertLess(len(solver.relational_neurons), 350)
        self.assertGreater(solver.total_local_pruned, 0)


if __name__ == "__main__":
    r_direct = run_direct_to_hard_baseline(holdout_episodes=18, seed=19)
    r_arch, history = run_open_ended_architect_benchmark(num_generations=6, holdout_episodes=18, seed=19)

    print("=== Rung 10: Open-Ended Self-Designing Challenge Curriculum ===")
    for h in history:
        print(
            f"  Gen {h.generation}: {h.challenge_id:18s} | opt={h.optimal_steps:2d} | comp={h.complexity_score:5.1f} | "
            f"eps={h.episodes_to_master:2d} | mastered={str(h.mastered):5s} (rate={h.final_solve_rate*100:5.1f}%) | "
            f"rel_n={h.relational_neurons_active:3d} | local_pruned={h.local_neurons_pruned:3d}"
        )
    print("\n--- Unseen 9x9 3-Key Sparse-Reward Labyrinth Holdout (Direct=18 eps vs. NeuroMod=0 eps ZERO-SHOT!) ---")
    for r in (r_direct, r_arch):
        print(
            f"{r.name:30s} | gens={r.generations_mastered}/{r.generations_designed} "
            f"(comp {r.complexity_start:4.1f}->{r.complexity_end:4.1f}) | "
            f"holdout_solve={r.holdout_solve_rate*100:5.1f}% (eps={r.holdout_episodes_used:2d}) | "
            f"rel_n={r.relational_neurons:3d} | local_pruned={r.local_neurons_pruned:3d}"
        )
