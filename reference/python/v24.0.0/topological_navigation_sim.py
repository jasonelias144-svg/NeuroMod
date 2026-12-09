from __future__ import annotations

import math
import random
import unittest
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Protocol, Sequence, Tuple


# ---------------------------------------------------------------------------
# 1. Unified Substrate-Agnostic Locomotion Protocol (Bridging Rung 24 & 25)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EdgeAffordance:
    """A locally visible movement option (A -> B) in any discrete topology."""
    edge_id: int
    target_id: int
    edge_kind: str          # "descend", "ascend", "lateral", "symlink", "hub", "gate"
    base_cost: float        # Traversal friction / latency cost
    local_scent: float      # Partial, potentially noisy/deceptive goal-bearing cue [0, 1]
    target_depth: int       # Structural depth / hierarchy level of target
    target_degree: int      # Local branching degree hint of target
    signature: str          # Compact structural motif tag (e.g., "mod", "hub", "link")


@dataclass(frozen=True)
class SubstrateObservation:
    """Local proprioceptive & perceptual view available to the navigator at a step."""
    node_id: int
    depth: int
    local_scent: float
    step_count: int
    step_budget: int
    energy_spent: float
    affordances: Tuple[EdgeAffordance, ...]
    at_dead_end: bool
    is_goal: bool


@dataclass(frozen=True)
class SubstrateTelemetry:
    """Universal movement feedback shared across physical and logical substrates."""
    intended_target: int
    actual_target: int
    slip_ratio: float          # 0.0 = exact execution, 1.0 = full slip/redirect/failure
    friction_cost: float       # Energy / latency / compute cost paid on this step
    stability_violation: bool  # Fell (physical) or hit trap/dead-end/cycle (logical)
    scent_delta: float         # Realized change in goal-bearing cue
    goal_reached: bool


class LocomotionSubstrate(Protocol):
    """Hardware- and topology-agnostic environment interface for NeuroMod v4.0.0.

    Implemented both by logical/fractal graph worlds (Rung 25) and via
    PhysicalSubstrateAdapter wrapping Rung 24's PlanarQuadrupedPhysicsEngine.
    """
    def reset(self, seed: int) -> SubstrateObservation: ...
    def step(self, action: Any) -> Tuple[SubstrateObservation, float, bool, SubstrateTelemetry]: ...
    def get_energy_spent(self) -> float: ...


# ---------------------------------------------------------------------------
# 2. Logical Topology Domain Specification & Fractal/Graph World Generator
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TopologyDomain:
    """Parameters defining a non-Euclidean logical navigation environment."""
    name: str
    topology_kind: str        # "fractal_fs", "deceptive_tree", "cyclic_graph", "fractal_hybrid"
    max_depth: int = 5
    branching: int = 3
    num_nodes: int = 240
    symlink_prob: float = 0.08
    broken_link_prob: float = 0.0      # Topological slip on symlinks/wormholes
    edge_slip_prob: float = 0.0        # General transition slip / redirect probability
    deception_strength: float = 0.0    # Strength of misleading high-scent decoy subtrees
    scent_noise: float = 0.05          # Local heuristic noise std dev
    friction_spread: float = 0.30      # Variance in edge traversal costs
    rewire_interval: int = 0           # Dynamic mid-episode edge rewiring cadence (0 = static)
    step_budget: int = 90


NOMINAL_TOPOLOGY = TopologyDomain(
    name="NOMINAL_FRACTAL_TREE",
    topology_kind="fractal_fs",
    max_depth=4,
    branching=3,
    num_nodes=121,
    symlink_prob=0.06,
    broken_link_prob=0.0,
    edge_slip_prob=0.0,
    deception_strength=0.0,
    scent_noise=0.04,
    friction_spread=0.20,
    rewire_interval=0,
    step_budget=60,
)

# Four Unseen Non-Euclidean Logical Navigation Benchmarks
TOPOLOGY_BENCHMARKS: Tuple[TopologyDomain, ...] = (
    TopologyDomain(
        name="FRACTAL_FILESYSTEM",
        topology_kind="fractal_fs",
        max_depth=5,
        branching=3,
        num_nodes=364,
        symlink_prob=0.14,
        broken_link_prob=0.45,
        edge_slip_prob=0.05,
        deception_strength=0.35,
        scent_noise=0.09,
        friction_spread=1.40,
        rewire_interval=0,
        step_budget=85,
    ),
    TopologyDomain(
        name="DECEPTIVE_DECISION_TREE",
        topology_kind="deceptive_tree",
        max_depth=5,
        branching=3,
        num_nodes=364,
        symlink_prob=0.04,
        broken_link_prob=0.25,
        edge_slip_prob=0.04,
        deception_strength=0.92,
        scent_noise=0.08,
        friction_spread=0.90,
        rewire_interval=0,
        step_budget=95,
    ),
    TopologyDomain(
        name="CYCLIC_DYNAMIC_GRAPH",
        topology_kind="cyclic_graph",
        max_depth=5,
        branching=4,
        num_nodes=180,
        symlink_prob=0.20,
        broken_link_prob=0.35,
        edge_slip_prob=0.16,
        deception_strength=0.45,
        scent_noise=0.12,
        friction_spread=1.30,
        rewire_interval=12,
        step_budget=90,
    ),
    TopologyDomain(
        name="UNSEEN_FRACTAL_HYBRID",
        topology_kind="fractal_hybrid",
        max_depth=5,
        branching=3,
        num_nodes=364,
        symlink_prob=0.18,
        broken_link_prob=0.50,
        edge_slip_prob=0.12,
        deception_strength=0.80,
        scent_noise=0.11,
        friction_spread=1.50,
        rewire_interval=15,
        step_budget=105,
    ),
)


@dataclass
class _GraphEdge:
    edge_id: int
    src: int
    dst: int
    kind: str
    cost: float
    is_broken: bool = False


@dataclass
class _GraphNode:
    node_id: int
    depth: int
    parent: Optional[int]
    signature: str
    true_dist: int = 999
    scent: float = 0.0
    is_decoy: bool = False
    is_trap: bool = False
    edges: List[_GraphEdge] = field(default_factory=list)


class FractalTopologyWorld:
    """Zero-dependency non-Euclidean logical navigation simulator.

    Models fractal directory trees, deceptive decision trees, and dynamic cyclic
    graphs with partial local observability, traversal friction, broken symlinks,
    topological slip, and mid-episode rewiring.
    """

    def __init__(self, domain: TopologyDomain) -> None:
        self.domain = domain
        self.rng = random.Random(0)
        self.nodes: Dict[int, _GraphNode] = {}
        self.start_id: int = 0
        self.goal_id: int = 0
        self.current_id: int = 0
        self.step_count: int = 0
        self.energy_spent: float = 0.0
        self.optimal_hops: int = 1
        self._next_edge_id: int = 0
        self._visited_counts: Dict[int, int] = {}

    def _add_edge(self, src: int, dst: int, kind: str, cost: float, is_broken: bool = False) -> None:
        e = _GraphEdge(
            edge_id=self._next_edge_id,
            src=src,
            dst=dst,
            kind=kind,
            cost=cost,
            is_broken=is_broken,
        )
        self._next_edge_id += 1
        self.nodes[src].edges.append(e)

    def _compute_true_distances(self) -> None:
        """Reverse BFS over reliable edges from goal_id to compute shortest hop distances."""
        rev: Dict[int, List[int]] = {nid: [] for nid in self.nodes}
        for nid, node in self.nodes.items():
            for e in node.edges:
                if not e.is_broken:
                    rev[e.dst].append(nid)
            node.true_dist = 999

        q: Deque[int] = deque([self.goal_id])
        self.nodes[self.goal_id].true_dist = 0
        while q:
            cur = q.popleft()
            d = self.nodes[cur].true_dist
            for prev in rev[cur]:
                if self.nodes[prev].true_dist > d + 1:
                    self.nodes[prev].true_dist = d + 1
                    q.append(prev)

    def _build_fractal_tree(self) -> List[int]:
        """Builds a self-similar fractal tree of depth max_depth and branching b."""
        b = self.domain.branching
        max_d = self.domain.max_depth
        tags = ("sys", "mod", "sub", "node", "leaf", "cfg")

        self.nodes[0] = _GraphNode(node_id=0, depth=0, parent=None, signature="root")
        next_id = 1
        frontier = [0]
        leaves: List[int] = []

        for d in range(1, max_d + 1):
            next_frontier: List[int] = []
            for pid in frontier:
                for slot in range(b):
                    nid = next_id
                    next_id += 1
                    sig = f"{tags[min(d, len(tags) - 1)]}_{slot}"
                    self.nodes[nid] = _GraphNode(node_id=nid, depth=d, parent=pid, signature=sig)
                    down_cost = 1.0 + self.rng.uniform(0.0, self.domain.friction_spread)
                    up_cost = 0.8 + self.rng.uniform(0.0, self.domain.friction_spread * 0.4)
                    self._add_edge(pid, nid, "descend", down_cost)
                    self._add_edge(nid, pid, "ascend", up_cost)
                    next_frontier.append(nid)
            frontier = next_frontier
            if d == max_d:
                leaves = list(frontier)

        # Add symlinks / cross-branch wormholes (some broken -> topological slip)
        all_ids = list(self.nodes.keys())
        for nid in all_ids:
            if nid == 0:
                continue
            if self.rng.random() < self.domain.symlink_prob:
                target = self.rng.choice(all_ids)
                if target != nid and target != self.nodes[nid].parent:
                    broken = self.rng.random() < self.domain.broken_link_prob
                    cost = 0.6 + self.rng.uniform(0.0, self.domain.friction_spread * 0.6)
                    self._add_edge(nid, target, "symlink", cost, is_broken=broken)

        return leaves

    def _build_cyclic_graph(self) -> List[int]:
        """Builds a scale-free connected graph with hubs, rings, and local clusters."""
        n = self.domain.num_nodes
        self.nodes[0] = _GraphNode(node_id=0, depth=0, parent=None, signature="hub_0")
        degrees = [1]
        for nid in range(1, n):
            if self.rng.random() < 0.35:
                parent = self.rng.choices(range(nid), weights=degrees, k=1)[0]
            else:
                parent = max(0, nid - self.rng.randint(1, min(nid, 6)))
            depth = min(self.domain.max_depth, self.nodes[parent].depth + 1)
            sig = "hub" if degrees[parent] >= 5 else f"cluster_{nid % 5}"
            self.nodes[nid] = _GraphNode(node_id=nid, depth=depth, parent=parent, signature=sig)
            cost = 1.0 + self.rng.uniform(0.0, self.domain.friction_spread)
            self._add_edge(parent, nid, "descend", cost)
            self._add_edge(nid, parent, "ascend", cost * 0.9)
            degrees[parent] += 1
            degrees.append(1)

        for nid in range(n):
            extra = self.rng.randint(1, 2)
            for _ in range(extra):
                if self.rng.random() < 0.55:
                    target = (nid + self.rng.randint(1, 7)) % n
                    kind = "lateral"
                else:
                    target = self.rng.choices(range(n), weights=degrees, k=1)[0]
                    kind = "hub" if self.rng.random() < 0.5 else "symlink"
                if target != nid and all(e.dst != target for e in self.nodes[nid].edges):
                    broken = (kind == "symlink") and (self.rng.random() < self.domain.broken_link_prob)
                    cost = 0.7 + self.rng.uniform(0.0, self.domain.friction_spread)
                    self._add_edge(nid, target, kind, cost, is_broken=broken)

        return [nid for nid in range(n // 2, n)]

    def _assign_scents_and_decoys(self) -> None:
        """Assigns partial noisy goal-bearing scent + adversarial decoy valleys."""
        max_dist = max(
            (n.true_dist for n in self.nodes.values() if n.true_dist < 900),
            default=1,
        )
        max_dist = max(max_dist, 1)

        goal_ancestors = set()
        cur: Optional[int] = self.goal_id
        while cur is not None:
            goal_ancestors.add(cur)
            cur = self.nodes[cur].parent

        decoy_roots: List[int] = []
        if self.domain.deception_strength > 0.0:
            depth1_candidates = [
                nid for nid, node in self.nodes.items()
                if node.depth == 1 and nid not in goal_ancestors
            ]
            if depth1_candidates:
                k = min(len(depth1_candidates), 2 if self.domain.deception_strength >= 0.7 else 1)
                decoy_roots = self.rng.sample(depth1_candidates, k=k)

        decoy_set = set()
        if decoy_roots:
            q: Deque[int] = deque(decoy_roots)
            while q:
                nid = q.popleft()
                if nid in decoy_set or nid in goal_ancestors:
                    continue
                decoy_set.add(nid)
                self.nodes[nid].is_decoy = True
                for e in self.nodes[nid].edges:
                    if e.kind == "descend" and e.dst not in decoy_set:
                        q.append(e.dst)

        for nid, node in self.nodes.items():
            if nid == self.goal_id:
                node.scent = 1.0
                continue
            base = max(0.0, 1.0 - (node.true_dist / (max_dist + 0.5)))
            if node.is_decoy:
                if node.depth < self.domain.max_depth:
                    decoy_boost = self.domain.deception_strength * (0.48 + 0.09 * node.depth)
                    base = min(0.96, base + decoy_boost)
                else:
                    node.is_trap = True
                    base = max(0.02, base - 0.50)
            elif nid in goal_ancestors and node.depth in (1, 2) and self.domain.deception_strength >= 0.7:
                base = max(0.12, base - 0.28 * self.domain.deception_strength)

            noisy = base + self.rng.gauss(0.0, self.domain.scent_noise)
            node.scent = max(0.01, min(0.99, noisy))

    def _dynamic_rewire(self) -> None:
        """Simulates dynamic topology drift (severed/repaired links, friction spikes)."""
        n = len(self.nodes)
        for _ in range(max(2, n // 30)):
            nid = self.rng.randrange(n)
            node = self.nodes[nid]
            for e in node.edges:
                if e.kind in ("symlink", "lateral", "hub"):
                    if self.rng.random() < 0.35:
                        e.is_broken = not e.is_broken
                    e.cost = max(0.4, e.cost * self.rng.uniform(0.75, 1.35))

    def reset(self, seed: int) -> SubstrateObservation:
        self.rng = random.Random(seed)
        self.nodes = {}
        self._next_edge_id = 0
        self.step_count = 0
        self.energy_spent = 0.0
        self._visited_counts = {}

        if self.domain.topology_kind in ("fractal_fs", "deceptive_tree", "fractal_hybrid"):
            candidates = self._build_fractal_tree()
            if self.domain.topology_kind == "fractal_hybrid":
                mids = [nid for nid, nd in self.nodes.items() if 2 <= nd.depth <= self.domain.max_depth - 1]
                for nid in mids:
                    if self.rng.random() < 0.25:
                        target = self.rng.choice(mids)
                        if target != nid:
                            broken = self.rng.random() < self.domain.broken_link_prob
                            self._add_edge(
                                nid,
                                target,
                                "lateral",
                                0.9 + self.rng.uniform(0.0, self.domain.friction_spread),
                                is_broken=broken,
                            )
        else:
            candidates = self._build_cyclic_graph()

        self.start_id = 0
        self.goal_id = self.rng.choice(candidates)
        if self.goal_id == self.start_id:
            self.goal_id = max(self.nodes.keys())

        self._compute_true_distances()
        self.optimal_hops = max(1, self.nodes[self.start_id].true_dist)
        self._assign_scents_and_decoys()

        self.current_id = self.start_id
        self._visited_counts[self.current_id] = 1
        return self._make_obs()

    def _make_obs(self) -> SubstrateObservation:
        node = self.nodes[self.current_id]
        affs: List[EdgeAffordance] = []
        has_forward = False
        for e in node.edges:
            dst = self.nodes[e.dst]
            if e.kind != "ascend":
                has_forward = True
            affs.append(
                EdgeAffordance(
                    edge_id=e.edge_id,
                    target_id=e.dst,
                    edge_kind=e.kind,
                    base_cost=e.cost,
                    local_scent=dst.scent,
                    target_depth=dst.depth,
                    target_degree=len(dst.edges),
                    signature=dst.signature,
                )
            )
        return SubstrateObservation(
            node_id=node.node_id,
            depth=node.depth,
            local_scent=node.scent,
            step_count=self.step_count,
            step_budget=self.domain.step_budget,
            energy_spent=self.energy_spent,
            affordances=tuple(affs),
            at_dead_end=(not has_forward) or node.is_trap,
            is_goal=(self.current_id == self.goal_id),
        )

    def step(self, action: int) -> Tuple[SubstrateObservation, float, bool, SubstrateTelemetry]:
        """Executes a discrete transition decision (action = edge_id)."""
        cur_node = self.nodes[self.current_id]
        chosen: Optional[_GraphEdge] = None
        for e in cur_node.edges:
            if e.edge_id == action:
                chosen = e
                break
        if chosen is None and cur_node.edges:
            chosen = cur_node.edges[0]

        self.step_count += 1
        if self.domain.rewire_interval > 0 and (self.step_count % self.domain.rewire_interval == 0):
            self._dynamic_rewire()

        prev_scent = cur_node.scent
        intended = chosen.dst if chosen is not None else self.current_id
        friction = chosen.cost if chosen is not None else 1.0
        slip_ratio = 0.0
        actual = intended

        if chosen is not None:
            if chosen.is_broken:
                slip_ratio = 1.0
                actual = self.current_id
                friction += 0.65
            elif chosen.kind != "ascend" and self.rng.random() < self.domain.edge_slip_prob:
                slip_ratio = 0.85
                alt_edges = [e for e in cur_node.edges if e.dst != intended and not e.is_broken]
                if alt_edges:
                    actual = self.rng.choice(alt_edges).dst
                else:
                    actual = self.current_id
                friction += 0.35

        self.current_id = actual
        self.energy_spent += friction
        self._visited_counts[actual] = self._visited_counts.get(actual, 0) + 1

        new_node = self.nodes[actual]
        scent_delta = new_node.scent - prev_scent
        goal_reached = (actual == self.goal_id)
        revisit_cycle = self._visited_counts[actual] >= 3
        stability_violation = (
            new_node.is_trap
            or (all(e.kind == "ascend" for e in new_node.edges) and not goal_reached)
            or revisit_cycle
            or slip_ratio >= 0.8
        )

        done = goal_reached or (self.step_count >= self.domain.step_budget)
        reward = 20.0 if goal_reached else (-0.15 * friction + 0.5 * scent_delta)
        if stability_violation and not goal_reached:
            reward -= 0.4

        telemetry = SubstrateTelemetry(
            intended_target=intended,
            actual_target=actual,
            slip_ratio=slip_ratio,
            friction_cost=friction,
            stability_violation=stability_violation,
            scent_delta=scent_delta,
            goal_reached=goal_reached,
        )
        return self._make_obs(), reward, done, telemetry

    def get_energy_spent(self) -> float:
        return self.energy_spent


# ---------------------------------------------------------------------------
# 3. Cross-Substrate Adapter (Bridging Rung 24 Physical Engine to Rung 25)
# ---------------------------------------------------------------------------

class PhysicalSubstrateAdapter:
    """Wraps Rung 24's PlanarQuadrupedPhysicsEngine into the Rung 25
    LocomotionSubstrate protocol, proving physical and logical navigation share
    a single telemetry & control abstraction.
    """

    def __init__(self, physics_engine: Any, domain: Any = None, target_x: float = 4.0) -> None:
        self.engine = physics_engine
        self.domain = domain
        self.target_x = target_x
        self.step_count = 0
        self._last_x = 0.0

    def _to_obs(self, prop: Any) -> SubstrateObservation:
        progress = max(0.0, min(1.0, prop.x / max(self.target_x, 1e-6)))
        aff = EdgeAffordance(
            edge_id=0,
            target_id=1,
            edge_kind="descend",
            base_cost=1.0,
            local_scent=progress,
            target_depth=0,
            target_degree=1,
            signature="physical_stride",
        )
        return SubstrateObservation(
            node_id=int(prop.x * 10.0),
            depth=0,
            local_scent=progress,
            step_count=self.step_count,
            step_budget=600,
            energy_spent=self.engine.get_energy_spent(),
            affordances=(aff,),
            at_dead_end=prop.fallen,
            is_goal=(prop.x >= self.target_x and not prop.fallen),
        )

    def reset(self, seed: int) -> SubstrateObservation:
        self.step_count = 0
        prop = self.engine.reset(self.domain, seed=seed)
        self._last_x = prop.x
        return self._to_obs(prop)

    def step(self, action: Any) -> Tuple[SubstrateObservation, float, bool, SubstrateTelemetry]:
        prev_energy = self.engine.get_energy_spent()
        prop, _step_reward, done_phys = self.engine.step(action)
        self.step_count += 1
        dx = prop.x - self._last_x
        self._last_x = prop.x
        energy_delta = max(0.0, self.engine.get_energy_spent() - prev_energy)
        avg_slip = sum(prop.foot_slips) / max(1, len(prop.foot_slips))
        goal_reached = (prop.x >= self.target_x) and (not prop.fallen)
        done = done_phys or prop.fallen or goal_reached or (self.step_count >= 600)
        telemetry = SubstrateTelemetry(
            intended_target=1,
            actual_target=1 if not prop.fallen else 0,
            slip_ratio=min(1.0, avg_slip / 2.5),
            friction_cost=energy_delta,
            stability_violation=prop.fallen,
            scent_delta=dx / max(self.target_x, 1e-6),
            goal_reached=goal_reached,
        )
        return self._to_obs(prop), dx, done, telemetry

    def get_energy_spent(self) -> float:
        return float(self.engine.get_energy_spent())


# ---------------------------------------------------------------------------
# 4. Bounded O(1) Topological Engram Bank (Locomotor Apoptosis)
# ---------------------------------------------------------------------------

@dataclass
class NavigationGenome:
    """Learnable navigation policy parameters + 4 Online Topological RMA gains."""
    w_scent: float = 2.60            # Weight on local goal-bearing scent
    w_novelty: float = 1.90          # Bonus for unvisited / frontier nodes
    w_friction: float = 0.25         # Penalty per unit edge friction cost
    w_momentum: float = 0.75         # Preference for continuing productive descent
    w_symlink: float = 0.45          # Prior preference for symlink / hub shortcuts
    w_somatic: float = 2.20          # Weight on somatic branch-failure credit assignment
    retreat_trigger: float = 1.15    # Somatic branch penalty threshold for macro-retreat
    # 4 Learnable Online Topological RMA Adaptation Weights (Rung 24 analog!)
    rma_deception_scent: float = 0.65    # Downweight scent when deception_ema rises
    rma_deception_retreat: float = 1.35  # Deepen macro-retreat to root under deception
    rma_slip_symlink: float = 1.80       # Penalize symlinks when kind_slip rises
    rma_cycle_repulse: float = 1.65      # Boost revisit repulsion when cycle_ema rises

    def to_vector(self) -> List[float]:
        return [
            self.w_scent, self.w_novelty, self.w_friction, self.w_momentum,
            self.w_symlink, self.w_somatic, self.retreat_trigger,
            self.rma_deception_scent, self.rma_deception_retreat,
            self.rma_slip_symlink, self.rma_cycle_repulse,
        ]

    @classmethod
    def from_vector(cls, v: Sequence[float]) -> "NavigationGenome":
        return cls(
            w_scent=max(0.2, min(6.0, v[0])),
            w_novelty=max(0.2, min(6.0, v[1])),
            w_friction=max(0.0, min(2.0, v[2])),
            w_momentum=max(0.0, min(3.0, v[3])),
            w_symlink=max(-1.5, min(2.5, v[4])),
            w_somatic=max(0.3, min(6.0, v[5])),
            retreat_trigger=max(0.4, min(3.5, v[6])),
            rma_deception_scent=max(0.0, min(2.5, v[7])),
            rma_deception_retreat=max(0.0, min(3.5, v[8])),
            rma_slip_symlink=max(0.0, min(4.5, v[9])),
            rma_cycle_repulse=max(0.0, min(4.5, v[10])),
        )


@dataclass
class TopologicalEngram:
    """Compact reusable navigation policy / structural motif engram."""
    engram_id: int
    regime_tag: str
    genome: NavigationGenome
    fitness: float
    success_rate: float
    avg_cot: float


class TopologicalEngramBank:
    """Strictly O(1) bounded memory of navigation engrams with Locomotor Apoptosis."""

    def __init__(self, max_engrams: int = 10) -> None:
        self.max_engrams = max_engrams
        self.engrams: List[TopologicalEngram] = []
        self.pruned_count: int = 0
        self._next_id: int = 0

    def record(self, regime_tag: str, genome: NavigationGenome, fitness: float,
               success_rate: float, avg_cot: float) -> None:
        self.engrams.append(
            TopologicalEngram(
                engram_id=self._next_id,
                regime_tag=regime_tag,
                genome=genome,
                fitness=fitness,
                success_rate=success_rate,
                avg_cot=avg_cot,
            )
        )
        self._next_id += 1
        self.engrams.sort(key=lambda e: e.fitness, reverse=True)
        while len(self.engrams) > self.max_engrams:
            self.engrams.pop()
            self.pruned_count += 1

    def best(self) -> Optional[TopologicalEngram]:
        return self.engrams[0] if self.engrams else None


# ---------------------------------------------------------------------------
# 5. Baselines & NeuroMod Topological Navigator
# ---------------------------------------------------------------------------

class GreedyHeuristicNavigator:
    """Baseline 1: Local greedy hill-climber with 1-step taboo memory.

    Works on clean monotonic trees, fails on deceptive heuristics, broken
    symlinks, and dense cycles.
    """

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)
        self.last_node: Optional[int] = None

    def reset(self) -> None:
        self.last_node = None

    def select_action(self, obs: SubstrateObservation, prev_tel: Optional[SubstrateTelemetry]) -> int:
        best_e = obs.affordances[0]
        best_score = -1e9
        for aff in obs.affordances:
            score = aff.local_scent - 0.15 * aff.base_cost
            if aff.target_id == self.last_node:
                score -= 0.45
            if aff.edge_kind == "ascend":
                score -= 0.20
            if score > best_score:
                best_score = score
                best_e = aff
        self.last_node = obs.node_id
        return best_e.edge_id


class BoundedDFSNavigator:
    """Baseline 2: Unadapted systematic depth-first search with bounded visited set.

    No online topological RMA, no somatic branch credit assignment, no macro-retreat.
    """

    def __init__(self, max_visited: int = 48) -> None:
        self.max_visited = max_visited
        self.visited: Deque[int] = deque()
        self.visited_set: set[int] = set()
        self.broken_edges: Deque[int] = deque()
        self.broken_set: set[int] = set()
        self._last_edge_id: Optional[int] = None

    def reset(self) -> None:
        self.visited.clear()
        self.visited_set.clear()
        self.broken_edges.clear()
        self.broken_set.clear()
        self._last_edge_id = None

    def _mark_visited(self, nid: int) -> None:
        if nid not in self.visited_set:
            self.visited.append(nid)
            self.visited_set.add(nid)
            while len(self.visited) > self.max_visited:
                old = self.visited.popleft()
                self.visited_set.discard(old)

    def select_action(self, obs: SubstrateObservation, prev_tel: Optional[SubstrateTelemetry]) -> int:
        if prev_tel is not None and prev_tel.slip_ratio >= 0.9 and self._last_edge_id is not None:
            if self._last_edge_id not in self.broken_set:
                self.broken_edges.append(self._last_edge_id)
                self.broken_set.add(self._last_edge_id)
                while len(self.broken_edges) > 24:
                    old = self.broken_edges.popleft()
                    self.broken_set.discard(old)

        self._mark_visited(obs.node_id)

        unvisited = [
            a for a in obs.affordances
            if a.target_id not in self.visited_set and a.edge_id not in self.broken_set and a.edge_kind != "ascend"
        ]
        if unvisited:
            choice = max(unvisited, key=lambda a: a.local_scent)
            self._last_edge_id = choice.edge_id
            return choice.edge_id

        ascends = [a for a in obs.affordances if a.edge_kind == "ascend" and a.edge_id not in self.broken_set]
        if ascends:
            self._last_edge_id = ascends[0].edge_id
            return ascends[0].edge_id

        valid = [a for a in obs.affordances if a.edge_id not in self.broken_set] or list(obs.affordances)
        choice = max(valid, key=lambda a: a.local_scent)
        self._last_edge_id = choice.edge_id
        return choice.edge_id


class NeuroModTopologicalNavigator:
    """NeuroMod v4.0.0 Substrate-Agnostic Topological Navigator.

    Combines four biologically & control-theoretically grounded mechanisms:
      1. Online Topological RMA: infers deception, per-edge-kind slip reliability,
         cycle density, and friction purely from local transition telemetry.
      2. Somatic Branch Credit Assignment: backpropagates dead-end / deception
         evidence up the active path stack (length O(depth)) into a strictly O(1)
         bounded branch-penalty table so deceptive subtrees are abandoned after
         1-2 probes instead of burning the step budget.
      3. Strategic Macro-Retreat Reflex: when a subtree's somatic penalty crosses
         threshold, sets a target ascent depth back to the shallowest junction
         with an unpenalized sibling branch.
      4. Strictly O(1) Bounded Working Memory: capped node visits, capped somatic
         branch penalties, capped broken-edge cache — never stores the whole graph.
    """

    def __init__(self, genome: NavigationGenome, max_working_nodes: int = 48) -> None:
        self.genome = genome
        self.max_working_nodes = max_working_nodes
        self.reset()

    def reset(self) -> None:
        # Strictly O(1) bounded working memory stores
        self.visit_order: Deque[int] = deque()
        self.visit_counts: Dict[int, int] = {}
        self.branch_penalty_order: Deque[int] = deque()
        self.branch_penalty: Dict[int, float] = {}
        self.broken_edges: Deque[int] = deque()
        self.broken_set: set[int] = set()

        # Active path stack (bounded to max_depth + 4 = O(1))
        self.path_stack: List[Tuple[int, int]] = []  # (node_id, depth)

        # Online Topological RMA state (proprioceptive EMAs)
        self.slip_ema: float = 0.0
        self.symlink_slip_ema: float = 0.0
        self.deception_ema: float = 0.0
        self.cycle_ema: float = 0.0
        self.friction_ema: float = 1.0

        # Cognitive Momentum & Strategic Macro-Retreat state
        self.retreat_target_depth: Optional[int] = None
        self._last_action: Optional[int] = None
        self._last_edge_kind: str = "descend"
        self._last_scent: float = 0.0
        self._last_node: Optional[int] = None

    def _record_visit(self, nid: int) -> int:
        if nid not in self.visit_counts:
            self.visit_order.append(nid)
            self.visit_counts[nid] = 1
            while len(self.visit_order) > self.max_working_nodes:
                evicted = self.visit_order.popleft()
                self.visit_counts.pop(evicted, None)
        else:
            self.visit_counts[nid] += 1
        return self.visit_counts[nid]

    def _add_branch_penalty(self, nid: int, amount: float) -> None:
        if nid not in self.branch_penalty:
            self.branch_penalty_order.append(nid)
            self.branch_penalty[nid] = amount
            while len(self.branch_penalty_order) > self.max_working_nodes:
                evicted = self.branch_penalty_order.popleft()
                self.branch_penalty.pop(evicted, None)
        else:
            self.branch_penalty[nid] = min(10.0, self.branch_penalty[nid] + amount)

    def _mark_broken(self, edge_id: int) -> None:
        if edge_id not in self.broken_set:
            self.broken_edges.append(edge_id)
            self.broken_set.add(edge_id)
            while len(self.broken_edges) > 32:
                old = self.broken_edges.popleft()
                self.broken_set.discard(old)

    def _update_path_stack(self, node_id: int, depth: int, jumped_branch: bool) -> None:
        if jumped_branch:
            # Cross-branch symlink/lateral jump: start fresh lineage so we never
            # misattribute dead-ends from the destination branch onto the source branch
            self.path_stack = [(node_id, depth)]
            return
        # Loop pruning: if node_id is already on our path stack, truncate the cycle!
        for i, (nid, _d) in enumerate(self.path_stack):
            if nid == node_id:
                self.path_stack = self.path_stack[: i + 1]
                return
        # If depth decreased via ascent, trim deeper entries
        while self.path_stack and self.path_stack[-1][1] >= depth and depth > 0:
            self.path_stack.pop()
        self.path_stack.append((node_id, depth))
        if len(self.path_stack) > 12:
            self.path_stack = self.path_stack[-12:]

    def _backpropagate_somatic_penalty(self, severity: float) -> None:
        """Credit-assigns dead-end/deception evidence up the active ancestor stack."""
        decay = 1.0
        for nid, d in reversed(self.path_stack):
            if d == 0:
                break  # Never penalize the root itself
            self._add_branch_penalty(nid, severity * decay)
            decay *= 0.72

    def _update_online_rma(self, obs: SubstrateObservation, prev_tel: Optional[SubstrateTelemetry]) -> None:
        visits = self._record_visit(obs.node_id)
        jumped = (prev_tel is not None) and (self._last_edge_kind == "symlink") and (prev_tel.slip_ratio < 0.8)
        self._update_path_stack(obs.node_id, obs.depth, jumped_branch=jumped)

        if prev_tel is None:
            self._last_scent = obs.local_scent
            return

        # 1. General & per-edge-kind slip EMA
        self.slip_ema = 0.72 * self.slip_ema + 0.28 * prev_tel.slip_ratio
        if self._last_edge_kind in ("symlink", "lateral"):
            self.symlink_slip_ema = 0.65 * self.symlink_slip_ema + 0.35 * prev_tel.slip_ratio
        if prev_tel.slip_ratio >= 0.90 and self._last_action is not None:
            self._mark_broken(self._last_action)

        # 2. Friction & cycle EMAs
        self.friction_ema = 0.80 * self.friction_ema + 0.20 * prev_tel.friction_cost
        revisit_sig = 1.0 if visits >= 2 else 0.0
        self.cycle_ema = 0.75 * self.cycle_ema + 0.25 * revisit_sig

        # 3. Deception & trap detection -> Somatic Credit Assignment + Macro-Retreat!
        g = self.genome
        deception_hit = 0.0
        # Classic decoy cliff: very promising scent abruptly collapses into a trap/dead-end
        is_decoy_cliff = (
            obs.at_dead_end
            and not obs.is_goal
            and (prev_tel.scent_delta <= -0.35 or (self._last_scent >= 0.72 and obs.local_scent <= 0.35))
        )
        # Cold-branch dead-end: scent has dropped very low at a leaf without ever peaking
        is_cold_leaf = obs.at_dead_end and not obs.is_goal and obs.local_scent <= 0.30 and self._last_scent <= 0.45

        if is_decoy_cliff:
            deception_hit = 1.0
            # Stamp a strong somatic warning onto the entire deceptive branch up to depth 1
            self._backpropagate_somatic_penalty(2.80)
            for nid, d in self.path_stack:
                if d == 1:
                    self._add_branch_penalty(nid, 3.20)
        elif is_cold_leaf:
            deception_hit = 0.35
            self._backpropagate_somatic_penalty(1.25)
        elif obs.at_dead_end and not obs.is_goal:
            # Warm leaf miss: we are likely near the goal! Only penalize this leaf, not the whole branch
            self._add_branch_penalty(obs.node_id, 2.50)
        elif prev_tel.scent_delta < -0.32 and self._last_edge_kind == "descend":
            deception_hit = 0.75
            self._backpropagate_somatic_penalty(1.30)

        self.deception_ema = 0.65 * self.deception_ema + 0.35 * deception_hit

        # Trigger Strategic Macro-Retreat ONLY for decoy cliffs or genuinely cold branches
        if is_decoy_cliff:
            self.retreat_target_depth = 0
        elif is_cold_leaf:
            branch_pen = max((self.branch_penalty.get(nid, 0.0) for nid, d in self.path_stack if d == 1), default=0.0)
            if branch_pen >= g.retreat_trigger:
                self.retreat_target_depth = 0
            else:
                self.retreat_target_depth = max(0, obs.depth - 2)

    def select_action(self, obs: SubstrateObservation, prev_tel: Optional[SubstrateTelemetry]) -> int:
        self._update_online_rma(obs, prev_tel)
        g = self.genome

        # If we reached our strategic macro-retreat target depth, clear retreat mode!
        if self.retreat_target_depth is not None and obs.depth <= self.retreat_target_depth:
            self.retreat_target_depth = None

        # Effective RMA-adapted weights
        eff_scent = max(0.20, g.w_scent * (1.0 - min(0.75, g.rma_deception_scent * self.deception_ema)))
        eff_symlink = g.w_symlink - g.rma_slip_symlink * max(self.slip_ema, self.symlink_slip_ema)
        eff_repulse = 1.55 + g.rma_cycle_repulse * self.cycle_ema

        # Check if any unvisited, unpenalized forward exit exists here
        unvisited_clean = [
            a for a in obs.affordances
            if a.edge_kind != "ascend"
            and a.edge_id not in self.broken_set
            and self.visit_counts.get(a.target_id, 0) == 0
            and self.branch_penalty.get(a.target_id, 0.0) < g.retreat_trigger
        ]

        # If we are in Macro-Retreat mode and an ascend edge exists, ascend cleanly all the way!
        ascends = [a for a in obs.affordances if a.edge_kind == "ascend" and a.edge_id not in self.broken_set]
        if self.retreat_target_depth is not None and obs.depth > self.retreat_target_depth and ascends:
            choice = ascends[0]
            self._last_action = choice.edge_id
            self._last_edge_kind = choice.edge_kind
            self._last_scent = obs.local_scent
            self._last_node = obs.node_id
            return choice.edge_id

        # If all forward exits are visited/penalized and we can ascend, mark node penalized & ascend
        if not unvisited_clean and ascends and obs.depth > 0:
            self._add_branch_penalty(obs.node_id, 1.2)
            choice = ascends[0]
            self._last_action = choice.edge_id
            self._last_edge_kind = choice.edge_kind
            self._last_scent = obs.local_scent
            self._last_node = obs.node_id
            return choice.edge_id

        best_aff = obs.affordances[0]
        best_score = -1e9

        for aff in obs.affordances:
            if aff.edge_id in self.broken_set:
                score = -100.0
            else:
                t_visits = self.visit_counts.get(aff.target_id, 0)
                t_pen = self.branch_penalty.get(aff.target_id, 0.0)

                score = eff_scent * aff.local_scent - g.w_friction * aff.base_cost
                score -= g.w_somatic * t_pen

                if t_visits == 0:
                    score += g.w_novelty
                else:
                    score -= eff_repulse * t_visits

                # Edge-kind adaptation under topological slip & cycles
                if aff.edge_kind == "symlink":
                    score += eff_symlink
                elif aff.edge_kind in ("hub", "lateral"):
                    score += 0.40 * eff_symlink + (0.65 * self.cycle_ema if t_visits == 0 else 0.0)
                elif aff.edge_kind == "descend":
                    if t_visits == 0 and t_pen < 0.5:
                        score += g.w_momentum * 0.45
                elif aff.edge_kind == "ascend":
                    score -= 0.85

                # Avoid immediate 2-cycle bounce unless ascending
                if aff.target_id == self._last_node and aff.edge_kind != "ascend":
                    score -= 2.0

            if score > best_score:
                best_score = score
                best_aff = aff

        self._last_action = best_aff.edge_id
        self._last_edge_kind = best_aff.edge_kind
        self._last_scent = obs.local_scent
        self._last_node = obs.node_id
        return best_aff.edge_id


# ---------------------------------------------------------------------------
# 6. Rollout Evaluation & Two-Stage Curriculum + Domain-Randomized Trainer
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EpisodeMetrics:
    domain_name: str
    reached: bool
    steps: int
    optimal_hops: int
    energy_spent: float
    topo_cot: float          # Topological Cost of Transport = energy / optimal_hops
    slip_events: int
    stability_hits: int


def evaluate_navigator(
    navigator: Any,
    domain: TopologyDomain,
    seed: int,
) -> EpisodeMetrics:
    world = FractalTopologyWorld(domain)
    obs = world.reset(seed)
    navigator.reset()

    prev_tel: Optional[SubstrateTelemetry] = None
    slip_events = 0
    stability_hits = 0
    done = obs.is_goal

    while not done:
        action = navigator.select_action(obs, prev_tel)
        obs, _rew, done, tel = world.step(action)
        prev_tel = tel
        if tel.slip_ratio >= 0.5:
            slip_events += 1
        if tel.stability_violation:
            stability_hits += 1

    topo_cot = world.energy_spent / max(1, world.optimal_hops)
    return EpisodeMetrics(
        domain_name=domain.name,
        reached=obs.is_goal,
        steps=obs.step_count,
        optimal_hops=world.optimal_hops,
        energy_spent=world.energy_spent,
        topo_cot=topo_cot,
        slip_events=slip_events,
        stability_hits=stability_hits,
    )


class NeuroModTopologyTrainer:
    """Two-Stage Curriculum + Domain-Randomized Topological Trainer with O(1) Apoptosis."""

    def __init__(self, seed: int, max_engrams: int = 10) -> None:
        self.rng = random.Random(seed)
        self.engram_bank = TopologicalEngramBank(max_engrams=max_engrams)

    def _sample_dr_domains(self, generation: int) -> List[TopologyDomain]:
        kinds = ("fractal_fs", "deceptive_tree", "cyclic_graph", "fractal_hybrid")
        domains: List[TopologyDomain] = []
        for idx, kind in enumerate(kinds):
            domains.append(
                TopologyDomain(
                    name=f"DR_{kind}_{generation}_{idx}",
                    topology_kind=kind,
                    max_depth=4 if kind == "fractal_fs" else 5,
                    branching=3,
                    num_nodes=160 if kind == "cyclic_graph" else 240,
                    symlink_prob=self.rng.uniform(0.05, 0.22),
                    broken_link_prob=self.rng.uniform(0.15, 0.55),
                    edge_slip_prob=self.rng.uniform(0.02, 0.16),
                    deception_strength=self.rng.uniform(0.35, 0.92),
                    scent_noise=self.rng.uniform(0.05, 0.12),
                    friction_spread=self.rng.uniform(0.50, 1.50),
                    rewire_interval=14 if kind in ("cyclic_graph", "fractal_hybrid") else 0,
                    step_budget=85,
                )
            )
        return domains

    def _mutate(self, genome: NavigationGenome, scale: float) -> NavigationGenome:
        vec = genome.to_vector()
        mutated = [v + self.rng.gauss(0.0, scale * max(0.35, abs(v))) for v in vec]
        return NavigationGenome.from_vector(mutated)

    def _score_on_domains(
        self,
        genome: NavigationGenome,
        domains: Sequence[TopologyDomain],
        ep_seeds: Sequence[int],
    ) -> Tuple[float, float, float]:
        nav = NeuroModTopologicalNavigator(genome)
        total_reached = 0
        total_runs = 0
        total_cot = 0.0
        total_steps_ratio = 0.0
        min_domain_rate = 1.0

        for dom in domains:
            dom_hits = 0
            for s in ep_seeds:
                m = evaluate_navigator(nav, dom, s)
                total_runs += 1
                if m.reached:
                    total_reached += 1
                    dom_hits += 1
                total_cot += m.topo_cot
                total_steps_ratio += m.steps / max(1, dom.step_budget)
            min_domain_rate = min(min_domain_rate, dom_hits / max(1, len(ep_seeds)))

        success_rate = total_reached / max(1, total_runs)
        avg_cot = total_cot / max(1, total_runs)
        avg_step_ratio = total_steps_ratio / max(1, total_runs)
        fitness = (
            12.0 * success_rate
            + 4.5 * min_domain_rate
            - 0.10 * avg_cot
            - 2.0 * avg_step_ratio
        )
        return fitness, success_rate, avg_cot

    def train(self) -> NavigationGenome:
        # Stage 1: Nominal Fractal Mastery
        elites: List[NavigationGenome] = [NavigationGenome()]
        stage1_seeds = [101 + i for i in range(3)]
        for gen in range(4):
            candidates = list(elites)
            for _ in range(8):
                parent = self.rng.choice(elites)
                candidates.append(self._mutate(parent, scale=0.25))
            scored = []
            for cand in candidates:
                fit, sr, cot = self._score_on_domains(cand, [NOMINAL_TOPOLOGY], stage1_seeds)
                self.engram_bank.record(f"S1_G{gen}", cand, fit, sr, cot)
                scored.append((fit, cand))
            scored.sort(key=lambda x: x[0], reverse=True)
            elites = [c for _, c in scored[:3]]

        stage1_anchor = elites[0]
        # Stage 2: Domain-Randomized Adversarial Topologies (with CRN elitist selection)
        val_domains = self._sample_dr_domains(generation=99)
        val_seeds = [self.rng.randint(10000, 19999) for _ in range(3)]
        for gen in range(5):
            dr_domains = self._sample_dr_domains(gen)
            ep_seeds = [self.rng.randint(1000, 9999) for _ in range(3)]
            candidates = list(elites)
            for _ in range(8):
                parent = self.rng.choice(elites)
                candidates.append(self._mutate(parent, scale=0.16 * (0.88 ** gen)))
            scored = []
            for cand in candidates:
                fit, sr, cot = self._score_on_domains(cand, dr_domains, ep_seeds)
                self.engram_bank.record(f"S2_G{gen}", cand, fit, sr, cot)
                scored.append((fit, cand))
            scored.sort(key=lambda x: x[0], reverse=True)
            elites = [c for _, c in scored[:3]]

        # Validate Stage 2 elites + Stage 1 anchor + default prior on held-out DR validation set
        pool = elites + [stage1_anchor, NavigationGenome()]
        best_genome = pool[0]
        best_val_fit = -1e9
        for cand in pool:
            fit, sr, cot = self._score_on_domains(cand, val_domains, val_seeds)
            self.engram_bank.record("S2_VAL", cand, fit, sr, cot)
            if fit > best_val_fit:
                best_val_fit = fit
                best_genome = cand
        return best_genome


# ---------------------------------------------------------------------------
# 7. Multi-Seed Benchmark Suite
# ---------------------------------------------------------------------------

def run_seed_benchmark(seed: int, episodes_per_domain: int = 5) -> Dict[str, Any]:
    trainer = NeuroModTopologyTrainer(seed=seed, max_engrams=10)
    best_genome = trainer.train()

    agents = {
        "Greedy": GreedyHeuristicNavigator(seed=seed),
        "BoundedDFS": BoundedDFSNavigator(max_visited=48),
        "NeuroMod": NeuroModTopologicalNavigator(best_genome, max_working_nodes=48),
    }

    summary: Dict[str, Any] = {
        "seed": seed,
        "engrams_retained": len(trainer.engram_bank.engrams),
        "engrams_pruned": trainer.engram_bank.pruned_count,
        "agents": {},
    }

    for agent_name, agent in agents.items():
        per_domain: Dict[str, Dict[str, float]] = {}
        total_reached = 0
        total_eps = 0
        total_steps = 0
        total_cot = 0.0

        for d_idx, dom in enumerate(TOPOLOGY_BENCHMARKS):
            d_reached = 0
            d_steps = 0
            d_cot = 0.0
            for ep in range(episodes_per_domain):
                eval_seed = seed * 1000 + d_idx * 100 + ep + 17
                m = evaluate_navigator(agent, dom, eval_seed)
                d_reached += int(m.reached)
                d_steps += m.steps
                d_cot += m.topo_cot
            per_domain[dom.name] = {
                "success_rate": d_reached / episodes_per_domain,
                "avg_steps": d_steps / episodes_per_domain,
                "avg_cot": d_cot / episodes_per_domain,
            }
            total_reached += d_reached
            total_eps += episodes_per_domain
            total_steps += d_steps
            total_cot += d_cot

        summary["agents"][agent_name] = {
            "overall_success": total_reached / max(1, total_eps),
            "avg_steps": total_steps / max(1, total_eps),
            "avg_cot": total_cot / max(1, total_eps),
            "per_domain": per_domain,
        }

    return summary


def main() -> None:
    seeds = (7, 19, 36, 42, 99)
    print("=" * 88)
    print("NeuroMod v4.0.0 — Rung 25: Substrate-Agnostic Topological & Fractal Navigation")
    print("=" * 88)

    agg = {name: {"success": [], "steps": [], "cot": []} for name in ("Greedy", "BoundedDFS", "NeuroMod")}
    domain_agg = {
        name: {d.name: [] for d in TOPOLOGY_BENCHMARKS}
        for name in ("Greedy", "BoundedDFS", "NeuroMod")
    }
    pruned_list: List[int] = []
    retained_list: List[int] = []

    for s in seeds:
        res = run_seed_benchmark(seed=s, episodes_per_domain=5)
        pruned_list.append(res["engrams_pruned"])
        retained_list.append(res["engrams_retained"])
        g = res["agents"]["Greedy"]
        d = res["agents"]["BoundedDFS"]
        n = res["agents"]["NeuroMod"]
        print(
            f"Seed {s:>2} | Greedy: {g['overall_success']*100:5.1f}% ({g['avg_steps']:4.1f} st) "
            f"| BoundedDFS: {d['overall_success']*100:5.1f}% ({d['avg_steps']:4.1f} st) "
            f"| NeuroMod: {n['overall_success']*100:5.1f}% ({n['avg_steps']:4.1f} st, "
            f"T-CoT={n['avg_cot']:5.2f}, engrams={res['engrams_retained']}/{res['engrams_pruned']}p)"
        )
        for name in ("Greedy", "BoundedDFS", "NeuroMod"):
            a = res["agents"][name]
            agg[name]["success"].append(a["overall_success"])
            agg[name]["steps"].append(a["avg_steps"])
            agg[name]["cot"].append(a["avg_cot"])
            for dom in TOPOLOGY_BENCHMARKS:
                domain_agg[name][dom.name].append(a["per_domain"][dom.name]["success_rate"])

    print("-" * 88)
    print("5-Seed Aggregate Means (100 unseen episodes per agent across 4 non-Euclidean regimes):")
    for name in ("Greedy", "BoundedDFS", "NeuroMod"):
        sr = sum(agg[name]["success"]) / len(seeds) * 100.0
        st = sum(agg[name]["steps"]) / len(seeds)
        ct = sum(agg[name]["cot"]) / len(seeds)
        print(f"  {name:<11}: {sr:5.1f}% reach | {st:5.1f} avg steps | {ct:5.2f} avg T-CoT")
    print(
        f"  Apoptosis  : {sum(retained_list)/len(seeds):.1f} retained / "
        f"{sum(pruned_list)/len(seeds):.1f} pruned engrams (strict O(1) cap = 10)"
    )
    print("-" * 88)
    print("Per-Regime 5-Seed Success Rates:")
    for dom in TOPOLOGY_BENCHMARKS:
        gs = sum(domain_agg["Greedy"][dom.name]) / len(seeds) * 100.0
        ds = sum(domain_agg["BoundedDFS"][dom.name]) / len(seeds) * 100.0
        ns = sum(domain_agg["NeuroMod"][dom.name]) / len(seeds) * 100.0
        print(f"  {dom.name:<24} | Greedy: {gs:5.1f}% | BoundedDFS: {ds:5.1f}% | NeuroMod: {ns:5.1f}%")


# ---------------------------------------------------------------------------
# 8. Unit Tests
# ---------------------------------------------------------------------------

class TestTopologicalNavigation(unittest.TestCase):
    def test_strict_o1_apoptosis_and_working_memory_bounds(self) -> None:
        bank = TopologicalEngramBank(max_engrams=6)
        for i in range(25):
            bank.record(f"R{i}", NavigationGenome(), fitness=float(i), success_rate=0.5, avg_cot=2.0)
        self.assertEqual(len(bank.engrams), 6)
        self.assertEqual(bank.pruned_count, 19)

        nav = NeuroModTopologicalNavigator(NavigationGenome(), max_working_nodes=16)
        world = FractalTopologyWorld(TOPOLOGY_BENCHMARKS[0])
        obs = world.reset(seed=77)
        prev_tel = None
        for _ in range(60):
            act = nav.select_action(obs, prev_tel)
            obs, _, done, prev_tel = world.step(act)
            self.assertLessEqual(len(nav.visit_counts), 16)
            self.assertLessEqual(len(nav.branch_penalty), 16)
            self.assertLessEqual(len(nav.broken_set), 32)
            if done:
                break

    def test_deterministic_world_seeding(self) -> None:
        w1 = FractalTopologyWorld(TOPOLOGY_BENCHMARKS[3])
        w2 = FractalTopologyWorld(TOPOLOGY_BENCHMARKS[3])
        o1 = w1.reset(seed=42)
        o2 = w2.reset(seed=42)
        self.assertEqual(o1, o2)
        self.assertEqual(w1.goal_id, w2.goal_id)

    def test_cross_substrate_bridge_with_rung24_physics(self) -> None:
        from physics_locomotion_sim import ActuatorCommand, NOMINAL_DOMAIN, PlanarQuadrupedPhysicsEngine

        phys = PlanarQuadrupedPhysicsEngine()
        adapter = PhysicalSubstrateAdapter(phys, domain=NOMINAL_DOMAIN, target_x=2.0)
        obs = adapter.reset(seed=7)
        self.assertEqual(obs.step_count, 0)
        cmd = ActuatorCommand(
            target_hips=(0.26, 0.26, 0.26, 0.26),
            target_knees=(-0.62, -0.62, -0.62, -0.62),
        )
        obs2, _rew, _done, tel = adapter.step(cmd)
        self.assertEqual(obs2.step_count, 1)
        self.assertGreaterEqual(tel.slip_ratio, 0.0)
        self.assertGreaterEqual(adapter.get_energy_spent(), 0.0)

    def test_neuromod_beats_baselines_on_unseen_topologies(self) -> None:
        res = run_seed_benchmark(seed=7, episodes_per_domain=5)
        nm = res["agents"]["NeuroMod"]["overall_success"]
        gr = res["agents"]["Greedy"]["overall_success"]
        df = res["agents"]["BoundedDFS"]["overall_success"]
        self.assertGreater(nm, gr)
        self.assertGreater(nm, df)
        self.assertGreaterEqual(nm, 0.70)


if __name__ == "__main__":
    main()
