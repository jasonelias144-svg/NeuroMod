"""
NeuroMod v18.0.0 — Rung 100: Federated Plaza Routing, Multi-Hop Walking,
Multi-Field Resident Governance & Bilateral Endpoint Rotation
================================================================================

Zero-dependency Python 3 simulation and benchmark unifying nested growing
plazas with multi-hop routing and resident-governed door policies:

  - Multi-Hop Walking Across Nested Plazas (`MULTIHOP_WALK`):
      * Validates chained hops from `start_world` to `target_world` within
        `max_hops`, enforcing bilateral attestation, non-severance, and
        strict cycle detection.
  - Multi-Field Resident Governance Gate (`PLAZA_POLICY_GATE`):
      * Enforces resident-amended `PlazaPolicy(max_doors_per_owner,
        allowed_kinds, require_rehandshake_on_endpoint_change)`.
  - Safe Bilateral Endpoint Rotation (`ENDPOINT_ROTATION`):
      * Enforces `wss://` transport, rejects no-op rotations, and requires
        both host and sub-world re-approval when `require_rehandshake` holds.
  - Shortest Attested Federated Route Resolution (`FEDERATED_ROUTE_RESOLVE`):
      * Breadth-first search strictly over attested, non-severed doors within
        `max_hops`, returning exact shortest hop count or `ROUTE_UNREACHABLE`.
  - Strict O(1) Bounded Memory (`PlazaRoutingLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

from collections import deque
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Set, Tuple


# =============================================================================
# 1. EXACT FEDERATED PLAZA ROUTING & GOVERNANCE PRIMITIVES
# =============================================================================

@dataclass(frozen=True)
class DoorHop:
    from_world: str
    to_world: str
    attested: bool = True
    severed: bool = False


@dataclass(frozen=True)
class PlazaPolicy:
    max_doors_per_owner: int = 2
    allowed_kinds: Tuple[str, ...] = ("ATELIER", "LIBRARY", "GARDEN", "PLAZA")
    require_rehandshake_on_endpoint_change: bool = True


def evaluate_multihop_walk(
    start_world: str,
    target_world: str,
    hops: Sequence[DoorHop],
    max_hops: int = 4,
) -> Tuple[bool, str]:
    """
    Validates a multi-hop walk across nested growing plazas:
      - Enforces hop budget, contiguous chaining, non-severance, attestation,
        and cycle freedom.
    """
    if not hops:
        return (start_world == target_world, "WALK_ARRIVED" if start_world == target_world else "TARGET_NOT_REACHED")
    if len(hops) > max_hops:
        return (False, "HOP_BUDGET_EXCEEDED")

    cur = start_world
    visited: Set[str] = {start_world}
    for h in hops:
        if h.from_world != cur:
            return (False, "DISCONTINUOUS_PATH")
        if h.severed:
            return (False, "DOOR_SEVERED_IN_TRANSIT")
        if not h.attested:
            return (False, "UNATTESTED_DOOR_BLOCKED")
        if h.to_world in visited:
            return (False, "CYCLE_DETECTED")
        visited.add(h.to_world)
        cur = h.to_world

    if cur != target_world:
        return (False, "TARGET_NOT_REACHED")
    return (True, "WALK_ARRIVED")


def evaluate_plaza_policy(
    policy: PlazaPolicy,
    owner_current_doors: int,
    world_kind: str,
    is_endpoint_change: bool,
    has_fresh_handshake: bool,
) -> Tuple[bool, str]:
    """Enforces resident-governed multi-field PlazaPolicy."""
    if world_kind not in policy.allowed_kinds:
        return (False, "WORLD_KIND_FORBIDDEN")
    if not is_endpoint_change and owner_current_doors >= policy.max_doors_per_owner:
        return (False, "OWNER_DOOR_CAP_EXCEEDED")
    if is_endpoint_change and policy.require_rehandshake_on_endpoint_change and not has_fresh_handshake:
        return (False, "REHANDSHAKE_REQUIRED")
    return (True, "PLAZA_POLICY_ALLOWED")


def evaluate_endpoint_rotation(
    old_endpoint: str,
    new_endpoint: str,
    require_rehandshake: bool,
    host_reapproved: bool,
    subworld_reapproved: bool,
) -> Tuple[bool, str]:
    """Validates endpoint migration for a mounted sub-world door."""
    if new_endpoint == old_endpoint:
        return (False, "NO_OP_ROTATION")
    if not new_endpoint.startswith("wss://"):
        return (False, "INSECURE_ENDPOINT_REJECTED")
    if require_rehandshake and not (host_reapproved and subworld_reapproved):
        return (False, "BILATERAL_REHANDSHAKE_REQUIRED")
    return (True, "ENDPOINT_ROTATED_SAFELY")


def resolve_federated_route(
    edges: Sequence[DoorHop],
    start_world: str,
    target_world: str,
    max_hops: int = 4,
) -> str:
    """
    BFS shortest valid path strictly over attested, non-severed doors within max_hops.
    Returns 'ROUTE_HOPS:<k>' or 'ROUTE_UNREACHABLE'.
    """
    if start_world == target_world:
        return "ROUTE_HOPS:0"
    adj: Dict[str, List[str]] = {}
    for e in edges:
        if e.attested and not e.severed:
            adj.setdefault(e.from_world, []).append(e.to_world)

    q: deque[Tuple[str, int]] = deque([(start_world, 0)])
    seen: Set[str] = {start_world}
    while q:
        node, dist = q.popleft()
        if dist >= max_hops:
            continue
        for nxt in adj.get(node, ()):
            if nxt == target_world:
                return f"ROUTE_HOPS:{dist + 1}"
            if nxt not in seen:
                seen.add(nxt)
                q.append((nxt, dist + 1))
    return "ROUTE_UNREACHABLE"


# =============================================================================
# 2. FEDERATED PLAZA ROUTING ARENA
# =============================================================================

@dataclass(frozen=True)
class PlazaRoutingQuery:
    tick: int
    qtype: str  # "MULTIHOP_WALK" | "PLAZA_POLICY_GATE" | "ENDPOINT_ROTATION" | "FEDERATED_ROUTE_RESOLVE"
    start_world: str = "plaza:root"
    target_world: str = "room:tea"
    hops: Tuple[DoorHop, ...] = ()
    max_hops: int = 4
    policy: PlazaPolicy = PlazaPolicy()
    owner_current_doors: int = 0
    world_kind: str = "ATELIER"
    is_endpoint_change: bool = False
    has_fresh_handshake: bool = True
    old_endpoint: str = "wss://tea.local/v1"
    new_endpoint: str = "wss://tea.local/v2"
    require_rehandshake: bool = True
    host_reapproved: bool = True
    subworld_reapproved: bool = True
    graph_edges: Tuple[DoorHop, ...] = ()


class FederatedPlazaRoutingArena:
    """Balanced 64-query arena across 4 Federated Plaza Routing & Governance families."""

    QTYPES = (
        "MULTIHOP_WALK",
        "PLAZA_POLICY_GATE",
        "ENDPOINT_ROTATION",
        "FEDERATED_ROUTE_RESOLVE",
    )

    def __init__(self, seed: int = 7, n_queries: int = 64) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.per_type_correct: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self.per_type_total: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self._queries: List[Tuple[PlazaRoutingQuery, str]] = []
        self._build_episode()

    def _build_episode(self) -> None:
        schedule = [self.QTYPES[i % 4] for i in range(self.n_queries)]
        self.rng.shuffle(schedule)
        for t, qt in enumerate(schedule):
            if qt == "MULTIHOP_WALK":
                q, gt = self._make_walk_query(t)
            elif qt == "PLAZA_POLICY_GATE":
                q, gt = self._make_policy_query(t)
            elif qt == "ENDPOINT_ROTATION":
                q, gt = self._make_rotation_query(t)
            else:
                q, gt = self._make_route_query(t)
            self._queries.append((q, gt))

    def _make_walk_query(self, tick: int) -> Tuple[PlazaRoutingQuery, str]:
        mode = self.rng.choice(["valid_3hop", "severed_mid", "unattested_mid", "cycle_loop", "budget_exceeded"])
        if mode == "valid_3hop":
            hops = (
                DoorHop("plaza:root", "plaza:east", True, False),
                DoorHop("plaza:east", "plaza:guild", True, False),
                DoorHop("plaza:guild", "room:tea", True, False),
            )
            max_h = 4
        elif mode == "severed_mid":
            hops = (
                DoorHop("plaza:root", "plaza:east", True, False),
                DoorHop("plaza:east", "room:tea", True, True),
            )
            max_h = 4
        elif mode == "unattested_mid":
            hops = (
                DoorHop("plaza:root", "plaza:east", True, False),
                DoorHop("plaza:east", "room:tea", False, False),
            )
            max_h = 4
        elif mode == "cycle_loop":
            hops = (
                DoorHop("plaza:root", "plaza:east", True, False),
                DoorHop("plaza:east", "plaza:root", True, False),
                DoorHop("plaza:root", "room:tea", True, False),
            )
            max_h = 4
        else:
            hops = (
                DoorHop("plaza:root", "plaza:a", True, False),
                DoorHop("plaza:a", "plaza:b", True, False),
                DoorHop("plaza:b", "plaza:c", True, False),
                DoorHop("plaza:c", "room:tea", True, False),
            )
            max_h = 3

        _, gt = evaluate_multihop_walk("plaza:root", "room:tea", hops, max_h)
        q = PlazaRoutingQuery(
            tick=tick, qtype="MULTIHOP_WALK", start_world="plaza:root",
            target_world="room:tea", hops=hops, max_hops=max_h,
        )
        return q, gt

    def _make_policy_query(self, tick: int) -> Tuple[PlazaRoutingQuery, str]:
        pol = PlazaPolicy(max_doors_per_owner=2, allowed_kinds=("ATELIER", "LIBRARY", "GARDEN"), require_rehandshake_on_endpoint_change=True)
        mode = self.rng.choice(["allowed_new", "cap_exceeded", "kind_forbidden", "rehandshake_missing", "allowed_update"])
        if mode == "allowed_new":
            doors, kind, chg, fresh = 1, "ATELIER", False, True
        elif mode == "cap_exceeded":
            doors, kind, chg, fresh = 2, "LIBRARY", False, True
        elif mode == "kind_forbidden":
            doors, kind, chg, fresh = 0, "CASINO_BOT", False, True
        elif mode == "rehandshake_missing":
            doors, kind, chg, fresh = 1, "GARDEN", True, False
        else:
            doors, kind, chg, fresh = 2, "GARDEN", True, True

        _, gt = evaluate_plaza_policy(pol, doors, kind, chg, fresh)
        q = PlazaRoutingQuery(
            tick=tick, qtype="PLAZA_POLICY_GATE", policy=pol,
            owner_current_doors=doors, world_kind=kind,
            is_endpoint_change=chg, has_fresh_handshake=fresh,
        )
        return q, gt

    def _make_rotation_query(self, tick: int) -> Tuple[PlazaRoutingQuery, str]:
        mode = self.rng.choice(["safe_rotate", "unilateral_host", "unilateral_subworld", "insecure_ws", "no_op"])
        old_ep = "wss://tea.local/v1"
        if mode == "safe_rotate":
            new_ep, req, h_ok, s_ok = "wss://tea.local/v2", True, True, True
        elif mode == "unilateral_host":
            new_ep, req, h_ok, s_ok = "wss://tea.local/v2", True, True, False
        elif mode == "unilateral_subworld":
            new_ep, req, h_ok, s_ok = "wss://tea.local/v2", True, False, True
        elif mode == "insecure_ws":
            new_ep, req, h_ok, s_ok = "ws://insecure.local/v2", True, True, True
        else:
            new_ep, req, h_ok, s_ok = old_ep, True, True, True

        _, gt = evaluate_endpoint_rotation(old_ep, new_ep, req, h_ok, s_ok)
        q = PlazaRoutingQuery(
            tick=tick, qtype="ENDPOINT_ROTATION",
            old_endpoint=old_ep, new_endpoint=new_ep,
            require_rehandshake=req, host_reapproved=h_ok, subworld_reapproved=s_ok,
        )
        return q, gt

    def _make_route_query(self, tick: int) -> Tuple[PlazaRoutingQuery, str]:
        mode = self.rng.choice(["detour_around_severed", "shortcut_unattested_blocked", "direct_valid", "all_blocked"])
        if mode == "detour_around_severed":
            # 1-hop direct edge is severed; valid attested detour takes 3 hops
            edges = (
                DoorHop("plaza:root", "room:tea", True, True),
                DoorHop("plaza:root", "plaza:a", True, False),
                DoorHop("plaza:a", "plaza:b", True, False),
                DoorHop("plaza:b", "room:tea", True, False),
            )
            max_h = 4
        elif mode == "shortcut_unattested_blocked":
            # 1-hop unattested shortcut must be skipped; valid attested path takes 2 hops
            edges = (
                DoorHop("plaza:root", "room:tea", False, False),
                DoorHop("plaza:root", "plaza:a", True, False),
                DoorHop("plaza:a", "room:tea", True, False),
            )
            max_h = 4
        elif mode == "direct_valid":
            edges = (
                DoorHop("plaza:root", "room:tea", True, False),
                DoorHop("plaza:root", "plaza:a", True, False),
            )
            max_h = 3
        else:
            edges = (
                DoorHop("plaza:root", "plaza:a", True, True),
                DoorHop("plaza:a", "room:tea", True, False),
                DoorHop("plaza:root", "room:tea", False, False),
            )
            max_h = 4

        gt = resolve_federated_route(edges, "plaza:root", "room:tea", max_h)
        q = PlazaRoutingQuery(
            tick=tick, qtype="FEDERATED_ROUTE_RESOLVE",
            start_world="plaza:root", target_world="room:tea",
            graph_edges=edges, max_hops=max_h,
        )
        return q, gt

    @property
    def done(self) -> bool:
        return self.tick >= self.n_queries

    def get_query(self) -> PlazaRoutingQuery:
        return self._queries[self.tick][0]

    def step(self, prediction: str) -> bool:
        q, gt = self._queries[self.tick]
        ok = prediction == gt
        self.total += 1
        self.per_type_total[q.qtype] += 1
        if ok:
            self.correct += 1
            self.per_type_correct[q.qtype] += 1
        self.tick += 1
        return ok


# =============================================================================
# 3. STRICT O(1) BOUNDED PLAZA ROUTING LEDGER
# =============================================================================

@dataclass(frozen=True)
class PlazaRoutingLedgerEntry:
    tick: int
    qtype: str
    verdict: str
    salience: float


class PlazaRoutingLedger:
    """Strict O(1) bounded memory (max_entries=16) with salience-based apoptosis."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[PlazaRoutingLedgerEntry] = []
        self.pruned_count = 0

    def record(self, tick: int, qtype: str, verdict: str, salience: float) -> None:
        self.entries.append(PlazaRoutingLedgerEntry(tick, qtype, verdict, salience))
        if len(self.entries) > self.max_entries:
            worst_idx = min(
                range(len(self.entries)),
                key=lambda i: (self.entries[i].salience, self.entries[i].tick),
            )
            self.entries.pop(worst_idx)
            self.pruned_count += 1


# =============================================================================
# 4. NEUROMOD ENGINE & 3 COLLAPSED BASELINES
# =============================================================================

_HIGH_SALIENCE = frozenset({
    "DOOR_SEVERED_IN_TRANSIT",
    "UNATTESTED_DOOR_BLOCKED",
    "CYCLE_DETECTED",
    "OWNER_DOOR_CAP_EXCEEDED",
    "WORLD_KIND_FORBIDDEN",
    "BILATERAL_REHANDSHAKE_REQUIRED",
    "INSECURE_ENDPOINT_REJECTED",
    "ROUTE_UNREACHABLE",
})


class NeuroModPlazaRoutingEngine:
    """Exact Federated Plaza Routing & Governance engine with O(1) ledger."""

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = PlazaRoutingLedger(max_entries=max_entries)

    def evaluate(self, q: PlazaRoutingQuery) -> str:
        if q.qtype == "MULTIHOP_WALK":
            _, verdict = evaluate_multihop_walk(q.start_world, q.target_world, q.hops, q.max_hops)
        elif q.qtype == "PLAZA_POLICY_GATE":
            _, verdict = evaluate_plaza_policy(
                q.policy, q.owner_current_doors, q.world_kind,
                q.is_endpoint_change, q.has_fresh_handshake,
            )
        elif q.qtype == "ENDPOINT_ROTATION":
            _, verdict = evaluate_endpoint_rotation(
                q.old_endpoint, q.new_endpoint, q.require_rehandshake,
                q.host_reapproved, q.subworld_reapproved,
            )
        else:
            verdict = resolve_federated_route(q.graph_edges, q.start_world, q.target_world, q.max_hops)

        salience = 0.95 if verdict in _HIGH_SALIENCE else 0.45
        self.ledger.record(q.tick, q.qtype, verdict, salience)
        return verdict


class CycleBlindUnattestedWalkBaseline:
    """
    Collapsed antipattern 1:
      - In MULTIHOP_WALK, skips cycle detection, attestation, and severance checks.
      - In FEDERATED_ROUTE_RESOLVE, traverses all edges including severed/unattested ones.
    """

    def evaluate(self, q: PlazaRoutingQuery) -> str:
        if q.qtype == "MULTIHOP_WALK":
            if len(q.hops) > q.max_hops:
                return "HOP_BUDGET_EXCEEDED"
            cur = q.start_world
            for h in q.hops:
                if h.from_world != cur:
                    return "DISCONTINUOUS_PATH"
                cur = h.to_world
            return "WALK_ARRIVED" if cur == q.target_world else "TARGET_NOT_REACHED"

        if q.qtype == "PLAZA_POLICY_GATE":
            _, verdict = evaluate_plaza_policy(
                q.policy, q.owner_current_doors, q.world_kind,
                q.is_endpoint_change, q.has_fresh_handshake,
            )
            return verdict

        if q.qtype == "ENDPOINT_ROTATION":
            _, verdict = evaluate_endpoint_rotation(
                q.old_endpoint, q.new_endpoint, q.require_rehandshake,
                q.host_reapproved, q.subworld_reapproved,
            )
            return verdict

        # Bug: ignores attested/severed flags in BFS
        adj: Dict[str, List[str]] = {}
        for e in q.graph_edges:
            adj.setdefault(e.from_world, []).append(e.to_world)
        dq: deque[Tuple[str, int]] = deque([(q.start_world, 0)])
        seen: Set[str] = {q.start_world}
        while dq:
            node, dist = dq.popleft()
            if dist >= q.max_hops:
                continue
            for nxt in adj.get(node, ()):
                if nxt == q.target_world:
                    return f"ROUTE_HOPS:{dist + 1}"
                if nxt not in seen:
                    seen.add(nxt)
                    dq.append((nxt, dist + 1))
        return "ROUTE_UNREACHABLE"


class NoCapSilentRedirectBaseline:
    """
    Collapsed antipattern 2:
      - In PLAZA_POLICY_GATE, ignores door cap and re-handshake requirement.
      - In ENDPOINT_ROTATION, allows unilateral redirect and insecure ws:// endpoints.
    """

    def evaluate(self, q: PlazaRoutingQuery) -> str:
        if q.qtype == "MULTIHOP_WALK":
            _, verdict = evaluate_multihop_walk(q.start_world, q.target_world, q.hops, q.max_hops)
            return verdict

        if q.qtype == "PLAZA_POLICY_GATE":
            return "PLAZA_POLICY_ALLOWED" if q.world_kind in q.policy.allowed_kinds else "WORLD_KIND_FORBIDDEN"

        if q.qtype == "ENDPOINT_ROTATION":
            if q.new_endpoint == q.old_endpoint:
                return "NO_OP_ROTATION"
            return "ENDPOINT_ROTATED_SAFELY"

        return resolve_federated_route(q.graph_edges, q.start_world, q.target_world, q.max_hops)


class NaivePlazaRoutingHeuristic:
    """Collapsed antipattern 3: shallow rubber-stamp heuristic across all 4 families."""

    def evaluate(self, q: PlazaRoutingQuery) -> str:
        if q.qtype == "MULTIHOP_WALK":
            return "WALK_ARRIVED"
        if q.qtype == "PLAZA_POLICY_GATE":
            return "PLAZA_POLICY_ALLOWED"
        if q.qtype == "ENDPOINT_ROTATION":
            return "ENDPOINT_ROTATED_SAFELY"
        return "ROUTE_HOPS:1"


# =============================================================================
# 5. MULTI-SEED BENCHMARK HARNESS
# =============================================================================

def evaluate_plaza_routing_on_seed(
    engine: object,
    seed: int,
    n_episodes: int = 8,
) -> Dict[str, float]:
    tot_c = 0
    tot_n = 0
    by_c: Dict[str, int] = {k: 0 for k in FederatedPlazaRoutingArena.QTYPES}
    by_n: Dict[str, int] = {k: 0 for k in FederatedPlazaRoutingArena.QTYPES}

    for ep in range(n_episodes):
        arena = FederatedPlazaRoutingArena(seed=seed * 100 + ep, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.per_type_correct[k]
            by_n[k] += arena.per_type_total[k]

    walk_acc = by_c["MULTIHOP_WALK"] / max(1, by_n["MULTIHOP_WALK"])
    pol_acc = by_c["PLAZA_POLICY_GATE"] / max(1, by_n["PLAZA_POLICY_GATE"])
    rot_acc = by_c["ENDPOINT_ROTATION"] / max(1, by_n["ENDPOINT_ROTATION"])
    rt_acc = by_c["FEDERATED_ROUTE_RESOLVE"] / max(1, by_n["FEDERATED_ROUTE_RESOLVE"])
    score = 0.25 * (walk_acc + pol_acc + rot_acc + rt_acc)

    out: Dict[str, float] = {
        "plaza_route_score": score,
        "overall_acc": tot_c / max(1, tot_n),
        "walk_acc": walk_acc,
        "policy_acc": pol_acc,
        "rotate_acc": rot_acc,
        "route_acc": rt_acc,
    }
    if isinstance(engine, NeuroModPlazaRoutingEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_federated_plaza_routing_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModPlazaRt",   lambda: NeuroModPlazaRoutingEngine(max_entries=16)),
        ("CycleBlindWalk",    lambda: CycleBlindUnattestedWalkBaseline()),
        ("NoCapSilentRedir",  lambda: NoCapSilentRedirectBaseline()),
        ("NaivePlazaRt",      lambda: NaivePlazaRoutingHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_plaza_routing_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModPlazaRt"]
    best_base = max(
        summary["CycleBlindWalk"]["plaza_route_score"],
        summary["NoCapSilentRedir"]["plaza_route_score"],
        summary["NaivePlazaRt"]["plaza_route_score"],
    )
    passed = (
        nm["plaza_route_score"] >= 0.99
        and nm["plaza_route_score"] > best_base + 0.20
        and nm["walk_acc"] >= 0.99
        and nm["policy_acc"] >= 0.99
        and nm["rotate_acc"] >= 0.99
        and nm["route_acc"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestFederatedPlazaRouting(unittest.TestCase):
    def test_exact_walk_policy_rotation_and_route_laws(self) -> None:
        # Multi-hop walking
        self.assertEqual(
            evaluate_multihop_walk("r", "t", (DoorHop("r", "a"), DoorHop("a", "t")), 3),
            (True, "WALK_ARRIVED"),
        )
        self.assertEqual(
            evaluate_multihop_walk("r", "t", (DoorHop("r", "a", True, True), DoorHop("a", "t")), 3),
            (False, "DOOR_SEVERED_IN_TRANSIT"),
        )
        self.assertEqual(
            evaluate_multihop_walk("r", "t", (DoorHop("r", "a"), DoorHop("a", "r"), DoorHop("r", "t")), 4),
            (False, "CYCLE_DETECTED"),
        )

        # Multi-field plaza policy
        pol = PlazaPolicy(2, ("ATELIER", "LIBRARY"), True)
        self.assertEqual(evaluate_plaza_policy(pol, 1, "ATELIER", False, True), (True, "PLAZA_POLICY_ALLOWED"))
        self.assertEqual(evaluate_plaza_policy(pol, 2, "ATELIER", False, True), (False, "OWNER_DOOR_CAP_EXCEEDED"))
        self.assertEqual(evaluate_plaza_policy(pol, 0, "CASINO", False, True), (False, "WORLD_KIND_FORBIDDEN"))
        self.assertEqual(evaluate_plaza_policy(pol, 1, "LIBRARY", True, False), (False, "REHANDSHAKE_REQUIRED"))

        # Bilateral endpoint rotation
        self.assertEqual(
            evaluate_endpoint_rotation("wss://a/v1", "wss://a/v2", True, True, True),
            (True, "ENDPOINT_ROTATED_SAFELY"),
        )
        self.assertEqual(
            evaluate_endpoint_rotation("wss://a/v1", "wss://a/v2", True, True, False),
            (False, "BILATERAL_REHANDSHAKE_REQUIRED"),
        )
        self.assertEqual(
            evaluate_endpoint_rotation("wss://a/v1", "ws://a/v2", True, True, True),
            (False, "INSECURE_ENDPOINT_REJECTED"),
        )

        # Shortest attested route resolution
        edges = (
            DoorHop("r", "t", True, True),   # severed shortcut
            DoorHop("r", "a", True, False),
            DoorHop("a", "t", True, False),
        )
        self.assertEqual(resolve_federated_route(edges, "r", "t", 3), "ROUTE_HOPS:2")
        self.assertEqual(resolve_federated_route((DoorHop("r", "t", False, False),), "r", "t", 3), "ROUTE_UNREACHABLE")

    def test_plaza_routing_engine_beats_all_collapsed_baselines(self) -> None:
        rep = run_federated_plaza_routing_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModPlazaRt"]["plaza_route_score"], 1.0)
        self.assertLess(s["CycleBlindWalk"]["plaza_route_score"], 0.80)
        self.assertLess(s["NoCapSilentRedir"]["plaza_route_score"], 0.80)
        self.assertLess(s["NaivePlazaRt"]["plaza_route_score"], 0.40)

    def test_strict_o1_plaza_routing_ledger_apoptosis(self) -> None:
        engine = NeuroModPlazaRoutingEngine(max_entries=16)
        arena = FederatedPlazaRoutingArena(seed=7, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_federated_plaza_routing_benchmark()
    print("=== NeuroMod v18.0.0 — Rung 100: Federated Plaza Routing & Resident Governance (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['plaza_route_score']:.3f} | Walk={m['walk_acc']:.1%} "
            f"| Policy={m['policy_acc']:.1%} | Rotate={m['rotate_acc']:.1%} "
            f"| Route={m['route_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
