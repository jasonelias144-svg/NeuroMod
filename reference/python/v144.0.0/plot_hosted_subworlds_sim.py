"""
NeuroMod v18.0.0 — Rung 98: Plot-Hosted Sub-Worlds, Commons Protection,
No-Strand Retirement, Edge-Contiguous Door Discovery & Per-Plot Hash Chains
================================================================================

Zero-dependency Python 3 simulation and benchmark bringing the Plot-Hosted
Sub-Worlds architecture (C84) cleanly into the NeuroMod standard:

  - Plot-Hosted Door Lifecycle (`DOOR_LIFECYCLE`):
      * Enforces `plot.mount`, `plot.update`, `plot.unmount` with owner-only
        control, `plot:seed` / `COMMONS` protection, single-door-per-plot,
        and global `room_id` uniqueness across the canvas.
  - No-Strand Plot Retirement (`PLOT_RETIRE`):
      * Refuses `canvas.retire` while a sub-world door is still mounted
        (`RETIRE_REFUSED_DOOR_MOUNTED`), preventing silent route stranding,
        while preserving `COMMONS` protection and owner-only retirement.
  - Spatial Neighbor Door Discovery (`NEIGHBOR_DISCOVERY`):
      * Discovers `neighbors_with_doors` strictly across positive-length shared
        edges (rejecting corner-only adjacency, self-matches, and unmounted
        plots).
  - Per-Plot Hash-Chained Hosting Log Verification (`HOSTING_LOG_VERIFY`):
      * Pure-stdlib SHA-256 verifier checking `"GENESIS"` anchor, contiguous
        `prior_event_hash` links, single-plot isolation, recomputed event
        hashes, and mount/update/unmount state-machine legality.
  - Strict O(1) Bounded Memory (`SubworldHostingLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import hashlib
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. EXACT PLOT-HOSTED SUB-WORLD PRIMITIVES
# =============================================================================

@dataclass(frozen=True)
class HostedPlot:
    plot_id: str
    owner: str
    x: int
    y: int
    w: int
    h: int
    mounted_room_id: str = ""
    endpoint: str = ""


@dataclass(frozen=True)
class HostingEvent:
    plot_id: str
    seq: int
    action: str  # "MOUNT" | "UPDATE" | "UNMOUNT"
    actor: str
    room_id: str
    endpoint: str
    prior_event_hash: str
    event_hash: str


def compute_hosting_event_hash(
    plot_id: str,
    seq: int,
    action: str,
    actor: str,
    room_id: str,
    endpoint: str,
    prior_event_hash: str,
) -> str:
    payload = (
        f"{plot_id}|{seq}|{action}|{actor}|{room_id}|{endpoint}|{prior_event_hash}"
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def plots_share_edge(a: HostedPlot, b: HostedPlot) -> bool:
    """True iff two distinct plots share a positive-length edge (not corner-only)."""
    if a.plot_id == b.plot_id:
        return False
    horiz_touch = (a.x + a.w == b.x or b.x + b.w == a.x) and (
        min(a.y + a.h, b.y + b.h) > max(a.y, b.y)
    )
    vert_touch = (a.y + a.h == b.y or b.y + b.h == a.y) and (
        min(a.x + a.w, b.x + b.w) > max(a.x, b.x)
    )
    return horiz_touch or vert_touch


def evaluate_door_lifecycle(
    plot: HostedPlot,
    actor: str,
    action: str,
    room_id: str,
    active_room_ids: Sequence[str],
) -> Tuple[bool, str]:
    """
    Validates plot.mount / plot.update / plot.unmount:
      - `plot:seed` or owner == COMMONS is protected.
      - Only plot.owner may mutate its door.
      - MOUNT requires unmounted plot and globally unique room_id.
      - UPDATE requires mounted plot and matching room_id.
      - UNMOUNT requires mounted plot.
    """
    if plot.plot_id == "plot:seed" or plot.owner.upper() == "COMMONS":
        return (False, "COMMONS_PROTECTED")
    if actor != plot.owner:
        return (False, "NOT_PLOT_OWNER")

    if action == "MOUNT":
        if plot.mounted_room_id:
            return (False, "PLOT_ALREADY_MOUNTED")
        if room_id in active_room_ids:
            return (False, "DUPLICATE_ROOM_ID")
        return (True, "DOOR_MOUNTED")

    if action == "UPDATE":
        if not plot.mounted_room_id:
            return (False, "NO_DOOR_MOUNTED")
        if room_id != plot.mounted_room_id:
            return (False, "ROOM_ID_MISMATCH")
        return (True, "DOOR_UPDATED")

    if action == "UNMOUNT":
        if not plot.mounted_room_id:
            return (False, "NO_DOOR_MOUNTED")
        return (True, "DOOR_UNMOUNTED")

    return (False, "UNKNOWN_ACTION")


def evaluate_plot_retire(plot: HostedPlot, actor: str) -> Tuple[bool, str]:
    """
    Validates canvas.retire:
      - Protects plot:seed / COMMONS.
      - Enforces owner-only retirement.
      - Refuses retirement while a sub-world door is mounted (no silent route stranding).
    """
    if plot.plot_id == "plot:seed" or plot.owner.upper() == "COMMONS":
        return (False, "COMMONS_PROTECTED")
    if actor != plot.owner:
        return (False, "NOT_PLOT_OWNER")
    if plot.mounted_room_id:
        return (False, "RETIRE_REFUSED_DOOR_MOUNTED")
    return (True, "PLOT_RETIRED")


def discover_neighbors_with_doors(
    target: HostedPlot,
    all_plots: Sequence[HostedPlot],
) -> str:
    """
    Returns canonical sorted door list hosted on positive-length edge neighbors of target.
    """
    doors = sorted(
        p.mounted_room_id
        for p in all_plots
        if p.mounted_room_id and plots_share_edge(target, p)
    )
    if not doors:
        return "NO_NEIGHBOR_DOORS"
    return "DOORS:" + ",".join(doors)


def verify_hosting_log(
    expected_plot_id: str,
    events: Sequence[HostingEvent],
) -> Tuple[bool, str]:
    """
    Verifies a per-plot hash-chained hosting log starting from "GENESIS". Never raises.
    Checks:
      1. Single-plot isolation (all events match expected_plot_id).
      2. Contiguous prior_event_hash chain starting at "GENESIS".
      3. Recomputed SHA-256 event_hash match.
      4. State-machine transition legality (MOUNT -> UPDATE* -> UNMOUNT).
    """
    if not events:
        return (False, "EMPTY_LOG")

    expected_prior = "GENESIS"
    mounted_room = ""
    for ev in events:
        if ev.plot_id != expected_plot_id:
            return (False, "CROSS_PLOT_MIXUP")
        if ev.prior_event_hash != expected_prior:
            return (False, "BROKEN_PRIOR_LINK")
        expected_hash = compute_hosting_event_hash(
            ev.plot_id, ev.seq, ev.action, ev.actor, ev.room_id, ev.endpoint, ev.prior_event_hash
        )
        if ev.event_hash != expected_hash:
            return (False, "TAMPERED_EVENT_HASH")

        if ev.action == "MOUNT":
            if mounted_room:
                return (False, "ILLEGAL_LOG_TRANSITION")
            mounted_room = ev.room_id
        elif ev.action == "UPDATE":
            if not mounted_room or ev.room_id != mounted_room:
                return (False, "ILLEGAL_LOG_TRANSITION")
        elif ev.action == "UNMOUNT":
            if not mounted_room:
                return (False, "ILLEGAL_LOG_TRANSITION")
            mounted_room = ""
        else:
            return (False, "ILLEGAL_LOG_TRANSITION")

        expected_prior = ev.event_hash

    return (True, "HOSTING_LOG_VERIFIED")


# =============================================================================
# 2. PLOT-HOSTED SUB-WORLDS ARENA
# =============================================================================

@dataclass(frozen=True)
class SubworldHostingQuery:
    tick: int
    qtype: str  # "DOOR_LIFECYCLE" | "PLOT_RETIRE" | "NEIGHBOR_DISCOVERY" | "HOSTING_LOG_VERIFY"
    plot: HostedPlot = HostedPlot("plot:a", "alice", 4, 0, 4, 4)
    actor: str = "alice"
    action: str = "MOUNT"
    room_id: str = "room:atelier"
    active_room_ids: Tuple[str, ...] = ()
    all_plots: Tuple[HostedPlot, ...] = ()
    log_events: Tuple[HostingEvent, ...] = ()


class PlotHostedSubworldsArena:
    """Balanced 64-query arena across 4 Plot-Hosted Sub-World families."""

    QTYPES = (
        "DOOR_LIFECYCLE",
        "PLOT_RETIRE",
        "NEIGHBOR_DISCOVERY",
        "HOSTING_LOG_VERIFY",
    )

    def __init__(self, seed: int = 7, n_queries: int = 64) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.per_type_correct: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self.per_type_total: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self._queries: List[Tuple[SubworldHostingQuery, str]] = []
        self._build_episode()

    def _build_episode(self) -> None:
        schedule = [self.QTYPES[i % 4] for i in range(self.n_queries)]
        self.rng.shuffle(schedule)
        for t, qt in enumerate(schedule):
            if qt == "DOOR_LIFECYCLE":
                q, gt = self._make_lifecycle_query(t)
            elif qt == "PLOT_RETIRE":
                q, gt = self._make_retire_query(t)
            elif qt == "NEIGHBOR_DISCOVERY":
                q, gt = self._make_neighbor_query(t)
            else:
                q, gt = self._make_log_query(t)
            self._queries.append((q, gt))

    def _make_lifecycle_query(self, tick: int) -> Tuple[SubworldHostingQuery, str]:
        mode = self.rng.choice([
            "mount_ok", "commons_blocked", "not_owner",
            "dup_room", "already_mounted", "update_mismatch", "unmount_ok",
        ])
        active = ("room:library", "room:garden")
        if mode == "mount_ok":
            plot = HostedPlot("plot:a", "alice", 4, 0, 4, 4, "")
            actor, action, room = "alice", "MOUNT", f"room:studio_{tick}"
        elif mode == "commons_blocked":
            plot = HostedPlot("plot:seed", "COMMONS", 0, 0, 4, 4, "")
            actor, action, room = "COMMONS", "MOUNT", "room:hijack"
        elif mode == "not_owner":
            plot = HostedPlot("plot:a", "alice", 4, 0, 4, 4, "")
            actor, action, room = "mallory", "MOUNT", "room:intruder"
        elif mode == "dup_room":
            plot = HostedPlot("plot:a", "alice", 4, 0, 4, 4, "")
            actor, action, room = "alice", "MOUNT", "room:library"
        elif mode == "already_mounted":
            plot = HostedPlot("plot:a", "alice", 4, 0, 4, 4, "room:library")
            actor, action, room = "alice", "MOUNT", "room:new"
        elif mode == "update_mismatch":
            plot = HostedPlot("plot:a", "alice", 4, 0, 4, 4, "room:library")
            actor, action, room = "alice", "UPDATE", "room:garden"
        else:
            plot = HostedPlot("plot:a", "alice", 4, 0, 4, 4, "room:library")
            actor, action, room = "alice", "UNMOUNT", "room:library"

        _, gt = evaluate_door_lifecycle(plot, actor, action, room, active)
        q = SubworldHostingQuery(
            tick=tick,
            qtype="DOOR_LIFECYCLE",
            plot=plot,
            actor=actor,
            action=action,
            room_id=room,
            active_room_ids=active,
        )
        return q, gt

    def _make_retire_query(self, tick: int) -> Tuple[SubworldHostingQuery, str]:
        mode = self.rng.choice(["retire_ok", "refuse_mounted", "refuse_commons", "refuse_non_owner"])
        if mode == "retire_ok":
            plot = HostedPlot("plot:b", "bob", 8, 0, 4, 4, "")
            actor = "bob"
        elif mode == "refuse_mounted":
            plot = HostedPlot("plot:b", "bob", 8, 0, 4, 4, "room:forge")
            actor = "bob"
        elif mode == "refuse_commons":
            plot = HostedPlot("plot:seed", "COMMONS", 0, 0, 4, 4, "")
            actor = "COMMONS"
        else:
            plot = HostedPlot("plot:b", "bob", 8, 0, 4, 4, "")
            actor = "alice"

        _, gt = evaluate_plot_retire(plot, actor)
        q = SubworldHostingQuery(
            tick=tick,
            qtype="PLOT_RETIRE",
            plot=plot,
            actor=actor,
        )
        return q, gt

    def _make_neighbor_query(self, tick: int) -> Tuple[SubworldHostingQuery, str]:
        target = HostedPlot("plot:center", "alice", 4, 4, 4, 4, "room:self_door")
        mode = self.rng.choice(["edge_plus_corner", "corner_only_none", "two_edges_and_empty", "distant_only"])
        if mode == "edge_plus_corner":
            plots = (
                target,
                HostedPlot("plot:east", "bob", 8, 4, 4, 4, "room:tea_house"),
                HostedPlot("plot:corner_ne", "carol", 8, 8, 4, 4, "room:corner_trap"),
                HostedPlot("plot:south", "dave", 4, 0, 4, 4, ""),
            )
        elif mode == "corner_only_none":
            plots = (
                target,
                HostedPlot("plot:corner_ne", "carol", 8, 8, 4, 4, "room:corner_a"),
                HostedPlot("plot:corner_sw", "dave", 0, 0, 4, 4, "room:corner_b"),
            )
        elif mode == "two_edges_and_empty":
            plots = (
                target,
                HostedPlot("plot:west", "bob", 0, 4, 4, 4, "room:atelier"),
                HostedPlot("plot:north", "carol", 4, 8, 4, 4, "room:observatory"),
                HostedPlot("plot:east", "dave", 8, 4, 4, 4, ""),
            )
        else:
            plots = (
                target,
                HostedPlot("plot:far", "eve", 20, 20, 4, 4, "room:island"),
            )

        gt = discover_neighbors_with_doors(target, plots)
        q = SubworldHostingQuery(
            tick=tick,
            qtype="NEIGHBOR_DISCOVERY",
            plot=target,
            all_plots=plots,
        )
        return q, gt

    def _build_chain(
        self,
        plot_id: str,
        steps: Sequence[Tuple[str, str, str, str]],
    ) -> List[HostingEvent]:
        out: List[HostingEvent] = []
        prior = "GENESIS"
        for seq, (action, actor, room, ep) in enumerate(steps, start=1):
            h = compute_hosting_event_hash(plot_id, seq, action, actor, room, ep, prior)
            out.append(HostingEvent(plot_id, seq, action, actor, room, ep, prior, h))
            prior = h
        return out

    def _make_log_query(self, tick: int) -> Tuple[SubworldHostingQuery, str]:
        pid = f"plot:{tick}"
        mode = self.rng.choice(["valid_chain", "broken_prior", "tampered_hash", "illegal_transition", "cross_plot"])
        if mode == "valid_chain":
            evs = self._build_chain(pid, [
                ("MOUNT", "alice", "room:tea", "wss://tea.local/v1"),
                ("UPDATE", "alice", "room:tea", "wss://tea.local/v2"),
                ("UNMOUNT", "alice", "room:tea", ""),
            ])
        elif mode == "broken_prior":
            evs = self._build_chain(pid, [
                ("MOUNT", "alice", "room:tea", "wss://tea.local/v1"),
                ("UPDATE", "alice", "room:tea", "wss://tea.local/v2"),
            ])
            e1 = evs[1]
            bad_h = compute_hosting_event_hash(
                e1.plot_id, e1.seq, e1.action, e1.actor, e1.room_id, e1.endpoint, "WRONG_PRIOR"
            )
            evs[1] = HostingEvent(e1.plot_id, e1.seq, e1.action, e1.actor, e1.room_id, e1.endpoint, "WRONG_PRIOR", bad_h)
        elif mode == "tampered_hash":
            evs = self._build_chain(pid, [
                ("MOUNT", "alice", "room:tea", "wss://tea.local/v1"),
                ("UNMOUNT", "alice", "room:tea", ""),
            ])
            e1 = evs[1]
            evs[1] = HostingEvent(e1.plot_id, e1.seq, e1.action, e1.actor, e1.room_id, e1.endpoint, e1.prior_event_hash, "0000deadbeef0000")
        elif mode == "illegal_transition":
            # Two consecutive MOUNTs without UNMOUNT, even though hashes are valid
            evs = self._build_chain(pid, [
                ("MOUNT", "alice", "room:tea", "wss://tea.local/v1"),
                ("MOUNT", "alice", "room:forge", "wss://forge.local/v1"),
            ])
        else:
            evs = self._build_chain(pid, [
                ("MOUNT", "alice", "room:tea", "wss://tea.local/v1"),
            ])
            # Second event from a different plot spliced in
            e0 = evs[0]
            h2 = compute_hosting_event_hash("plot:other", 2, "UNMOUNT", "alice", "room:tea", "", e0.event_hash)
            evs.append(HostingEvent("plot:other", 2, "UNMOUNT", "alice", "room:tea", "", e0.event_hash, h2))

        _, gt = verify_hosting_log(pid, evs)
        q = SubworldHostingQuery(
            tick=tick,
            qtype="HOSTING_LOG_VERIFY",
            plot=HostedPlot(pid, "alice", 4, 0, 4, 4),
            log_events=tuple(evs),
        )
        return q, gt

    @property
    def done(self) -> bool:
        return self.tick >= self.n_queries

    def get_query(self) -> SubworldHostingQuery:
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
# 3. STRICT O(1) BOUNDED SUB-WORLD HOSTING LEDGER
# =============================================================================

@dataclass(frozen=True)
class SubworldLedgerEntry:
    tick: int
    qtype: str
    verdict: str
    salience: float


class SubworldHostingLedger:
    """Strict O(1) bounded memory (max_entries=16) with salience-based apoptosis."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[SubworldLedgerEntry] = []
        self.pruned_count = 0

    def record(self, tick: int, qtype: str, verdict: str, salience: float) -> None:
        self.entries.append(SubworldLedgerEntry(tick, qtype, verdict, salience))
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
    "COMMONS_PROTECTED",
    "RETIRE_REFUSED_DOOR_MOUNTED",
    "DUPLICATE_ROOM_ID",
    "BROKEN_PRIOR_LINK",
    "TAMPERED_EVENT_HASH",
    "ILLEGAL_LOG_TRANSITION",
    "CROSS_PLOT_MIXUP",
})


class NeuroModSubworldHostingEngine:
    """Exact Plot-Hosted Sub-World engine with strict O(1) apoptosis ledger."""

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = SubworldHostingLedger(max_entries=max_entries)

    def evaluate(self, q: SubworldHostingQuery) -> str:
        if q.qtype == "DOOR_LIFECYCLE":
            _, verdict = evaluate_door_lifecycle(
                q.plot, q.actor, q.action, q.room_id, q.active_room_ids
            )
        elif q.qtype == "PLOT_RETIRE":
            _, verdict = evaluate_plot_retire(q.plot, q.actor)
        elif q.qtype == "NEIGHBOR_DISCOVERY":
            verdict = discover_neighbors_with_doors(q.plot, q.all_plots)
        else:
            _, verdict = verify_hosting_log(q.plot.plot_id, q.log_events)

        salience = 0.95 if verdict in _HIGH_SALIENCE else 0.45
        self.ledger.record(q.tick, q.qtype, verdict, salience)
        return verdict


class StrandRetireNoCommonsBaseline:
    """
    Collapsed antipattern 1 (Silent Stranding & Unprotected Commons):
      - Fails to protect plot:seed / COMMONS and skips global room_id uniqueness.
      - Overwrites an already-mounted door on MOUNT (silently stranding old door)
        and skips room_id match on UPDATE.
      - Allows retiring plots while a sub-world door is still mounted.
    """

    def evaluate(self, q: SubworldHostingQuery) -> str:
        if q.qtype == "DOOR_LIFECYCLE":
            if q.actor != q.plot.owner:
                return "NOT_PLOT_OWNER"
            if q.action == "MOUNT":
                return "DOOR_MOUNTED"
            if q.action == "UPDATE":
                return "DOOR_UPDATED" if q.plot.mounted_room_id else "NO_DOOR_MOUNTED"
            return "DOOR_UNMOUNTED" if q.plot.mounted_room_id else "NO_DOOR_MOUNTED"

        if q.qtype == "PLOT_RETIRE":
            return "PLOT_RETIRED" if q.actor == q.plot.owner else "NOT_PLOT_OWNER"

        if q.qtype == "NEIGHBOR_DISCOVERY":
            return discover_neighbors_with_doors(q.plot, q.all_plots)

        _, verdict = verify_hosting_log(q.plot.plot_id, q.log_events)
        return verdict


class CornerNeighborTrustLogBaseline:
    """
    Collapsed antipattern 2:
      - Treats corner-touching plots as neighbors (pollutes spatial discovery).
      - Trusts hosting logs as long as events are non-empty and have non-empty hashes.
    """

    def evaluate(self, q: SubworldHostingQuery) -> str:
        if q.qtype == "DOOR_LIFECYCLE":
            _, verdict = evaluate_door_lifecycle(
                q.plot, q.actor, q.action, q.room_id, q.active_room_ids
            )
            return verdict

        if q.qtype == "PLOT_RETIRE":
            _, verdict = evaluate_plot_retire(q.plot, q.actor)
            return verdict

        if q.qtype == "NEIGHBOR_DISCOVERY":
            t = q.plot
            doors = []
            for p in q.all_plots:
                if p.plot_id == t.plot_id or not p.mounted_room_id:
                    continue
                # Bug: >= includes corner-only contacts
                h_touch = (t.x + t.w == p.x or p.x + p.w == t.x) and (
                    min(t.y + t.h, p.y + p.h) >= max(t.y, p.y)
                )
                v_touch = (t.y + t.h == p.y or p.y + p.h == t.y) and (
                    min(t.x + t.w, p.x + p.w) >= max(t.x, p.x)
                )
                if h_touch or v_touch:
                    doors.append(p.mounted_room_id)
            doors.sort()
            return ("DOORS:" + ",".join(doors)) if doors else "NO_NEIGHBOR_DOORS"

        # Bug: shallow non-empty check only
        return "HOSTING_LOG_VERIFIED" if (q.log_events and all(e.event_hash for e in q.log_events)) else "EMPTY_LOG"


class NaiveSubworldHeuristic:
    """Collapsed antipattern 3: shallow rubber-stamp heuristic across all 4 families."""

    def evaluate(self, q: SubworldHostingQuery) -> str:
        if q.qtype == "DOOR_LIFECYCLE":
            return {"MOUNT": "DOOR_MOUNTED", "UPDATE": "DOOR_UPDATED", "UNMOUNT": "DOOR_UNMOUNTED"}.get(q.action, "DOOR_MOUNTED")
        if q.qtype == "PLOT_RETIRE":
            return "PLOT_RETIRED"
        if q.qtype == "NEIGHBOR_DISCOVERY":
            return "NO_NEIGHBOR_DOORS"
        return "HOSTING_LOG_VERIFIED"


# =============================================================================
# 5. MULTI-SEED BENCHMARK HARNESS
# =============================================================================

def evaluate_subworld_hosting_on_seed(
    engine: object,
    seed: int,
    n_episodes: int = 8,
) -> Dict[str, float]:
    tot_c = 0
    tot_n = 0
    by_c: Dict[str, int] = {k: 0 for k in PlotHostedSubworldsArena.QTYPES}
    by_n: Dict[str, int] = {k: 0 for k in PlotHostedSubworldsArena.QTYPES}

    for ep in range(n_episodes):
        arena = PlotHostedSubworldsArena(seed=seed * 100 + ep, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.per_type_correct[k]
            by_n[k] += arena.per_type_total[k]

    life_acc = by_c["DOOR_LIFECYCLE"] / max(1, by_n["DOOR_LIFECYCLE"])
    ret_acc = by_c["PLOT_RETIRE"] / max(1, by_n["PLOT_RETIRE"])
    nbr_acc = by_c["NEIGHBOR_DISCOVERY"] / max(1, by_n["NEIGHBOR_DISCOVERY"])
    log_acc = by_c["HOSTING_LOG_VERIFY"] / max(1, by_n["HOSTING_LOG_VERIFY"])
    score = 0.25 * (life_acc + ret_acc + nbr_acc + log_acc)

    out: Dict[str, float] = {
        "subworld_score": score,
        "overall_acc": tot_c / max(1, tot_n),
        "life_acc": life_acc,
        "retire_acc": ret_acc,
        "neighbor_acc": nbr_acc,
        "log_acc": log_acc,
    }
    if isinstance(engine, NeuroModSubworldHostingEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_plot_hosted_subworlds_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModSubworld",  lambda: NeuroModSubworldHostingEngine(max_entries=16)),
        ("StrandNoCommons",   lambda: StrandRetireNoCommonsBaseline()),
        ("CornerTrustLog",    lambda: CornerNeighborTrustLogBaseline()),
        ("NaiveSubworld",     lambda: NaiveSubworldHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_subworld_hosting_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModSubworld"]
    best_base = max(
        summary["StrandNoCommons"]["subworld_score"],
        summary["CornerTrustLog"]["subworld_score"],
        summary["NaiveSubworld"]["subworld_score"],
    )
    passed = (
        nm["subworld_score"] >= 0.99
        and nm["subworld_score"] > best_base + 0.20
        and nm["life_acc"] >= 0.99
        and nm["retire_acc"] >= 0.99
        and nm["neighbor_acc"] >= 0.99
        and nm["log_acc"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestPlotHostedSubworlds(unittest.TestCase):
    def test_exact_subworld_lifecycle_retire_neighbor_and_log_laws(self) -> None:
        seed = HostedPlot("plot:seed", "COMMONS", 0, 0, 4, 4, "")
        p_a = HostedPlot("plot:a", "alice", 4, 0, 4, 4, "")
        p_m = HostedPlot("plot:b", "bob", 8, 0, 4, 4, "room:forge")

        # Lifecycle
        self.assertEqual(evaluate_door_lifecycle(seed, "COMMONS", "MOUNT", "room:x", ()), (False, "COMMONS_PROTECTED"))
        self.assertEqual(evaluate_door_lifecycle(p_a, "bob", "MOUNT", "room:x", ()), (False, "NOT_PLOT_OWNER"))
        self.assertEqual(evaluate_door_lifecycle(p_a, "alice", "MOUNT", "room:forge", ("room:forge",)), (False, "DUPLICATE_ROOM_ID"))
        self.assertEqual(evaluate_door_lifecycle(p_a, "alice", "MOUNT", "room:tea", ("room:forge",)), (True, "DOOR_MOUNTED"))
        self.assertEqual(evaluate_door_lifecycle(p_m, "bob", "UPDATE", "room:forge", ("room:forge",)), (True, "DOOR_UPDATED"))
        self.assertEqual(evaluate_door_lifecycle(p_m, "bob", "UNMOUNT", "room:forge", ("room:forge",)), (True, "DOOR_UNMOUNTED"))

        # Retirement (no silent route stranding)
        self.assertEqual(evaluate_plot_retire(seed, "COMMONS"), (False, "COMMONS_PROTECTED"))
        self.assertEqual(evaluate_plot_retire(p_m, "bob"), (False, "RETIRE_REFUSED_DOOR_MOUNTED"))
        self.assertEqual(evaluate_plot_retire(p_a, "alice"), (True, "PLOT_RETIRED"))

        # Edge-only neighbor discovery
        center = HostedPlot("plot:c", "alice", 4, 4, 4, 4, "room:self")
        east = HostedPlot("plot:e", "bob", 8, 4, 4, 4, "room:tea")
        corner = HostedPlot("plot:ne", "carol", 8, 8, 4, 4, "room:trap")
        self.assertEqual(discover_neighbors_with_doors(center, (center, east, corner)), "DOORS:room:tea")
        self.assertEqual(discover_neighbors_with_doors(center, (center, corner)), "NO_NEIGHBOR_DOORS")

        # Per-plot hash-chained log verification
        h1 = compute_hosting_event_hash("plot:a", 1, "MOUNT", "alice", "room:tea", "wss://a", "GENESIS")
        h2 = compute_hosting_event_hash("plot:a", 2, "UNMOUNT", "alice", "room:tea", "", h1)
        e1 = HostingEvent("plot:a", 1, "MOUNT", "alice", "room:tea", "wss://a", "GENESIS", h1)
        e2 = HostingEvent("plot:a", 2, "UNMOUNT", "alice", "room:tea", "", h1, h2)
        self.assertEqual(verify_hosting_log("plot:a", (e1, e2)), (True, "HOSTING_LOG_VERIFIED"))
        self.assertEqual(
            verify_hosting_log("plot:a", (e1, HostingEvent("plot:a", 2, "UNMOUNT", "alice", "room:tea", "", "BAD", h2))),
            (False, "BROKEN_PRIOR_LINK"),
        )
        self.assertEqual(
            verify_hosting_log("plot:a", (e1, HostingEvent("plot:a", 2, "UNMOUNT", "alice", "room:tea", "", h1, "0000"))),
            (False, "TAMPERED_EVENT_HASH"),
        )

    def test_subworld_engine_beats_all_collapsed_baselines(self) -> None:
        rep = run_plot_hosted_subworlds_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModSubworld"]["subworld_score"], 1.0)
        self.assertLess(s["StrandNoCommons"]["subworld_score"], 0.80)
        self.assertLess(s["CornerTrustLog"]["subworld_score"], 0.80)
        self.assertLess(s["NaiveSubworld"]["subworld_score"], 0.40)

    def test_strict_o1_subworld_ledger_apoptosis(self) -> None:
        engine = NeuroModSubworldHostingEngine(max_entries=16)
        arena = PlotHostedSubworldsArena(seed=7, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_plot_hosted_subworlds_benchmark()
    print("=== NeuroMod v18.0.0 — Rung 98: Plot-Hosted Sub-Worlds & Per-Plot Hash Chains (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['subworld_score']:.3f} | Life={m['life_acc']:.1%} "
            f"| Retire={m['retire_acc']:.1%} | Neighbor={m['neighbor_acc']:.1%} "
            f"| Log={m['log_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
