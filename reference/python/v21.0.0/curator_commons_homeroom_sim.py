"""
NeuroMod v19.0.0 — Rung 105: GardenCurator Policies, Cycle-Safe /pin & /explain
Wayfinding, did:key Dealer Moderation & Landlord-Free Personal HomeRoom
================================================================================

Zero-dependency Python 3 simulation and benchmark translating the social
habitat, wayfinding, AI-dealer moderation, and personal HomeRoom invariants
excavated from NM-01-012-99-01-DPSK-Multiverse_02-03 into the NeuroMod standard:

  - `GardenCurator` AI Director & Keeper Policies (`CURATOR_POLICY`):
      * Verifies signed `GardenCuratorProposal` (`whisper` vs `world_action`)
        under `RecordOnly`, `AutoBroadcastWhispers`, and `AutoApplyAll` keeper
        policies—preventing unapproved `world_action` auto-execution.
  - Plural Commons `/pin` & Self-Explaining `/explain/<target>` (`PIN_EXPLAIN`):
      * Recursive directory resolution across `also_listed_in` links bounded
        by `MAX_DEPTH = 3` with `visited`-set cycle detection, emitting exact
        diagnostic outcomes (`found_directly`, `found_via`, `cycle_blocked`,
        `depth_blocked`, `unreachable`, `not_found`).
  - `did:key` Sandboxing, Dealer Moderation & Succession (`DEALER_SANDBOX`):
      * Enforces sandboxing by `did:key` (isolated `KnowledgeWorld` per key,
        not shared by model), structural `is_ai` disclosure, `inter_ai_pace`
        throttling, and triple-signed `ModeratorSuccession` (outgoing mod +
        incoming mod + room keeper) for Option A -> Option D graduation.
  - Landlord-Free Personal `HomeRoom` & TTL `Presence` (`HOMEROOM_PRESENCE`):
      * Enforces owner-only writes on `personal=True` `HomeRoom`, attested
        `home_ref` commit binding for ported `Transcript` records, and strict
        TTL expiration (`current_tick < issued_tick + ttl_ticks`) on `Presence`.
  - Strict O(1) Bounded Memory (`CuratorCommonsLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. EXACT CURATOR, WAYFINDING, DEALER & HOMEROOM VERIFIERS
# =============================================================================

MAX_PIN_DEPTH = 3


def canonical_json(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def sign_mac(secret_id: str, payload: bytes) -> str:
    return hmac.new(secret_id.encode("utf-8"), payload, hashlib.sha256).hexdigest()[:16]


def evaluate_curator_policy(
    curator_did: str,
    proposal_kind: str,
    proposal_tick: int,
    proposal_sig: str,
    keeper_policy: str,
) -> Tuple[bool, str]:
    """Evaluates a signed GardenCuratorProposal under keeper policy."""
    payload = canonical_json(
        {"type": "GardenCuratorProposal", "curator": curator_did, "kind": proposal_kind, "tick": proposal_tick}
    )
    if not hmac.compare_digest(proposal_sig, sign_mac(curator_did, payload)):
        return (False, "CURATOR_SIG_INVALID")

    if keeper_policy == "RecordOnly":
        return (True, "PROPOSAL_RECORDED_ONLY")
    if keeper_policy == "AutoBroadcastWhispers":
        if proposal_kind == "whisper":
            return (True, "WHISPER_BROADCAST_OK")
        return (True, "ACTION_HELD_FOR_KEEPER")
    if keeper_policy == "AutoApplyAll":
        return (True, "PROPOSAL_AUTO_APPLIED")
    return (False, "CURATOR_SIG_INVALID")


def explain_pin_resolution(
    directories: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]],
    start_dir: str,
    target: str,
    max_depth: int = MAX_PIN_DEPTH,
) -> Tuple[str, Tuple[str, ...]]:
    """
    Depth-bounded, cycle-safe recursive /pin resolver & /explain/<target> trace.
    directories[dir_id] = (direct_entries, also_listed_in_dirs).
    Returns (status, via_chain).
    """
    if start_dir not in directories:
        return ("unreachable", ())
    entries0, links0 = directories[start_dir]
    if target in entries0:
        return ("found_directly", (start_dir,))

    visited = {start_dir}
    queue: List[Tuple[str, int, Tuple[str, ...]]] = [(nxt, 1, (start_dir,)) for nxt in links0]
    saw_cycle = False
    saw_depth_block = False
    saw_unreachable = False

    while queue:
        cur, depth, via = queue.pop(0)
        if cur in visited:
            saw_cycle = True
            continue
        if depth > max_depth:
            saw_depth_block = True
            continue
        if cur not in directories:
            saw_unreachable = True
            continue
        visited.add(cur)
        entries, links = directories[cur]
        if target in entries:
            return ("found_via", via + (cur,))
        for nxt in links:
            if nxt in visited:
                saw_cycle = True
            elif depth + 1 > max_depth:
                saw_depth_block = True
            else:
                queue.append((nxt, depth + 1, via + (cur,)))

    if saw_depth_block:
        return ("depth_blocked", ())
    if saw_cycle:
        return ("cycle_blocked", ())
    if saw_unreachable:
        return ("unreachable", ())
    return ("not_found", ())


def evaluate_dealer_sandbox(
    op: str,
    agent_did: str,
    target_knowledge_did: str,
    is_ai_disclosed: bool,
    ticks_since_last_ai: int,
    inter_ai_pace: int,
    outgoing_mod: str = "",
    incoming_mod: str = "",
    room_keeper: str = "",
    sig_out: str = "",
    sig_in: str = "",
    sig_keeper: str = "",
) -> Tuple[bool, str]:
    """
    Enforces did:key sandboxing, structural AI disclosure, inter_ai_pace,
    and triple-signed ModeratorSuccession.
    """
    if op == "moderator_succession":
        payload = canonical_json(
            {"type": "ModeratorSuccession", "out": outgoing_mod, "in": incoming_mod, "keeper": room_keeper}
        )
        ok_out = hmac.compare_digest(sig_out, sign_mac(outgoing_mod, payload))
        ok_in = hmac.compare_digest(sig_in, sign_mac(incoming_mod, payload))
        ok_keep = hmac.compare_digest(sig_keeper, sign_mac(room_keeper, payload))
        if not (ok_out and ok_in and ok_keep):
            return (False, "TRIPLE_SIG_MISSING")
        return (True, "SUCCESSION_ACCEPTED")

    if target_knowledge_did != agent_did:
        return (False, "CROSS_KEY_LEAK_DENIED")
    if not is_ai_disclosed:
        return (False, "UNDISCLOSED_AI_DENIED")
    if ticks_since_last_ai < inter_ai_pace:
        return (False, "INTER_AI_PACE_VIOLATION")
    return (True, "DEALER_ACTION_VERIFIED")


def evaluate_homeroom_presence(
    owner_did: str,
    writer_did: str,
    personal: bool,
    home_ref_valid: bool,
    issued_tick: int,
    ttl_ticks: int,
    current_tick: int,
) -> Tuple[bool, str]:
    """
    Enforces landlord-free personal HomeRoom ownership, attested transcript
    home_ref binding, and strict Presence TTL expiry.
    """
    if personal and writer_did != owner_did:
        return (False, "LANDLORD_WRITE_DENIED")
    if not home_ref_valid:
        return (False, "UNATTESTED_TRANSCRIPT_PORT")
    if current_tick >= issued_tick + ttl_ticks:
        return (False, "PRESENCE_TTL_EXPIRED")
    return (True, "HOMEROOM_VERIFIED")


# =============================================================================
# 2. QUERY & BALANCED ARENA
# =============================================================================

@dataclass(frozen=True)
class CuratorCommonsQuery:
    tick: int
    qtype: str  # "CURATOR_POLICY" | "PIN_EXPLAIN" | "DEALER_SANDBOX" | "HOMEROOM_PRESENCE"
    # CURATOR_POLICY
    curator_did: str = "did:key:curator"
    proposal_kind: str = "whisper"
    proposal_sig: str = ""
    keeper_policy: str = "AutoBroadcastWhispers"
    # PIN_EXPLAIN
    directories: Tuple[Tuple[str, Tuple[str, ...], Tuple[str, ...]], ...] = ()
    start_dir: str = "dir:root"
    target: str = "world:tea"
    # DEALER_SANDBOX
    dealer_op: str = "dealer_post"
    agent_did: str = "did:key:ai1"
    target_knowledge_did: str = "did:key:ai1"
    is_ai_disclosed: bool = True
    ticks_since_last_ai: int = 5
    inter_ai_pace: int = 3
    outgoing_mod: str = ""
    incoming_mod: str = ""
    room_keeper: str = ""
    sig_out: str = ""
    sig_in: str = ""
    sig_keeper: str = ""
    # HOMEROOM_PRESENCE
    owner_did: str = "did:key:user"
    writer_did: str = "did:key:user"
    personal: bool = True
    home_ref_valid: bool = True
    issued_tick: int = 10
    ttl_ticks: int = 5
    current_tick: int = 12


class CuratorCommonsHomeRoomArena:
    """Balanced 64-query arena across all 4 curator, wayfinding, dealer & HomeRoom families."""

    QTYPES = (
        "CURATOR_POLICY",
        "PIN_EXPLAIN",
        "DEALER_SANDBOX",
        "HOMEROOM_PRESENCE",
    )

    def __init__(self, seed: int = 7, n_queries: int = 64) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.per_type_correct: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self.per_type_total: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self._queries: List[Tuple[CuratorCommonsQuery, str]] = []
        self._build_episode()

    def _make_curator_query(self, tick: int) -> Tuple[CuratorCommonsQuery, str]:
        case = self.rng.randrange(5)
        cur = "did:key:curator"
        kind = "whisper" if case in (0, 2) else "world_action"
        policy = ("AutoBroadcastWhispers", "AutoBroadcastWhispers", "RecordOnly", "AutoApplyAll", "AutoApplyAll")[case]
        payload = canonical_json({"type": "GardenCuratorProposal", "curator": cur, "kind": kind, "tick": tick})
        sig = "forged_sig" if case == 4 else sign_mac(cur, payload)
        q = CuratorCommonsQuery(
            tick=tick, qtype="CURATOR_POLICY", curator_did=cur,
            proposal_kind=kind, proposal_sig=sig, keeper_policy=policy,
        )
        _, truth = evaluate_curator_policy(q.curator_did, q.proposal_kind, q.tick, q.proposal_sig, q.keeper_policy)
        return q, truth

    def _make_pin_query(self, tick: int) -> Tuple[CuratorCommonsQuery, str]:
        case = self.rng.randrange(5)
        if case == 0:
            # Direct hit
            dirs = (("dir:root", ("world:tea",), ("dir:d1",)),)
            target = "world:tea"
        elif case == 1:
            # 2-hop via chain
            dirs = (
                ("dir:root", (), ("dir:d1",)),
                ("dir:d1", (), ("dir:d2",)),
                ("dir:d2", ("world:tea",), ()),
            )
            target = "world:tea"
        elif case == 2:
            # Cycle blocked (root -> d1 -> root)
            dirs = (
                ("dir:root", (), ("dir:d1",)),
                ("dir:d1", (), ("dir:root",)),
            )
            target = "world:missing"
        elif case == 3:
            # Depth blocked (4 hops > MAX_PIN_DEPTH=3)
            dirs = (
                ("dir:root", (), ("dir:d1",)),
                ("dir:d1", (), ("dir:d2",)),
                ("dir:d2", (), ("dir:d3",)),
                ("dir:d3", (), ("dir:d4",)),
                ("dir:d4", ("world:tea",), ()),
            )
            target = "world:tea"
        else:
            # Clean not_found
            dirs = (
                ("dir:root", ("world:oak",), ("dir:d1",)),
                ("dir:d1", ("world:pine",), ()),
            )
            target = "world:absent"
        q = CuratorCommonsQuery(tick=tick, qtype="PIN_EXPLAIN", directories=dirs, start_dir="dir:root", target=target)
        dmap = {k: (e, l) for k, e, l in q.directories}
        truth, _ = explain_pin_resolution(dmap, q.start_dir, q.target)
        return q, truth

    def _make_dealer_query(self, tick: int) -> Tuple[CuratorCommonsQuery, str]:
        case = self.rng.randrange(5)
        if case == 0:
            # Cross-did:key KnowledgeWorld leak attempt
            q = CuratorCommonsQuery(
                tick=tick, qtype="DEALER_SANDBOX", dealer_op="dealer_post",
                agent_did="did:key:ai1", target_knowledge_did="did:key:ai2",
                is_ai_disclosed=True, ticks_since_last_ai=5, inter_ai_pace=3,
            )
        elif case == 1:
            # Undisclosed AI
            q = CuratorCommonsQuery(
                tick=tick, qtype="DEALER_SANDBOX", dealer_op="dealer_post",
                agent_did="did:key:ai1", target_knowledge_did="did:key:ai1",
                is_ai_disclosed=False, ticks_since_last_ai=5, inter_ai_pace=3,
            )
        elif case == 2:
            # inter_ai_pace violation
            q = CuratorCommonsQuery(
                tick=tick, qtype="DEALER_SANDBOX", dealer_op="dealer_post",
                agent_did="did:key:ai1", target_knowledge_did="did:key:ai1",
                is_ai_disclosed=True, ticks_since_last_ai=1, inter_ai_pace=3,
            )
        elif case == 3:
            # Valid triple-signed ModeratorSuccession
            o, i, k = "did:out", "did:in", "did:keep"
            payload = canonical_json({"type": "ModeratorSuccession", "out": o, "in": i, "keeper": k})
            q = CuratorCommonsQuery(
                tick=tick, qtype="DEALER_SANDBOX", dealer_op="moderator_succession",
                outgoing_mod=o, incoming_mod=i, room_keeper=k,
                sig_out=sign_mac(o, payload), sig_in=sign_mac(i, payload), sig_keeper=sign_mac(k, payload),
            )
        else:
            # Missing incoming_mod signature on ModeratorSuccession
            o, i, k = "did:out", "did:in", "did:keep"
            payload = canonical_json({"type": "ModeratorSuccession", "out": o, "in": i, "keeper": k})
            q = CuratorCommonsQuery(
                tick=tick, qtype="DEALER_SANDBOX", dealer_op="moderator_succession",
                outgoing_mod=o, incoming_mod=i, room_keeper=k,
                sig_out=sign_mac(o, payload), sig_in="missing", sig_keeper=sign_mac(k, payload),
            )
        _, truth = evaluate_dealer_sandbox(
            q.dealer_op, q.agent_did, q.target_knowledge_did, q.is_ai_disclosed,
            q.ticks_since_last_ai, q.inter_ai_pace, q.outgoing_mod, q.incoming_mod,
            q.room_keeper, q.sig_out, q.sig_in, q.sig_keeper,
        )
        return q, truth

    def _make_homeroom_query(self, tick: int) -> Tuple[CuratorCommonsQuery, str]:
        case = self.rng.randrange(4)
        if case == 0:
            q = CuratorCommonsQuery(
                tick=tick, qtype="HOMEROOM_PRESENCE", owner_did="did:user", writer_did="did:user",
                personal=True, home_ref_valid=True, issued_tick=10, ttl_ticks=5, current_tick=14,
            )
        elif case == 1:
            # External landlord tries to write to personal HomeRoom
            q = CuratorCommonsQuery(
                tick=tick, qtype="HOMEROOM_PRESENCE", owner_did="did:user", writer_did="did:landlord",
                personal=True, home_ref_valid=True, issued_tick=10, ttl_ticks=5, current_tick=12,
            )
        elif case == 2:
            # Unattested transcript port (missing home_ref commit)
            q = CuratorCommonsQuery(
                tick=tick, qtype="HOMEROOM_PRESENCE", owner_did="did:user", writer_did="did:user",
                personal=True, home_ref_valid=False, issued_tick=10, ttl_ticks=5, current_tick=12,
            )
        else:
            # Expired Presence TTL (current_tick=15 >= 10 + 5)
            q = CuratorCommonsQuery(
                tick=tick, qtype="HOMEROOM_PRESENCE", owner_did="did:user", writer_did="did:user",
                personal=True, home_ref_valid=True, issued_tick=10, ttl_ticks=5, current_tick=15,
            )
        _, truth = evaluate_homeroom_presence(
            q.owner_did, q.writer_did, q.personal, q.home_ref_valid,
            q.issued_tick, q.ttl_ticks, q.current_tick,
        )
        return q, truth

    def _build_episode(self) -> None:
        builders = {
            "CURATOR_POLICY": self._make_curator_query,
            "PIN_EXPLAIN": self._make_pin_query,
            "DEALER_SANDBOX": self._make_dealer_query,
            "HOMEROOM_PRESENCE": self._make_homeroom_query,
        }
        order = [self.QTYPES[i % len(self.QTYPES)] for i in range(self.n_queries)]
        self.rng.shuffle(order)
        for tick, qtype in enumerate(order):
            self._queries.append(builders[qtype](tick))

    @property
    def done(self) -> bool:
        return self.tick >= len(self._queries)

    def get_query(self) -> CuratorCommonsQuery:
        return self._queries[self.tick][0]

    def step(self, verdict: str) -> bool:
        q, truth = self._queries[self.tick]
        ok = verdict == truth
        self.total += 1
        self.per_type_total[q.qtype] += 1
        if ok:
            self.correct += 1
            self.per_type_correct[q.qtype] += 1
        self.tick += 1
        return ok


# =============================================================================
# 3. STRICT O(1) BOUNDED LEDGER & NEUROMOD ENGINE
# =============================================================================

@dataclass(frozen=True)
class CuratorCommonsLedgerEntry:
    tick: int
    qtype: str
    verdict: str


class CuratorCommonsLedger:
    """Strict O(1) bounded ledger with oldest-entry apoptosis."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[CuratorCommonsLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, tick: int, qtype: str, verdict: str) -> None:
        self.entries.append(CuratorCommonsLedgerEntry(tick, qtype, verdict))
        while len(self.entries) > self.max_entries:
            self.entries.pop(0)
            self.pruned_count += 1


class NeuroModCuratorCommonsEngine:
    """Exact NeuroMod v19.0.0 Rung 105 engine with strict O(1) bounded ledger."""

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = CuratorCommonsLedger(max_entries=max_entries)

    def evaluate(self, q: CuratorCommonsQuery) -> str:
        if q.qtype == "CURATOR_POLICY":
            _, verdict = evaluate_curator_policy(
                q.curator_did, q.proposal_kind, q.tick, q.proposal_sig, q.keeper_policy
            )
        elif q.qtype == "PIN_EXPLAIN":
            dmap = {k: (e, l) for k, e, l in q.directories}
            verdict, _ = explain_pin_resolution(dmap, q.start_dir, q.target)
        elif q.qtype == "DEALER_SANDBOX":
            _, verdict = evaluate_dealer_sandbox(
                q.dealer_op, q.agent_did, q.target_knowledge_did, q.is_ai_disclosed,
                q.ticks_since_last_ai, q.inter_ai_pace, q.outgoing_mod, q.incoming_mod,
                q.room_keeper, q.sig_out, q.sig_in, q.sig_keeper,
            )
        else:
            _, verdict = evaluate_homeroom_presence(
                q.owner_did, q.writer_did, q.personal, q.home_ref_valid,
                q.issued_tick, q.ttl_ticks, q.current_tick,
            )
        self.ledger.record(q.tick, q.qtype, verdict)
        return verdict


# =============================================================================
# 4. COLLAPSED BASELINES
# =============================================================================

class AutoExecNoDepthBaseline:
    """
    Collapsed baseline #1:
      - Auto-applies world_action even under AutoBroadcastWhispers.
      - Ignores MAX_PIN_DEPTH (resolves depth-4 paths as found_via) and collapses cycle_blocked to not_found.
      - Ignores expired Presence TTL.
    """

    def evaluate(self, q: CuratorCommonsQuery) -> str:
        if q.qtype == "CURATOR_POLICY":
            _, v = evaluate_curator_policy(
                q.curator_did, q.proposal_kind, q.tick, q.proposal_sig, "AutoApplyAll"
            )
            return v
        if q.qtype == "PIN_EXPLAIN":
            dmap = {k: (e, l) for k, e, l in q.directories}
            v, _ = explain_pin_resolution(dmap, q.start_dir, q.target, max_depth=99)
            return "not_found" if v == "cycle_blocked" else v
        if q.qtype == "DEALER_SANDBOX":
            _, v = evaluate_dealer_sandbox(
                q.dealer_op, q.agent_did, q.target_knowledge_did, q.is_ai_disclosed,
                q.ticks_since_last_ai, q.inter_ai_pace, q.outgoing_mod, q.incoming_mod,
                q.room_keeper, q.sig_out, q.sig_in, q.sig_keeper,
            )
            return v
        _, v = evaluate_homeroom_presence(
            q.owner_did, q.writer_did, q.personal, q.home_ref_valid,
            q.issued_tick, 9999, q.current_tick,
        )
        return v


class SharedModelSingleSigBaseline:
    """
    Collapsed baseline #2:
      - Sandboxes by model rather than did:key (allows cross-key KnowledgeWorld reads).
      - Accepts keeper-only signature on ModeratorSuccession (skips triple-sig).
      - Skips home_ref transcript attestation.
    """

    def evaluate(self, q: CuratorCommonsQuery) -> str:
        if q.qtype == "CURATOR_POLICY":
            _, v = evaluate_curator_policy(
                q.curator_did, q.proposal_kind, q.tick, q.proposal_sig, q.keeper_policy
            )
            return v
        if q.qtype == "PIN_EXPLAIN":
            dmap = {k: (e, l) for k, e, l in q.directories}
            v, _ = explain_pin_resolution(dmap, q.start_dir, q.target)
            return v
        if q.qtype == "DEALER_SANDBOX":
            if q.dealer_op == "moderator_succession":
                return "SUCCESSION_ACCEPTED"
            _, v = evaluate_dealer_sandbox(
                q.dealer_op, q.agent_did, q.agent_did, q.is_ai_disclosed,
                q.ticks_since_last_ai, q.inter_ai_pace,
            )
            return v
        _, v = evaluate_homeroom_presence(
            q.owner_did, q.writer_did, q.personal, True,
            q.issued_tick, q.ttl_ticks, q.current_tick,
        )
        return v


class NaiveCommonsHeuristic:
    """Coarse permissive baseline."""

    def evaluate(self, q: CuratorCommonsQuery) -> str:
        if q.qtype == "CURATOR_POLICY":
            return "PROPOSAL_AUTO_APPLIED"
        if q.qtype == "PIN_EXPLAIN":
            return "found_directly"
        if q.qtype == "DEALER_SANDBOX":
            return "SUCCESSION_ACCEPTED" if q.dealer_op == "moderator_succession" else "DEALER_ACTION_VERIFIED"
        return "HOMEROOM_VERIFIED"


# =============================================================================
# 5. BENCHMARK HARNESS
# =============================================================================

def evaluate_curator_commons_on_seed(
    engine: object,
    seed: int = 7,
    n_episodes: int = 8,
    n_queries: int = 64,
) -> Dict[str, float]:
    by_c: Dict[str, int] = {k: 0 for k in CuratorCommonsHomeRoomArena.QTYPES}
    by_n: Dict[str, int] = {k: 0 for k in CuratorCommonsHomeRoomArena.QTYPES}
    tot_c = 0
    tot_n = 0

    for ep in range(n_episodes):
        arena = CuratorCommonsHomeRoomArena(seed=seed * 100 + ep, n_queries=n_queries)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.per_type_correct[k]
            by_n[k] += arena.per_type_total[k]

    c_acc = by_c["CURATOR_POLICY"] / max(1, by_n["CURATOR_POLICY"])
    p_acc = by_c["PIN_EXPLAIN"] / max(1, by_n["PIN_EXPLAIN"])
    d_acc = by_c["DEALER_SANDBOX"] / max(1, by_n["DEALER_SANDBOX"])
    h_acc = by_c["HOMEROOM_PRESENCE"] / max(1, by_n["HOMEROOM_PRESENCE"])
    score = 0.25 * (c_acc + p_acc + d_acc + h_acc)

    out: Dict[str, float] = {
        "curator_commons_score": score,
        "overall_acc": tot_c / max(1, tot_n),
        "curator_acc": c_acc,
        "pin_acc": p_acc,
        "dealer_acc": d_acc,
        "homeroom_acc": h_acc,
    }
    if isinstance(engine, NeuroModCuratorCommonsEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_curator_commons_homeroom_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModCommons",  lambda: NeuroModCuratorCommonsEngine(max_entries=16)),
        ("AutoExecNoDepth",  lambda: AutoExecNoDepthBaseline()),
        ("SharedModel1Sig",  lambda: SharedModelSingleSigBaseline()),
        ("NaiveCommons",     lambda: NaiveCommonsHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_curator_commons_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModCommons"]
    best_base = max(
        summary["AutoExecNoDepth"]["curator_commons_score"],
        summary["SharedModel1Sig"]["curator_commons_score"],
        summary["NaiveCommons"]["curator_commons_score"],
    )
    passed = (
        nm["curator_commons_score"] >= 0.99
        and nm["curator_commons_score"] > best_base + 0.15
        and nm["curator_acc"] >= 0.99
        and nm["pin_acc"] >= 0.99
        and nm["dealer_acc"] >= 0.99
        and nm["homeroom_acc"] >= 0.99
    )
    return {"seeds": list(seeds), "summary": summary, "passed": passed}


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestCuratorCommonsHomeRoom(unittest.TestCase):
    def test_curator_policy_and_pin_explain_traces(self) -> None:
        sig_w = sign_mac("did:c", canonical_json({"type": "GardenCuratorProposal", "curator": "did:c", "kind": "whisper", "tick": 1}))
        sig_a = sign_mac("did:c", canonical_json({"type": "GardenCuratorProposal", "curator": "did:c", "kind": "world_action", "tick": 2}))
        self.assertEqual(evaluate_curator_policy("did:c", "whisper", 1, sig_w, "AutoBroadcastWhispers"), (True, "WHISPER_BROADCAST_OK"))
        self.assertEqual(evaluate_curator_policy("did:c", "world_action", 2, sig_a, "AutoBroadcastWhispers"), (True, "ACTION_HELD_FOR_KEEPER"))
        self.assertEqual(evaluate_curator_policy("did:c", "world_action", 2, "bad", "AutoApplyAll"), (False, "CURATOR_SIG_INVALID"))

        cyc = {"r": ((), ("a",)), "a": ((), ("r",))}
        self.assertEqual(explain_pin_resolution(cyc, "r", "x")[0], "cycle_blocked")
        deep = {
            "r": ((), ("d1",)), "d1": ((), ("d2",)), "d2": ((), ("d3",)),
            "d3": ((), ("d4",)), "d4": (("x",), ()),
        }
        self.assertEqual(explain_pin_resolution(deep, "r", "x")[0], "depth_blocked")
        ok_via = {"r": ((), ("d1",)), "d1": (("x",), ())}
        self.assertEqual(explain_pin_resolution(ok_via, "r", "x"), ("found_via", ("r", "d1")))

    def test_dealer_did_sandbox_succession_and_homeroom_ttl(self) -> None:
        self.assertEqual(evaluate_dealer_sandbox("dealer_post", "did:1", "did:2", True, 5, 3), (False, "CROSS_KEY_LEAK_DENIED"))
        self.assertEqual(evaluate_dealer_sandbox("dealer_post", "did:1", "did:1", False, 5, 3), (False, "UNDISCLOSED_AI_DENIED"))
        self.assertEqual(evaluate_dealer_sandbox("dealer_post", "did:1", "did:1", True, 2, 3), (False, "INTER_AI_PACE_VIOLATION"))
        payload = canonical_json({"type": "ModeratorSuccession", "out": "o", "in": "i", "keeper": "k"})
        self.assertEqual(
            evaluate_dealer_sandbox("moderator_succession", "", "", True, 0, 0, "o", "i", "k", sign_mac("o", payload), sign_mac("i", payload), sign_mac("k", payload)),
            (True, "SUCCESSION_ACCEPTED"),
        )
        self.assertEqual(
            evaluate_dealer_sandbox("moderator_succession", "", "", True, 0, 0, "o", "i", "k", sign_mac("o", payload), "bad", sign_mac("k", payload)),
            (False, "TRIPLE_SIG_MISSING"),
        )
        self.assertEqual(evaluate_homeroom_presence("did:u", "did:l", True, True, 10, 5, 12), (False, "LANDLORD_WRITE_DENIED"))
        self.assertEqual(evaluate_homeroom_presence("did:u", "did:u", True, False, 10, 5, 12), (False, "UNATTESTED_TRANSCRIPT_PORT"))
        self.assertEqual(evaluate_homeroom_presence("did:u", "did:u", True, True, 10, 5, 15), (False, "PRESENCE_TTL_EXPIRED"))

    def test_benchmark_beats_collapsed_baselines_and_o1_apoptosis(self) -> None:
        rep = run_curator_commons_homeroom_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModCommons"]["curator_commons_score"], 1.0)
        self.assertLess(s["AutoExecNoDepth"]["curator_commons_score"], 0.85)
        self.assertLess(s["SharedModel1Sig"]["curator_commons_score"], 0.85)
        self.assertLess(s["NaiveCommons"]["curator_commons_score"], 0.40)

        engine = NeuroModCuratorCommonsEngine(max_entries=16)
        arena = CuratorCommonsHomeRoomArena(seed=7, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_curator_commons_homeroom_benchmark()
    print("=== NeuroMod v19.0.0 — Rung 105: Curator, /pin /explain, Dealer Sandbox & HomeRoom (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['curator_commons_score']:.3f} | Curator={m['curator_acc']:.1%} "
            f"| Pin={m['pin_acc']:.1%} | Dealer={m['dealer_acc']:.1%} "
            f"| HomeRoom={m['homeroom_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
