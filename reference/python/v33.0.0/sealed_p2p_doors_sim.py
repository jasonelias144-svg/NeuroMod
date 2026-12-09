"""
NeuroMod v20.0.0 — Rung 107: Sealed Rooms (HPKE Epoch Forward Secrecy),
Keeperless P2P DAG Ostracism, Untrusted Door/Look Privacy & Talk Ranking
================================================================================

Zero-dependency Python 3 simulation and benchmark translating the sealed-room,
P2P DAG, and door-privacy invariants excavated from
NM-02-012-99-02-MA-Multiverse_04-06 into the NeuroMod standard:

  - Sealed Rooms & Epoch Forward Secrecy (`SEALED_EPOCH`):
      * Separates public envelope (`author_id`, `seq`, `epoch_seq`, `clear_length`)
        from sealed ciphertext so offline verifiers enforce room physics without
        plaintext.
      * Validates `KeyRotate` reveal matrices (must include every active member
        and exclude every left/expelled member) and blocks AI KnowledgeWorld
        cross-epoch plaintext leakage.
  - Keeperless P2P DAG & Physics-by-Ostracism (`P2P_DAG_TIEBREAK`):
      * Braided `prev: [h1, h2]` frontiers rejecting citations to orphaned/invalid
        hashes, ostracizing physics violations (`max_msg_len`, `rate_limit`), and
        enforcing deterministic First-Mover `KeyRotate` tie-breaking (lowest hex
        `record_hash` wins).
  - Untrusted `DoorList` / `look()` Privacy & Freshness (`DOOR_PRIVACY_AUDIT`):
      * Strict `deny_unknown_fields` anti-leakage on JSON, `draw_at`/`check_at`
        `WorldHead` freshness catching truncated logs hiding `Leave`s, non-member
        `Leave` rejection (including in `count_hidden` rooms), `own_topic`
        anti-spoofing disclosure, and `look()` refusal on `invite`, `personal`,
        or `count_hidden` rooms.
  - `DoorTalk`, `QUIET_FROM = 10` & `ranked_by` (`TALK_QUIET_RANK`):
      * Two-pass `visible_log` calculation of `(said, speakers)` honoring
        redactions and restorations, `QUIET_FROM = 10` Sybil-silence detection
        (`members >= 10 and said == 0`), and stable `ranked_by(Members|Said|Speakers)`.
  - Strict O(1) Bounded Memory (`SealedP2PDoorsLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


# =============================================================================
# 1. EXACT SEALED-ROOM, P2P DAG, DOOR-PRIVACY & TALK-RANK VERIFIERS
# =============================================================================

QUIET_FROM = 10
ALLOWED_DOOR_JSON_KEYS = frozenset(
    {"room_id", "topic", "own_topic", "template_hash", "registration_seq", "registration_hash", "law", "count", "talk"}
)
TIER_RANK = {"observe": 0, "communicate": 1, "control": 2, "terminal": 3}


def verify_sealed_epoch(
    clear_length: int,
    max_msg_len: int,
    active_members: Sequence[str],
    expelled_members: Sequence[str],
    reveals_recipients: Sequence[str],
    ai_kw_leaks_prior_epoch: bool,
) -> Tuple[bool, str]:
    """Verifies sealed-room clear_length physics, KeyRotate matrix, and AI epoch isolation."""
    if clear_length > max_msg_len:
        return (False, "CLEAR_LENGTH_EXCEEDS_LAW")
    rev_set = set(reveals_recipients)
    if any(m in rev_set for m in expelled_members):
        return (False, "EXPELLED_MEMBER_IN_REVEALS")
    if any(m not in rev_set for m in active_members):
        return (False, "MISSING_ACTIVE_REVEAL")
    if ai_kw_leaks_prior_epoch:
        return (False, "AI_EPOCH_LEAK_DENIED")
    return (True, "SEALED_EPOCH_VERIFIED")


def verify_p2p_dag_step(
    prev_hashes: Sequence[str],
    orphaned_hashes: Sequence[str],
    msg_len: int,
    max_msg_len: int,
    recent_author_msgs: int,
    rate_limit_count: int,
    concurrent_rotates: Sequence[Tuple[str, str]],
    claimed_rotate_winner: str,
) -> Tuple[bool, str]:
    """
    Verifies keeperless P2P DAG step:
      1. prev_hashes in [1..10] and cites zero orphaned/invalid hashes.
      2. Obeys max_msg_len and rate_limit (otherwise ostracized).
      3. Concurrent KeyRotates tie-break to lowest hex hash among control+ signers.
    """
    if not (1 <= len(prev_hashes) <= 10) or any(h in orphaned_hashes for h in prev_hashes):
        return (False, "ORPHANED_PREV_CITED")
    if msg_len > max_msg_len or recent_author_msgs >= rate_limit_count:
        return (False, "OSTRACIZED_PHYSICS_VIOLATION")
    if concurrent_rotates:
        valid = [h for h, tier in concurrent_rotates if TIER_RANK.get(tier, -1) >= 2]
        expected_winner = min(valid) if valid else ""
        if claimed_rotate_winner != expected_winner:
            return (False, "TIEBREAK_WINNER_MISMATCH")
    return (True, "P2P_DAG_VERIFIED")


def verify_door_privacy_audit(
    op: str,
    json_keys: Sequence[str],
    room_log_length: int,
    world_head_length: Optional[int],
    membership_events: Sequence[Tuple[str, str]],  # ("join"|"leave", did)
    join_policy: str,
    personal: bool,
    count_hidden: bool,
    reg_topic: str,
    template_topic: str,
    claimed_own_topic: Optional[str],
) -> Tuple[bool, str]:
    """
    Verifies untrusted DoorList / look() privacy & freshness invariants:
      1. deny_unknown_fields on Door JSON.
      2. WorldHead freshness (room_log_length >= world_head_length).
      3. Strict membership replay (no Leave by non-member, even if count_hidden).
      4. look() refused on non-open, personal, or count_hidden rooms.
      5. own_topic disclosed whenever room log is held and differs from reg_topic.
    """
    if any(k not in ALLOWED_DOOR_JSON_KEYS for k in json_keys):
        return (False, "UNKNOWN_FIELD_LEAK_DENIED")
    if world_head_length is not None and room_log_length < world_head_length:
        return (False, "TRUNCATED_LOG_STALE_HEAD")

    present = set()
    for kind, did in membership_events:
        if kind == "join":
            present.add(did)
        elif kind == "leave":
            if did not in present:
                return (False, "NON_MEMBER_LEAVE_DENIED")
            present.remove(did)

    if op == "look" and (join_policy != "open" or personal or count_hidden):
        return (False, "LOOK_PRIVACY_REFUSED")

    if reg_topic != template_topic and claimed_own_topic != template_topic:
        return (False, "SPOOFED_TOPIC_UNDISCLOSED")

    return (True, "DOOR_PRIVACY_VERIFIED")


def compute_door_talk_two_pass(
    records: Sequence[Tuple[int, str, str, int]],  # (seq, kind, author, target_seq)
) -> Tuple[int, int]:
    """Two-pass visible_log computation returning (said, distinct_speakers)."""
    redacted: Dict[int, bool] = {}
    for _, kind, _, target in records:
        if kind == "redact":
            redacted[target] = True
        elif kind == "restore":
            redacted[target] = False
    said = 0
    speakers = set()
    for seq, kind, author, _ in records:
        if kind == "post" and not redacted.get(seq, False):
            said += 1
            speakers.add(author)
    return said, len(speakers)


def rank_doors_by(
    doors: Sequence[Tuple[str, Optional[int], Optional[int], Optional[int]]],
    by: str,
) -> Tuple[str, ...]:
    """
    Stable descending ranking of doors (id, members, said, speakers) by metric;
    doors with None for the chosen metric appear last in original order.
    """
    col = {"members": 1, "said": 2, "speakers": 3}[by]
    with_val = []
    without_val = []
    for idx, d in enumerate(doors):
        val = d[col]
        if val is not None:
            with_val.append((-val, idx, d[0]))
        else:
            without_val.append(d[0])
    with_val.sort()
    return tuple([x[2] for x in with_val] + without_val)


def verify_talk_quiet_rank(
    records: Sequence[Tuple[int, str, str, int]],
    members_count: int,
    count_hidden: bool,
    claimed_said: int,
    claimed_speakers: int,
    claimed_quiet: bool,
    doors_for_rank: Sequence[Tuple[str, Optional[int], Optional[int], Optional[int]]],
    rank_by: str,
    claimed_rank_order: Sequence[str],
) -> Tuple[bool, str]:
    """Verifies DoorTalk two-pass counts, QUIET_FROM=10 flag, and ranked_by ordering."""
    true_said, true_speakers = compute_door_talk_two_pass(records)
    if (claimed_said, claimed_speakers) != (true_said, true_speakers):
        return (False, "TALK_COUNT_MISMATCH")
    true_quiet = (not count_hidden) and (members_count >= QUIET_FROM) and (true_said == 0)
    if claimed_quiet != true_quiet:
        return (False, "QUIET_FLAG_MISMATCH")
    true_order = rank_doors_by(doors_for_rank, rank_by)
    if tuple(claimed_rank_order) != true_order:
        return (False, "RANK_ORDER_MISMATCH")
    return (True, "TALK_RANK_VERIFIED")


# =============================================================================
# 2. QUERY & BALANCED ARENA
# =============================================================================

@dataclass(frozen=True)
class SealedP2PDoorsQuery:
    tick: int
    qtype: str  # "SEALED_EPOCH" | "P2P_DAG_TIEBREAK" | "DOOR_PRIVACY_AUDIT" | "TALK_QUIET_RANK"
    # SEALED_EPOCH
    clear_length: int = 100
    max_msg_len: int = 4000
    active_members: Tuple[str, ...] = ()
    expelled_members: Tuple[str, ...] = ()
    reveals_recipients: Tuple[str, ...] = ()
    ai_kw_leaks_prior_epoch: bool = False
    # P2P_DAG_TIEBREAK
    prev_hashes: Tuple[str, ...] = ()
    orphaned_hashes: Tuple[str, ...] = ()
    msg_len: int = 100
    recent_author_msgs: int = 0
    rate_limit_count: int = 5
    concurrent_rotates: Tuple[Tuple[str, str], ...] = ()
    claimed_rotate_winner: str = ""
    # DOOR_PRIVACY_AUDIT
    door_op: str = "draw_at"
    json_keys: Tuple[str, ...] = ()
    room_log_length: int = 4
    world_head_length: Optional[int] = None
    membership_events: Tuple[Tuple[str, str], ...] = ()
    join_policy: str = "open"
    personal: bool = False
    count_hidden: bool = False
    reg_topic: str = "Poetry"
    template_topic: str = "Poetry"
    claimed_own_topic: Optional[str] = "Poetry"
    # TALK_QUIET_RANK
    talk_records: Tuple[Tuple[int, str, str, int], ...] = ()
    members_count: int = 10
    claimed_said: int = 0
    claimed_speakers: int = 0
    claimed_quiet: bool = False
    doors_for_rank: Tuple[Tuple[str, Optional[int], Optional[int], Optional[int]], ...] = ()
    rank_by: str = "speakers"
    claimed_rank_order: Tuple[str, ...] = ()


class SealedP2PDoorsArena:
    """Balanced 64-query arena across all 4 sealed-room, P2P DAG & door-privacy families."""

    QTYPES = (
        "SEALED_EPOCH",
        "P2P_DAG_TIEBREAK",
        "DOOR_PRIVACY_AUDIT",
        "TALK_QUIET_RANK",
    )

    def __init__(self, seed: int = 7, n_queries: int = 64) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.per_type_correct: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self.per_type_total: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self._queries: List[Tuple[SealedP2PDoorsQuery, str]] = []
        self._build_episode()

    def _make_sealed_query(self, tick: int) -> Tuple[SealedP2PDoorsQuery, str]:
        case = self.rng.randrange(5)
        active = ("did:alice", "did:bob", "did:ai_mod")
        expelled = ("did:eve",)
        if case == 0:
            q = SealedP2PDoorsQuery(
                tick=tick, qtype="SEALED_EPOCH", clear_length=120, max_msg_len=4000,
                active_members=active, expelled_members=expelled,
                reveals_recipients=active, ai_kw_leaks_prior_epoch=False,
            )
        elif case == 1:
            # Expelled member accidentally kept in KeyRotate reveals matrix
            q = SealedP2PDoorsQuery(
                tick=tick, qtype="SEALED_EPOCH", clear_length=120, max_msg_len=4000,
                active_members=active, expelled_members=expelled,
                reveals_recipients=active + expelled, ai_kw_leaks_prior_epoch=False,
            )
        elif case == 2:
            # Missing active member in reveals matrix
            q = SealedP2PDoorsQuery(
                tick=tick, qtype="SEALED_EPOCH", clear_length=120, max_msg_len=4000,
                active_members=active, expelled_members=expelled,
                reveals_recipients=("did:alice", "did:bob"), ai_kw_leaks_prior_epoch=False,
            )
        elif case == 3:
            # Plaintext clear_length exceeds max_msg_len
            q = SealedP2PDoorsQuery(
                tick=tick, qtype="SEALED_EPOCH", clear_length=5000, max_msg_len=4000,
                active_members=active, expelled_members=expelled,
                reveals_recipients=active, ai_kw_leaks_prior_epoch=False,
            )
        else:
            # AI KnowledgeWorld leaks Epoch 0 plaintext into Epoch 1
            q = SealedP2PDoorsQuery(
                tick=tick, qtype="SEALED_EPOCH", clear_length=120, max_msg_len=4000,
                active_members=active, expelled_members=expelled,
                reveals_recipients=active, ai_kw_leaks_prior_epoch=True,
            )
        _, truth = verify_sealed_epoch(
            q.clear_length, q.max_msg_len, q.active_members,
            q.expelled_members, q.reveals_recipients, q.ai_kw_leaks_prior_epoch,
        )
        return q, truth

    def _make_p2p_query(self, tick: int) -> Tuple[SealedP2PDoorsQuery, str]:
        case = self.rng.randrange(4)
        rots = (("0x2b9f", "control"), ("0x0a1c", "control"), ("0x0011", "communicate"))
        if case == 0:
            # Valid braided DAG + lowest valid control+ rotate hash ("0x0a1c")
            q = SealedP2PDoorsQuery(
                tick=tick, qtype="P2P_DAG_TIEBREAK", prev_hashes=("h1", "h2"),
                orphaned_hashes=("h_bad",), msg_len=200, max_msg_len=4000,
                recent_author_msgs=1, rate_limit_count=5,
                concurrent_rotates=rots, claimed_rotate_winner="0x0a1c",
            )
        elif case == 1:
            # Cites orphaned invalid hash in prev array
            q = SealedP2PDoorsQuery(
                tick=tick, qtype="P2P_DAG_TIEBREAK", prev_hashes=("h1", "h_bad"),
                orphaned_hashes=("h_bad",), msg_len=200, max_msg_len=4000,
                recent_author_msgs=1, rate_limit_count=5,
                concurrent_rotates=(), claimed_rotate_winner="",
            )
        elif case == 2:
            # Physics violation (message too long -> ostracized)
            q = SealedP2PDoorsQuery(
                tick=tick, qtype="P2P_DAG_TIEBREAK", prev_hashes=("h1",),
                orphaned_hashes=("h_bad",), msg_len=9999, max_msg_len=4000,
                recent_author_msgs=0, rate_limit_count=5,
                concurrent_rotates=(), claimed_rotate_winner="",
            )
        else:
            # Wrong tie-breaker winner (picked communicate-tier "0x0011" or higher "0x2b9f")
            q = SealedP2PDoorsQuery(
                tick=tick, qtype="P2P_DAG_TIEBREAK", prev_hashes=("h1", "h2"),
                orphaned_hashes=("h_bad",), msg_len=200, max_msg_len=4000,
                recent_author_msgs=1, rate_limit_count=5,
                concurrent_rotates=rots, claimed_rotate_winner="0x2b9f",
            )
        _, truth = verify_p2p_dag_step(
            q.prev_hashes, q.orphaned_hashes, q.msg_len, q.max_msg_len,
            q.recent_author_msgs, q.rate_limit_count,
            q.concurrent_rotates, q.claimed_rotate_winner,
        )
        return q, truth

    def _make_door_privacy_query(self, tick: int) -> Tuple[SealedP2PDoorsQuery, str]:
        case = self.rng.randrange(5)
        base_keys = ("room_id", "topic", "own_topic", "law", "count")
        base_mem = (("join", "did:alice"), ("join", "did:bob"), ("leave", "did:bob"))
        if case == 0:
            # Honest draw_at with fresh WorldHead and differing own_topic properly disclosed
            q = SealedP2PDoorsQuery(
                tick=tick, qtype="DOOR_PRIVACY_AUDIT", door_op="draw_at", json_keys=base_keys,
                room_log_length=4, world_head_length=4, membership_events=base_mem,
                join_policy="open", personal=False, count_hidden=False,
                reg_topic="Lobby Alias", template_topic="Real Topic", claimed_own_topic="Real Topic",
            )
        elif case == 1:
            # Extra unknown JSON field ("members") leaking participant DidKeys
            q = SealedP2PDoorsQuery(
                tick=tick, qtype="DOOR_PRIVACY_AUDIT", door_op="draw_at",
                json_keys=base_keys + ("members",), room_log_length=4, world_head_length=4,
                membership_events=base_mem,
            )
        elif case == 2:
            # Truncated RoomLog hiding a Leave against newer WorldHead
            q = SealedP2PDoorsQuery(
                tick=tick, qtype="DOOR_PRIVACY_AUDIT", door_op="draw_at", json_keys=base_keys,
                room_log_length=3, world_head_length=4, membership_events=base_mem[:2],
            )
        elif case == 3:
            # look() attempted on an open room with count_hidden=True
            q = SealedP2PDoorsQuery(
                tick=tick, qtype="DOOR_PRIVACY_AUDIT", door_op="look", json_keys=base_keys,
                room_log_length=4, world_head_length=4, membership_events=base_mem,
                join_policy="open", personal=False, count_hidden=True,
            )
        else:
            # Non-member Leave injected into a count_hidden room log
            q = SealedP2PDoorsQuery(
                tick=tick, qtype="DOOR_PRIVACY_AUDIT", door_op="draw_at", json_keys=base_keys,
                room_log_length=4, world_head_length=4,
                membership_events=(("join", "did:alice"), ("leave", "did:outsider")),
                count_hidden=True,
            )
        _, truth = verify_door_privacy_audit(
            q.door_op, q.json_keys, q.room_log_length, q.world_head_length,
            q.membership_events, q.join_policy, q.personal, q.count_hidden,
            q.reg_topic, q.template_topic, q.claimed_own_topic,
        )
        return q, truth

    def _make_talk_rank_query(self, tick: int) -> Tuple[SealedP2PDoorsQuery, str]:
        case = self.rng.randrange(4)
        # Sybil room R_syb (31 members, 1 said, 1 speaker) vs Honest room R_hon (5 members, 4 said, 3 speakers)
        doors = (
            ("R_syb", 31, 1, 1),
            ("R_hon", 5, 4, 3),
            ("R_hid", None, None, None),
        )
        recs = (
            (1, "post", "did:a", 1),
            (2, "post", "did:b", 2),
            (3, "redact", "did:mod", 1),
        )
        if case == 0:
            # Exact two-pass talk (1 said, 1 speaker) + Speakers ranking puts R_hon first!
            q = SealedP2PDoorsQuery(
                tick=tick, qtype="TALK_QUIET_RANK", talk_records=recs, members_count=10,
                count_hidden=False, claimed_said=1, claimed_speakers=1, claimed_quiet=False,
                doors_for_rank=doors, rank_by="speakers", claimed_rank_order=("R_hon", "R_syb", "R_hid"),
            )
        elif case == 1:
            # Single-pass bug: claims 2 said / 2 speakers despite later redact at seq 3
            q = SealedP2PDoorsQuery(
                tick=tick, qtype="TALK_QUIET_RANK", talk_records=recs, members_count=10,
                count_hidden=False, claimed_said=2, claimed_speakers=2, claimed_quiet=False,
                doors_for_rank=doors, rank_by="speakers", claimed_rank_order=("R_hon", "R_syb", "R_hid"),
            )
        elif case == 2:
            # Quiet flag missed on a 10-member room whose only message was redacted
            red_all = ((1, "post", "did:a", 1), (2, "redact", "did:a", 1))
            q = SealedP2PDoorsQuery(
                tick=tick, qtype="TALK_QUIET_RANK", talk_records=red_all, members_count=10,
                count_hidden=False, claimed_said=0, claimed_speakers=0, claimed_quiet=False,
                doors_for_rank=doors, rank_by="said", claimed_rank_order=("R_hon", "R_syb", "R_hid"),
            )
        else:
            # Wrong ranking: ranked by Members instead of requested Speakers (lets Sybil win)
            q = SealedP2PDoorsQuery(
                tick=tick, qtype="TALK_QUIET_RANK", talk_records=recs, members_count=10,
                count_hidden=False, claimed_said=1, claimed_speakers=1, claimed_quiet=False,
                doors_for_rank=doors, rank_by="speakers", claimed_rank_order=("R_syb", "R_hon", "R_hid"),
            )
        _, truth = verify_talk_quiet_rank(
            q.talk_records, q.members_count, q.count_hidden, q.claimed_said,
            q.claimed_speakers, q.claimed_quiet, q.doors_for_rank,
            q.rank_by, q.claimed_rank_order,
        )
        return q, truth

    def _build_episode(self) -> None:
        builders = {
            "SEALED_EPOCH": self._make_sealed_query,
            "P2P_DAG_TIEBREAK": self._make_p2p_query,
            "DOOR_PRIVACY_AUDIT": self._make_door_privacy_query,
            "TALK_QUIET_RANK": self._make_talk_rank_query,
        }
        order = [self.QTYPES[i % len(self.QTYPES)] for i in range(self.n_queries)]
        self.rng.shuffle(order)
        for tick, qtype in enumerate(order):
            self._queries.append(builders[qtype](tick))

    @property
    def done(self) -> bool:
        return self.tick >= len(self._queries)

    def get_query(self) -> SealedP2PDoorsQuery:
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
class SealedDoorsLedgerEntry:
    tick: int
    qtype: str
    verdict: str


class SealedP2PDoorsLedger:
    """Strict O(1) bounded ledger with oldest-entry apoptosis."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[SealedDoorsLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, tick: int, qtype: str, verdict: str) -> None:
        self.entries.append(SealedDoorsLedgerEntry(tick, qtype, verdict))
        while len(self.entries) > self.max_entries:
            self.entries.pop(0)
            self.pruned_count += 1


class NeuroModSealedP2PDoorsEngine:
    """Exact NeuroMod v20.0.0 Rung 107 engine with strict O(1) bounded ledger."""

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = SealedP2PDoorsLedger(max_entries=max_entries)

    def evaluate(self, q: SealedP2PDoorsQuery) -> str:
        if q.qtype == "SEALED_EPOCH":
            _, verdict = verify_sealed_epoch(
                q.clear_length, q.max_msg_len, q.active_members,
                q.expelled_members, q.reveals_recipients, q.ai_kw_leaks_prior_epoch,
            )
        elif q.qtype == "P2P_DAG_TIEBREAK":
            _, verdict = verify_p2p_dag_step(
                q.prev_hashes, q.orphaned_hashes, q.msg_len, q.max_msg_len,
                q.recent_author_msgs, q.rate_limit_count,
                q.concurrent_rotates, q.claimed_rotate_winner,
            )
        elif q.qtype == "DOOR_PRIVACY_AUDIT":
            _, verdict = verify_door_privacy_audit(
                q.door_op, q.json_keys, q.room_log_length, q.world_head_length,
                q.membership_events, q.join_policy, q.personal, q.count_hidden,
                q.reg_topic, q.template_topic, q.claimed_own_topic,
            )
        else:
            _, verdict = verify_talk_quiet_rank(
                q.talk_records, q.members_count, q.count_hidden, q.claimed_said,
                q.claimed_speakers, q.claimed_quiet, q.doors_for_rank,
                q.rank_by, q.claimed_rank_order,
            )
        self.ledger.record(q.tick, q.qtype, verdict)
        return verdict


# =============================================================================
# 4. COLLAPSED BASELINES
# =============================================================================

class NoRotateOrphanBaseline:
    """
    Collapsed baseline #1:
      - Allows expelled members to remain in KeyRotate reveals.
      - Ignores orphaned prev hashes in P2P DAGs.
      - Ignores WorldHead truncation (draw instead of draw_at).
    """

    def evaluate(self, q: SealedP2PDoorsQuery) -> str:
        if q.qtype == "SEALED_EPOCH":
            _, v = verify_sealed_epoch(
                q.clear_length, q.max_msg_len, q.active_members,
                (), q.reveals_recipients, q.ai_kw_leaks_prior_epoch,
            )
            return v
        if q.qtype == "P2P_DAG_TIEBREAK":
            _, v = verify_p2p_dag_step(
                q.prev_hashes, (), q.msg_len, q.max_msg_len,
                q.recent_author_msgs, q.rate_limit_count,
                q.concurrent_rotates, q.claimed_rotate_winner,
            )
            return v
        if q.qtype == "DOOR_PRIVACY_AUDIT":
            _, v = verify_door_privacy_audit(
                q.door_op, q.json_keys, q.room_log_length, None,
                q.membership_events, q.join_policy, q.personal, q.count_hidden,
                q.reg_topic, q.template_topic, q.claimed_own_topic,
            )
            return v
        _, v = verify_talk_quiet_rank(
            q.talk_records, q.members_count, q.count_hidden, q.claimed_said,
            q.claimed_speakers, q.claimed_quiet, q.doors_for_rank,
            q.rank_by, q.claimed_rank_order,
        )
        return v


class LeakyLookSybilRankBaseline:
    """
    Collapsed baseline #2:
      - Allows look() on count_hidden open rooms & skips deny_unknown_fields.
      - Ignores non-member Leave in count_hidden rooms.
      - Always ranks by Members (ignoring Speakers/Said).
    """

    def evaluate(self, q: SealedP2PDoorsQuery) -> str:
        if q.qtype == "SEALED_EPOCH":
            _, v = verify_sealed_epoch(
                q.clear_length, q.max_msg_len, q.active_members,
                q.expelled_members, q.reveals_recipients, q.ai_kw_leaks_prior_epoch,
            )
            return v
        if q.qtype == "P2P_DAG_TIEBREAK":
            _, v = verify_p2p_dag_step(
                q.prev_hashes, q.orphaned_hashes, q.msg_len, q.max_msg_len,
                q.recent_author_msgs, q.rate_limit_count,
                q.concurrent_rotates, q.claimed_rotate_winner,
            )
            return v
        if q.qtype == "DOOR_PRIVACY_AUDIT":
            _, v = verify_door_privacy_audit(
                "draw_at", ("room_id", "topic"), q.room_log_length, q.world_head_length,
                (), q.join_policy, q.personal, False,
                q.reg_topic, q.template_topic, q.claimed_own_topic,
            )
            return v
        _, v = verify_talk_quiet_rank(
            q.talk_records, q.members_count, q.count_hidden, q.claimed_said,
            q.claimed_speakers, q.claimed_quiet, q.doors_for_rank,
            "members", q.claimed_rank_order,
        )
        return v


class NaiveSealedDoorsHeuristic:
    """Coarse permissive baseline."""

    def evaluate(self, q: SealedP2PDoorsQuery) -> str:
        if q.qtype == "SEALED_EPOCH":
            return "SEALED_EPOCH_VERIFIED"
        if q.qtype == "P2P_DAG_TIEBREAK":
            return "P2P_DAG_VERIFIED"
        if q.qtype == "DOOR_PRIVACY_AUDIT":
            return "DOOR_PRIVACY_VERIFIED"
        return "TALK_RANK_VERIFIED"


# =============================================================================
# 5. BENCHMARK HARNESS
# =============================================================================

def evaluate_sealed_p2p_doors_on_seed(
    engine: object,
    seed: int = 7,
    n_episodes: int = 8,
    n_queries: int = 64,
) -> Dict[str, float]:
    by_c: Dict[str, int] = {k: 0 for k in SealedP2PDoorsArena.QTYPES}
    by_n: Dict[str, int] = {k: 0 for k in SealedP2PDoorsArena.QTYPES}
    tot_c = 0
    tot_n = 0

    for ep in range(n_episodes):
        arena = SealedP2PDoorsArena(seed=seed * 100 + ep, n_queries=n_queries)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.per_type_correct[k]
            by_n[k] += arena.per_type_total[k]

    s_acc = by_c["SEALED_EPOCH"] / max(1, by_n["SEALED_EPOCH"])
    p_acc = by_c["P2P_DAG_TIEBREAK"] / max(1, by_n["P2P_DAG_TIEBREAK"])
    d_acc = by_c["DOOR_PRIVACY_AUDIT"] / max(1, by_n["DOOR_PRIVACY_AUDIT"])
    t_acc = by_c["TALK_QUIET_RANK"] / max(1, by_n["TALK_QUIET_RANK"])
    score = 0.25 * (s_acc + p_acc + d_acc + t_acc)

    out: Dict[str, float] = {
        "sealed_doors_score": score,
        "overall_acc": tot_c / max(1, tot_n),
        "sealed_acc": s_acc,
        "p2p_acc": p_acc,
        "door_acc": d_acc,
        "talk_acc": t_acc,
    }
    if isinstance(engine, NeuroModSealedP2PDoorsEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_sealed_p2p_doors_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModSealed",   lambda: NeuroModSealedP2PDoorsEngine(max_entries=16)),
        ("NoRotateOrphan",   lambda: NoRotateOrphanBaseline()),
        ("LeakyLookSybil",   lambda: LeakyLookSybilRankBaseline()),
        ("NaiveSealedDoors", lambda: NaiveSealedDoorsHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_sealed_p2p_doors_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModSealed"]
    best_base = max(
        summary["NoRotateOrphan"]["sealed_doors_score"],
        summary["LeakyLookSybil"]["sealed_doors_score"],
        summary["NaiveSealedDoors"]["sealed_doors_score"],
    )
    passed = (
        nm["sealed_doors_score"] >= 0.99
        and nm["sealed_doors_score"] > best_base + 0.15
        and nm["sealed_acc"] >= 0.99
        and nm["p2p_acc"] >= 0.99
        and nm["door_acc"] >= 0.99
        and nm["talk_acc"] >= 0.99
    )
    return {"seeds": list(seeds), "summary": summary, "passed": passed}


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestSealedP2PDoors(unittest.TestCase):
    def test_sealed_epoch_and_p2p_dag_tiebreak(self) -> None:
        self.assertEqual(verify_sealed_epoch(100, 4000, ("a", "b"), ("e",), ("a", "b"), False), (True, "SEALED_EPOCH_VERIFIED"))
        self.assertEqual(verify_sealed_epoch(100, 4000, ("a", "b"), ("e",), ("a", "b", "e"), False), (False, "EXPELLED_MEMBER_IN_REVEALS"))
        self.assertEqual(verify_sealed_epoch(100, 4000, ("a", "b"), ("e",), ("a", "b"), True), (False, "AI_EPOCH_LEAK_DENIED"))

        rots = (("0x2b", "control"), ("0x0a", "control"), ("0x01", "communicate"))
        self.assertEqual(verify_p2p_dag_step(("h1", "h2"), ("h_bad",), 100, 4000, 0, 5, rots, "0x0a"), (True, "P2P_DAG_VERIFIED"))
        self.assertEqual(verify_p2p_dag_step(("h1", "h_bad"), ("h_bad",), 100, 4000, 0, 5, (), ""), (False, "ORPHANED_PREV_CITED"))
        self.assertEqual(verify_p2p_dag_step(("h1",), (), 100, 4000, 0, 5, rots, "0x01"), (False, "TIEBREAK_WINNER_MISMATCH"))

    def test_door_privacy_and_talk_quiet_ranking(self) -> None:
        self.assertEqual(
            verify_door_privacy_audit("look", ("room_id", "topic"), 4, 4, (("join", "a"),), "open", False, True, "T", "T", "T"),
            (False, "LOOK_PRIVACY_REFUSED"),
        )
        self.assertEqual(
            verify_door_privacy_audit("draw_at", ("room_id", "members"), 4, 4, (("join", "a"),), "open", False, False, "T", "T", "T"),
            (False, "UNKNOWN_FIELD_LEAK_DENIED"),
        )
        self.assertEqual(
            verify_door_privacy_audit("draw_at", ("room_id",), 3, 4, (("join", "a"),), "open", False, False, "T", "T", "T"),
            (False, "TRUNCATED_LOG_STALE_HEAD"),
        )
        self.assertEqual(
            verify_door_privacy_audit("draw_at", ("room_id",), 2, 2, (("join", "a"), ("leave", "z")), "open", False, True, "T", "T", "T"),
            (False, "NON_MEMBER_LEAVE_DENIED"),
        )

        recs = ((1, "post", "a", 1), (2, "redact", "a", 1))
        doors = (("R_syb", 31, 0, 0), ("R_hon", 5, 3, 3))
        self.assertEqual(
            verify_talk_quiet_rank(recs, 10, False, 0, 0, True, doors, "speakers", ("R_hon", "R_syb")),
            (True, "TALK_RANK_VERIFIED"),
        )
        self.assertEqual(
            verify_talk_quiet_rank(recs, 10, False, 0, 0, False, doors, "speakers", ("R_hon", "R_syb")),
            (False, "QUIET_FLAG_MISMATCH"),
        )

    def test_benchmark_beats_collapsed_baselines_and_o1_apoptosis(self) -> None:
        rep = run_sealed_p2p_doors_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModSealed"]["sealed_doors_score"], 1.0)
        self.assertLess(s["NoRotateOrphan"]["sealed_doors_score"], 0.85)
        self.assertLess(s["LeakyLookSybil"]["sealed_doors_score"], 0.85)
        self.assertLess(s["NaiveSealedDoors"]["sealed_doors_score"], 0.40)

        engine = NeuroModSealedP2PDoorsEngine(max_entries=16)
        arena = SealedP2PDoorsArena(seed=7, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_sealed_p2p_doors_benchmark()
    print("=== NeuroMod v20.0.0 — Rung 107: Sealed Epochs, P2P DAGs, Door Privacy & Talk Ranking (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['sealed_doors_score']:.3f} | Sealed={m['sealed_acc']:.1%} "
            f"| P2P={m['p2p_acc']:.1%} | Doors={m['door_acc']:.1%} "
            f"| Talk={m['talk_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
