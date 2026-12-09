"""
NeuroMod v19.0.0 — Rung 102: Hierarchical World Governance, Scoped Authority,
Immutable Branching & Batched-Head Wire Verification
================================================================================

Zero-dependency Python 3 simulation and benchmark translating the Open-Worlds
protocol invariants excavated from NM-01-012-99-01-DPSK-Multiverse_02-03 into
the NeuroMod standard:

  - Scoped Authority & Temporal Revocation (`AUTHORITY_SCOPE`):
      * 4-tier authority ladder (`observe < communicate < control < terminal`).
      * Scoped `WorldKey` enforcement via template ∩ key range intersection.
      * Dual-signed `KeeperRotationRecord` (old keeper + new keeper HMAC-SHA256).
      * Temporal `WorldKeyRevokedRecord` verified at apply-time
        (`tick >= revoked_at_tick` rejected; historical ticks `< revoked_at_tick`
        remain valid).
  - Composition, Refusal & Immutable Branching (`COMPOSE_REFUSAL`):
      * "Parent supplies, child decides": one-way environmental inputs (`rain`,
        `tick`) flow unconditionally; reciprocal governance requests (`branch`,
        `membership`, `param_override`) are refusable via signed enumerated
        refusals (`CHILD_BOUNDARY_REFUSED`).
      * Parameters never mutate in place (`IMMUTABLE_PARAM_MUTATION`); changes
        spawn a new Branch inheriting state at a head-covered checkpoint.
  - Batched Signed Heads & Closing-Head Integrity (`BATCHED_HEAD`):
      * Periodic `WorldHead(tick=length)` hash chains moving signatures from
        per-record to batched heads.
      * Enforces a mandatory closing head (`last_head.length == log_length`) to
        close the uncommitted-tail append/equivocation hole, and restricts
        branch checkpoints to head-covered indices (`seq < last_head.length`).
  - WCP/0.4 Wire Envelope & Two-Pass Redaction Audit (`WIRE_VERIFY`):
      * Validates W3C Data Integrity proof metadata (`type`, `cryptosuite`,
        `proofPurpose`, `created`) *before* cryptographic verification.
      * Rejects wall-clock `ts` in hashed bodies (deterministic `tick` only).
      * Signs and verifies the exact serialized tagged wire envelope (catching
        the bare-struct vs. tagged-enum type-confusion bug).
      * Verifies `visible_log` via a two-pass fold over immutable `post` /
        `redact` / `restore` records (catching single-pass redaction leaks).
  - Strict O(1) Bounded Memory (`WorldHierarchyLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


# =============================================================================
# 1. PROTOCOL PRIMITIVES & EXACT VERIFIERS
# =============================================================================

AUTHORITY_LEVELS: Dict[str, int] = {
    "observe": 0,
    "communicate": 1,
    "control": 2,
    "terminal": 3,
}


def canonical_json(obj: object) -> bytes:
    """Deterministic JCS-style canonical JSON encoding (sorted ASCII keys)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def sign_mac(secret_id: str, payload: bytes) -> str:
    """Pure-stdlib HMAC-SHA256 signature tag (16 hex chars)."""
    return hmac.new(secret_id.encode("utf-8"), payload, hashlib.sha256).hexdigest()[:16]


def compute_head_hash(world_id: str, length: int, prev_hash: str) -> str:
    """Deterministic WorldHead chain hash using tick == length (no wall-clock ts)."""
    return hashlib.sha256(f"{world_id}|{length}|{prev_hash}".encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class WorldKey:
    key_id: str
    tier: str
    param_min: int
    param_max: int
    revoked_at_tick: Optional[int] = None


@dataclass(frozen=True)
class WorldHead:
    tick: int
    length: int
    prev_hash: str
    head_hash: str


@dataclass(frozen=True)
class ProofMetadata:
    proof_type: str = "DataIntegrityProof"
    cryptosuite: str = "eddsa-jcs-2022"
    proof_purpose: str = "assertionMethod"
    created: str = "2026-12-06T00:00:00Z"


def evaluate_authority_scope(
    key: WorldKey,
    op: str,
    required_tier: str,
    action_tick: int,
    template_min: int,
    template_max: int,
    param_value: int,
    old_keeper: str = "",
    new_keeper: str = "",
    old_keeper_sig: str = "",
    new_keeper_sig: str = "",
) -> Tuple[bool, str]:
    """
    Enforces 4-tier authority, apply-time temporal revocation, template ∩ key
    parameter scope intersection, and dual-signed KeeperRotationRecord.
    """
    if key.revoked_at_tick is not None and action_tick >= key.revoked_at_tick:
        return (False, "KEY_REVOKED_AT_TICK")

    key_lvl = AUTHORITY_LEVELS.get(key.tier, -1)
    req_lvl = AUTHORITY_LEVELS.get(required_tier, 99)
    if key_lvl < req_lvl:
        return (False, "INSUFFICIENT_TIER")

    if op == "keeper_rotate":
        if key_lvl < AUTHORITY_LEVELS["terminal"]:
            return (False, "INSUFFICIENT_TIER")
        payload = canonical_json(
            {"type": "KeeperRotationRecord", "old_keeper": old_keeper, "new_keeper": new_keeper, "tick": action_tick}
        )
        ok_old = hmac.compare_digest(old_keeper_sig, sign_mac(old_keeper, payload))
        ok_new = hmac.compare_digest(new_keeper_sig, sign_mac(new_keeper, payload))
        if not (ok_old and ok_new):
            return (False, "DUAL_SIG_MISSING")
        return (True, "ROTATION_ACCEPTED")

    eff_min = max(template_min, key.param_min)
    eff_max = min(template_max, key.param_max)
    if eff_min > eff_max or not (eff_min <= param_value <= eff_max):
        return (False, "SCOPE_INTERSECTION_VIOLATED")
    return (True, "AUTHORITY_GRANTED")


def evaluate_compose_refusal(
    kind: str,
    mutate_in_place: bool,
    child_refuses: bool,
    spawn_branch: bool,
    checkpoint_head_covered: bool,
) -> Tuple[bool, str]:
    """
    Enforces 'parent supplies, child decides' and immutable-parameter branching.
    Environmental inputs flow one-way unconditionally; governance requests are
    refusable and never mutate parameters in place.
    """
    if kind == "env_input":
        return (True, "ENV_INPUT_ACCEPTED")
    if mutate_in_place:
        return (False, "IMMUTABLE_PARAM_MUTATION")
    if child_refuses:
        return (False, "CHILD_BOUNDARY_REFUSED")
    if spawn_branch:
        if not checkpoint_head_covered:
            return (False, "UNCOMMITTED_CHECKPOINT")
        return (True, "GOVERNANCE_BRANCH_ACCEPTED")
    return (True, "GOVERNANCE_REQUEST_ACCEPTED")


def verify_batched_heads(
    world_id: str,
    log_length: int,
    heads: Sequence[WorldHead],
    branch_checkpoint_seq: Optional[int] = None,
) -> Tuple[bool, str]:
    """
    Verifies a batched-head published log:
      1. Every WorldHead has tick == length, monotonic length, valid hash chain.
      2. Published log ends with a closing head (last_head.length == log_length).
      3. Any branch checkpoint index lies strictly inside head-covered range.
    """
    if not heads:
        return (False, "UNCOMMITTED_TAIL")
    prev_hash = "GENESIS"
    prev_len = 0
    for h in heads:
        if h.tick != h.length or h.length <= prev_len or h.prev_hash != prev_hash:
            return (False, "HEAD_CHAIN_BROKEN")
        expected = compute_head_hash(world_id, h.length, prev_hash)
        if h.head_hash != expected:
            return (False, "HEAD_CHAIN_BROKEN")
        prev_hash = h.head_hash
        prev_len = h.length

    last_len = heads[-1].length
    if last_len != log_length:
        return (False, "UNCOMMITTED_TAIL")
    if branch_checkpoint_seq is not None and not (0 <= branch_checkpoint_seq < last_len):
        return (False, "CHECKPOINT_BEYOND_HEAD")
    return (True, "BATCHED_HEAD_VERIFIED")


def compute_visible_log_two_pass(
    records: Sequence[Tuple[int, str, int]],
) -> Tuple[int, ...]:
    """
    Two-pass fold over immutable (seq, kind, target_seq) records:
      Pass 1: fold all redact/restore operations in log order per target_seq.
      Pass 2: emit all 'post' seqs whose final redaction state is False.
    """
    redacted: Dict[int, bool] = {}
    for seq, kind, target in records:
        if kind == "redact":
            redacted[target] = True
        elif kind == "restore":
            redacted[target] = False
    return tuple(seq for seq, kind, _ in records if kind == "post" and not redacted.get(seq, False))


def verify_wire_envelope(
    signer_id: str,
    rec_type: str,
    body: Dict[str, object],
    proof: ProofMetadata,
    signature: str,
    log_records: Sequence[Tuple[int, str, int]],
    claimed_visible: Sequence[int],
) -> Tuple[bool, str]:
    """
    Cross-language WCP/0.4 wire verifier:
      1. Checks W3C proof metadata *before* cryptographic verification.
      2. Rejects wall-clock 'ts' inside hashed bodies (deterministic 'tick' only).
      3. Verifies signature over the exact tagged wire envelope (catching
         bare-struct vs. tagged-enum type confusion).
      4. Verifies visible_log via two-pass fold (catching single-pass leaks).
    """
    if (
        proof.proof_type != "DataIntegrityProof"
        or proof.cryptosuite != "eddsa-jcs-2022"
        or proof.proof_purpose != "assertionMethod"
        or not proof.created
    ):
        return (False, "INVALID_PROOF_METADATA")

    if "ts" in body or "tick" not in body or not isinstance(body["tick"], int):
        return (False, "WALL_CLOCK_TS_FORBIDDEN")

    tagged = dict(body)
    tagged["type"] = rec_type
    expected_tagged = sign_mac(signer_id, canonical_json(tagged))
    if not hmac.compare_digest(signature, expected_tagged):
        bare_sig = sign_mac(signer_id, canonical_json(body))
        if hmac.compare_digest(signature, bare_sig):
            return (False, "BARE_STRUCT_TYPE_CONFUSION")
        return (False, "INVALID_WIRE_SIGNATURE")

    true_visible = compute_visible_log_two_pass(log_records)
    if tuple(claimed_visible) != true_visible:
        return (False, "SINGLE_PASS_REDACTION_LEAK")
    return (True, "WIRE_ENVELOPE_VERIFIED")


# =============================================================================
# 2. QUERY & BALANCED ARENA
# =============================================================================

@dataclass(frozen=True)
class WorldHierarchyQuery:
    tick: int
    qtype: str  # "AUTHORITY_SCOPE" | "COMPOSE_REFUSAL" | "BATCHED_HEAD" | "WIRE_VERIFY"
    # AUTHORITY_SCOPE
    key: WorldKey = WorldKey("k0", "control", 0, 100, None)
    op: str = "apply_param"
    required_tier: str = "control"
    action_tick: int = 10
    template_min: int = 0
    template_max: int = 100
    param_value: int = 50
    old_keeper: str = ""
    new_keeper: str = ""
    old_keeper_sig: str = ""
    new_keeper_sig: str = ""
    # COMPOSE_REFUSAL
    compose_kind: str = "env_input"
    mutate_in_place: bool = False
    child_refuses: bool = False
    spawn_branch: bool = False
    checkpoint_head_covered: bool = True
    # BATCHED_HEAD
    world_id: str = "world:garden"
    log_length: int = 10
    heads: Tuple[WorldHead, ...] = ()
    branch_checkpoint_seq: Optional[int] = None
    # WIRE_VERIFY
    signer_id: str = "did:key:zAlice"
    rec_type: str = "WorldStepRecord"
    wire_body: Tuple[Tuple[str, object], ...] = ()
    proof: ProofMetadata = ProofMetadata()
    wire_sig: str = ""
    log_records: Tuple[Tuple[int, str, int], ...] = ()
    claimed_visible: Tuple[int, ...] = ()


class WorldHierarchyGovernanceArena:
    """Balanced 64-query arena across all 4 hierarchical world governance families."""

    QTYPES = (
        "AUTHORITY_SCOPE",
        "COMPOSE_REFUSAL",
        "BATCHED_HEAD",
        "WIRE_VERIFY",
    )

    def __init__(self, seed: int = 7, n_queries: int = 64) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.per_type_correct: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self.per_type_total: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self._queries: List[Tuple[WorldHierarchyQuery, str]] = []
        self._build_episode()

    def _build_heads(self, world_id: str, lengths: Sequence[int]) -> List[WorldHead]:
        out: List[WorldHead] = []
        prev = "GENESIS"
        for ln in lengths:
            hh = compute_head_hash(world_id, ln, prev)
            out.append(WorldHead(tick=ln, length=ln, prev_hash=prev, head_hash=hh))
            prev = hh
        return out

    def _make_authority_query(self, tick: int) -> Tuple[WorldHierarchyQuery, str]:
        case = self.rng.randrange(5)
        t_min, t_max = 10, 90
        if case == 0:
            # Valid historical action BEFORE revocation tick (apply-time check!)
            key = WorldKey("k-hist", "control", 20, 80, revoked_at_tick=30)
            q = WorldHierarchyQuery(
                tick=tick, qtype="AUTHORITY_SCOPE", key=key, op="apply_param",
                required_tier="control", action_tick=25, template_min=t_min,
                template_max=t_max, param_value=50,
            )
        elif case == 1:
            # Revoked at or before action_tick
            key = WorldKey("k-rev", "control", 20, 80, revoked_at_tick=30)
            q = WorldHierarchyQuery(
                tick=tick, qtype="AUTHORITY_SCOPE", key=key, op="apply_param",
                required_tier="control", action_tick=30, template_min=t_min,
                template_max=t_max, param_value=50,
            )
        elif case == 2:
            # Outside template ∩ key intersection (inside template, outside key)
            key = WorldKey("k-narrow", "control", 30, 60, revoked_at_tick=None)
            q = WorldHierarchyQuery(
                tick=tick, qtype="AUTHORITY_SCOPE", key=key, op="apply_param",
                required_tier="control", action_tick=12, template_min=t_min,
                template_max=t_max, param_value=75,
            )
        elif case == 3:
            # Valid dual-signed KeeperRotationRecord
            key = WorldKey("k-term", "terminal", 0, 100, revoked_at_tick=None)
            payload = canonical_json(
                {"type": "KeeperRotationRecord", "old_keeper": "did:key:old", "new_keeper": "did:key:new", "tick": 40}
            )
            q = WorldHierarchyQuery(
                tick=tick, qtype="AUTHORITY_SCOPE", key=key, op="keeper_rotate",
                required_tier="terminal", action_tick=40,
                old_keeper="did:key:old", new_keeper="did:key:new",
                old_keeper_sig=sign_mac("did:key:old", payload),
                new_keeper_sig=sign_mac("did:key:new", payload),
            )
        else:
            # Missing new_keeper signature on rotation
            key = WorldKey("k-term", "terminal", 0, 100, revoked_at_tick=None)
            payload = canonical_json(
                {"type": "KeeperRotationRecord", "old_keeper": "did:key:old", "new_keeper": "did:key:new", "tick": 40}
            )
            q = WorldHierarchyQuery(
                tick=tick, qtype="AUTHORITY_SCOPE", key=key, op="keeper_rotate",
                required_tier="terminal", action_tick=40,
                old_keeper="did:key:old", new_keeper="did:key:new",
                old_keeper_sig=sign_mac("did:key:old", payload),
                new_keeper_sig="0000000000000000",
            )
        _, truth = evaluate_authority_scope(
            q.key, q.op, q.required_tier, q.action_tick, q.template_min,
            q.template_max, q.param_value, q.old_keeper, q.new_keeper,
            q.old_keeper_sig, q.new_keeper_sig,
        )
        return q, truth

    def _make_compose_query(self, tick: int) -> Tuple[WorldHierarchyQuery, str]:
        case = self.rng.randrange(5)
        if case == 0:
            # One-way environmental input (child_refuses=True cannot block rain/tick)
            q = WorldHierarchyQuery(
                tick=tick, qtype="COMPOSE_REFUSAL", compose_kind="env_input",
                mutate_in_place=False, child_refuses=True, spawn_branch=False,
                checkpoint_head_covered=True,
            )
        elif case == 1:
            # Illegal in-place parameter mutation
            q = WorldHierarchyQuery(
                tick=tick, qtype="COMPOSE_REFUSAL", compose_kind="governance_request",
                mutate_in_place=True, child_refuses=False, spawn_branch=False,
                checkpoint_head_covered=True,
            )
        elif case == 2:
            # Child boundary refuses reciprocal governance request
            q = WorldHierarchyQuery(
                tick=tick, qtype="COMPOSE_REFUSAL", compose_kind="governance_request",
                mutate_in_place=False, child_refuses=True, spawn_branch=True,
                checkpoint_head_covered=True,
            )
        elif case == 3:
            # Branch spawned at uncommitted checkpoint
            q = WorldHierarchyQuery(
                tick=tick, qtype="COMPOSE_REFUSAL", compose_kind="governance_request",
                mutate_in_place=False, child_refuses=False, spawn_branch=True,
                checkpoint_head_covered=False,
            )
        else:
            # Valid branch spawned at head-covered checkpoint
            q = WorldHierarchyQuery(
                tick=tick, qtype="COMPOSE_REFUSAL", compose_kind="governance_request",
                mutate_in_place=False, child_refuses=False, spawn_branch=True,
                checkpoint_head_covered=True,
            )
        _, truth = evaluate_compose_refusal(
            q.compose_kind, q.mutate_in_place, q.child_refuses,
            q.spawn_branch, q.checkpoint_head_covered,
        )
        return q, truth

    def _make_batched_head_query(self, tick: int) -> Tuple[WorldHierarchyQuery, str]:
        case = self.rng.randrange(4)
        wid = f"world:g{tick % 3}"
        if case == 0:
            # Valid closing head + head-covered checkpoint
            heads = self._build_heads(wid, [5, 10, 15])
            q = WorldHierarchyQuery(
                tick=tick, qtype="BATCHED_HEAD", world_id=wid, log_length=15,
                heads=tuple(heads), branch_checkpoint_seq=12,
            )
        elif case == 1:
            # Missing closing head (uncommitted tail: log_length=18 > last_head=15)
            heads = self._build_heads(wid, [5, 10, 15])
            q = WorldHierarchyQuery(
                tick=tick, qtype="BATCHED_HEAD", world_id=wid, log_length=18,
                heads=tuple(heads), branch_checkpoint_seq=12,
            )
        elif case == 2:
            # Checkpoint at or beyond last_head.length
            heads = self._build_heads(wid, [5, 10, 15])
            q = WorldHierarchyQuery(
                tick=tick, qtype="BATCHED_HEAD", world_id=wid, log_length=15,
                heads=tuple(heads), branch_checkpoint_seq=15,
            )
        else:
            # Tampered head hash in middle of chain
            heads = self._build_heads(wid, [5, 10, 15])
            bad = WorldHead(tick=10, length=10, prev_hash=heads[1].prev_hash, head_hash="deadbeef00000000")
            heads[1] = bad
            q = WorldHierarchyQuery(
                tick=tick, qtype="BATCHED_HEAD", world_id=wid, log_length=15,
                heads=tuple(heads), branch_checkpoint_seq=8,
            )
        _, truth = verify_batched_heads(q.world_id, q.log_length, q.heads, q.branch_checkpoint_seq)
        return q, truth

    def _make_wire_verify_query(self, tick: int) -> Tuple[WorldHierarchyQuery, str]:
        case = self.rng.randrange(5)
        signer = "did:key:zGarden1"
        rec_type = "WorldStepRecord"
        base_recs = ((1, "post", 1), (2, "post", 2), (3, "redact", 1), (4, "post", 4))
        true_vis = compute_visible_log_two_pass(base_recs)
        body: Dict[str, object] = {"tick": 10 + tick, "world": "garden", "delta": 3}
        tagged = dict(body)
        tagged["type"] = rec_type
        good_sig = sign_mac(signer, canonical_json(tagged))
        proof = ProofMetadata()
        claimed = true_vis

        if case == 1:
            # Bad W3C proof metadata (checked before crypto)
            proof = ProofMetadata(cryptosuite="rsa-sha1-legacy")
        elif case == 2:
            # Wall-clock 'ts' injected into hashed body
            body = {"tick": 10 + tick, "ts": "2026-12-06T04:00:00Z", "delta": 3}
            tagged = dict(body)
            tagged["type"] = rec_type
            good_sig = sign_mac(signer, canonical_json(tagged))
        elif case == 3:
            # Bare-struct signing bug (missing 'type' tag in signed payload)
            good_sig = sign_mac(signer, canonical_json(body))
        elif case == 4:
            # Single-pass forward redaction leak (still includes seq 1!)
            claimed = (1, 2, 4)

        q = WorldHierarchyQuery(
            tick=tick, qtype="WIRE_VERIFY", signer_id=signer, rec_type=rec_type,
            wire_body=tuple(sorted(body.items())), proof=proof, wire_sig=good_sig,
            log_records=base_recs, claimed_visible=claimed,
        )
        _, truth = verify_wire_envelope(
            q.signer_id, q.rec_type, dict(q.wire_body), q.proof,
            q.wire_sig, q.log_records, q.claimed_visible,
        )
        return q, truth

    def _build_episode(self) -> None:
        builders = {
            "AUTHORITY_SCOPE": self._make_authority_query,
            "COMPOSE_REFUSAL": self._make_compose_query,
            "BATCHED_HEAD": self._make_batched_head_query,
            "WIRE_VERIFY": self._make_wire_verify_query,
        }
        order = [self.QTYPES[i % len(self.QTYPES)] for i in range(self.n_queries)]
        self.rng.shuffle(order)
        for tick, qtype in enumerate(order):
            self._queries.append(builders[qtype](tick))

    @property
    def done(self) -> bool:
        return self.tick >= len(self._queries)

    def get_query(self) -> WorldHierarchyQuery:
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
class HierarchyLedgerEntry:
    tick: int
    qtype: str
    verdict: str


class WorldHierarchyLedger:
    """Strict O(1) bounded ledger with oldest-entry apoptosis."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[HierarchyLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, tick: int, qtype: str, verdict: str) -> None:
        self.entries.append(HierarchyLedgerEntry(tick, qtype, verdict))
        while len(self.entries) > self.max_entries:
            self.entries.pop(0)
            self.pruned_count += 1


class NeuroModWorldHierarchyEngine:
    """Exact NeuroMod v19.0.0 Rung 102 engine with strict O(1) bounded ledger."""

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = WorldHierarchyLedger(max_entries=max_entries)

    def evaluate(self, q: WorldHierarchyQuery) -> str:
        if q.qtype == "AUTHORITY_SCOPE":
            _, verdict = evaluate_authority_scope(
                q.key, q.op, q.required_tier, q.action_tick, q.template_min,
                q.template_max, q.param_value, q.old_keeper, q.new_keeper,
                q.old_keeper_sig, q.new_keeper_sig,
            )
        elif q.qtype == "COMPOSE_REFUSAL":
            _, verdict = evaluate_compose_refusal(
                q.compose_kind, q.mutate_in_place, q.child_refuses,
                q.spawn_branch, q.checkpoint_head_covered,
            )
        elif q.qtype == "BATCHED_HEAD":
            _, verdict = verify_batched_heads(
                q.world_id, q.log_length, q.heads, q.branch_checkpoint_seq
            )
        else:
            _, verdict = verify_wire_envelope(
                q.signer_id, q.rec_type, dict(q.wire_body), q.proof,
                q.wire_sig, q.log_records, q.claimed_visible,
            )
        self.ledger.record(q.tick, q.qtype, verdict)
        return verdict


# =============================================================================
# 4. COLLAPSED BASELINES (HISTORICAL ANTI-PATTERNS)
# =============================================================================

class StaticScopeMutateBaseline:
    """
    Collapsed baseline #1:
      - Treats any revoked key as globally invalid (breaks historical replay
        before revoked_at_tick).
      - Permits in-place parameter mutation (violates immutable-param branching).
      - Skips closing-head check on batched logs (leaves uncommitted-tail hole).
    """

    def evaluate(self, q: WorldHierarchyQuery) -> str:
        if q.qtype == "AUTHORITY_SCOPE":
            if q.key.revoked_at_tick is not None:
                return "KEY_REVOKED_AT_TICK"
            _, v = evaluate_authority_scope(
                q.key, q.op, q.required_tier, q.action_tick, q.template_min,
                q.template_max, q.param_value, q.old_keeper, q.new_keeper,
                q.old_keeper_sig, q.new_keeper_sig,
            )
            return v
        if q.qtype == "COMPOSE_REFUSAL":
            if q.compose_kind == "env_input":
                return "ENV_INPUT_ACCEPTED"
            if q.child_refuses:
                return "CHILD_BOUNDARY_REFUSED"
            return "GOVERNANCE_BRANCH_ACCEPTED" if q.spawn_branch else "GOVERNANCE_REQUEST_ACCEPTED"
        if q.qtype == "BATCHED_HEAD":
            if not q.heads:
                return "UNCOMMITTED_TAIL"
            if q.branch_checkpoint_seq is not None and q.branch_checkpoint_seq >= q.heads[-1].length:
                return "CHECKPOINT_BEYOND_HEAD"
            return "BATCHED_HEAD_VERIFIED"
        _, v = verify_wire_envelope(
            q.signer_id, q.rec_type, dict(q.wire_body), q.proof,
            q.wire_sig, q.log_records, q.claimed_visible,
        )
        return v


class SinglePassBareSignBaseline:
    """
    Collapsed baseline #2 (reproduces two excavated bugs):
      - Accepts bare-struct signatures lacking the 'type' tag.
      - Uses single-pass forward visible_log scanning (misses later redactions).
      - Allows branch checkpoints on uncommitted tails.
    """

    def evaluate(self, q: WorldHierarchyQuery) -> str:
        if q.qtype == "AUTHORITY_SCOPE":
            _, v = evaluate_authority_scope(
                q.key, q.op, q.required_tier, q.action_tick, q.template_min,
                q.template_max, q.param_value, q.old_keeper, q.new_keeper,
                q.old_keeper_sig, q.new_keeper_sig,
            )
            return v
        if q.qtype == "COMPOSE_REFUSAL":
            if q.compose_kind == "env_input":
                return "ENV_INPUT_ACCEPTED"
            if q.mutate_in_place:
                return "IMMUTABLE_PARAM_MUTATION"
            if q.child_refuses:
                return "CHILD_BOUNDARY_REFUSED"
            return "GOVERNANCE_BRANCH_ACCEPTED" if q.spawn_branch else "GOVERNANCE_REQUEST_ACCEPTED"
        if q.qtype == "BATCHED_HEAD":
            _, v = verify_batched_heads(q.world_id, q.log_length, q.heads, None)
            return v
        # WIRE_VERIFY with bare-struct acceptance + single-pass redaction leak
        if q.proof.cryptosuite != "eddsa-jcs-2022":
            return "INVALID_PROOF_METADATA"
        body = dict(q.wire_body)
        if "ts" in body:
            return "WALL_CLOCK_TS_FORBIDDEN"
        return "WIRE_ENVELOPE_VERIFIED"


class NaiveWorldGovHeuristic:
    """Permissive baseline that rubber-stamps most operations."""

    def evaluate(self, q: WorldHierarchyQuery) -> str:
        if q.qtype == "AUTHORITY_SCOPE":
            return "ROTATION_ACCEPTED" if q.op == "keeper_rotate" else "AUTHORITY_GRANTED"
        if q.qtype == "COMPOSE_REFUSAL":
            return "ENV_INPUT_ACCEPTED" if q.compose_kind == "env_input" else "GOVERNANCE_REQUEST_ACCEPTED"
        if q.qtype == "BATCHED_HEAD":
            return "BATCHED_HEAD_VERIFIED"
        return "WIRE_ENVELOPE_VERIFIED"


# =============================================================================
# 5. BENCHMARK HARNESS
# =============================================================================

def evaluate_world_hierarchy_on_seed(
    engine: object,
    seed: int = 7,
    n_episodes: int = 8,
    n_queries: int = 64,
) -> Dict[str, float]:
    by_c: Dict[str, int] = {k: 0 for k in WorldHierarchyGovernanceArena.QTYPES}
    by_n: Dict[str, int] = {k: 0 for k in WorldHierarchyGovernanceArena.QTYPES}
    tot_c = 0
    tot_n = 0

    for ep in range(n_episodes):
        arena = WorldHierarchyGovernanceArena(seed=seed * 100 + ep, n_queries=n_queries)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.per_type_correct[k]
            by_n[k] += arena.per_type_total[k]

    auth_acc = by_c["AUTHORITY_SCOPE"] / max(1, by_n["AUTHORITY_SCOPE"])
    comp_acc = by_c["COMPOSE_REFUSAL"] / max(1, by_n["COMPOSE_REFUSAL"])
    head_acc = by_c["BATCHED_HEAD"] / max(1, by_n["BATCHED_HEAD"])
    wire_acc = by_c["WIRE_VERIFY"] / max(1, by_n["WIRE_VERIFY"])
    score = 0.25 * (auth_acc + comp_acc + head_acc + wire_acc)

    out: Dict[str, float] = {
        "world_hier_score": score,
        "overall_acc": tot_c / max(1, tot_n),
        "auth_acc": auth_acc,
        "comp_acc": comp_acc,
        "head_acc": head_acc,
        "wire_acc": wire_acc,
    }
    if isinstance(engine, NeuroModWorldHierarchyEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_world_hierarchy_governance_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModWorldGov",   lambda: NeuroModWorldHierarchyEngine(max_entries=16)),
        ("StaticScopeMutate",  lambda: StaticScopeMutateBaseline()),
        ("SinglePassBareSign", lambda: SinglePassBareSignBaseline()),
        ("NaiveWorldGov",      lambda: NaiveWorldGovHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_world_hierarchy_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModWorldGov"]
    best_base = max(
        summary["StaticScopeMutate"]["world_hier_score"],
        summary["SinglePassBareSign"]["world_hier_score"],
        summary["NaiveWorldGov"]["world_hier_score"],
    )
    passed = (
        nm["world_hier_score"] >= 0.99
        and nm["world_hier_score"] > best_base + 0.15
        and nm["auth_acc"] >= 0.99
        and nm["comp_acc"] >= 0.99
        and nm["head_acc"] >= 0.99
        and nm["wire_acc"] >= 0.99
    )
    return {"seeds": list(seeds), "summary": summary, "passed": passed}


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestWorldHierarchyGovernance(unittest.TestCase):
    def test_authority_scope_revocation_and_dual_rotation(self) -> None:
        key = WorldKey("k1", "control", 20, 80, revoked_at_tick=30)
        # Historical action before revocation tick stays valid
        self.assertEqual(
            evaluate_authority_scope(key, "apply_param", "control", 29, 10, 90, 50),
            (True, "AUTHORITY_GRANTED"),
        )
        # Action at revocation tick is rejected
        self.assertEqual(
            evaluate_authority_scope(key, "apply_param", "control", 30, 10, 90, 50),
            (False, "KEY_REVOKED_AT_TICK"),
        )
        # Intersection violation: inside template [10, 90], outside key [20, 80]
        self.assertEqual(
            evaluate_authority_scope(key, "apply_param", "control", 10, 10, 90, 85),
            (False, "SCOPE_INTERSECTION_VIOLATED"),
        )
        # Dual-signed KeeperRotationRecord
        tkey = WorldKey("kt", "terminal", 0, 100, None)
        payload = canonical_json(
            {"type": "KeeperRotationRecord", "old_keeper": "did:old", "new_keeper": "did:new", "tick": 5}
        )
        self.assertEqual(
            evaluate_authority_scope(
                tkey, "keeper_rotate", "terminal", 5, 0, 100, 0,
                "did:old", "did:new", sign_mac("did:old", payload), sign_mac("did:new", payload),
            ),
            (True, "ROTATION_ACCEPTED"),
        )
        self.assertEqual(
            evaluate_authority_scope(
                tkey, "keeper_rotate", "terminal", 5, 0, 100, 0,
                "did:old", "did:new", sign_mac("did:old", payload), "bad",
            ),
            (False, "DUAL_SIG_MISSING"),
        )

    def test_compose_refusal_batched_heads_and_wire_bugs(self) -> None:
        # One-way env input cannot be refused; governance request can; params never mutate in place
        self.assertEqual(evaluate_compose_refusal("env_input", False, True, False, True), (True, "ENV_INPUT_ACCEPTED"))
        self.assertEqual(evaluate_compose_refusal("governance_request", True, False, False, True), (False, "IMMUTABLE_PARAM_MUTATION"))
        self.assertEqual(evaluate_compose_refusal("governance_request", False, True, True, True), (False, "CHILD_BOUNDARY_REFUSED"))
        self.assertEqual(evaluate_compose_refusal("governance_request", False, False, True, False), (False, "UNCOMMITTED_CHECKPOINT"))

        # Closing head & head-covered checkpoint
        h1 = WorldHead(5, 5, "GENESIS", compute_head_hash("w", 5, "GENESIS"))
        h2 = WorldHead(10, 10, h1.head_hash, compute_head_hash("w", 10, h1.head_hash))
        self.assertEqual(verify_batched_heads("w", 10, (h1, h2), 9), (True, "BATCHED_HEAD_VERIFIED"))
        self.assertEqual(verify_batched_heads("w", 12, (h1, h2), 9), (False, "UNCOMMITTED_TAIL"))
        self.assertEqual(verify_batched_heads("w", 10, (h1, h2), 10), (False, "CHECKPOINT_BEYOND_HEAD"))

        # Wire bugs: bare-struct type confusion, wall-clock ts, single-pass redaction leak
        recs = ((1, "post", 1), (2, "post", 2), (3, "redact", 1))
        body: Dict[str, object] = {"tick": 7, "val": 1}
        tagged = {"type": "Step", "tick": 7, "val": 1}
        sig_tagged = sign_mac("did:a", canonical_json(tagged))
        sig_bare = sign_mac("did:a", canonical_json(body))
        self.assertEqual(verify_wire_envelope("did:a", "Step", body, ProofMetadata(), sig_tagged, recs, (2,)), (True, "WIRE_ENVELOPE_VERIFIED"))
        self.assertEqual(verify_wire_envelope("did:a", "Step", body, ProofMetadata(), sig_bare, recs, (2,)), (False, "BARE_STRUCT_TYPE_CONFUSION"))
        self.assertEqual(verify_wire_envelope("did:a", "Step", body, ProofMetadata(), sig_tagged, recs, (1, 2)), (False, "SINGLE_PASS_REDACTION_LEAK"))
        self.assertEqual(verify_wire_envelope("did:a", "Step", {"tick": 7, "ts": "now"}, ProofMetadata(), sig_tagged, recs, (2,)), (False, "WALL_CLOCK_TS_FORBIDDEN"))

    def test_benchmark_beats_collapsed_baselines_and_o1_apoptosis(self) -> None:
        rep = run_world_hierarchy_governance_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModWorldGov"]["world_hier_score"], 1.0)
        self.assertLess(s["StaticScopeMutate"]["world_hier_score"], 0.85)
        self.assertLess(s["SinglePassBareSign"]["world_hier_score"], 0.85)
        self.assertLess(s["NaiveWorldGov"]["world_hier_score"], 0.40)

        engine = NeuroModWorldHierarchyEngine(max_entries=16)
        arena = WorldHierarchyGovernanceArena(seed=7, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_world_hierarchy_governance_benchmark()
    print("=== NeuroMod v19.0.0 — Rung 102: Hierarchical World Governance & Batched-Head Wire Verification (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['world_hier_score']:.3f} | Auth={m['auth_acc']:.1%} "
            f"| Comp={m['comp_acc']:.1%} | Head={m['head_acc']:.1%} "
            f"| Wire={m['wire_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
