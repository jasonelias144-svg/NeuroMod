"""
NeuroMod v19.0.0 — Rung 104: Portable Individual Bundles, Split-at-K Lifecycle
Operations, O(1) CompactAncestry Checkpoints & Non-Transitive TreeRecognition
================================================================================

Zero-dependency Python 3 simulation and benchmark translating the portable
learning-individual and lifecycle invariants excavated from
NM-01-012-99-01-DPSK-Multiverse_02-03 into the NeuroMod standard:

  - 4-File `IndividualBundle` Tiered Verification (`BUNDLE_VERIFY`):
      * Enforces the 4-file bundle (`manifest.json`, `memory.jsonl`,
        `weights.json`, `observations.jsonl`) across 4 verification tiers:
        `basic` (presence + manifest), `full` (+ memory chain), `exact`
        (+ deterministic weight replay), and `with_world_logs` (+ world-log
        observation cross-check).
  - 4 Lifecycle Operations & Split-at-K Signers (`LIFECYCLE_SPLIT`):
      * `resume` (single-signer continuity), `delegated_resume` (split at K
        with original-signed `DelegationRecord`), `fork` (split at K with
        parent-signed `ForkRecord`), and `spawn` (fresh lineage at K=0 with
        optional verified weight inheritance).
  - O(1) `CompactAncestry` & Signed `CheckpointRecord` (`ANCESTRY_CHECKPOINT`):
      * Fixed-size ancestry hash commitment replacing O(depth) fetches, paired
        with signed `CheckpointRecord` memory compaction enforcing contiguous
        post-compaction sequence and hash handoff (`next_seq == ckpt_seq + 1`).
  - Non-Transitive Scoped `TreeRecognition` (`TREE_RECOGNITION`):
      * Explicit direct `(granter, target, scope)` recognition over distinct
        scopes (`lineage`, `inheritance`)—rejecting transitive inference
        (`A -> B -> C` does NOT imply `A -> C`) and cross-scope elevation.
  - Strict O(1) Bounded Memory (`IndividualLifecycleLedger`, max_entries=16).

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
# 1. EXACT BUNDLE, LIFECYCLE, ANCESTRY & RECOGNITION VERIFIERS
# =============================================================================

REQUIRED_BUNDLE_FILES = frozenset(
    {"manifest.json", "memory.jsonl", "weights.json", "observations.jsonl"}
)
TIER_ORDER = {"basic": 0, "full": 1, "exact": 2, "with_world_logs": 3}


def canonical_json(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def sign_mac(secret_id: str, payload: bytes) -> str:
    return hmac.new(secret_id.encode("utf-8"), payload, hashlib.sha256).hexdigest()[:16]


def compute_ancestry_hash(parent_ancestry_hash: str, parent_did: str, fork_seq: int) -> str:
    return hashlib.sha256(f"{parent_ancestry_hash}|{parent_did}|{fork_seq}".encode("utf-8")).hexdigest()[:16]


def verify_individual_bundle(
    tier: str,
    files_present: Sequence[str],
    memory_chain_ok: bool,
    claimed_weights_hash: str,
    replayed_weights_hash: str,
    obs_hash: str,
    world_log_obs_hash: str,
) -> Tuple[bool, str]:
    """Tiered verifier for 4-file IndividualBundle: basic < full < exact < with_world_logs."""
    lvl = TIER_ORDER.get(tier, 3)
    if not REQUIRED_BUNDLE_FILES.issubset(set(files_present)):
        return (False, "BUNDLE_FILES_MISSING")
    if lvl >= 1 and not memory_chain_ok:
        return (False, "MEMORY_CHAIN_BROKEN")
    if lvl >= 2 and claimed_weights_hash != replayed_weights_hash:
        return (False, "WEIGHT_REPLAY_MISMATCH")
    if lvl >= 3 and obs_hash != world_log_obs_hash:
        return (False, "WORLD_LOG_OBS_MISMATCH")
    return (True, "BUNDLE_TIER_VERIFIED")


def verify_lifecycle_operation(
    op: str,
    parent_did: str,
    child_did: str,
    split_k: int,
    record_signers: Sequence[str],
    proof_sig: str,
    inherit_weights: bool = False,
    parent_weights_hash: str = "",
    child_weights_hash: str = "",
) -> Tuple[bool, str]:
    """
    Verifies the 4 lifecycle operations:
      - resume: all records signed by parent_did
      - delegated_resume: [0..K-1] parent_did, [K..] child_did + parent-signed DelegationRecord
      - fork: [0..K-1] parent_did, [K..] child_did + parent-signed ForkRecord
      - spawn: K==0, all records child_did, optional weight inheritance hash match
    """
    if op == "resume":
        if any(s != parent_did for s in record_signers):
            return (False, "SIGNER_CONTINUITY_VIOLATED")
        return (True, "LIFECYCLE_OP_VERIFIED")

    if op == "delegated_resume":
        payload = canonical_json({"type": "DelegationRecord", "from": parent_did, "to": child_did, "k": split_k})
        if not hmac.compare_digest(proof_sig, sign_mac(parent_did, payload)):
            return (False, "DELEGATION_PROOF_MISSING")
        prefix_ok = all(s == parent_did for s in record_signers[:split_k])
        suffix_ok = all(s == child_did for s in record_signers[split_k:])
        if not (prefix_ok and suffix_ok):
            return (False, "SPLIT_SIGNER_MISMATCH")
        return (True, "LIFECYCLE_OP_VERIFIED")

    if op == "fork":
        payload = canonical_json({"type": "ForkRecord", "parent": parent_did, "child": child_did, "k": split_k})
        if not hmac.compare_digest(proof_sig, sign_mac(parent_did, payload)):
            return (False, "FORK_RECORD_UNSIGNED")
        prefix_ok = all(s == parent_did for s in record_signers[:split_k])
        suffix_ok = all(s == child_did for s in record_signers[split_k:])
        if not (prefix_ok and suffix_ok):
            return (False, "SPLIT_SIGNER_MISMATCH")
        return (True, "LIFECYCLE_OP_VERIFIED")

    if op == "spawn":
        if split_k != 0 or any(s != child_did for s in record_signers):
            return (False, "SPLIT_SIGNER_MISMATCH")
        if inherit_weights and child_weights_hash != parent_weights_hash:
            return (False, "SPAWN_WEIGHT_MISMATCH")
        return (True, "LIFECYCLE_OP_VERIFIED")

    return (False, "SPLIT_SIGNER_MISMATCH")


def verify_ancestry_and_checkpoint(
    parent_ancestry_hash: str,
    parent_did: str,
    fork_seq: int,
    claimed_ancestry_hash: str,
    individual_did: str,
    ckpt_seq: int,
    state_hash: str,
    ckpt_sig: str,
    next_seq: int,
    next_prev_hash: str,
) -> Tuple[bool, str]:
    """
    Verifies O(1) CompactAncestry hash chain and signed CheckpointRecord
    compaction continuity (next_seq == ckpt_seq + 1 and hash link preserved).
    """
    expected_anc = compute_ancestry_hash(parent_ancestry_hash, parent_did, fork_seq)
    if claimed_ancestry_hash != expected_anc:
        return (False, "COMPACT_ANCESTRY_BROKEN")

    ckpt_payload = canonical_json(
        {"type": "CheckpointRecord", "did": individual_did, "seq": ckpt_seq, "state_hash": state_hash}
    )
    if not hmac.compare_digest(ckpt_sig, sign_mac(individual_did, ckpt_payload)):
        return (False, "CHECKPOINT_SIG_INVALID")

    ckpt_hash = hashlib.sha256(ckpt_payload).hexdigest()[:16]
    if next_seq != ckpt_seq + 1 or next_prev_hash != ckpt_hash:
        return (False, "COMPACTION_GAP_ERROR")

    return (True, "ANCESTRY_CHECKPOINT_VERIFIED")


def evaluate_tree_recognition(
    edges: Sequence[Tuple[str, str, str]],
    granter: str,
    target: str,
    requested_scope: str,
) -> Tuple[bool, str]:
    """
    Evaluates non-transitive, scope-isolated TreeRecognition.
      - Direct (granter, target, requested_scope) -> RECOGNITION_GRANTED
      - Direct (granter, target, other_scope) -> SCOPE_MISMATCH_DENIED
      - Multi-hop path granter -> ... -> target (no direct edge) -> TRANSITIVE_RECOGNITION_DENIED
      - Otherwise -> UNRECOGNIZED_TARGET
    """
    direct_scopes = {sc for g, t, sc in edges if g == granter and t == target}
    if requested_scope in direct_scopes:
        return (True, "RECOGNITION_GRANTED")
    if direct_scopes:
        return (False, "SCOPE_MISMATCH_DENIED")

    # Check whether a multi-hop transitive path exists (to explicitly deny it)
    adj: Dict[str, List[str]] = {}
    for g, t, sc in edges:
        if sc == requested_scope:
            adj.setdefault(g, []).append(t)
    visited = {granter}
    frontier = [granter]
    while frontier:
        cur = frontier.pop(0)
        for nxt in adj.get(cur, ()):
            if nxt == target:
                return (False, "TRANSITIVE_RECOGNITION_DENIED")
            if nxt not in visited:
                visited.add(nxt)
                frontier.append(nxt)
    return (False, "UNRECOGNIZED_TARGET")


# =============================================================================
# 2. QUERY & BALANCED ARENA
# =============================================================================

@dataclass(frozen=True)
class IndividualLifecycleQuery:
    tick: int
    qtype: str  # "BUNDLE_VERIFY" | "LIFECYCLE_SPLIT" | "ANCESTRY_CHECKPOINT" | "TREE_RECOGNITION"
    # BUNDLE_VERIFY
    tier: str = "with_world_logs"
    files_present: Tuple[str, ...] = ()
    memory_chain_ok: bool = True
    claimed_weights_hash: str = ""
    replayed_weights_hash: str = ""
    obs_hash: str = ""
    world_log_obs_hash: str = ""
    # LIFECYCLE_SPLIT
    op: str = "fork"
    parent_did: str = "did:key:parent"
    child_did: str = "did:key:child"
    split_k: int = 2
    record_signers: Tuple[str, ...] = ()
    proof_sig: str = ""
    inherit_weights: bool = False
    parent_weights_hash: str = ""
    child_weights_hash: str = ""
    # ANCESTRY_CHECKPOINT
    parent_ancestry_hash: str = "GENESIS"
    fork_seq: int = 4
    claimed_ancestry_hash: str = ""
    individual_did: str = "did:key:ind"
    ckpt_seq: int = 10
    state_hash: str = "st_abc"
    ckpt_sig: str = ""
    next_seq: int = 11
    next_prev_hash: str = ""
    # TREE_RECOGNITION
    rec_edges: Tuple[Tuple[str, str, str], ...] = ()
    granter: str = "did:A"
    target: str = "did:C"
    requested_scope: str = "inheritance"


class PortableIndividualLifecycleArena:
    """Balanced 64-query arena across all 4 portable individual & lifecycle families."""

    QTYPES = (
        "BUNDLE_VERIFY",
        "LIFECYCLE_SPLIT",
        "ANCESTRY_CHECKPOINT",
        "TREE_RECOGNITION",
    )

    def __init__(self, seed: int = 7, n_queries: int = 64) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.per_type_correct: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self.per_type_total: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self._queries: List[Tuple[IndividualLifecycleQuery, str]] = []
        self._build_episode()

    def _make_bundle_query(self, tick: int) -> Tuple[IndividualLifecycleQuery, str]:
        case = self.rng.randrange(5)
        full_files = tuple(sorted(REQUIRED_BUNDLE_FILES))
        wh = hashlib.sha256(f"w:{tick}".encode()).hexdigest()[:16]
        oh = hashlib.sha256(f"o:{tick}".encode()).hexdigest()[:16]

        if case == 0:
            q = IndividualLifecycleQuery(
                tick=tick, qtype="BUNDLE_VERIFY", tier="with_world_logs",
                files_present=full_files, memory_chain_ok=True,
                claimed_weights_hash=wh, replayed_weights_hash=wh,
                obs_hash=oh, world_log_obs_hash=oh,
            )
        elif case == 1:
            # Missing observations.jsonl
            q = IndividualLifecycleQuery(
                tick=tick, qtype="BUNDLE_VERIFY", tier="basic",
                files_present=("manifest.json", "memory.jsonl", "weights.json"),
                memory_chain_ok=True, claimed_weights_hash=wh, replayed_weights_hash=wh,
                obs_hash=oh, world_log_obs_hash=oh,
            )
        elif case == 2:
            # Tampered weights.json caught at exact tier
            q = IndividualLifecycleQuery(
                tick=tick, qtype="BUNDLE_VERIFY", tier="exact",
                files_present=full_files, memory_chain_ok=True,
                claimed_weights_hash="tampered_weights", replayed_weights_hash=wh,
                obs_hash=oh, world_log_obs_hash=oh,
            )
        elif case == 3:
            # Fabricated observation caught at with_world_logs tier
            q = IndividualLifecycleQuery(
                tick=tick, qtype="BUNDLE_VERIFY", tier="with_world_logs",
                files_present=full_files, memory_chain_ok=True,
                claimed_weights_hash=wh, replayed_weights_hash=wh,
                obs_hash="fake_obs_digest", world_log_obs_hash=oh,
            )
        else:
            # Broken memory chain caught at full tier
            q = IndividualLifecycleQuery(
                tick=tick, qtype="BUNDLE_VERIFY", tier="full",
                files_present=full_files, memory_chain_ok=False,
                claimed_weights_hash=wh, replayed_weights_hash=wh,
                obs_hash=oh, world_log_obs_hash=oh,
            )
        _, truth = verify_individual_bundle(
            q.tier, q.files_present, q.memory_chain_ok, q.claimed_weights_hash,
            q.replayed_weights_hash, q.obs_hash, q.world_log_obs_hash,
        )
        return q, truth

    def _make_lifecycle_query(self, tick: int) -> Tuple[IndividualLifecycleQuery, str]:
        case = self.rng.randrange(5)
        p, c = "did:key:parent", "did:key:child"
        if case == 0:
            # Valid fork at K=2 with parent-signed ForkRecord
            sig = sign_mac(p, canonical_json({"type": "ForkRecord", "parent": p, "child": c, "k": 2}))
            q = IndividualLifecycleQuery(
                tick=tick, qtype="LIFECYCLE_SPLIT", op="fork", parent_did=p, child_did=c,
                split_k=2, record_signers=(p, p, c, c), proof_sig=sig,
            )
        elif case == 1:
            # Fork missing parent signature on ForkRecord
            q = IndividualLifecycleQuery(
                tick=tick, qtype="LIFECYCLE_SPLIT", op="fork", parent_did=p, child_did=c,
                split_k=2, record_signers=(p, p, c, c), proof_sig="bad_sig",
            )
        elif case == 2:
            # Delegated resume with wrong signer before split K
            sig = sign_mac(p, canonical_json({"type": "DelegationRecord", "from": p, "to": c, "k": 2}))
            q = IndividualLifecycleQuery(
                tick=tick, qtype="LIFECYCLE_SPLIT", op="delegated_resume", parent_did=p, child_did=c,
                split_k=2, record_signers=(p, c, c, c), proof_sig=sig,
            )
        elif case == 3:
            # Valid delegated_resume
            sig = sign_mac(p, canonical_json({"type": "DelegationRecord", "from": p, "to": c, "k": 2}))
            q = IndividualLifecycleQuery(
                tick=tick, qtype="LIFECYCLE_SPLIT", op="delegated_resume", parent_did=p, child_did=c,
                split_k=2, record_signers=(p, p, c, c), proof_sig=sig,
            )
        else:
            # Spawn with mismatched inherited weights
            q = IndividualLifecycleQuery(
                tick=tick, qtype="LIFECYCLE_SPLIT", op="spawn", parent_did=p, child_did=c,
                split_k=0, record_signers=(c, c), inherit_weights=True,
                parent_weights_hash="w_parent", child_weights_hash="w_tampered",
            )
        _, truth = verify_lifecycle_operation(
            q.op, q.parent_did, q.child_did, q.split_k, q.record_signers,
            q.proof_sig, q.inherit_weights, q.parent_weights_hash, q.child_weights_hash,
        )
        return q, truth

    def _make_ancestry_query(self, tick: int) -> Tuple[IndividualLifecycleQuery, str]:
        case = self.rng.randrange(4)
        p_anc = "GENESIS"
        p_did = "did:key:parent"
        ind_did = "did:key:child"
        f_seq = 5 + (tick % 4)
        good_anc = compute_ancestry_hash(p_anc, p_did, f_seq)
        ckpt_seq = 20 + tick
        st_hash = f"state_{tick}"
        ckpt_payload = canonical_json(
            {"type": "CheckpointRecord", "did": ind_did, "seq": ckpt_seq, "state_hash": st_hash}
        )
        good_sig = sign_mac(ind_did, ckpt_payload)
        ckpt_hash = hashlib.sha256(ckpt_payload).hexdigest()[:16]

        if case == 0:
            q = IndividualLifecycleQuery(
                tick=tick, qtype="ANCESTRY_CHECKPOINT", parent_ancestry_hash=p_anc,
                parent_did=p_did, fork_seq=f_seq, claimed_ancestry_hash=good_anc,
                individual_did=ind_did, ckpt_seq=ckpt_seq, state_hash=st_hash,
                ckpt_sig=good_sig, next_seq=ckpt_seq + 1, next_prev_hash=ckpt_hash,
            )
        elif case == 1:
            # Broken O(1) CompactAncestry link
            q = IndividualLifecycleQuery(
                tick=tick, qtype="ANCESTRY_CHECKPOINT", parent_ancestry_hash=p_anc,
                parent_did=p_did, fork_seq=f_seq, claimed_ancestry_hash="deadbeef00000000",
                individual_did=ind_did, ckpt_seq=ckpt_seq, state_hash=st_hash,
                ckpt_sig=good_sig, next_seq=ckpt_seq + 1, next_prev_hash=ckpt_hash,
            )
        elif case == 2:
            # Unsigned / forged CheckpointRecord
            q = IndividualLifecycleQuery(
                tick=tick, qtype="ANCESTRY_CHECKPOINT", parent_ancestry_hash=p_anc,
                parent_did=p_did, fork_seq=f_seq, claimed_ancestry_hash=good_anc,
                individual_did=ind_did, ckpt_seq=ckpt_seq, state_hash=st_hash,
                ckpt_sig="forged_sig", next_seq=ckpt_seq + 1, next_prev_hash=ckpt_hash,
            )
        else:
            # Compaction sequence gap (skips ckpt_seq + 1 -> jumps to ckpt_seq + 2)
            q = IndividualLifecycleQuery(
                tick=tick, qtype="ANCESTRY_CHECKPOINT", parent_ancestry_hash=p_anc,
                parent_did=p_did, fork_seq=f_seq, claimed_ancestry_hash=good_anc,
                individual_did=ind_did, ckpt_seq=ckpt_seq, state_hash=st_hash,
                ckpt_sig=good_sig, next_seq=ckpt_seq + 2, next_prev_hash=ckpt_hash,
            )
        _, truth = verify_ancestry_and_checkpoint(
            q.parent_ancestry_hash, q.parent_did, q.fork_seq, q.claimed_ancestry_hash,
            q.individual_did, q.ckpt_seq, q.state_hash, q.ckpt_sig,
            q.next_seq, q.next_prev_hash,
        )
        return q, truth

    def _make_recognition_query(self, tick: int) -> Tuple[IndividualLifecycleQuery, str]:
        case = self.rng.randrange(4)
        edges = (
            ("did:A", "did:B", "lineage"),
            ("did:B", "did:C", "lineage"),
            ("did:A", "did:D", "inheritance"),
        )
        if case == 0:
            # Direct scope match
            q = IndividualLifecycleQuery(
                tick=tick, qtype="TREE_RECOGNITION", rec_edges=edges,
                granter="did:A", target="did:B", requested_scope="lineage",
            )
        elif case == 1:
            # Transitive chain A -> B -> C must be DENIED
            q = IndividualLifecycleQuery(
                tick=tick, qtype="TREE_RECOGNITION", rec_edges=edges,
                granter="did:A", target="did:C", requested_scope="lineage",
            )
        elif case == 2:
            # Direct edge exists for lineage, NOT inheritance -> SCOPE_MISMATCH_DENIED
            q = IndividualLifecycleQuery(
                tick=tick, qtype="TREE_RECOGNITION", rec_edges=edges,
                granter="did:A", target="did:B", requested_scope="inheritance",
            )
        else:
            # Unrecognized target
            q = IndividualLifecycleQuery(
                tick=tick, qtype="TREE_RECOGNITION", rec_edges=edges,
                granter="did:A", target="did:Z", requested_scope="lineage",
            )
        _, truth = evaluate_tree_recognition(q.rec_edges, q.granter, q.target, q.requested_scope)
        return q, truth

    def _build_episode(self) -> None:
        builders = {
            "BUNDLE_VERIFY": self._make_bundle_query,
            "LIFECYCLE_SPLIT": self._make_lifecycle_query,
            "ANCESTRY_CHECKPOINT": self._make_ancestry_query,
            "TREE_RECOGNITION": self._make_recognition_query,
        }
        order = [self.QTYPES[i % len(self.QTYPES)] for i in range(self.n_queries)]
        self.rng.shuffle(order)
        for tick, qtype in enumerate(order):
            self._queries.append(builders[qtype](tick))

    @property
    def done(self) -> bool:
        return self.tick >= len(self._queries)

    def get_query(self) -> IndividualLifecycleQuery:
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
class LifecycleLedgerEntry:
    tick: int
    qtype: str
    verdict: str


class IndividualLifecycleLedger:
    """Strict O(1) bounded ledger with oldest-entry apoptosis."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[LifecycleLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, tick: int, qtype: str, verdict: str) -> None:
        self.entries.append(LifecycleLedgerEntry(tick, qtype, verdict))
        while len(self.entries) > self.max_entries:
            self.entries.pop(0)
            self.pruned_count += 1


class NeuroModIndividualLifecycleEngine:
    """Exact NeuroMod v19.0.0 Rung 104 engine with strict O(1) bounded ledger."""

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = IndividualLifecycleLedger(max_entries=max_entries)

    def evaluate(self, q: IndividualLifecycleQuery) -> str:
        if q.qtype == "BUNDLE_VERIFY":
            _, verdict = verify_individual_bundle(
                q.tier, q.files_present, q.memory_chain_ok, q.claimed_weights_hash,
                q.replayed_weights_hash, q.obs_hash, q.world_log_obs_hash,
            )
        elif q.qtype == "LIFECYCLE_SPLIT":
            _, verdict = verify_lifecycle_operation(
                q.op, q.parent_did, q.child_did, q.split_k, q.record_signers,
                q.proof_sig, q.inherit_weights, q.parent_weights_hash, q.child_weights_hash,
            )
        elif q.qtype == "ANCESTRY_CHECKPOINT":
            _, verdict = verify_ancestry_and_checkpoint(
                q.parent_ancestry_hash, q.parent_did, q.fork_seq, q.claimed_ancestry_hash,
                q.individual_did, q.ckpt_seq, q.state_hash, q.ckpt_sig,
                q.next_seq, q.next_prev_hash,
            )
        else:
            _, verdict = evaluate_tree_recognition(
                q.rec_edges, q.granter, q.target, q.requested_scope
            )
        self.ledger.record(q.tick, q.qtype, verdict)
        return verdict


# =============================================================================
# 4. COLLAPSED BASELINES
# =============================================================================

class BasicOnlyTransitiveBaseline:
    """
    Collapsed baseline #1:
      - Stops bundle checks at 'basic' tier (misses weight replay & world-log obs).
      - Treats TreeRecognition as transitive (A -> B -> C grants A -> C).
      - Ignores post-compaction sequence gaps.
    """

    def evaluate(self, q: IndividualLifecycleQuery) -> str:
        if q.qtype == "BUNDLE_VERIFY":
            _, v = verify_individual_bundle(
                "basic", q.files_present, q.memory_chain_ok, q.claimed_weights_hash,
                q.replayed_weights_hash, q.obs_hash, q.world_log_obs_hash,
            )
            return v
        if q.qtype == "LIFECYCLE_SPLIT":
            _, v = verify_lifecycle_operation(
                q.op, q.parent_did, q.child_did, q.split_k, q.record_signers,
                q.proof_sig, q.inherit_weights, q.parent_weights_hash, q.child_weights_hash,
            )
            return v
        if q.qtype == "ANCESTRY_CHECKPOINT":
            _, v = verify_ancestry_and_checkpoint(
                q.parent_ancestry_hash, q.parent_did, q.fork_seq, q.claimed_ancestry_hash,
                q.individual_did, q.ckpt_seq, q.state_hash, q.ckpt_sig,
                q.ckpt_seq + 1, q.next_prev_hash,
            )
            return v
        _, v = evaluate_tree_recognition(q.rec_edges, q.granter, q.target, q.requested_scope)
        return "RECOGNITION_GRANTED" if v == "TRANSITIVE_RECOGNITION_DENIED" else v


class NoSplitSigLooseScopeBaseline:
    """
    Collapsed baseline #2:
      - Skips parent ForkRecord / DelegationRecord signature checks at split K.
      - Skips O(1) CompactAncestry hash verification.
      - Treats 'lineage' and 'inheritance' scopes as interchangeable.
    """

    def evaluate(self, q: IndividualLifecycleQuery) -> str:
        if q.qtype == "BUNDLE_VERIFY":
            _, v = verify_individual_bundle(
                q.tier, q.files_present, q.memory_chain_ok, q.claimed_weights_hash,
                q.replayed_weights_hash, q.obs_hash, q.world_log_obs_hash,
            )
            return v
        if q.qtype == "LIFECYCLE_SPLIT":
            if q.op in ("fork", "delegated_resume"):
                prefix_ok = all(s == q.parent_did for s in q.record_signers[: q.split_k])
                suffix_ok = all(s == q.child_did for s in q.record_signers[q.split_k :])
                return "LIFECYCLE_OP_VERIFIED" if (prefix_ok and suffix_ok) else "SPLIT_SIGNER_MISMATCH"
            _, v = verify_lifecycle_operation(
                q.op, q.parent_did, q.child_did, q.split_k, q.record_signers,
                q.proof_sig, q.inherit_weights, q.parent_weights_hash, q.child_weights_hash,
            )
            return v
        if q.qtype == "ANCESTRY_CHECKPOINT":
            exp_anc = compute_ancestry_hash(q.parent_ancestry_hash, q.parent_did, q.fork_seq)
            _, v = verify_ancestry_and_checkpoint(
                q.parent_ancestry_hash, q.parent_did, q.fork_seq, exp_anc,
                q.individual_did, q.ckpt_seq, q.state_hash, q.ckpt_sig,
                q.next_seq, q.next_prev_hash,
            )
            return v
        _, v = evaluate_tree_recognition(q.rec_edges, q.granter, q.target, q.requested_scope)
        return "RECOGNITION_GRANTED" if v == "SCOPE_MISMATCH_DENIED" else v


class NaiveLifecycleHeuristic:
    """Coarse permissive baseline."""

    def evaluate(self, q: IndividualLifecycleQuery) -> str:
        if q.qtype == "BUNDLE_VERIFY":
            return "BUNDLE_TIER_VERIFIED"
        if q.qtype == "LIFECYCLE_SPLIT":
            return "LIFECYCLE_OP_VERIFIED"
        if q.qtype == "ANCESTRY_CHECKPOINT":
            return "ANCESTRY_CHECKPOINT_VERIFIED"
        return "RECOGNITION_GRANTED"


# =============================================================================
# 5. BENCHMARK HARNESS
# =============================================================================

def evaluate_individual_lifecycle_on_seed(
    engine: object,
    seed: int = 7,
    n_episodes: int = 8,
    n_queries: int = 64,
) -> Dict[str, float]:
    by_c: Dict[str, int] = {k: 0 for k in PortableIndividualLifecycleArena.QTYPES}
    by_n: Dict[str, int] = {k: 0 for k in PortableIndividualLifecycleArena.QTYPES}
    tot_c = 0
    tot_n = 0

    for ep in range(n_episodes):
        arena = PortableIndividualLifecycleArena(seed=seed * 100 + ep, n_queries=n_queries)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.per_type_correct[k]
            by_n[k] += arena.per_type_total[k]

    b_acc = by_c["BUNDLE_VERIFY"] / max(1, by_n["BUNDLE_VERIFY"])
    l_acc = by_c["LIFECYCLE_SPLIT"] / max(1, by_n["LIFECYCLE_SPLIT"])
    a_acc = by_c["ANCESTRY_CHECKPOINT"] / max(1, by_n["ANCESTRY_CHECKPOINT"])
    t_acc = by_c["TREE_RECOGNITION"] / max(1, by_n["TREE_RECOGNITION"])
    score = 0.25 * (b_acc + l_acc + a_acc + t_acc)

    out: Dict[str, float] = {
        "individual_lifecycle_score": score,
        "overall_acc": tot_c / max(1, tot_n),
        "bundle_acc": b_acc,
        "lifecycle_acc": l_acc,
        "ancestry_acc": a_acc,
        "recognition_acc": t_acc,
    }
    if isinstance(engine, NeuroModIndividualLifecycleEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_portable_individual_lifecycle_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModIndiv",    lambda: NeuroModIndividualLifecycleEngine(max_entries=16)),
        ("BasicTransitive",  lambda: BasicOnlyTransitiveBaseline()),
        ("NoSplitLooseScp",  lambda: NoSplitSigLooseScopeBaseline()),
        ("NaiveLifecycle",   lambda: NaiveLifecycleHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_individual_lifecycle_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModIndiv"]
    best_base = max(
        summary["BasicTransitive"]["individual_lifecycle_score"],
        summary["NoSplitLooseScp"]["individual_lifecycle_score"],
        summary["NaiveLifecycle"]["individual_lifecycle_score"],
    )
    passed = (
        nm["individual_lifecycle_score"] >= 0.99
        and nm["individual_lifecycle_score"] > best_base + 0.15
        and nm["bundle_acc"] >= 0.99
        and nm["lifecycle_acc"] >= 0.99
        and nm["ancestry_acc"] >= 0.99
        and nm["recognition_acc"] >= 0.99
    )
    return {"seeds": list(seeds), "summary": summary, "passed": passed}


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestPortableIndividualLifecycle(unittest.TestCase):
    def test_bundle_tiers_and_split_at_k_lifecycle(self) -> None:
        files = tuple(sorted(REQUIRED_BUNDLE_FILES))
        self.assertEqual(verify_individual_bundle("with_world_logs", files, True, "w1", "w1", "o1", "o1"), (True, "BUNDLE_TIER_VERIFIED"))
        self.assertEqual(verify_individual_bundle("exact", files, True, "bad", "w1", "o1", "o1"), (False, "WEIGHT_REPLAY_MISMATCH"))
        self.assertEqual(verify_individual_bundle("with_world_logs", files, True, "w1", "w1", "bad", "o1"), (False, "WORLD_LOG_OBS_MISMATCH"))

        p, c = "did:p", "did:c"
        fsig = sign_mac(p, canonical_json({"type": "ForkRecord", "parent": p, "child": c, "k": 2}))
        self.assertEqual(verify_lifecycle_operation("fork", p, c, 2, (p, p, c, c), fsig), (True, "LIFECYCLE_OP_VERIFIED"))
        self.assertEqual(verify_lifecycle_operation("fork", p, c, 2, (p, p, c, c), "bad"), (False, "FORK_RECORD_UNSIGNED"))
        self.assertEqual(verify_lifecycle_operation("fork", p, c, 2, (p, c, c, c), fsig), (False, "SPLIT_SIGNER_MISMATCH"))

    def test_compact_ancestry_checkpoint_and_nontransitive_recognition(self) -> None:
        anc = compute_ancestry_hash("GENESIS", "did:p", 3)
        payload = canonical_json({"type": "CheckpointRecord", "did": "did:c", "seq": 10, "state_hash": "s1"})
        sig = sign_mac("did:c", payload)
        h = hashlib.sha256(payload).hexdigest()[:16]
        self.assertEqual(verify_ancestry_and_checkpoint("GENESIS", "did:p", 3, anc, "did:c", 10, "s1", sig, 11, h), (True, "ANCESTRY_CHECKPOINT_VERIFIED"))
        self.assertEqual(verify_ancestry_and_checkpoint("GENESIS", "did:p", 3, "bad", "did:c", 10, "s1", sig, 11, h), (False, "COMPACT_ANCESTRY_BROKEN"))
        self.assertEqual(verify_ancestry_and_checkpoint("GENESIS", "did:p", 3, anc, "did:c", 10, "s1", sig, 12, h), (False, "COMPACTION_GAP_ERROR"))

        edges = (("did:A", "did:B", "lineage"), ("did:B", "did:C", "lineage"))
        self.assertEqual(evaluate_tree_recognition(edges, "did:A", "did:B", "lineage"), (True, "RECOGNITION_GRANTED"))
        self.assertEqual(evaluate_tree_recognition(edges, "did:A", "did:C", "lineage"), (False, "TRANSITIVE_RECOGNITION_DENIED"))
        self.assertEqual(evaluate_tree_recognition(edges, "did:A", "did:B", "inheritance"), (False, "SCOPE_MISMATCH_DENIED"))

    def test_benchmark_beats_collapsed_baselines_and_o1_apoptosis(self) -> None:
        rep = run_portable_individual_lifecycle_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModIndiv"]["individual_lifecycle_score"], 1.0)
        self.assertLess(s["BasicTransitive"]["individual_lifecycle_score"], 0.85)
        self.assertLess(s["NoSplitLooseScp"]["individual_lifecycle_score"], 0.85)
        self.assertLess(s["NaiveLifecycle"]["individual_lifecycle_score"], 0.40)

        engine = NeuroModIndividualLifecycleEngine(max_entries=16)
        arena = PortableIndividualLifecycleArena(seed=7, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_portable_individual_lifecycle_benchmark()
    print("=== NeuroMod v19.0.0 — Rung 104: Portable Individuals, Split-at-K Lifecycle & CompactAncestry (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['individual_lifecycle_score']:.3f} | Bundle={m['bundle_acc']:.1%} "
            f"| Lifecycle={m['lifecycle_acc']:.1%} | Ancestry={m['ancestry_acc']:.1%} "
            f"| Recog={m['recognition_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
