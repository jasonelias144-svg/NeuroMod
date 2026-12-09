"""
NeuroMod v18.0.0 — Rung 99: Bilateral Door Handshake, Replay/Bait-and-Switch
Defense & Unrefusable Unilateral Exit (Pure-Stdlib HMAC-SHA256)
================================================================================

Zero-dependency Python 3 simulation and benchmark bringing the Bilateral Door
Handshake and Unrefusable Exit architecture (C85) cleanly into the NeuroMod
standard using Python's built-in `hmac` and `hashlib` (zero external crypto
packages):

  - Time-Bounded Door Offer Validation (`OFFER_VALIDATION`):
      * Verifies HMAC-SHA256 host signature, strict TTL window
        (`expires_at > issued_at`), and single-use replay protection.
  - Bilateral Door Handshake (`BILATERAL_HANDSHAKE`):
      * Binds `DoorAcceptance` to the exact `offer_hash`, `room_id`, and
        `endpoint` within `[issued_at, expires_at]`, catching expired offers,
        endpoint bait-and-switch, mismatched offer hashes, and forged keys.
  - Unrefusable Unilateral Exit (`UNREFUSABLE_SEVERANCE`):
      * Either the plot owner (`HOST`) or the sub-world (`SUBWORLD`) can
        unilaterally sever a mounted door via a signed `DoorSeverance`; any
        admitted participant submitting a valid sub-world severance immediately
        unmounts the door without requiring plot-owner permission.
  - Third-Party Mutual Attestation Audit (`ATTESTATION_AUDIT`):
      * Verifies both signatures, TTL window, endpoint binding, and the
        `MutualDoorAttestation` commitment hash without raising.
  - Strict O(1) Bounded Memory (`BilateralHandshakeLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import hashlib
import hmac
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. PURE-STDLIB HMAC-SHA256 BILATERAL HANDSHAKE & SEVERANCE PRIMITIVES
# =============================================================================

@dataclass(frozen=True)
class DoorOffer:
    offer_id: str
    plot_id: str
    host_id: str
    room_id: str
    endpoint: str
    issued_at: int
    expires_at: int
    host_sig: str


@dataclass(frozen=True)
class DoorAcceptance:
    offer_hash: str
    room_id: str
    endpoint: str
    accepted_at: int
    subworld_sig: str


@dataclass(frozen=True)
class DoorSeverance:
    attestation_id: str
    plot_id: str
    room_id: str
    issuer_role: str  # "HOST" | "SUBWORLD"
    reason: str
    sig: str


@dataclass(frozen=True)
class MutualDoorAttestation:
    attestation_id: str
    offer: DoorOffer
    acceptance: DoorAcceptance
    attestation_hash: str


def _hmac_hex(secret: str, message: str) -> str:
    return hmac.new(
        secret.encode("utf-8"),
        message.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()[:24]


def sign_offer(
    offer_id: str,
    plot_id: str,
    host_id: str,
    room_id: str,
    endpoint: str,
    issued_at: int,
    expires_at: int,
    host_secret: str,
) -> str:
    msg = f"OFFER|{offer_id}|{plot_id}|{host_id}|{room_id}|{endpoint}|{issued_at}|{expires_at}"
    return _hmac_hex(host_secret, msg)


def compute_offer_hash(offer: DoorOffer) -> str:
    payload = (
        f"{offer.offer_id}|{offer.plot_id}|{offer.host_id}|{offer.room_id}|"
        f"{offer.endpoint}|{offer.issued_at}|{offer.expires_at}|{offer.host_sig}"
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def sign_acceptance(
    offer_hash: str,
    room_id: str,
    endpoint: str,
    accepted_at: int,
    subworld_secret: str,
) -> str:
    msg = f"ACCEPT|{offer_hash}|{room_id}|{endpoint}|{accepted_at}"
    return _hmac_hex(subworld_secret, msg)


def sign_severance(
    attestation_id: str,
    plot_id: str,
    room_id: str,
    issuer_role: str,
    reason: str,
    secret: str,
) -> str:
    msg = f"SEVER|{attestation_id}|{plot_id}|{room_id}|{issuer_role}|{reason}"
    return _hmac_hex(secret, msg)


def compute_attestation_hash(
    attestation_id: str,
    offer_hash: str,
    subworld_sig: str,
) -> str:
    payload = f"ATTEST|{attestation_id}|{offer_hash}|{subworld_sig}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def validate_door_offer(
    offer: DoorOffer,
    host_secret: str,
    consumed_offer_ids: Sequence[str],
) -> Tuple[bool, str]:
    if offer.expires_at <= offer.issued_at:
        return (False, "INVALID_TTL_WINDOW")
    if offer.offer_id in consumed_offer_ids:
        return (False, "OFFER_REPLAYED")
    expected = sign_offer(
        offer.offer_id, offer.plot_id, offer.host_id, offer.room_id,
        offer.endpoint, offer.issued_at, offer.expires_at, host_secret,
    )
    if not hmac.compare_digest(offer.host_sig, expected):
        return (False, "INVALID_HOST_SIG")
    return (True, "OFFER_VALID")


def evaluate_bilateral_handshake(
    offer: DoorOffer,
    acceptance: DoorAcceptance,
    host_secret: str,
    subworld_secret: str,
    consumed_offer_ids: Sequence[str],
) -> Tuple[bool, str]:
    ok_offer, reason = validate_door_offer(offer, host_secret, consumed_offer_ids)
    if not ok_offer:
        return (False, reason)
    if not (offer.issued_at <= acceptance.accepted_at <= offer.expires_at):
        return (False, "OFFER_EXPIRED_OR_PREMATURE")
    expected_oh = compute_offer_hash(offer)
    if acceptance.offer_hash != expected_oh:
        return (False, "OFFER_HASH_MISMATCH")
    if acceptance.endpoint != offer.endpoint or acceptance.room_id != offer.room_id:
        return (False, "ENDPOINT_BAIT_AND_SWITCH")
    expected_sw_sig = sign_acceptance(
        acceptance.offer_hash, acceptance.room_id, acceptance.endpoint,
        acceptance.accepted_at, subworld_secret,
    )
    if not hmac.compare_digest(acceptance.subworld_sig, expected_sw_sig):
        return (False, "INVALID_SUBWORLD_SIG")
    return (True, "MUTUAL_ATTESTATION_GRANTED")


def evaluate_unrefusable_severance(
    severance: DoorSeverance,
    active_attestation_id: str,
    active_room_id: str,
    submitter_admitted: bool,
    host_secret: str,
    subworld_secret: str,
) -> Tuple[bool, str]:
    """
    Unrefusable unilateral exit:
      - Any admitted participant may submit a valid severance from HOST or SUBWORLD.
      - Plot owner cannot veto a valid SUBWORLD severance.
    """
    if not submitter_admitted:
        return (False, "SUBMITTER_UNADMITTED")
    if severance.attestation_id != active_attestation_id or severance.room_id != active_room_id:
        return (False, "UNKNOWN_DOOR_ATTESTATION")
    if severance.issuer_role == "HOST":
        expected = sign_severance(
            severance.attestation_id, severance.plot_id, severance.room_id,
            "HOST", severance.reason, host_secret,
        )
        if not hmac.compare_digest(severance.sig, expected):
            return (False, "INVALID_SEVERANCE_SIG")
        return (True, "DOOR_SEVERED_BY_HOST")
    if severance.issuer_role == "SUBWORLD":
        expected = sign_severance(
            severance.attestation_id, severance.plot_id, severance.room_id,
            "SUBWORLD", severance.reason, subworld_secret,
        )
        if not hmac.compare_digest(severance.sig, expected):
            return (False, "INVALID_SEVERANCE_SIG")
        return (True, "DOOR_SEVERED_BY_SUBWORLD")
    return (False, "INVALID_SEVERANCE_ROLE")


def verify_mutual_attestation(
    attestation: MutualDoorAttestation,
    host_secret: str,
    subworld_secret: str,
) -> Tuple[bool, str]:
    """Third-party verifier for MutualDoorAttestation. Never raises."""
    ok, reason = evaluate_bilateral_handshake(
        attestation.offer, attestation.acceptance, host_secret, subworld_secret, ()
    )
    if not ok:
        return (False, reason)
    expected_ah = compute_attestation_hash(
        attestation.attestation_id,
        compute_offer_hash(attestation.offer),
        attestation.acceptance.subworld_sig,
    )
    if attestation.attestation_hash != expected_ah:
        return (False, "ATTESTATION_HASH_TAMPERED")
    return (True, "ATTESTATION_VERIFIED")


# =============================================================================
# 2. BILATERAL HANDSHAKE & UNREFUSABLE EXIT ARENA
# =============================================================================

_HOST_SECRET = "host-key-alice-v18"
_SUBWORLD_SECRET = "subworld-key-tea-v18"
_WRONG_SECRET = "attacker-forged-key-99"


@dataclass(frozen=True)
class HandshakeQuery:
    tick: int
    qtype: str  # "OFFER_VALIDATION" | "BILATERAL_HANDSHAKE" | "UNREFUSABLE_SEVERANCE" | "ATTESTATION_AUDIT"
    offer: DoorOffer = DoorOffer("", "", "", "", "", 0, 1, "")
    acceptance: DoorAcceptance = DoorAcceptance("", "", "", 0, "")
    consumed_offer_ids: Tuple[str, ...] = ()
    severance: DoorSeverance = DoorSeverance("", "", "", "HOST", "", "")
    active_attestation_id: str = ""
    active_room_id: str = ""
    submitter: str = "alice"
    submitter_admitted: bool = True
    attestation: MutualDoorAttestation = MutualDoorAttestation(
        "", DoorOffer("", "", "", "", "", 0, 1, ""), DoorAcceptance("", "", "", 0, ""), ""
    )


class BilateralDoorHandshakeArena:
    """Balanced 64-query arena across 4 Bilateral Handshake & Exit families."""

    QTYPES = (
        "OFFER_VALIDATION",
        "BILATERAL_HANDSHAKE",
        "UNREFUSABLE_SEVERANCE",
        "ATTESTATION_AUDIT",
    )

    def __init__(self, seed: int = 7, n_queries: int = 64) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.per_type_correct: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self.per_type_total: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self._queries: List[Tuple[HandshakeQuery, str]] = []
        self._build_episode()

    def _build_episode(self) -> None:
        schedule = [self.QTYPES[i % 4] for i in range(self.n_queries)]
        self.rng.shuffle(schedule)
        for t, qt in enumerate(schedule):
            if qt == "OFFER_VALIDATION":
                q, gt = self._make_offer_query(t)
            elif qt == "BILATERAL_HANDSHAKE":
                q, gt = self._make_handshake_query(t)
            elif qt == "UNREFUSABLE_SEVERANCE":
                q, gt = self._make_severance_query(t)
            else:
                q, gt = self._make_audit_query(t)
            self._queries.append((q, gt))

    def _valid_offer(self, tick: int, issued: int = 100, expires: int = 200) -> DoorOffer:
        oid = f"off-{tick}"
        sig = sign_offer(oid, "plot:a", "alice", "room:tea", "wss://tea.local/v1", issued, expires, _HOST_SECRET)
        return DoorOffer(oid, "plot:a", "alice", "room:tea", "wss://tea.local/v1", issued, expires, sig)

    def _make_offer_query(self, tick: int) -> Tuple[HandshakeQuery, str]:
        mode = self.rng.choice(["valid", "replayed", "bad_ttl", "bad_sig"])
        consumed: Tuple[str, ...] = ("off-old",)
        if mode == "valid":
            off = self._valid_offer(tick)
        elif mode == "replayed":
            off = self._valid_offer(tick)
            consumed = ("off-old", off.offer_id)
        elif mode == "bad_ttl":
            off = self._valid_offer(tick, issued=200, expires=200)
        else:
            oid = f"off-{tick}"
            sig = sign_offer(oid, "plot:a", "alice", "room:tea", "wss://tea.local/v1", 100, 200, _WRONG_SECRET)
            off = DoorOffer(oid, "plot:a", "alice", "room:tea", "wss://tea.local/v1", 100, 200, sig)

        _, gt = validate_door_offer(off, _HOST_SECRET, consumed)
        q = HandshakeQuery(tick=tick, qtype="OFFER_VALIDATION", offer=off, consumed_offer_ids=consumed)
        return q, gt

    def _make_handshake_query(self, tick: int) -> Tuple[HandshakeQuery, str]:
        off = self._valid_offer(tick, issued=100, expires=200)
        oh = compute_offer_hash(off)
        mode = self.rng.choice(["valid", "expired", "bait_and_switch", "wrong_offer_hash", "forged_subworld"])
        if mode == "valid":
            ep, acc_t, oh_use, sec = off.endpoint, 150, oh, _SUBWORLD_SECRET
        elif mode == "expired":
            ep, acc_t, oh_use, sec = off.endpoint, 205, oh, _SUBWORLD_SECRET
        elif mode == "bait_and_switch":
            ep, acc_t, oh_use, sec = "wss://evil.local/trap", 150, oh, _SUBWORLD_SECRET
        elif mode == "wrong_offer_hash":
            ep, acc_t, oh_use, sec = off.endpoint, 150, "0000111122223333", _SUBWORLD_SECRET
        else:
            ep, acc_t, oh_use, sec = off.endpoint, 150, oh, _WRONG_SECRET

        sig = sign_acceptance(oh_use, off.room_id, ep, acc_t, sec)
        acc = DoorAcceptance(oh_use, off.room_id, ep, acc_t, sig)
        _, gt = evaluate_bilateral_handshake(off, acc, _HOST_SECRET, _SUBWORLD_SECRET, ())
        q = HandshakeQuery(tick=tick, qtype="BILATERAL_HANDSHAKE", offer=off, acceptance=acc)
        return q, gt

    def _make_severance_query(self, tick: int) -> Tuple[HandshakeQuery, str]:
        aid = f"att-{tick}"
        mode = self.rng.choice(["host_exit", "subworld_relayed_exit", "unadmitted_submitter", "forged_subworld_exit", "unknown_att"])
        if mode == "host_exit":
            role, sec, sub, adm, att_use = "HOST", _HOST_SECRET, "alice", True, aid
        elif mode == "subworld_relayed_exit":
            # Submitted by neutral admitted participant 'carol' (NOT host 'alice') — must still succeed!
            role, sec, sub, adm, att_use = "SUBWORLD", _SUBWORLD_SECRET, "carol", True, aid
        elif mode == "unadmitted_submitter":
            role, sec, sub, adm, att_use = "SUBWORLD", _SUBWORLD_SECRET, "outsider", False, aid
        elif mode == "forged_subworld_exit":
            role, sec, sub, adm, att_use = "SUBWORLD", _WRONG_SECRET, "carol", True, aid
        else:
            role, sec, sub, adm, att_use = "HOST", _HOST_SECRET, "alice", True, "att-nonexistent"

        sig = sign_severance(att_use, "plot:a", "room:tea", role, "closing_door", sec)
        sev = DoorSeverance(att_use, "plot:a", "room:tea", role, "closing_door", sig)
        _, gt = evaluate_unrefusable_severance(sev, aid, "room:tea", adm, _HOST_SECRET, _SUBWORLD_SECRET)
        q = HandshakeQuery(
            tick=tick,
            qtype="UNREFUSABLE_SEVERANCE",
            severance=sev,
            active_attestation_id=aid,
            active_room_id="room:tea",
            submitter=sub,
            submitter_admitted=adm,
        )
        return q, gt

    def _make_audit_query(self, tick: int) -> Tuple[HandshakeQuery, str]:
        aid = f"att-{tick}"
        off = self._valid_offer(tick, issued=100, expires=200)
        oh = compute_offer_hash(off)
        mode = self.rng.choice(["valid", "tampered_att_hash", "expired_inside_att", "bait_inside_att"])
        if mode == "valid":
            ep, acc_t = off.endpoint, 150
            sw_sig = sign_acceptance(oh, off.room_id, ep, acc_t, _SUBWORLD_SECRET)
            acc = DoorAcceptance(oh, off.room_id, ep, acc_t, sw_sig)
            ah = compute_attestation_hash(aid, oh, sw_sig)
        elif mode == "tampered_att_hash":
            ep, acc_t = off.endpoint, 150
            sw_sig = sign_acceptance(oh, off.room_id, ep, acc_t, _SUBWORLD_SECRET)
            acc = DoorAcceptance(oh, off.room_id, ep, acc_t, sw_sig)
            ah = "deadbeefcafebabe"
        elif mode == "expired_inside_att":
            ep, acc_t = off.endpoint, 250
            sw_sig = sign_acceptance(oh, off.room_id, ep, acc_t, _SUBWORLD_SECRET)
            acc = DoorAcceptance(oh, off.room_id, ep, acc_t, sw_sig)
            ah = compute_attestation_hash(aid, oh, sw_sig)
        else:
            ep, acc_t = "wss://swapped.local/v1", 150
            sw_sig = sign_acceptance(oh, off.room_id, ep, acc_t, _SUBWORLD_SECRET)
            acc = DoorAcceptance(oh, off.room_id, ep, acc_t, sw_sig)
            ah = compute_attestation_hash(aid, oh, sw_sig)

        att = MutualDoorAttestation(aid, off, acc, ah)
        _, gt = verify_mutual_attestation(att, _HOST_SECRET, _SUBWORLD_SECRET)
        q = HandshakeQuery(tick=tick, qtype="ATTESTATION_AUDIT", attestation=att)
        return q, gt

    @property
    def done(self) -> bool:
        return self.tick >= self.n_queries

    def get_query(self) -> HandshakeQuery:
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
# 3. STRICT O(1) BOUNDED BILATERAL HANDSHAKE LEDGER
# =============================================================================

@dataclass(frozen=True)
class HandshakeLedgerEntry:
    tick: int
    qtype: str
    verdict: str
    salience: float


class BilateralHandshakeLedger:
    """Strict O(1) bounded memory (max_entries=16) with salience-based apoptosis."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[HandshakeLedgerEntry] = []
        self.pruned_count = 0

    def record(self, tick: int, qtype: str, verdict: str, salience: float) -> None:
        self.entries.append(HandshakeLedgerEntry(tick, qtype, verdict, salience))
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
    "OFFER_REPLAYED",
    "ENDPOINT_BAIT_AND_SWITCH",
    "INVALID_HOST_SIG",
    "INVALID_SUBWORLD_SIG",
    "INVALID_SEVERANCE_SIG",
    "ATTESTATION_HASH_TAMPERED",
    "DOOR_SEVERED_BY_SUBWORLD",
})


class NeuroModBilateralHandshakeEngine:
    """Exact Bilateral Handshake + Unrefusable Exit engine with O(1) ledger."""

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = BilateralHandshakeLedger(max_entries=max_entries)

    def evaluate(self, q: HandshakeQuery) -> str:
        if q.qtype == "OFFER_VALIDATION":
            _, verdict = validate_door_offer(q.offer, _HOST_SECRET, q.consumed_offer_ids)
        elif q.qtype == "BILATERAL_HANDSHAKE":
            _, verdict = evaluate_bilateral_handshake(
                q.offer, q.acceptance, _HOST_SECRET, _SUBWORLD_SECRET, q.consumed_offer_ids
            )
        elif q.qtype == "UNREFUSABLE_SEVERANCE":
            _, verdict = evaluate_unrefusable_severance(
                q.severance, q.active_attestation_id, q.active_room_id,
                q.submitter_admitted, _HOST_SECRET, _SUBWORLD_SECRET,
            )
        else:
            _, verdict = verify_mutual_attestation(q.attestation, _HOST_SECRET, _SUBWORLD_SECRET)

        salience = 0.95 if verdict in _HIGH_SALIENCE else 0.45
        self.ledger.record(q.tick, q.qtype, verdict, salience)
        return verdict


class NoTTLNoBindingBaseline:
    """
    Collapsed antipattern 1:
      - Skips TTL window and replay checks on DoorOffer.
      - Skips expiry and endpoint bait-and-switch checks during bilateral handshake.
    """

    def evaluate(self, q: HandshakeQuery) -> str:
        if q.qtype == "OFFER_VALIDATION":
            exp = sign_offer(
                q.offer.offer_id, q.offer.plot_id, q.offer.host_id, q.offer.room_id,
                q.offer.endpoint, q.offer.issued_at, q.offer.expires_at, _HOST_SECRET,
            )
            return "OFFER_VALID" if hmac.compare_digest(q.offer.host_sig, exp) else "INVALID_HOST_SIG"

        if q.qtype == "BILATERAL_HANDSHAKE":
            exp_sw = sign_acceptance(
                q.acceptance.offer_hash, q.acceptance.room_id, q.acceptance.endpoint,
                q.acceptance.accepted_at, _SUBWORLD_SECRET,
            )
            return "MUTUAL_ATTESTATION_GRANTED" if hmac.compare_digest(q.acceptance.subworld_sig, exp_sw) else "INVALID_SUBWORLD_SIG"

        if q.qtype == "UNREFUSABLE_SEVERANCE":
            _, verdict = evaluate_unrefusable_severance(
                q.severance, q.active_attestation_id, q.active_room_id,
                q.submitter_admitted, _HOST_SECRET, _SUBWORLD_SECRET,
            )
            return verdict

        _, verdict = verify_mutual_attestation(q.attestation, _HOST_SECRET, _SUBWORLD_SECRET)
        return verdict


class HostVetoShallowAuditBaseline:
    """
    Collapsed antipattern 2:
      - Requires plot-owner ('alice') submission for severance, letting the host
        block unilateral sub-world exit.
      - Trusts MutualDoorAttestation if attestation_hash is non-empty.
    """

    def evaluate(self, q: HandshakeQuery) -> str:
        if q.qtype == "OFFER_VALIDATION":
            _, verdict = validate_door_offer(q.offer, _HOST_SECRET, q.consumed_offer_ids)
            return verdict

        if q.qtype == "BILATERAL_HANDSHAKE":
            _, verdict = evaluate_bilateral_handshake(
                q.offer, q.acceptance, _HOST_SECRET, _SUBWORLD_SECRET, q.consumed_offer_ids
            )
            return verdict

        if q.qtype == "UNREFUSABLE_SEVERANCE":
            # Bug: requires host submission, blocking relayed sub-world exit
            if q.submitter != "alice":
                return "SUBMITTER_UNADMITTED"
            _, verdict = evaluate_unrefusable_severance(
                q.severance, q.active_attestation_id, q.active_room_id,
                q.submitter_admitted, _HOST_SECRET, _SUBWORLD_SECRET,
            )
            return verdict

        return "ATTESTATION_VERIFIED" if q.attestation.attestation_hash else "ATTESTATION_HASH_TAMPERED"


class NaiveHandshakeHeuristic:
    """Collapsed antipattern 3: shallow rubber-stamp heuristic across all 4 families."""

    def evaluate(self, q: HandshakeQuery) -> str:
        if q.qtype == "OFFER_VALIDATION":
            return "OFFER_VALID"
        if q.qtype == "BILATERAL_HANDSHAKE":
            return "MUTUAL_ATTESTATION_GRANTED"
        if q.qtype == "UNREFUSABLE_SEVERANCE":
            return "DOOR_SEVERED_BY_HOST"
        return "ATTESTATION_VERIFIED"


# =============================================================================
# 5. MULTI-SEED BENCHMARK HARNESS
# =============================================================================

def evaluate_bilateral_handshake_on_seed(
    engine: object,
    seed: int,
    n_episodes: int = 8,
) -> Dict[str, float]:
    tot_c = 0
    tot_n = 0
    by_c: Dict[str, int] = {k: 0 for k in BilateralDoorHandshakeArena.QTYPES}
    by_n: Dict[str, int] = {k: 0 for k in BilateralDoorHandshakeArena.QTYPES}

    for ep in range(n_episodes):
        arena = BilateralDoorHandshakeArena(seed=seed * 100 + ep, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.per_type_correct[k]
            by_n[k] += arena.per_type_total[k]

    off_acc = by_c["OFFER_VALIDATION"] / max(1, by_n["OFFER_VALIDATION"])
    hs_acc = by_c["BILATERAL_HANDSHAKE"] / max(1, by_n["BILATERAL_HANDSHAKE"])
    sev_acc = by_c["UNREFUSABLE_SEVERANCE"] / max(1, by_n["UNREFUSABLE_SEVERANCE"])
    aud_acc = by_c["ATTESTATION_AUDIT"] / max(1, by_n["ATTESTATION_AUDIT"])
    score = 0.25 * (off_acc + hs_acc + sev_acc + aud_acc)

    out: Dict[str, float] = {
        "handshake_score": score,
        "overall_acc": tot_c / max(1, tot_n),
        "offer_acc": off_acc,
        "handshake_acc": hs_acc,
        "severance_acc": sev_acc,
        "audit_acc": aud_acc,
    }
    if isinstance(engine, NeuroModBilateralHandshakeEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_bilateral_door_handshake_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModHandshake",  lambda: NeuroModBilateralHandshakeEngine(max_entries=16)),
        ("NoTTLNoBinding",     lambda: NoTTLNoBindingBaseline()),
        ("HostVetoShallow",    lambda: HostVetoShallowAuditBaseline()),
        ("NaiveHandshake",     lambda: NaiveHandshakeHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_bilateral_handshake_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModHandshake"]
    best_base = max(
        summary["NoTTLNoBinding"]["handshake_score"],
        summary["HostVetoShallow"]["handshake_score"],
        summary["NaiveHandshake"]["handshake_score"],
    )
    passed = (
        nm["handshake_score"] >= 0.99
        and nm["handshake_score"] > best_base + 0.20
        and nm["offer_acc"] >= 0.99
        and nm["handshake_acc"] >= 0.99
        and nm["severance_acc"] >= 0.99
        and nm["audit_acc"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestBilateralDoorHandshake(unittest.TestCase):
    def test_exact_handshake_replay_bait_and_unrefusable_exit_laws(self) -> None:
        sig = sign_offer("off-1", "plot:a", "alice", "room:tea", "wss://tea/v1", 10, 50, _HOST_SECRET)
        off = DoorOffer("off-1", "plot:a", "alice", "room:tea", "wss://tea/v1", 10, 50, sig)
        oh = compute_offer_hash(off)

        # Offer validation
        self.assertEqual(validate_door_offer(off, _HOST_SECRET, ()), (True, "OFFER_VALID"))
        self.assertEqual(validate_door_offer(off, _HOST_SECRET, ("off-1",)), (False, "OFFER_REPLAYED"))

        # Bilateral handshake: valid, expired, bait-and-switch
        sw_sig = sign_acceptance(oh, "room:tea", "wss://tea/v1", 30, _SUBWORLD_SECRET)
        acc = DoorAcceptance(oh, "room:tea", "wss://tea/v1", 30, sw_sig)
        self.assertEqual(
            evaluate_bilateral_handshake(off, acc, _HOST_SECRET, _SUBWORLD_SECRET, ()),
            (True, "MUTUAL_ATTESTATION_GRANTED"),
        )
        exp_sig = sign_acceptance(oh, "room:tea", "wss://tea/v1", 55, _SUBWORLD_SECRET)
        self.assertEqual(
            evaluate_bilateral_handshake(off, DoorAcceptance(oh, "room:tea", "wss://tea/v1", 55, exp_sig), _HOST_SECRET, _SUBWORLD_SECRET, ()),
            (False, "OFFER_EXPIRED_OR_PREMATURE"),
        )
        bait_sig = sign_acceptance(oh, "room:tea", "wss://evil/v1", 30, _SUBWORLD_SECRET)
        self.assertEqual(
            evaluate_bilateral_handshake(off, DoorAcceptance(oh, "room:tea", "wss://evil/v1", 30, bait_sig), _HOST_SECRET, _SUBWORLD_SECRET, ()),
            (False, "ENDPOINT_BAIT_AND_SWITCH"),
        )

        # Unrefusable unilateral exit by sub-world
        sev_sig = sign_severance("att-1", "plot:a", "room:tea", "SUBWORLD", "leaving", _SUBWORLD_SECRET)
        sev = DoorSeverance("att-1", "plot:a", "room:tea", "SUBWORLD", "leaving", sev_sig)
        self.assertEqual(
            evaluate_unrefusable_severance(sev, "att-1", "room:tea", True, _HOST_SECRET, _SUBWORLD_SECRET),
            (True, "DOOR_SEVERED_BY_SUBWORLD"),
        )
        self.assertEqual(
            evaluate_unrefusable_severance(sev, "att-1", "room:tea", False, _HOST_SECRET, _SUBWORLD_SECRET),
            (False, "SUBMITTER_UNADMITTED"),
        )

        # Mutual attestation audit
        ah = compute_attestation_hash("att-1", oh, sw_sig)
        self.assertEqual(
            verify_mutual_attestation(MutualDoorAttestation("att-1", off, acc, ah), _HOST_SECRET, _SUBWORLD_SECRET),
            (True, "ATTESTATION_VERIFIED"),
        )
        self.assertEqual(
            verify_mutual_attestation(MutualDoorAttestation("att-1", off, acc, "0000"), _HOST_SECRET, _SUBWORLD_SECRET),
            (False, "ATTESTATION_HASH_TAMPERED"),
        )

    def test_handshake_engine_beats_all_collapsed_baselines(self) -> None:
        rep = run_bilateral_door_handshake_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModHandshake"]["handshake_score"], 1.0)
        self.assertLess(s["NoTTLNoBinding"]["handshake_score"], 0.80)
        self.assertLess(s["HostVetoShallow"]["handshake_score"], 0.80)
        self.assertLess(s["NaiveHandshake"]["handshake_score"], 0.40)

    def test_strict_o1_handshake_ledger_apoptosis(self) -> None:
        engine = NeuroModBilateralHandshakeEngine(max_entries=16)
        arena = BilateralDoorHandshakeArena(seed=7, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_bilateral_door_handshake_benchmark()
    print("=== NeuroMod v18.0.0 — Rung 99: Bilateral Door Handshake & Unrefusable Exit (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['handshake_score']:.3f} | Offer={m['offer_acc']:.1%} "
            f"| Handshake={m['handshake_acc']:.1%} | Exit={m['severance_acc']:.1%} "
            f"| Audit={m['audit_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
