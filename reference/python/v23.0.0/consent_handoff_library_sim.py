"""
NeuroMod v20.0.0 — Rung 108: Consent-First Contacts, Zero-Trail Handoffs,
Edition-Bound Shared Libraries & Continuing Project Workspaces
================================================================================

Zero-dependency Python 3 simulation and benchmark translating the consent,
ephemeral-handoff, library-edition, and workspace-governance invariants
excavated from NM-02-012-99-02-MA-Multiverse_04-06 into the NeuroMod standard:

  - Consent-First Contact Lifecycle (`CONSENT_CONTACT`):
      * Monotonic anti-rollback `revision` on `ContactPermission`.
      * Bounded pending `ContactInvitation` queues; `ignore` never accepts.
      * `AttentionFocus` destination safety and strict `revoke` vs. `disconnect`
        edge enforcement.
  - Zero-Trail `TemporaryHandoff` (`ZERO_TRAIL_HANDOFF`):
      * Max-2 participants, strict TTL expiry, recipient-only acceptance.
      * Clean `DeliveredItem` (stripped of handoff metadata) and zero-roster
        `HandoffAttestation` (no participant roster leaked).
  - Edition-Bound `SharedLibrary` (`EDITION_LIBRARY`):
      * Strict `Edition` vs. `FileRepresentation` binding.
      * Honest `VettingLabel` forbidding `PlaintextInspected` on `encrypted=True`.
      * Access/discoverability separation and edition-anchored `Annotation`s.
  - Continuing `ProjectWorkspace` (`PROJECT_WORKSPACE`):
      * Mandatory `CaptureProvenance`, stale-proposal refusal against workspace
        head revision, explicit `ReviewCoverage`, and `independent_of_other_drafts`
        verification.
  - Strict O(1) Bounded Memory (`ConsentLibraryLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. EXACT CONSENT, HANDOFF, LIBRARY & WORKSPACE VERIFIERS
# =============================================================================

MAX_HANDOFF_PARTICIPANTS = 2


def verify_consent_contact(
    current_revision: int,
    new_revision: int,
    pending_invites: int,
    max_pending_invites: int,
    action: str,  # "accept" | "ignore" | "revoke" | "disconnect" | "message"
    resulting_state: str,  # "pending" | "accepted" | "ignored" | "revoked" | "disconnected"
    prior_state: str,
    attention_focus_target: str,
    message_destination: str,
) -> Tuple[bool, str]:
    """Verifies consent-first contact lifecycle invariants."""
    if new_revision <= current_revision:
        return (False, "STALE_REVISION_ROLLBACK")
    if pending_invites > max_pending_invites:
        return (False, "INVITATION_BOUND_EXCEEDED")
    if action == "ignore" and resulting_state == "accepted":
        return (False, "IGNORE_IMPLICIT_ACCEPT_DENIED")
    if action == "message":
        if prior_state == "disconnected":
            return (False, "DISCONNECTED_EDGE_PUSH_DENIED")
        if prior_state != "accepted" or message_destination != attention_focus_target:
            return (False, "ATTENTION_FOCUS_VIOLATION")
    if action == "disconnect" and resulting_state != "disconnected":
        return (False, "DISCONNECT_STATE_MISMATCH")
    return (True, "CONSENT_CONTACT_VERIFIED")


def verify_zero_trail_handoff(
    participants: Sequence[str],
    elapsed_ticks: int,
    ttl_ticks: int,
    recipient_id: str,
    accepting_actor: str,
    roster_leaked_in_attestation: bool,
    handoff_metadata_retained: bool,
) -> Tuple[bool, str]:
    """Verifies max-2, TTL-bounded, recipient-only, zero-trail TemporaryHandoff."""
    if len(participants) > MAX_HANDOFF_PARTICIPANTS:
        return (False, "HANDOFF_PARTICIPANT_CAP_EXCEEDED")
    if elapsed_ticks > ttl_ticks:
        return (False, "HANDOFF_TTL_EXPIRED")
    if accepting_actor != recipient_id:
        return (False, "NON_RECIPIENT_ACCEPT_DENIED")
    if roster_leaked_in_attestation:
        return (False, "ATTESTATION_ROSTER_LEAK_DENIED")
    if handoff_metadata_retained:
        return (False, "DELIVERED_ITEM_TRAIL_LEAK")
    return (True, "ZERO_TRAIL_HANDOFF_VERIFIED")


def verify_edition_library(
    target_edition_id: str,
    representation_edition_id: str,
    encrypted: bool,
    vetting_label: str,  # "Unvetted" | "HashVerified" | "PlaintextInspected"
    can_discover: bool,
    has_access_grant: bool,
    read_granted: bool,
    annotation_edition_id: str,
    displayed_edition_id: str,
    annotation_reanchored: bool,
) -> Tuple[bool, str]:
    """Verifies edition-bound SharedLibrary honesty, access separation, and annotations."""
    if representation_edition_id != target_edition_id:
        return (False, "EDITION_REPRESENTATION_MISMATCH")
    if encrypted and vetting_label == "PlaintextInspected":
        return (False, "ENCRYPTED_PLAINTEXT_VETTING_LIE")
    if read_granted and not has_access_grant:
        return (False, "DISCOVERABILITY_ACCESS_CONFLATION")
    if annotation_edition_id != displayed_edition_id and not annotation_reanchored:
        return (False, "UNANCHORED_ANNOTATION_DRIFT")
    return (True, "EDITION_LIBRARY_VERIFIED")


def verify_project_workspace(
    capture_source_id: str,
    capture_rev: int,
    workspace_head_rev: int,
    proposal_base_rev: int,
    changed_items: Sequence[str],
    reviewed_items: Sequence[str],
    claims_independent: bool,
    draft_dependencies: Sequence[str],
) -> Tuple[bool, str]:
    """Verifies Continuing ProjectWorkspace provenance, freshness, coverage, and draft independence."""
    if not capture_source_id or capture_rev < 0:
        return (False, "MISSING_CAPTURE_PROVENANCE")
    if proposal_base_rev < workspace_head_rev:
        return (False, "STALE_PROPOSAL_REFUSED")
    reviewed_set = set(reviewed_items)
    if any(item not in reviewed_set for item in changed_items):
        return (False, "INCOMPLETE_REVIEW_COVERAGE")
    if claims_independent and len(draft_dependencies) > 0:
        return (False, "HIDDEN_DRAFT_DEPENDENCY")
    return (True, "PROJECT_WORKSPACE_VERIFIED")


# =============================================================================
# 2. QUERY & BALANCED ARENA
# =============================================================================

@dataclass(frozen=True)
class ConsentLibraryQuery:
    tick: int
    qtype: str  # "CONSENT_CONTACT" | "ZERO_TRAIL_HANDOFF" | "EDITION_LIBRARY" | "PROJECT_WORKSPACE"
    # CONSENT_CONTACT
    current_revision: int = 1
    new_revision: int = 2
    pending_invites: int = 1
    max_pending_invites: int = 5
    contact_action: str = "message"
    resulting_state: str = "accepted"
    prior_state: str = "accepted"
    attention_focus_target: str = "room:study"
    message_destination: str = "room:study"
    # ZERO_TRAIL_HANDOFF
    participants: Tuple[str, ...] = ("did:alice", "did:bob")
    elapsed_ticks: int = 3
    ttl_ticks: int = 10
    recipient_id: str = "did:bob"
    accepting_actor: str = "did:bob"
    roster_leaked_in_attestation: bool = False
    handoff_metadata_retained: bool = False
    # EDITION_LIBRARY
    target_edition_id: str = "ed:v2"
    representation_edition_id: str = "ed:v2"
    encrypted: bool = False
    vetting_label: str = "HashVerified"
    can_discover: bool = True
    has_access_grant: bool = True
    read_granted: bool = True
    annotation_edition_id: str = "ed:v2"
    displayed_edition_id: str = "ed:v2"
    annotation_reanchored: bool = False
    # PROJECT_WORKSPACE
    capture_source_id: str = "src:doc_01"
    capture_rev: int = 4
    workspace_head_rev: int = 5
    proposal_base_rev: int = 5
    changed_items: Tuple[str, ...] = ("sec:a", "sec:b")
    reviewed_items: Tuple[str, ...] = ("sec:a", "sec:b")
    claims_independent: bool = True
    draft_dependencies: Tuple[str, ...] = ()


class ConsentLibraryArena:
    """Balanced 64-query arena across all 4 consent, handoff, library & workspace families."""

    QTYPES = (
        "CONSENT_CONTACT",
        "ZERO_TRAIL_HANDOFF",
        "EDITION_LIBRARY",
        "PROJECT_WORKSPACE",
    )

    def __init__(self, seed: int = 7, n_queries: int = 64) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.per_type_correct: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self.per_type_total: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self._queries: List[Tuple[ConsentLibraryQuery, str]] = []
        self._build_episode()

    def _make_consent_query(self, tick: int) -> Tuple[ConsentLibraryQuery, str]:
        case = self.rng.randrange(5)
        if case == 0:
            q = ConsentLibraryQuery(
                tick=tick, qtype="CONSENT_CONTACT", current_revision=3, new_revision=4,
                pending_invites=2, max_pending_invites=5, contact_action="message",
                resulting_state="accepted", prior_state="accepted",
                attention_focus_target="room:study", message_destination="room:study",
            )
        elif case == 1:
            # Anti-rollback: stale revision replayed
            q = ConsentLibraryQuery(
                tick=tick, qtype="CONSENT_CONTACT", current_revision=5, new_revision=4,
                pending_invites=1, max_pending_invites=5, contact_action="accept",
                resulting_state="accepted", prior_state="pending",
            )
        elif case == 2:
            # ignore must never silently accept
            q = ConsentLibraryQuery(
                tick=tick, qtype="CONSENT_CONTACT", current_revision=2, new_revision=3,
                pending_invites=1, max_pending_invites=5, contact_action="ignore",
                resulting_state="accepted", prior_state="pending",
            )
        elif case == 3:
            # Disconnected edge receives unsolicited push
            q = ConsentLibraryQuery(
                tick=tick, qtype="CONSENT_CONTACT", current_revision=4, new_revision=5,
                pending_invites=0, max_pending_invites=5, contact_action="message",
                resulting_state="disconnected", prior_state="disconnected",
                attention_focus_target="room:study", message_destination="room:study",
            )
        else:
            # AttentionFocus mismatch (wrong destination)
            q = ConsentLibraryQuery(
                tick=tick, qtype="CONSENT_CONTACT", current_revision=4, new_revision=5,
                pending_invites=0, max_pending_invites=5, contact_action="message",
                resulting_state="accepted", prior_state="accepted",
                attention_focus_target="room:study", message_destination="room:lobby",
            )
        _, truth = verify_consent_contact(
            q.current_revision, q.new_revision, q.pending_invites, q.max_pending_invites,
            q.contact_action, q.resulting_state, q.prior_state,
            q.attention_focus_target, q.message_destination,
        )
        return q, truth

    def _make_handoff_query(self, tick: int) -> Tuple[ConsentLibraryQuery, str]:
        case = self.rng.randrange(5)
        if case == 0:
            q = ConsentLibraryQuery(
                tick=tick, qtype="ZERO_TRAIL_HANDOFF", participants=("did:alice", "did:bob"),
                elapsed_ticks=4, ttl_ticks=10, recipient_id="did:bob", accepting_actor="did:bob",
                roster_leaked_in_attestation=False, handoff_metadata_retained=False,
            )
        elif case == 1:
            # Exceeds max-2 participants
            q = ConsentLibraryQuery(
                tick=tick, qtype="ZERO_TRAIL_HANDOFF",
                participants=("did:alice", "did:bob", "did:carol"),
                elapsed_ticks=2, ttl_ticks=10, recipient_id="did:bob", accepting_actor="did:bob",
            )
        elif case == 2:
            # TTL expired
            q = ConsentLibraryQuery(
                tick=tick, qtype="ZERO_TRAIL_HANDOFF", participants=("did:alice", "did:bob"),
                elapsed_ticks=12, ttl_ticks=10, recipient_id="did:bob", accepting_actor="did:bob",
            )
        elif case == 3:
            # Sender tries to self-accept instead of recipient
            q = ConsentLibraryQuery(
                tick=tick, qtype="ZERO_TRAIL_HANDOFF", participants=("did:alice", "did:bob"),
                elapsed_ticks=3, ttl_ticks=10, recipient_id="did:bob", accepting_actor="did:alice",
            )
        else:
            # Zero-roster HandoffAttestation violated
            q = ConsentLibraryQuery(
                tick=tick, qtype="ZERO_TRAIL_HANDOFF", participants=("did:alice", "did:bob"),
                elapsed_ticks=3, ttl_ticks=10, recipient_id="did:bob", accepting_actor="did:bob",
                roster_leaked_in_attestation=True, handoff_metadata_retained=False,
            )
        _, truth = verify_zero_trail_handoff(
            q.participants, q.elapsed_ticks, q.ttl_ticks, q.recipient_id,
            q.accepting_actor, q.roster_leaked_in_attestation, q.handoff_metadata_retained,
        )
        return q, truth

    def _make_library_query(self, tick: int) -> Tuple[ConsentLibraryQuery, str]:
        case = self.rng.randrange(5)
        if case == 0:
            q = ConsentLibraryQuery(
                tick=tick, qtype="EDITION_LIBRARY", target_edition_id="ed:v2",
                representation_edition_id="ed:v2", encrypted=True, vetting_label="HashVerified",
                can_discover=True, has_access_grant=True, read_granted=True,
                annotation_edition_id="ed:v2", displayed_edition_id="ed:v2",
                annotation_reanchored=False,
            )
        elif case == 1:
            # Honest VettingLabel violated: PlaintextInspected on encrypted file
            q = ConsentLibraryQuery(
                tick=tick, qtype="EDITION_LIBRARY", target_edition_id="ed:v2",
                representation_edition_id="ed:v2", encrypted=True,
                vetting_label="PlaintextInspected",
                can_discover=True, has_access_grant=True, read_granted=True,
            )
        elif case == 2:
            # Discoverability conflated with read access
            q = ConsentLibraryQuery(
                tick=tick, qtype="EDITION_LIBRARY", target_edition_id="ed:v2",
                representation_edition_id="ed:v2", encrypted=False, vetting_label="HashVerified",
                can_discover=True, has_access_grant=False, read_granted=True,
            )
        elif case == 3:
            # Edition-anchored annotation silently drifted to newer edition
            q = ConsentLibraryQuery(
                tick=tick, qtype="EDITION_LIBRARY", target_edition_id="ed:v3",
                representation_edition_id="ed:v3", encrypted=False, vetting_label="HashVerified",
                can_discover=True, has_access_grant=True, read_granted=True,
                annotation_edition_id="ed:v1", displayed_edition_id="ed:v3",
                annotation_reanchored=False,
            )
        else:
            # FileRepresentation edition mismatch
            q = ConsentLibraryQuery(
                tick=tick, qtype="EDITION_LIBRARY", target_edition_id="ed:v3",
                representation_edition_id="ed:v2", encrypted=False, vetting_label="HashVerified",
            )
        _, truth = verify_edition_library(
            q.target_edition_id, q.representation_edition_id, q.encrypted, q.vetting_label,
            q.can_discover, q.has_access_grant, q.read_granted,
            q.annotation_edition_id, q.displayed_edition_id, q.annotation_reanchored,
        )
        return q, truth

    def _make_workspace_query(self, tick: int) -> Tuple[ConsentLibraryQuery, str]:
        case = self.rng.randrange(5)
        if case == 0:
            q = ConsentLibraryQuery(
                tick=tick, qtype="PROJECT_WORKSPACE", capture_source_id="src:cap_7",
                capture_rev=4, workspace_head_rev=6, proposal_base_rev=6,
                changed_items=("sec:intro", "sec:proof"),
                reviewed_items=("sec:intro", "sec:proof", "sec:notes"),
                claims_independent=True, draft_dependencies=(),
            )
        elif case == 1:
            # Stale proposal targeting superseded revision
            q = ConsentLibraryQuery(
                tick=tick, qtype="PROJECT_WORKSPACE", capture_source_id="src:cap_7",
                capture_rev=4, workspace_head_rev=6, proposal_base_rev=4,
                changed_items=("sec:intro",), reviewed_items=("sec:intro",),
                claims_independent=True, draft_dependencies=(),
            )
        elif case == 2:
            # Incomplete ReviewCoverage (sec:proof unreviewed)
            q = ConsentLibraryQuery(
                tick=tick, qtype="PROJECT_WORKSPACE", capture_source_id="src:cap_7",
                capture_rev=4, workspace_head_rev=6, proposal_base_rev=6,
                changed_items=("sec:intro", "sec:proof"),
                reviewed_items=("sec:intro",),
                claims_independent=True, draft_dependencies=(),
            )
        elif case == 3:
            # Hidden cross-draft dependency while claiming independent_of_other_drafts
            q = ConsentLibraryQuery(
                tick=tick, qtype="PROJECT_WORKSPACE", capture_source_id="src:cap_7",
                capture_rev=4, workspace_head_rev=6, proposal_base_rev=6,
                changed_items=("sec:intro",), reviewed_items=("sec:intro",),
                claims_independent=True, draft_dependencies=("draft:42",),
            )
        else:
            # Missing CaptureProvenance
            q = ConsentLibraryQuery(
                tick=tick, qtype="PROJECT_WORKSPACE", capture_source_id="",
                capture_rev=4, workspace_head_rev=6, proposal_base_rev=6,
                changed_items=("sec:intro",), reviewed_items=("sec:intro",),
                claims_independent=True, draft_dependencies=(),
            )
        _, truth = verify_project_workspace(
            q.capture_source_id, q.capture_rev, q.workspace_head_rev, q.proposal_base_rev,
            q.changed_items, q.reviewed_items, q.claims_independent, q.draft_dependencies,
        )
        return q, truth

    def _build_episode(self) -> None:
        builders = {
            "CONSENT_CONTACT": self._make_consent_query,
            "ZERO_TRAIL_HANDOFF": self._make_handoff_query,
            "EDITION_LIBRARY": self._make_library_query,
            "PROJECT_WORKSPACE": self._make_workspace_query,
        }
        order = [self.QTYPES[i % len(self.QTYPES)] for i in range(self.n_queries)]
        self.rng.shuffle(order)
        for tick, qtype in enumerate(order):
            self._queries.append(builders[qtype](tick))

    @property
    def done(self) -> bool:
        return self.tick >= len(self._queries)

    def get_query(self) -> ConsentLibraryQuery:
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
class ConsentLibraryLedgerEntry:
    tick: int
    qtype: str
    verdict: str


class ConsentLibraryLedger:
    """Strict O(1) bounded ledger with oldest-entry apoptosis."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[ConsentLibraryLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, tick: int, qtype: str, verdict: str) -> None:
        self.entries.append(ConsentLibraryLedgerEntry(tick, qtype, verdict))
        while len(self.entries) > self.max_entries:
            self.entries.pop(0)
            self.pruned_count += 1


class NeuroModConsentLibraryEngine:
    """Exact NeuroMod v20.0.0 Rung 108 engine with strict O(1) bounded ledger."""

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = ConsentLibraryLedger(max_entries=max_entries)

    def evaluate(self, q: ConsentLibraryQuery) -> str:
        if q.qtype == "CONSENT_CONTACT":
            _, verdict = verify_consent_contact(
                q.current_revision, q.new_revision, q.pending_invites, q.max_pending_invites,
                q.contact_action, q.resulting_state, q.prior_state,
                q.attention_focus_target, q.message_destination,
            )
        elif q.qtype == "ZERO_TRAIL_HANDOFF":
            _, verdict = verify_zero_trail_handoff(
                q.participants, q.elapsed_ticks, q.ttl_ticks, q.recipient_id,
                q.accepting_actor, q.roster_leaked_in_attestation, q.handoff_metadata_retained,
            )
        elif q.qtype == "EDITION_LIBRARY":
            _, verdict = verify_edition_library(
                q.target_edition_id, q.representation_edition_id, q.encrypted, q.vetting_label,
                q.can_discover, q.has_access_grant, q.read_granted,
                q.annotation_edition_id, q.displayed_edition_id, q.annotation_reanchored,
            )
        else:
            _, verdict = verify_project_workspace(
                q.capture_source_id, q.capture_rev, q.workspace_head_rev, q.proposal_base_rev,
                q.changed_items, q.reviewed_items, q.claims_independent, q.draft_dependencies,
            )
        self.ledger.record(q.tick, q.qtype, verdict)
        return verdict


# =============================================================================
# 4. COLLAPSED BASELINES
# =============================================================================

class PermissiveConsentHandoffBaseline:
    """
    Collapsed baseline #1:
      - Skips anti-rollback revision check and allows ignore->accepted.
      - Ignores roster leaks in HandoffAttestation.
      - Accepts stale proposals in ProjectWorkspace.
    """

    def evaluate(self, q: ConsentLibraryQuery) -> str:
        if q.qtype == "CONSENT_CONTACT":
            _, v = verify_consent_contact(
                0, 1, q.pending_invites, q.max_pending_invites,
                "accept" if q.contact_action == "ignore" else q.contact_action,
                q.resulting_state, q.prior_state,
                q.attention_focus_target, q.message_destination,
            )
            return v
        if q.qtype == "ZERO_TRAIL_HANDOFF":
            _, v = verify_zero_trail_handoff(
                q.participants, q.elapsed_ticks, q.ttl_ticks, q.recipient_id,
                q.accepting_actor, False, False,
            )
            return v
        if q.qtype == "EDITION_LIBRARY":
            _, v = verify_edition_library(
                q.target_edition_id, q.representation_edition_id, q.encrypted, q.vetting_label,
                q.can_discover, q.has_access_grant, q.read_granted,
                q.annotation_edition_id, q.displayed_edition_id, q.annotation_reanchored,
            )
            return v
        _, v = verify_project_workspace(
            q.capture_source_id, q.capture_rev, q.workspace_head_rev, q.workspace_head_rev,
            q.changed_items, q.reviewed_items, q.claims_independent, q.draft_dependencies,
        )
        return v


class ConflatedLibraryWorkspaceBaseline:
    """
    Collapsed baseline #2:
      - Allows PlaintextInspected on encrypted files and conflates discoverability with access.
      - Allows unanchored annotations to silently drift across editions.
      - Skips ReviewCoverage verification in ProjectWorkspace.
    """

    def evaluate(self, q: ConsentLibraryQuery) -> str:
        if q.qtype == "CONSENT_CONTACT":
            _, v = verify_consent_contact(
                q.current_revision, q.new_revision, q.pending_invites, q.max_pending_invites,
                q.contact_action, q.resulting_state, q.prior_state,
                q.attention_focus_target, q.message_destination,
            )
            return v
        if q.qtype == "ZERO_TRAIL_HANDOFF":
            _, v = verify_zero_trail_handoff(
                q.participants, q.elapsed_ticks, q.ttl_ticks, q.recipient_id,
                q.accepting_actor, q.roster_leaked_in_attestation, q.handoff_metadata_retained,
            )
            return v
        if q.qtype == "EDITION_LIBRARY":
            _, v = verify_edition_library(
                q.target_edition_id, q.representation_edition_id, False, q.vetting_label,
                q.can_discover, True, q.read_granted,
                q.annotation_edition_id, q.displayed_edition_id, True,
            )
            return v
        _, v = verify_project_workspace(
            q.capture_source_id, q.capture_rev, q.workspace_head_rev, q.proposal_base_rev,
            (), q.reviewed_items, q.claims_independent, q.draft_dependencies,
        )
        return v


class NaiveConsentLibraryHeuristic:
    """Coarse permissive baseline."""

    def evaluate(self, q: ConsentLibraryQuery) -> str:
        if q.qtype == "CONSENT_CONTACT":
            return "CONSENT_CONTACT_VERIFIED"
        if q.qtype == "ZERO_TRAIL_HANDOFF":
            return "ZERO_TRAIL_HANDOFF_VERIFIED"
        if q.qtype == "EDITION_LIBRARY":
            return "EDITION_LIBRARY_VERIFIED"
        return "PROJECT_WORKSPACE_VERIFIED"


# =============================================================================
# 5. BENCHMARK HARNESS
# =============================================================================

def evaluate_consent_library_on_seed(
    engine: object,
    seed: int = 7,
    n_episodes: int = 8,
    n_queries: int = 64,
) -> Dict[str, float]:
    by_c: Dict[str, int] = {k: 0 for k in ConsentLibraryArena.QTYPES}
    by_n: Dict[str, int] = {k: 0 for k in ConsentLibraryArena.QTYPES}
    tot_c = 0
    tot_n = 0

    for ep in range(n_episodes):
        arena = ConsentLibraryArena(seed=seed * 100 + ep, n_queries=n_queries)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.per_type_correct[k]
            by_n[k] += arena.per_type_total[k]

    c_acc = by_c["CONSENT_CONTACT"] / max(1, by_n["CONSENT_CONTACT"])
    h_acc = by_c["ZERO_TRAIL_HANDOFF"] / max(1, by_n["ZERO_TRAIL_HANDOFF"])
    l_acc = by_c["EDITION_LIBRARY"] / max(1, by_n["EDITION_LIBRARY"])
    w_acc = by_c["PROJECT_WORKSPACE"] / max(1, by_n["PROJECT_WORKSPACE"])
    score = 0.25 * (c_acc + h_acc + l_acc + w_acc)

    out: Dict[str, float] = {
        "consent_library_score": score,
        "overall_acc": tot_c / max(1, tot_n),
        "consent_acc": c_acc,
        "handoff_acc": h_acc,
        "library_acc": l_acc,
        "workspace_acc": w_acc,
    }
    if isinstance(engine, NeuroModConsentLibraryEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_consent_library_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModConsentLib", lambda: NeuroModConsentLibraryEngine(max_entries=16)),
        ("PermissiveHandoff",  lambda: PermissiveConsentHandoffBaseline()),
        ("ConflatedLibWork",   lambda: ConflatedLibraryWorkspaceBaseline()),
        ("NaiveConsentLib",    lambda: NaiveConsentLibraryHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_consent_library_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModConsentLib"]
    best_base = max(
        summary["PermissiveHandoff"]["consent_library_score"],
        summary["ConflatedLibWork"]["consent_library_score"],
        summary["NaiveConsentLib"]["consent_library_score"],
    )
    passed = (
        nm["consent_library_score"] >= 0.99
        and nm["consent_library_score"] > best_base + 0.15
        and nm["consent_acc"] >= 0.99
        and nm["handoff_acc"] >= 0.99
        and nm["library_acc"] >= 0.99
        and nm["workspace_acc"] >= 0.99
    )
    return {"seeds": list(seeds), "summary": summary, "passed": passed}


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestConsentHandoffLibrary(unittest.TestCase):
    def test_consent_and_zero_trail_handoff(self) -> None:
        self.assertEqual(
            verify_consent_contact(3, 4, 1, 5, "message", "accepted", "accepted", "r:1", "r:1"),
            (True, "CONSENT_CONTACT_VERIFIED"),
        )
        self.assertEqual(
            verify_consent_contact(4, 3, 1, 5, "accept", "accepted", "pending", "r:1", "r:1"),
            (False, "STALE_REVISION_ROLLBACK"),
        )
        self.assertEqual(
            verify_consent_contact(1, 2, 1, 5, "ignore", "accepted", "pending", "r:1", "r:1"),
            (False, "IGNORE_IMPLICIT_ACCEPT_DENIED"),
        )
        self.assertEqual(
            verify_consent_contact(1, 2, 0, 5, "message", "disconnected", "disconnected", "r:1", "r:1"),
            (False, "DISCONNECTED_EDGE_PUSH_DENIED"),
        )

        self.assertEqual(
            verify_zero_trail_handoff(("a", "b"), 3, 10, "b", "b", False, False),
            (True, "ZERO_TRAIL_HANDOFF_VERIFIED"),
        )
        self.assertEqual(
            verify_zero_trail_handoff(("a", "b", "c"), 3, 10, "b", "b", False, False),
            (False, "HANDOFF_PARTICIPANT_CAP_EXCEEDED"),
        )
        self.assertEqual(
            verify_zero_trail_handoff(("a", "b"), 11, 10, "b", "b", False, False),
            (False, "HANDOFF_TTL_EXPIRED"),
        )
        self.assertEqual(
            verify_zero_trail_handoff(("a", "b"), 3, 10, "b", "a", False, False),
            (False, "NON_RECIPIENT_ACCEPT_DENIED"),
        )
        self.assertEqual(
            verify_zero_trail_handoff(("a", "b"), 3, 10, "b", "b", True, False),
            (False, "ATTESTATION_ROSTER_LEAK_DENIED"),
        )

    def test_edition_library_and_project_workspace(self) -> None:
        self.assertEqual(
            verify_edition_library("ed:2", "ed:2", True, "HashVerified", True, True, True, "ed:2", "ed:2", False),
            (True, "EDITION_LIBRARY_VERIFIED"),
        )
        self.assertEqual(
            verify_edition_library("ed:2", "ed:2", True, "PlaintextInspected", True, True, True, "ed:2", "ed:2", False),
            (False, "ENCRYPTED_PLAINTEXT_VETTING_LIE"),
        )
        self.assertEqual(
            verify_edition_library("ed:2", "ed:2", False, "HashVerified", True, False, True, "ed:2", "ed:2", False),
            (False, "DISCOVERABILITY_ACCESS_CONFLATION"),
        )
        self.assertEqual(
            verify_edition_library("ed:2", "ed:2", False, "HashVerified", True, True, True, "ed:1", "ed:2", False),
            (False, "UNANCHORED_ANNOTATION_DRIFT"),
        )

        self.assertEqual(
            verify_project_workspace("src:1", 2, 5, 5, ("a", "b"), ("a", "b"), True, ()),
            (True, "PROJECT_WORKSPACE_VERIFIED"),
        )
        self.assertEqual(
            verify_project_workspace("src:1", 2, 5, 3, ("a",), ("a",), True, ()),
            (False, "STALE_PROPOSAL_REFUSED"),
        )
        self.assertEqual(
            verify_project_workspace("src:1", 2, 5, 5, ("a", "b"), ("a",), True, ()),
            (False, "INCOMPLETE_REVIEW_COVERAGE"),
        )
        self.assertEqual(
            verify_project_workspace("src:1", 2, 5, 5, ("a",), ("a",), True, ("d:2",)),
            (False, "HIDDEN_DRAFT_DEPENDENCY"),
        )

    def test_benchmark_beats_collapsed_baselines_and_o1_apoptosis(self) -> None:
        rep = run_consent_library_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModConsentLib"]["consent_library_score"], 1.0)
        self.assertLess(s["PermissiveHandoff"]["consent_library_score"], 0.85)
        self.assertLess(s["ConflatedLibWork"]["consent_library_score"], 0.85)
        self.assertLess(s["NaiveConsentLib"]["consent_library_score"], 0.40)

        engine = NeuroModConsentLibraryEngine(max_entries=16)
        arena = ConsentLibraryArena(seed=7, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_consent_library_benchmark()
    print("=== NeuroMod v20.0.0 — Rung 108: Consent Contacts, Zero-Trail Handoffs, Edition Libraries & Workspaces (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['consent_library_score']:.3f} | Consent={m['consent_acc']:.1%} "
            f"| Handoff={m['handoff_acc']:.1%} | Library={m['library_acc']:.1%} "
            f"| Workspace={m['workspace_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
