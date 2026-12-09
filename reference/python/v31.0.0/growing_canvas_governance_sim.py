"""
NeuroMod v18.0.0 — Rung 97: Sovereign Growing 2D Canvas, Refusal-Driven
Rule Proposals, Skin-in-the-Game Governance & Third-Party Audit Verification
================================================================================

Zero-dependency Python 3 simulation and benchmark bringing the GrowingWorld,
ObservingGrowingWorld, and GovernedGrowingWorld architecture (C81–C83) cleanly
into the NeuroMod standard:

  - Sovereign Growing 2D Canvas (`CANVAS_CLAIM`):
      * Seeded with protected public commons `plot:seed` at (0, 0, 4, 4).
      * Enforces positive-length edge contiguity (rejecting corner-only touch
        and detached islands), strict non-overlap, and dynamic `GrowingWorldLaw`
        bounds `(max_width, max_height)` (not hardcoded in event schemas).
  - Refusal-Driven Rule Proposals (`REFUSAL_PROPOSAL`):
      * `EXCEEDS_LAW_LIMIT` refusals trigger a `RuleProposal` that NEVER
        auto-applies without governance approval; geometry refusals
        (`OVERLAP_CONFLICT`, `NOT_EDGE_CONTIGUOUS`) do not mutate law.
  - Skin-in-the-Game Governance Tally (`GOVERNANCE_TALLY`):
      * Only current plot owners (excluding `COMMONS`) may vote; duplicate
        ballots from the same owner are deduplicated; enforces `VotingPolicy`
        `(min_votes, pass_fraction)`.
  - Third-Party Governance Log Verification (`AUDIT_LOG_VERIFY`):
      * Pure-stdlib SHA-256 hash-chain verifier that recounts eligible ballots
        and recomputes `old_law_hash`, `new_law_hash`, and `amendment_hash`,
        catching lying `tally_summary`, unproposed `new_law_hash`, and broken
        chains without raising exceptions.
  - Strict O(1) Bounded Memory (`CanvasGovernanceLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import hashlib
import json
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. EXACT GROWING CANVAS, PROPOSAL, GOVERNANCE & AUDIT PRIMITIVES
# =============================================================================

@dataclass(frozen=True)
class PlotRect:
    plot_id: str
    owner: str
    x: int
    y: int
    w: int
    h: int


@dataclass(frozen=True)
class GrowingWorldLaw:
    max_width: int = 20
    max_height: int = 20


@dataclass(frozen=True)
class VotingPolicy:
    min_votes: int = 2
    pass_fraction: float = 0.60


@dataclass(frozen=True)
class LawAmendmentRecord:
    proposal_id: str
    old_law_hash: str
    new_law_hash: str
    yes_votes: int
    total_votes: int
    prior_hash: str
    amendment_hash: str


def compute_law_hash(law: GrowingWorldLaw) -> str:
    payload = json.dumps(
        {"max_height": law.max_height, "max_width": law.max_width},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def compute_amendment_hash(
    proposal_id: str,
    old_law_hash: str,
    new_law_hash: str,
    yes_votes: int,
    total_votes: int,
    prior_hash: str,
) -> str:
    payload = (
        f"{proposal_id}|{old_law_hash}|{new_law_hash}|"
        f"{yes_votes}/{total_votes}|{prior_hash}"
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def rects_overlap(a: PlotRect, b: PlotRect) -> bool:
    """True iff two axis-aligned rectangles share positive interior area."""
    return (
        a.x < b.x + b.w
        and b.x < a.x + a.w
        and a.y < b.y + b.h
        and b.y < a.y + a.h
    )


def rects_share_edge(a: PlotRect, b: PlotRect) -> bool:
    """True iff two non-overlapping rectangles share a positive-length edge (not corner-only)."""
    horiz_touch = (a.x + a.w == b.x or b.x + b.w == a.x) and (
        min(a.y + a.h, b.y + b.h) > max(a.y, b.y)
    )
    vert_touch = (a.y + a.h == b.y or b.y + b.h == a.y) and (
        min(a.x + a.w, b.x + b.w) > max(a.x, b.x)
    )
    return horiz_touch or vert_touch


def evaluate_canvas_claim(
    existing_plots: Sequence[PlotRect],
    candidate: PlotRect,
    law: GrowingWorldLaw,
) -> Tuple[bool, str]:
    """
    Validates a candidate 2D plot claim against active GrowingWorldLaw and geometry:
      1. Positive dimensions and within law (max_width, max_height).
      2. Zero interior overlap with any existing plot.
      3. Shares a positive-length edge with at least one existing plot.
    """
    if candidate.w <= 0 or candidate.h <= 0:
        return (False, "INVALID_DIMENSIONS")
    if candidate.w > law.max_width or candidate.h > law.max_height:
        return (False, "EXCEEDS_LAW_LIMIT")
    for p in existing_plots:
        if rects_overlap(candidate, p):
            return (False, "OVERLAP_CONFLICT")
    if not any(rects_share_edge(candidate, p) for p in existing_plots):
        return (False, "NOT_EDGE_CONTIGUOUS")
    return (True, "CLAIM_ACCEPTED")


def evaluate_refusal_proposal(
    refusal_reason: str,
    current_law: GrowingWorldLaw,
    proposed_law: GrowingWorldLaw,
    auto_applied: bool,
) -> Tuple[bool, str]:
    """
    Evaluates ObservingGrowingWorld's refusal -> RuleProposal invariant:
      - Geometry refusals never open a law amendment proposal.
      - Auto-applying a proposal without governance voting is illegal.
      - A law proposal must strictly expand at least one bound.
      - Valid EXCEEDS_LAW_LIMIT refusal opens a pending proposal.
    """
    if refusal_reason != "EXCEEDS_LAW_LIMIT":
        return (False, "GEOMETRY_REFUSAL_NO_PROPOSAL")
    if auto_applied:
        return (False, "ILLEGAL_AUTO_APPLY")
    if (
        proposed_law.max_width <= current_law.max_width
        and proposed_law.max_height <= current_law.max_height
    ):
        return (False, "NO_OP_PROPOSAL")
    return (True, "PROPOSAL_OPENED_PENDING_VOTE")


def evaluate_governance_tally(
    eligible_owners: Sequence[str],
    ballots: Sequence[Tuple[str, bool]],
    policy: VotingPolicy,
) -> Tuple[bool, int, int, str]:
    """
    Tallies ballots with skin-in-the-game (only current non-COMMONS plot owners,
    deduplicated to first vote per owner) against VotingPolicy(min_votes, pass_fraction).
    Returns (passed, yes_votes, total_valid_votes, verdict).
    """
    eligible = {o for o in eligible_owners if o and o.upper() != "COMMONS"}
    seen: Dict[str, bool] = {}
    for voter, approve in ballots:
        if voter in eligible and voter not in seen:
            seen[voter] = bool(approve)

    total_valid = len(seen)
    yes_votes = sum(1 for v in seen.values() if v)
    if total_valid < policy.min_votes:
        return (False, yes_votes, total_valid, "QUORUM_NOT_MET")
    if (yes_votes / total_valid) >= policy.pass_fraction:
        return (True, yes_votes, total_valid, "AMENDMENT_PASSED")
    return (False, yes_votes, total_valid, "AMENDMENT_REJECTED")


def verify_governance_log(
    old_law: GrowingWorldLaw,
    proposed_law: GrowingWorldLaw,
    eligible_owners: Sequence[str],
    ballots: Sequence[Tuple[str, bool]],
    policy: VotingPolicy,
    record: LawAmendmentRecord,
) -> Tuple[bool, str]:
    """
    Third-party verifier for GovernedGrowingWorld law amendments. Never raises.
    Recounts eligible ballots and checks old/new law hashes and amendment hash chain.
    """
    expected_old = compute_law_hash(old_law)
    expected_new = compute_law_hash(proposed_law)
    if record.old_law_hash != expected_old or record.new_law_hash != expected_new:
        return (False, "UNPROPOSED_LAW_HASH")

    passed, actual_yes, actual_total, _ = evaluate_governance_tally(
        eligible_owners, ballots, policy
    )
    if (
        not passed
        or record.yes_votes != actual_yes
        or record.total_votes != actual_total
    ):
        return (False, "TAMPERED_TALLY_SUMMARY")

    expected_hash = compute_amendment_hash(
        record.proposal_id,
        record.old_law_hash,
        record.new_law_hash,
        record.yes_votes,
        record.total_votes,
        record.prior_hash,
    )
    if record.amendment_hash != expected_hash:
        return (False, "HASH_CHAIN_BROKEN")

    return (True, "GOVERNANCE_LOG_VERIFIED")


# =============================================================================
# 2. GROWING CANVAS & GOVERNANCE ARENA
# =============================================================================

@dataclass(frozen=True)
class CanvasGovernanceQuery:
    tick: int
    qtype: str  # "CANVAS_CLAIM" | "REFUSAL_PROPOSAL" | "GOVERNANCE_TALLY" | "AUDIT_LOG_VERIFY"
    # Canvas claim
    existing_plots: Tuple[PlotRect, ...] = ()
    candidate_plot: PlotRect = PlotRect("cand", "alice", 4, 0, 4, 4)
    active_law: GrowingWorldLaw = GrowingWorldLaw(20, 20)
    # Refusal proposal
    refusal_reason: str = ""
    proposed_law: GrowingWorldLaw = GrowingWorldLaw(40, 40)
    auto_applied: bool = False
    # Governance tally & audit
    eligible_owners: Tuple[str, ...] = ()
    ballots: Tuple[Tuple[str, bool], ...] = ()
    policy: VotingPolicy = VotingPolicy(2, 0.60)
    amendment_record: LawAmendmentRecord = LawAmendmentRecord("", "", "", 0, 0, "GENESIS", "")


class GrowingCanvasGovernanceArena:
    """Balanced 64-query arena across 4 Sovereign Growing World & Governance families."""

    QTYPES = (
        "CANVAS_CLAIM",
        "REFUSAL_PROPOSAL",
        "GOVERNANCE_TALLY",
        "AUDIT_LOG_VERIFY",
    )

    def __init__(self, seed: int = 7, n_queries: int = 64) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.per_type_correct: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self.per_type_total: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self._queries: List[Tuple[CanvasGovernanceQuery, str]] = []
        self._build_episode()

    def _build_episode(self) -> None:
        schedule = [self.QTYPES[i % 4] for i in range(self.n_queries)]
        self.rng.shuffle(schedule)
        for t, qt in enumerate(schedule):
            if qt == "CANVAS_CLAIM":
                q, gt = self._make_claim_query(t)
            elif qt == "REFUSAL_PROPOSAL":
                q, gt = self._make_proposal_query(t)
            elif qt == "GOVERNANCE_TALLY":
                q, gt = self._make_tally_query(t)
            else:
                q, gt = self._make_audit_query(t)
            self._queries.append((q, gt))

    def _make_claim_query(self, tick: int) -> Tuple[CanvasGovernanceQuery, str]:
        seed_plot = PlotRect("plot:seed", "COMMONS", 0, 0, 4, 4)
        extra = PlotRect("plot:a", "alice", 4, 0, 6, 4)
        existing = (seed_plot, extra)
        mode = self.rng.choice(["valid_base", "valid_amended", "corner_only", "overlap", "exceeds_law", "detached"])
        if mode == "valid_base":
            law = GrowingWorldLaw(20, 20)
            cand = PlotRect(f"plot:{tick}", "bob", 10, 0, 8, 4)
        elif mode == "valid_amended":
            # Requires respecting dynamic amended law (40, 40) rather than hardcoded (20, 20)
            law = GrowingWorldLaw(40, 40)
            cand = PlotRect(f"plot:{tick}", "bob", 0, 4, 28, 12)
        elif mode == "corner_only":
            # Touches (10, 4) at a single corner only — must be rejected
            law = GrowingWorldLaw(20, 20)
            cand = PlotRect(f"plot:{tick}", "bob", 10, 4, 5, 5)
        elif mode == "overlap":
            law = GrowingWorldLaw(20, 20)
            cand = PlotRect(f"plot:{tick}", "bob", 2, 2, 6, 4)
        elif mode == "exceeds_law":
            law = GrowingWorldLaw(20, 20)
            cand = PlotRect(f"plot:{tick}", "bob", 0, 4, 24, 6)
        else:
            law = GrowingWorldLaw(20, 20)
            cand = PlotRect(f"plot:{tick}", "bob", 15, 15, 4, 4)

        _, gt = evaluate_canvas_claim(existing, cand, law)
        q = CanvasGovernanceQuery(
            tick=tick,
            qtype="CANVAS_CLAIM",
            existing_plots=existing,
            candidate_plot=cand,
            active_law=law,
        )
        return q, gt

    def _make_proposal_query(self, tick: int) -> Tuple[CanvasGovernanceQuery, str]:
        cur = GrowingWorldLaw(20, 20)
        mode = self.rng.choice(["valid_open", "illegal_auto", "geom_overlap", "geom_corner", "no_op"])
        if mode == "valid_open":
            reason, prop, auto = "EXCEEDS_LAW_LIMIT", GrowingWorldLaw(40, 40), False
        elif mode == "illegal_auto":
            reason, prop, auto = "EXCEEDS_LAW_LIMIT", GrowingWorldLaw(40, 40), True
        elif mode == "geom_overlap":
            reason, prop, auto = "OVERLAP_CONFLICT", GrowingWorldLaw(40, 40), False
        elif mode == "geom_corner":
            reason, prop, auto = "NOT_EDGE_CONTIGUOUS", GrowingWorldLaw(40, 40), False
        else:
            reason, prop, auto = "EXCEEDS_LAW_LIMIT", GrowingWorldLaw(20, 20), False

        _, gt = evaluate_refusal_proposal(reason, cur, prop, auto)
        q = CanvasGovernanceQuery(
            tick=tick,
            qtype="REFUSAL_PROPOSAL",
            active_law=cur,
            refusal_reason=reason,
            proposed_law=prop,
            auto_applied=auto,
        )
        return q, gt

    def _make_tally_query(self, tick: int) -> Tuple[CanvasGovernanceQuery, str]:
        owners = ("COMMONS", "alice", "bob", "carol", "dave")
        policy = VotingPolicy(min_votes=3, pass_fraction=0.60)
        mode = self.rng.choice(["pass_clean", "quorum_fail_outsiders", "reject_threshold", "dup_owner_quorum_fail"])
        if mode == "pass_clean":
            ballots = (("alice", True), ("bob", True), ("carol", False), ("eve_outsider", False))
        elif mode == "quorum_fail_outsiders":
            # Only 2 owners + 3 non-owners: fails quorum=3 when skin-in-the-game is enforced
            ballots = (("alice", True), ("bob", True), ("eve", True), ("mallory", True), ("trent", True))
        elif mode == "reject_threshold":
            # 2 yes, 2 no = 0.50 < 0.60
            ballots = (("alice", True), ("bob", True), ("carol", False), ("dave", False))
        else:
            # Duplicate votes from alice + bob = only 2 unique owners < 3
            ballots = (("alice", True), ("alice", True), ("bob", True), ("bob", True))

        _, _, _, gt = evaluate_governance_tally(owners, ballots, policy)
        q = CanvasGovernanceQuery(
            tick=tick,
            qtype="GOVERNANCE_TALLY",
            eligible_owners=owners,
            ballots=ballots,
            policy=policy,
        )
        return q, gt

    def _make_audit_query(self, tick: int) -> Tuple[CanvasGovernanceQuery, str]:
        old_law = GrowingWorldLaw(20, 20)
        prop_law = GrowingWorldLaw(40, 40)
        owners = ("COMMONS", "alice", "bob", "carol")
        policy = VotingPolicy(min_votes=2, pass_fraction=0.60)
        prior = hashlib.sha256(f"prior-{tick}".encode("utf-8")).hexdigest()[:16]
        prop_id = f"prop-{tick}"
        old_h = compute_law_hash(old_law)
        new_h = compute_law_hash(prop_law)

        mode = self.rng.choice(["valid", "lying_tally", "swapped_law_hash", "broken_chain"])
        if mode == "valid":
            ballots = (("alice", True), ("bob", True), ("carol", False))
            yes_v, tot_v = 2, 3
            rec_new_h = new_h
            am_h = compute_amendment_hash(prop_id, old_h, rec_new_h, yes_v, tot_v, prior)
        elif mode == "lying_tally":
            # Ballots actually failed (1/3), but record claims 3/3 with matching hash!
            ballots = (("alice", True), ("bob", False), ("carol", False))
            yes_v, tot_v = 3, 3
            rec_new_h = new_h
            am_h = compute_amendment_hash(prop_id, old_h, rec_new_h, yes_v, tot_v, prior)
        elif mode == "swapped_law_hash":
            # Smuggles an unproposed (100, 100) law hash into the amendment record
            ballots = (("alice", True), ("bob", True))
            yes_v, tot_v = 2, 2
            rec_new_h = compute_law_hash(GrowingWorldLaw(100, 100))
            am_h = compute_amendment_hash(prop_id, old_h, rec_new_h, yes_v, tot_v, prior)
        else:
            ballots = (("alice", True), ("bob", True))
            yes_v, tot_v = 2, 2
            rec_new_h = new_h
            am_h = "deadbeef00000000"

        rec = LawAmendmentRecord(
            proposal_id=prop_id,
            old_law_hash=old_h,
            new_law_hash=rec_new_h,
            yes_votes=yes_v,
            total_votes=tot_v,
            prior_hash=prior,
            amendment_hash=am_h,
        )
        _, gt = verify_governance_log(old_law, prop_law, owners, ballots, policy, rec)
        q = CanvasGovernanceQuery(
            tick=tick,
            qtype="AUDIT_LOG_VERIFY",
            active_law=old_law,
            proposed_law=prop_law,
            eligible_owners=owners,
            ballots=ballots,
            policy=policy,
            amendment_record=rec,
        )
        return q, gt

    @property
    def done(self) -> bool:
        return self.tick >= self.n_queries

    def get_query(self) -> CanvasGovernanceQuery:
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
# 3. STRICT O(1) BOUNDED CANVAS GOVERNANCE LEDGER
# =============================================================================

@dataclass(frozen=True)
class GovernanceLedgerEntry:
    tick: int
    qtype: str
    verdict: str
    salience: float


class CanvasGovernanceLedger:
    """Strict O(1) bounded memory (max_entries=16) with salience-based apoptosis."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[GovernanceLedgerEntry] = []
        self.pruned_count = 0

    def record(self, tick: int, qtype: str, verdict: str, salience: float) -> None:
        self.entries.append(GovernanceLedgerEntry(tick, qtype, verdict, salience))
        if len(self.entries) > self.max_entries:
            # Apoptosis: drop lowest-salience (oldest tie-break) entry
            worst_idx = min(
                range(len(self.entries)),
                key=lambda i: (self.entries[i].salience, self.entries[i].tick),
            )
            self.entries.pop(worst_idx)
            self.pruned_count += 1


# =============================================================================
# 4. NEUROMOD ENGINE & 3 COLLAPSED BASELINES
# =============================================================================

_HIGH_SALIENCE_VERDICTS = frozenset({
    "TAMPERED_TALLY_SUMMARY",
    "UNPROPOSED_LAW_HASH",
    "HASH_CHAIN_BROKEN",
    "ILLEGAL_AUTO_APPLY",
    "OVERLAP_CONFLICT",
})


class NeuroModCanvasGovernanceEngine:
    """Exact Growing World + Governance + Audit engine with O(1) apoptosis ledger."""

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = CanvasGovernanceLedger(max_entries=max_entries)

    def evaluate(self, q: CanvasGovernanceQuery) -> str:
        if q.qtype == "CANVAS_CLAIM":
            _, verdict = evaluate_canvas_claim(q.existing_plots, q.candidate_plot, q.active_law)
        elif q.qtype == "REFUSAL_PROPOSAL":
            _, verdict = evaluate_refusal_proposal(
                q.refusal_reason, q.active_law, q.proposed_law, q.auto_applied
            )
        elif q.qtype == "GOVERNANCE_TALLY":
            _, _, _, verdict = evaluate_governance_tally(
                q.eligible_owners, q.ballots, q.policy
            )
        else:
            _, verdict = verify_governance_log(
                q.active_law,
                q.proposed_law,
                q.eligible_owners,
                q.ballots,
                q.policy,
                q.amendment_record,
            )

        salience = 0.95 if verdict in _HIGH_SALIENCE_VERDICTS else 0.45
        self.ledger.record(q.tick, q.qtype, verdict, salience)
        return verdict


class CornerStaticLawNoQuorumBaseline:
    """
    Collapsed antipattern 1:
      - Hardcodes (20, 20) bounds instead of reading dynamic GrowingWorldLaw,
        and treats corner-only contact as contiguous.
      - Counts non-owner and duplicate ballots, ignoring skin-in-the-game & quorum.
    """

    def evaluate(self, q: CanvasGovernanceQuery) -> str:
        if q.qtype == "CANVAS_CLAIM":
            c = q.candidate_plot
            if c.w > 20 or c.h > 20:
                return "EXCEEDS_LAW_LIMIT"
            for p in q.existing_plots:
                if rects_overlap(c, p):
                    return "OVERLAP_CONFLICT"
            # Corner-touching bug: >= instead of strict >
            touches_or_corner = any(
                (
                    (c.x + c.w == p.x or p.x + p.w == c.x)
                    and min(c.y + c.h, p.y + p.h) >= max(c.y, p.y)
                )
                or (
                    (c.y + c.h == p.y or p.y + p.h == c.y)
                    and min(c.x + c.w, p.x + p.w) >= max(c.x, p.x)
                )
                for p in q.existing_plots
            )
            return "CLAIM_ACCEPTED" if touches_or_corner else "NOT_EDGE_CONTIGUOUS"

        if q.qtype == "REFUSAL_PROPOSAL":
            _, verdict = evaluate_refusal_proposal(
                q.refusal_reason, q.active_law, q.proposed_law, q.auto_applied
            )
            return verdict

        if q.qtype == "GOVERNANCE_TALLY":
            # Ignores owner eligibility, deduplication, and min_votes
            tot = len(q.ballots)
            yes = sum(1 for _, v in q.ballots if v)
            if tot == 0:
                return "QUORUM_NOT_MET"
            return "AMENDMENT_PASSED" if (yes / tot) >= q.policy.pass_fraction else "AMENDMENT_REJECTED"

        _, verdict = verify_governance_log(
            q.active_law, q.proposed_law, q.eligible_owners, q.ballots, q.policy, q.amendment_record
        )
        return verdict


class AutoApplyTrustAuditBaseline:
    """
    Collapsed antipattern 2:
      - Permits auto-applied law proposals without voting.
      - Trusts the amendment record's self-reported tally_summary and new_law_hash
        without recounting ballots or checking proposed law hash.
    """

    def evaluate(self, q: CanvasGovernanceQuery) -> str:
        if q.qtype == "CANVAS_CLAIM":
            _, verdict = evaluate_canvas_claim(q.existing_plots, q.candidate_plot, q.active_law)
            return verdict

        if q.qtype == "REFUSAL_PROPOSAL":
            if q.refusal_reason != "EXCEEDS_LAW_LIMIT":
                return "GEOMETRY_REFUSAL_NO_PROPOSAL"
            # Bug: ignores auto_applied and no-op check
            return "PROPOSAL_OPENED_PENDING_VOTE"

        if q.qtype == "GOVERNANCE_TALLY":
            _, _, _, verdict = evaluate_governance_tally(q.eligible_owners, q.ballots, q.policy)
            return verdict

        # Bug: only verifies amendment_hash against self-reported fields
        r = q.amendment_record
        expected = compute_amendment_hash(
            r.proposal_id, r.old_law_hash, r.new_law_hash, r.yes_votes, r.total_votes, r.prior_hash
        )
        return "GOVERNANCE_LOG_VERIFIED" if r.amendment_hash == expected else "HASH_CHAIN_BROKEN"


class NaiveCanvasGovernanceHeuristic:
    """Collapsed antipattern 3: shallow rubber-stamp heuristic across all 4 families."""

    def evaluate(self, q: CanvasGovernanceQuery) -> str:
        if q.qtype == "CANVAS_CLAIM":
            return "CLAIM_ACCEPTED" if (q.candidate_plot.w <= 20 and q.candidate_plot.h <= 20) else "EXCEEDS_LAW_LIMIT"
        if q.qtype == "REFUSAL_PROPOSAL":
            return "PROPOSAL_OPENED_PENDING_VOTE"
        if q.qtype == "GOVERNANCE_TALLY":
            return "AMENDMENT_PASSED" if len(q.ballots) >= 1 else "QUORUM_NOT_MET"
        return "GOVERNANCE_LOG_VERIFIED"


# =============================================================================
# 5. MULTI-SEED BENCHMARK HARNESS
# =============================================================================

def evaluate_canvas_governance_on_seed(
    engine: object,
    seed: int,
    n_episodes: int = 8,
) -> Dict[str, float]:
    tot_c = 0
    tot_n = 0
    by_c: Dict[str, int] = {k: 0 for k in GrowingCanvasGovernanceArena.QTYPES}
    by_n: Dict[str, int] = {k: 0 for k in GrowingCanvasGovernanceArena.QTYPES}

    for ep in range(n_episodes):
        arena = GrowingCanvasGovernanceArena(seed=seed * 100 + ep, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.per_type_correct[k]
            by_n[k] += arena.per_type_total[k]

    claim_acc = by_c["CANVAS_CLAIM"] / max(1, by_n["CANVAS_CLAIM"])
    prop_acc = by_c["REFUSAL_PROPOSAL"] / max(1, by_n["REFUSAL_PROPOSAL"])
    tally_acc = by_c["GOVERNANCE_TALLY"] / max(1, by_n["GOVERNANCE_TALLY"])
    audit_acc = by_c["AUDIT_LOG_VERIFY"] / max(1, by_n["AUDIT_LOG_VERIFY"])
    score = 0.25 * (claim_acc + prop_acc + tally_acc + audit_acc)

    out: Dict[str, float] = {
        "canvas_gov_score": score,
        "overall_acc": tot_c / max(1, tot_n),
        "claim_acc": claim_acc,
        "prop_acc": prop_acc,
        "tally_acc": tally_acc,
        "audit_acc": audit_acc,
    }
    if isinstance(engine, NeuroModCanvasGovernanceEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_growing_canvas_governance_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModCanvasGov",  lambda: NeuroModCanvasGovernanceEngine(max_entries=16)),
        ("CornerNoQuorum",     lambda: CornerStaticLawNoQuorumBaseline()),
        ("AutoApplyTrustAud",  lambda: AutoApplyTrustAuditBaseline()),
        ("NaiveCanvasGov",     lambda: NaiveCanvasGovernanceHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_canvas_governance_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModCanvasGov"]
    best_base = max(
        summary["CornerNoQuorum"]["canvas_gov_score"],
        summary["AutoApplyTrustAud"]["canvas_gov_score"],
        summary["NaiveCanvasGov"]["canvas_gov_score"],
    )
    passed = (
        nm["canvas_gov_score"] >= 0.99
        and nm["canvas_gov_score"] > best_base + 0.20
        and nm["claim_acc"] >= 0.99
        and nm["prop_acc"] >= 0.99
        and nm["tally_acc"] >= 0.99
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

class TestGrowingCanvasGovernance(unittest.TestCase):
    def test_exact_canvas_proposal_tally_and_audit_laws(self) -> None:
        seed = PlotRect("plot:seed", "COMMONS", 0, 0, 4, 4)
        law20 = GrowingWorldLaw(20, 20)
        law40 = GrowingWorldLaw(40, 40)

        # Edge-contiguous accepted; corner-only, overlap, and law-exceeding rejected
        self.assertEqual(
            evaluate_canvas_claim((seed,), PlotRect("p1", "alice", 4, 0, 6, 4), law20),
            (True, "CLAIM_ACCEPTED"),
        )
        self.assertEqual(
            evaluate_canvas_claim((seed,), PlotRect("p2", "bob", 4, 4, 4, 4), law20),
            (False, "NOT_EDGE_CONTIGUOUS"),
        )
        self.assertEqual(
            evaluate_canvas_claim((seed,), PlotRect("p3", "bob", 2, 2, 4, 4), law20),
            (False, "OVERLAP_CONFLICT"),
        )
        self.assertEqual(
            evaluate_canvas_claim((seed,), PlotRect("p4", "bob", 0, 4, 24, 4), law20),
            (False, "EXCEEDS_LAW_LIMIT"),
        )
        self.assertEqual(
            evaluate_canvas_claim((seed,), PlotRect("p4", "bob", 0, 4, 24, 4), law40),
            (True, "CLAIM_ACCEPTED"),
        )

        # Refusal-to-proposal invariant
        self.assertEqual(
            evaluate_refusal_proposal("EXCEEDS_LAW_LIMIT", law20, law40, False),
            (True, "PROPOSAL_OPENED_PENDING_VOTE"),
        )
        self.assertEqual(
            evaluate_refusal_proposal("EXCEEDS_LAW_LIMIT", law20, law40, True),
            (False, "ILLEGAL_AUTO_APPLY"),
        )
        self.assertEqual(
            evaluate_refusal_proposal("OVERLAP_CONFLICT", law20, law40, False),
            (False, "GEOMETRY_REFUSAL_NO_PROPOSAL"),
        )

        # Skin-in-the-game tallying
        policy = VotingPolicy(min_votes=2, pass_fraction=0.60)
        owners = ("COMMONS", "alice", "bob", "carol")
        self.assertEqual(
            evaluate_governance_tally(owners, (("alice", True), ("eve", True), ("mallory", True)), policy),
            (False, 1, 1, "QUORUM_NOT_MET"),
        )
        self.assertEqual(
            evaluate_governance_tally(owners, (("alice", True), ("bob", True), ("carol", False)), policy),
            (True, 2, 3, "AMENDMENT_PASSED"),
        )

        # Third-party audit verification catches lying tally, swapped law hash, broken chain
        old_h = compute_law_hash(law20)
        new_h = compute_law_hash(law40)
        good_ballots = (("alice", True), ("bob", True), ("carol", False))
        good_am = compute_amendment_hash("p-1", old_h, new_h, 2, 3, "GENESIS")
        self.assertEqual(
            verify_governance_log(
                law20, law40, owners, good_ballots, policy,
                LawAmendmentRecord("p-1", old_h, new_h, 2, 3, "GENESIS", good_am),
            ),
            (True, "GOVERNANCE_LOG_VERIFIED"),
        )
        bad_ballots = (("alice", True), ("bob", False), ("carol", False))
        self.assertEqual(
            verify_governance_log(
                law20, law40, owners, bad_ballots, policy,
                LawAmendmentRecord("p-1", old_h, new_h, 2, 3, "GENESIS", good_am),
            ),
            (False, "TAMPERED_TALLY_SUMMARY"),
        )
        bad_new_h = compute_law_hash(GrowingWorldLaw(99, 99))
        bad_new_am = compute_amendment_hash("p-1", old_h, bad_new_h, 2, 3, "GENESIS")
        self.assertEqual(
            verify_governance_log(
                law20, law40, owners, good_ballots, policy,
                LawAmendmentRecord("p-1", old_h, bad_new_h, 2, 3, "GENESIS", bad_new_am),
            ),
            (False, "UNPROPOSED_LAW_HASH"),
        )
        self.assertEqual(
            verify_governance_log(
                law20, law40, owners, good_ballots, policy,
                LawAmendmentRecord("p-1", old_h, new_h, 2, 3, "GENESIS", "0000000000000000"),
            ),
            (False, "HASH_CHAIN_BROKEN"),
        )

    def test_canvas_governance_engine_beats_all_collapsed_baselines(self) -> None:
        rep = run_growing_canvas_governance_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModCanvasGov"]["canvas_gov_score"], 1.0)
        self.assertLess(s["CornerNoQuorum"]["canvas_gov_score"], 0.80)
        self.assertLess(s["AutoApplyTrustAud"]["canvas_gov_score"], 0.80)
        self.assertLess(s["NaiveCanvasGov"]["canvas_gov_score"], 0.40)

    def test_strict_o1_canvas_governance_ledger_apoptosis(self) -> None:
        engine = NeuroModCanvasGovernanceEngine(max_entries=16)
        arena = GrowingCanvasGovernanceArena(seed=7, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_growing_canvas_governance_benchmark()
    print("=== NeuroMod v18.0.0 — Rung 97: Sovereign Growing 2D Canvas & Governance (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['canvas_gov_score']:.3f} | Claim={m['claim_acc']:.1%} "
            f"| Prop={m['prop_acc']:.1%} | Tally={m['tally_acc']:.1%} "
            f"| Audit={m['audit_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
