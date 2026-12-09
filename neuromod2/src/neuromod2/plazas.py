"""Independent finite-rule solvers for the sovereign-world curriculum."""

from collections import deque
from dataclasses import asdict
import hashlib
import hmac
import json


def digest(*fields):
    return hashlib.sha256("|".join(map(str, fields)).encode()).hexdigest()[:16]


def spans(a, b):
    return (
        min(a.x + a.w, b.x + b.w) - max(a.x, b.x),
        min(a.y + a.h, b.y + b.h) - max(a.y, b.y),
    )


def adjacent(a, b):
    x, y = spans(a, b)
    return min(x, y) == 0 and max(x, y) > 0


def vote(q):
    choices = {}
    owners = {o for o in q.eligible_owners if o and o.upper() != "COMMONS"}
    for who, yes in q.ballots:
        if who in owners:
            choices.setdefault(who, yes)
    return sum(choices.values()), len(choices)


def canvas(q):
    law = q.active_law
    if q.qtype == "CANVAS_CLAIM":
        p = q.candidate_plot
        if min(p.w, p.h) <= 0:
            return "INVALID_DIMENSIONS"
        if p.w > law.max_width or p.h > law.max_height:
            return "EXCEEDS_LAW_LIMIT"
        if any(min(spans(p, b)) > 0 for b in q.existing_plots):
            return "OVERLAP_CONFLICT"
        return (
            "CLAIM_ACCEPTED"
            if any(adjacent(p, b) for b in q.existing_plots)
            else "NOT_EDGE_CONTIGUOUS"
        )
    if q.qtype == "REFUSAL_PROPOSAL":
        if q.refusal_reason != "EXCEEDS_LAW_LIMIT":
            return "GEOMETRY_REFUSAL_NO_PROPOSAL"
        if q.auto_applied:
            return "ILLEGAL_AUTO_APPLY"
        if (
            q.proposed_law.max_width <= law.max_width
            and q.proposed_law.max_height <= law.max_height
        ):
            return "NO_OP_PROPOSAL"
        return "PROPOSAL_OPENED_PENDING_VOTE"
    yes, total = vote(q)
    passed = total >= q.policy.min_votes and yes >= q.policy.pass_fraction * total
    if q.qtype == "GOVERNANCE_TALLY":
        if total < q.policy.min_votes:
            return "QUORUM_NOT_MET"
        return "AMENDMENT_PASSED" if passed else "AMENDMENT_REJECTED"
    rec = q.amendment_record
    old, new = (
        digest(json.dumps(asdict(law), sort_keys=True, separators=(",", ":")))
        for law in (law, q.proposed_law)
    )
    if (old, new) != (rec.old_law_hash, rec.new_law_hash):
        return "UNPROPOSED_LAW_HASH"
    if not passed or (yes, total) != (rec.yes_votes, rec.total_votes):
        return "TAMPERED_TALLY_SUMMARY"
    expected = digest(rec.proposal_id, old, new, f"{yes}/{total}", rec.prior_hash)
    return (
        "GOVERNANCE_LOG_VERIFIED"
        if expected == rec.amendment_hash
        else "HASH_CHAIN_BROKEN"
    )


def hosting(q):
    p = q.plot
    if q.qtype == "NEIGHBOR_DISCOVERY":
        doors = sorted(
            b.mounted_room_id
            for b in q.all_plots
            if b.plot_id != p.plot_id and b.mounted_room_id and adjacent(p, b)
        )
        return "DOORS:" + ",".join(doors) if doors else "NO_NEIGHBOR_DOORS"
    if q.qtype == "HOSTING_LOG_VERIFY":
        last, room = "GENESIS", ""
        if not q.log_events:
            return "EMPTY_LOG"
        for e in q.log_events:
            if e.plot_id != p.plot_id:
                return "CROSS_PLOT_MIXUP"
            if e.prior_event_hash != last:
                return "BROKEN_PRIOR_LINK"
            last = digest(
                e.plot_id, e.seq, e.action, e.actor, e.room_id, e.endpoint, last
            )
            if last != e.event_hash:
                return "TAMPERED_EVENT_HASH"
            if e.action == "MOUNT" and not room:
                room = e.room_id
            elif e.action == "UNMOUNT" and room:
                room = ""
            elif e.action != "UPDATE" or not room or e.room_id != room:
                return "ILLEGAL_LOG_TRANSITION"
        return "HOSTING_LOG_VERIFIED"
    if p.plot_id == "plot:seed" or p.owner.upper() == "COMMONS":
        return "COMMONS_PROTECTED"
    if q.actor != p.owner:
        return "NOT_PLOT_OWNER"
    if q.qtype == "PLOT_RETIRE":
        return "RETIRE_REFUSED_DOOR_MOUNTED" if p.mounted_room_id else "PLOT_RETIRED"
    if q.action == "MOUNT":
        if p.mounted_room_id:
            return "PLOT_ALREADY_MOUNTED"
        return "DUPLICATE_ROOM_ID" if q.room_id in q.active_room_ids else "DOOR_MOUNTED"
    if q.action not in ("UPDATE", "UNMOUNT"):
        return "UNKNOWN_ACTION"
    if not p.mounted_room_id:
        return "NO_DOOR_MOUNTED"
    if q.action == "UNMOUNT":
        return "DOOR_UNMOUNTED"
    return "DOOR_UPDATED" if p.mounted_room_id == q.room_id else "ROOM_ID_MISMATCH"


def handshake(q, host_key, guest_key):
    def signed(sig, key, *parts):
        actual = hmac.new(
            key.encode(), "|".join(map(str, parts)).encode(), "sha256"
        ).hexdigest()[:24]
        return hmac.compare_digest(actual, sig)

    if q.qtype == "UNREFUSABLE_SEVERANCE":
        s = q.severance
        if not q.submitter_admitted:
            return "SUBMITTER_UNADMITTED"
        if (s.attestation_id, s.room_id) != (q.active_attestation_id, q.active_room_id):
            return "UNKNOWN_DOOR_ATTESTATION"
        keys = {"HOST": host_key, "SUBWORLD": guest_key}
        if s.issuer_role not in keys:
            return "INVALID_SEVERANCE_ROLE"
        if not signed(
            s.sig,
            keys[s.issuer_role],
            "SEVER",
            s.attestation_id,
            s.plot_id,
            s.room_id,
            s.issuer_role,
            s.reason,
        ):
            return "INVALID_SEVERANCE_SIG"
        return "DOOR_SEVERED_BY_" + s.issuer_role
    audit = q.qtype == "ATTESTATION_AUDIT"
    pair = q.attestation if audit else q
    o, a = pair.offer, pair.acceptance
    fields = (
        o.offer_id,
        o.plot_id,
        o.host_id,
        o.room_id,
        o.endpoint,
        o.issued_at,
        o.expires_at,
    )
    if o.expires_at <= o.issued_at:
        return "INVALID_TTL_WINDOW"
    if not audit and o.offer_id in q.consumed_offer_ids:
        return "OFFER_REPLAYED"
    if not signed(o.host_sig, host_key, "OFFER", *fields):
        return "INVALID_HOST_SIG"
    if q.qtype == "OFFER_VALIDATION":
        return "OFFER_VALID"
    if not o.issued_at <= a.accepted_at <= o.expires_at:
        return "OFFER_EXPIRED_OR_PREMATURE"
    if a.offer_hash != digest(*fields, o.host_sig):
        return "OFFER_HASH_MISMATCH"
    if (a.room_id, a.endpoint) != (o.room_id, o.endpoint):
        return "ENDPOINT_BAIT_AND_SWITCH"
    if not signed(
        a.subworld_sig,
        guest_key,
        "ACCEPT",
        a.offer_hash,
        a.room_id,
        a.endpoint,
        a.accepted_at,
    ):
        return "INVALID_SUBWORLD_SIG"
    if audit:
        expected = digest("ATTEST", pair.attestation_id, a.offer_hash, a.subworld_sig)
        return (
            "ATTESTATION_VERIFIED"
            if expected == pair.attestation_hash
            else "ATTESTATION_HASH_TAMPERED"
        )
    return "MUTUAL_ATTESTATION_GRANTED"


def reachable_hops(q):
    queue = deque([(q.start_world, 0)])
    seen = {q.start_world}
    while queue:
        node, hops = queue.popleft()
        if node == q.target_world:
            return hops
        if hops < q.max_hops:
            for edge in q.graph_edges:
                if (
                    edge.from_world == node
                    and edge.attested
                    and not edge.severed
                    and edge.to_world not in seen
                ):
                    seen.add(edge.to_world)
                    queue.append((edge.to_world, hops + 1))
    return None


def plaza(q):
    if q.qtype == "FEDERATED_ROUTE_RESOLVE":
        hops = reachable_hops(q)
        return "ROUTE_UNREACHABLE" if hops is None else f"ROUTE_HOPS:{hops}"
    if q.qtype == "MULTIHOP_WALK":
        if len(q.hops) > q.max_hops:
            return "HOP_BUDGET_EXCEEDED"
        at, seen = q.start_world, {q.start_world}
        for h in q.hops:
            if h.from_world != at:
                return "DISCONTINUOUS_PATH"
            if h.severed:
                return "DOOR_SEVERED_IN_TRANSIT"
            if not h.attested:
                return "UNATTESTED_DOOR_BLOCKED"
            if h.to_world in seen:
                return "CYCLE_DETECTED"
            at = h.to_world
            seen.add(at)
        return "WALK_ARRIVED" if at == q.target_world else "TARGET_NOT_REACHED"
    if q.qtype == "PLAZA_POLICY_GATE":
        p = q.policy
        if q.world_kind not in p.allowed_kinds:
            return "WORLD_KIND_FORBIDDEN"
        if not q.is_endpoint_change and q.owner_current_doors >= p.max_doors_per_owner:
            return "OWNER_DOOR_CAP_EXCEEDED"
        if (
            q.is_endpoint_change
            and p.require_rehandshake_on_endpoint_change
            and not q.has_fresh_handshake
        ):
            return "REHANDSHAKE_REQUIRED"
        return "PLAZA_POLICY_ALLOWED"
    if q.old_endpoint == q.new_endpoint:
        return "NO_OP_ROTATION"
    if not q.new_endpoint.startswith("wss://"):
        return "INSECURE_ENDPOINT_REJECTED"
    return (
        "BILATERAL_REHANDSHAKE_REQUIRED"
        if q.require_rehandshake and not (q.host_reapproved and q.subworld_reapproved)
        else "ENDPOINT_ROTATED_SAFELY"
    )
