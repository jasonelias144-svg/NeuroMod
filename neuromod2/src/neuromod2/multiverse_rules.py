"""Finite rules for v19’s simulated worlds. Signatures here follow the historical toy format."""

from collections import deque
import hashlib
import hmac
import json


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode()


def digest(blob):
    return hashlib.sha256(blob).hexdigest()[:16]


def signed(who, record, tag):
    return hmac.compare_digest(
        hmac.new(who.encode(), canonical(record), "sha256").hexdigest()[:16], tag
    )


def hierarchy(q):
    if q.qtype == "AUTHORITY_SCOPE":
        key = q.key
        if key.revoked_at_tick is not None and q.action_tick >= key.revoked_at_tick:
            return "KEY_REVOKED_AT_TICK"
        ranks = {
            t: i
            for i, t in enumerate(("observe", "communicate", "control", "terminal"))
        }
        if ranks.get(key.tier, -1) < ranks.get(q.required_tier, 4):
            return "INSUFFICIENT_TIER"
        if q.op == "keeper_rotate":
            if key.tier != "terminal":
                return "INSUFFICIENT_TIER"
            record = dict(
                type="KeeperRotationRecord",
                old_keeper=q.old_keeper,
                new_keeper=q.new_keeper,
                tick=q.action_tick,
            )
            accepted = signed(q.new_keeper, record, q.new_keeper_sig) and signed(
                q.old_keeper, record, q.old_keeper_sig
            )
            return "ROTATION_ACCEPTED" if accepted else "DUAL_SIG_MISSING"
        allowed = (
            max(key.param_min, q.template_min)
            <= q.param_value
            <= min(key.param_max, q.template_max)
        )
        return "AUTHORITY_GRANTED" if allowed else "SCOPE_INTERSECTION_VIOLATED"
    if q.qtype == "COMPOSE_REFUSAL":
        if q.compose_kind == "env_input":
            return "ENV_INPUT_ACCEPTED"
        if q.mutate_in_place:
            return "IMMUTABLE_PARAM_MUTATION"
        if q.child_refuses:
            return "CHILD_BOUNDARY_REFUSED"
        if q.spawn_branch:
            return (
                "GOVERNANCE_BRANCH_ACCEPTED"
                if q.checkpoint_head_covered
                else "UNCOMMITTED_CHECKPOINT"
            )
        return "GOVERNANCE_REQUEST_ACCEPTED"
    if q.qtype == "BATCHED_HEAD":
        prev, length = "GENESIS", 0
        for head in q.heads:
            expected = digest(f"{q.world_id}|{head.length}|{prev}".encode())
            if (
                head.tick != head.length
                or head.length <= length
                or head.prev_hash != prev
                or head.head_hash != expected
            ):
                return "HEAD_CHAIN_BROKEN"
            prev, length = expected, head.length
        if not q.heads or length != q.log_length:
            return "UNCOMMITTED_TAIL"
        if (
            q.branch_checkpoint_seq is not None
            and not 0 <= q.branch_checkpoint_seq < length
        ):
            return "CHECKPOINT_BEYOND_HEAD"
        return "BATCHED_HEAD_VERIFIED"
    p = q.proof
    if (p.proof_type, p.cryptosuite, p.proof_purpose) != (
        "DataIntegrityProof",
        "eddsa-jcs-2022",
        "assertionMethod",
    ) or not p.created:
        return "INVALID_PROOF_METADATA"
    body = dict(q.wire_body)
    if "ts" in body or not isinstance(body.get("tick"), int):
        return "WALL_CLOCK_TS_FORBIDDEN"
    if not signed(q.signer_id, {**body, "type": q.rec_type}, q.wire_sig):
        return (
            "BARE_STRUCT_TYPE_CONFUSION"
            if signed(q.signer_id, body, q.wire_sig)
            else "INVALID_WIRE_SIGNATURE"
        )
    hidden = {
        target: kind == "redact"
        for _, kind, target in q.log_records
        if kind in ("redact", "restore")
    }
    visible = tuple(
        seq for seq, kind, _ in q.log_records if kind == "post" and not hidden.get(seq)
    )
    return (
        "WIRE_ENVELOPE_VERIFIED"
        if visible == q.claimed_visible
        else "SINGLE_PASS_REDACTION_LEAK"
    )


def schedule(q, with_burst):
    scores = dict(q.deficits)
    for m in q.members:
        scores[m] = scores.get(m, 0) + dict(q.quanta)[m]
        if with_burst and q.burst.member_id == m:
            scores[m] += q.burst.extra_quantum
    order = sorted(q.members)
    if not order:
        return "", scores
    winner = next((m for m in order if scores[m] >= q.step_cost), None) or max(
        order, key=scores.get
    )
    scores[winner] -= q.step_cost
    return winner, scores


def coupled(q):
    if q.qtype == "AGENCY_VERIFY":
        mod = max(1, q.modulus)
        if q.agency_class == "deterministic":
            return (
                "AGENCY_VERIFIED"
                if q.claimed_choice == (3 * q.prev_state + 7) % mod
                else "DETERMINISTIC_REPLAY_MISMATCH"
            )
        if q.agency_class == "seeded_random":
            mask = (1 << 64) - 1
            x = q.prng_seed & mask or 0x9E3779B97F4A7C15
            x ^= x >> 12
            x ^= (x << 25) & mask
            x ^= x >> 27
            draw = ((x * 0x2545F4914F6CDD1D) & mask) % mod
            return "AGENCY_VERIFIED" if q.claimed_choice == draw else "PRNG_MISMATCH"
        event = dict(world_id=q.world_id, tick=q.tick, choice=q.claimed_choice)
        if q.agency_class == "signed_choice":
            return (
                "AGENCY_VERIFIED"
                if signed(q.world_id, event, q.signature)
                else "WORLD_ATTESTATION_INVALID"
            )
        if (
            q.agency_class == "external_input"
            and q.authority_id
            and signed(
                q.authority_id, {**event, "authority": q.authority_id}, q.signature
            )
        ):
            return "AGENCY_VERIFIED"
        return "AUTHORITY_SIG_INVALID"
    if q.qtype == "COUPLING_GAIN":
        if not (0 <= q.k_a <= 100 and 0 <= q.k_b <= 100):
            return "GAIN_OUT_OF_RANGE"
        if q.k_a == q.k_b == 0:
            return "DECOUPLED_INDEPENDENT"
        if min(q.k_a, q.k_b) == 0:
            return "ASYMMETRIC_ONE_WAY"
        collisions = sum(a == b for a, b in q.picks) / max(1, len(q.picks))
        return (
            "BIDIRECTIONAL_REPULSION_OK"
            if collisions <= q.collision_ceiling
            else "COLLISION_LOCK_VIOLATION"
        )
    if q.qtype == "ADAPTER_CROSSCHECK":
        required = {
            "open",
            "enter",
            "state",
            "action_from_index",
            "submit",
            "step_fields",
            "verify_step",
        }
        if required.difference(q.methods):
            return "ADAPTER_INTERFACE_INCOMPLETE"
        if not 0 <= q.action_idx < q.action_space_size:
            return "ACTION_INDEX_OUT_OF_BOUNDS"
        if q.world_log_step_count != q.adapter_step_count:
            return "STEP_COUNT_DESYNC"
        return (
            "ADAPTER_STEP_VERIFIED"
            if digest(canonical(dict(q.step_fields))) == q.claimed_fields_hash
            else "STEP_FIELDS_MISMATCH"
        )
    active = q.burst is not None and q.current_tick < q.burst.expires_at_tick
    expected = schedule(q, active)
    claimed = q.claimed_chosen, dict(q.claimed_deficits)
    if claimed == expected:
        return "DRR_SCHEDULE_VERIFIED"
    if q.burst and not active and claimed == schedule(q, True):
        return "STALE_BURST_NOT_EXPIRED"
    return (
        "DEFICIT_ACCOUNTING_MISMATCH"
        if expected[0] == claimed[0]
        else "STARVATION_FAIRNESS_VIOLATION"
    )


def individual(q):
    if q.qtype == "BUNDLE_VERIFY":
        files = {"manifest.json", "weights.json", "memory.jsonl", "observations.jsonl"}
        if files.difference(q.files_present):
            return "BUNDLE_FILES_MISSING"
        if q.tier != "basic" and not q.memory_chain_ok:
            return "MEMORY_CHAIN_BROKEN"
        if (
            q.tier not in ("basic", "full")
            and q.claimed_weights_hash != q.replayed_weights_hash
        ):
            return "WEIGHT_REPLAY_MISMATCH"
        if (
            q.tier not in ("basic", "full", "exact")
            and q.obs_hash != q.world_log_obs_hash
        ):
            return "WORLD_LOG_OBS_MISMATCH"
        return "BUNDLE_TIER_VERIFIED"
    if q.qtype == "LIFECYCLE_SPLIT":
        parent, child, k = q.parent_did, q.child_did, q.split_k
        if q.op == "resume":
            return (
                "LIFECYCLE_OP_VERIFIED"
                if all(s == parent for s in q.record_signers)
                else "SIGNER_CONTINUITY_VIOLATED"
            )
        if q.op == "fork":
            if not signed(
                parent,
                dict(type="ForkRecord", parent=parent, child=child, k=k),
                q.proof_sig,
            ):
                return "FORK_RECORD_UNSIGNED"
        elif q.op == "delegated_resume":
            if not signed(
                parent,
                {"type": "DelegationRecord", "from": parent, "to": child, "k": k},
                q.proof_sig,
            ):
                return "DELEGATION_PROOF_MISSING"
        elif q.op != "spawn" or k != 0:
            return "SPLIT_SIGNER_MISMATCH"
        if any(s != parent for s in q.record_signers[:k]) or any(
            s != child for s in q.record_signers[k:]
        ):
            return "SPLIT_SIGNER_MISMATCH"
        if (
            q.op == "spawn"
            and q.inherit_weights
            and q.parent_weights_hash != q.child_weights_hash
        ):
            return "SPAWN_WEIGHT_MISMATCH"
        return "LIFECYCLE_OP_VERIFIED"
    if q.qtype == "ANCESTRY_CHECKPOINT":
        if (
            digest(f"{q.parent_ancestry_hash}|{q.parent_did}|{q.fork_seq}".encode())
            != q.claimed_ancestry_hash
        ):
            return "COMPACT_ANCESTRY_BROKEN"
        mark = dict(
            type="CheckpointRecord",
            did=q.individual_did,
            seq=q.ckpt_seq,
            state_hash=q.state_hash,
        )
        if not signed(q.individual_did, mark, q.ckpt_sig):
            return "CHECKPOINT_SIG_INVALID"
        if q.next_seq != q.ckpt_seq + 1 or q.next_prev_hash != digest(canonical(mark)):
            return "COMPACTION_GAP_ERROR"
        return "ANCESTRY_CHECKPOINT_VERIFIED"
    scopes = {s for a, b, s in q.rec_edges if (a, b) == (q.granter, q.target)}
    if scopes:
        return (
            "RECOGNITION_GRANTED"
            if q.requested_scope in scopes
            else "SCOPE_MISMATCH_DENIED"
        )
    seen = {q.granter}
    queue = deque(seen)
    while queue:
        at = queue.popleft()
        for a, b, s in q.rec_edges:
            if a != at or s != q.requested_scope:
                continue
            if b == q.target:
                return "TRANSITIVE_RECOGNITION_DENIED"
            if b not in seen:
                seen.add(b)
                queue.append(b)
    return "UNRECOGNIZED_TARGET"


def pin_status(q):
    dirs = {d: (entries, links) for d, entries, links in q.directories}
    queue = deque([(q.start_dir, 0)])
    seen = set()
    failures = set()
    while queue:
        key, depth = queue.popleft()
        if key in seen:
            failures.add("cycle_blocked")
        elif depth > 3:
            failures.add("depth_blocked")
        elif key not in dirs:
            failures.add("unreachable")
        else:
            seen.add(key)
            entries, links = dirs[key]
            if q.target in entries:
                return "found_via" if depth else "found_directly"
            for nxt in links:
                queue.append((nxt, depth + 1))
    return next(
        (x for x in ("depth_blocked", "cycle_blocked", "unreachable") if x in failures),
        "not_found",
    )


def curator(q):
    if q.qtype == "HOMEROOM_PRESENCE":
        if q.personal and q.writer_did != q.owner_did:
            return "LANDLORD_WRITE_DENIED"
        if not q.home_ref_valid:
            return "UNATTESTED_TRANSCRIPT_PORT"
        return (
            "HOMEROOM_VERIFIED"
            if q.current_tick < q.issued_tick + q.ttl_ticks
            else "PRESENCE_TTL_EXPIRED"
        )
    if q.qtype == "PIN_EXPLAIN":
        return pin_status(q)
    if q.qtype == "CURATOR_POLICY":
        record = dict(
            type="GardenCuratorProposal",
            curator=q.curator_did,
            kind=q.proposal_kind,
            tick=q.tick,
        )
        if not signed(q.curator_did, record, q.proposal_sig):
            return "CURATOR_SIG_INVALID"
        if q.keeper_policy == "RecordOnly":
            return "PROPOSAL_RECORDED_ONLY"
        if q.keeper_policy == "AutoApplyAll":
            return "PROPOSAL_AUTO_APPLIED"
        if q.keeper_policy == "AutoBroadcastWhispers":
            return (
                "WHISPER_BROADCAST_OK"
                if q.proposal_kind == "whisper"
                else "ACTION_HELD_FOR_KEEPER"
            )
        return "CURATOR_SIG_INVALID"
    if q.dealer_op == "moderator_succession":
        record = {
            "type": "ModeratorSuccession",
            "out": q.outgoing_mod,
            "in": q.incoming_mod,
            "keeper": q.room_keeper,
        }
        votes = (
            (q.outgoing_mod, q.sig_out),
            (q.incoming_mod, q.sig_in),
            (q.room_keeper, q.sig_keeper),
        )
        return (
            "SUCCESSION_ACCEPTED"
            if all(signed(who, record, tag) for who, tag in votes)
            else "TRIPLE_SIG_MISSING"
        )
    if q.agent_did != q.target_knowledge_did:
        return "CROSS_KEY_LEAK_DENIED"
    if not q.is_ai_disclosed:
        return "UNDISCLOSED_AI_DENIED"
    return (
        "DEALER_ACTION_VERIFIED"
        if q.ticks_since_last_ai >= q.inter_ai_pace
        else "INTER_AI_PACE_VIOLATION"
    )
