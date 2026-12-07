"""Pure decisions for the finite questions in Gemini's v20 course."""

import hashlib

DOOR_FIELDS = set(
    "room_id topic own_topic template_hash registration_seq registration_hash law count talk".split()
)


def doors(q):
    if q.qtype == "SEALED_EPOCH":
        recipients = set(q.reveals_recipients)
        if q.clear_length > q.max_msg_len:
            return "CLEAR_LENGTH_EXCEEDS_LAW"
        if recipients.intersection(q.expelled_members):
            return "EXPELLED_MEMBER_IN_REVEALS"
        if set(q.active_members) - recipients:
            return "MISSING_ACTIVE_REVEAL"
        return (
            "AI_EPOCH_LEAK_DENIED"
            if q.ai_kw_leaks_prior_epoch
            else "SEALED_EPOCH_VERIFIED"
        )
    if q.qtype == "P2P_DAG_TIEBREAK":
        if not 1 <= len(q.prev_hashes) <= 10 or set(q.prev_hashes).intersection(
            q.orphaned_hashes
        ):
            return "ORPHANED_PREV_CITED"
        if q.msg_len > q.max_msg_len or q.recent_author_msgs >= q.rate_limit_count:
            return "OSTRACIZED_PHYSICS_VIOLATION"
        candidates = (
            h for h, tier in q.concurrent_rotates if tier in ("control", "terminal")
        )
        if q.concurrent_rotates and q.claimed_rotate_winner != min(
            candidates, default=""
        ):
            return "TIEBREAK_WINNER_MISMATCH"
        return "P2P_DAG_VERIFIED"
    if q.qtype == "DOOR_PRIVACY_AUDIT":
        if set(q.json_keys) - DOOR_FIELDS:
            return "UNKNOWN_FIELD_LEAK_DENIED"
        if q.world_head_length is not None and q.world_head_length > q.room_log_length:
            return "TRUNCATED_LOG_STALE_HEAD"
        members = set()
        for action, who in q.membership_events:
            if action == "join":
                members.add(who)
            elif action == "leave":
                if who not in members:
                    return "NON_MEMBER_LEAVE_DENIED"
                members.remove(who)
        if q.door_op == "look" and (
            q.personal or q.count_hidden or q.join_policy != "open"
        ):
            return "LOOK_PRIVACY_REFUSED"
        if q.template_topic != q.reg_topic and q.claimed_own_topic != q.template_topic:
            return "SPOOFED_TOPIC_UNDISCLOSED"
        return "DOOR_PRIVACY_VERIFIED"
    if q.qtype != "TALK_QUIET_RANK":
        raise ValueError(q.qtype)
    visible = {
        target: kind == "restore"
        for _, kind, _, target in q.talk_records
        if kind in ("redact", "restore")
    }
    speakers = [
        who
        for seq, kind, who, _ in q.talk_records
        if kind == "post" and visible.get(seq, True)
    ]
    if (q.claimed_said, q.claimed_speakers) != (len(speakers), len(set(speakers))):
        return "TALK_COUNT_MISMATCH"
    if q.claimed_quiet != (
        q.members_count >= 10 and not q.count_hidden and not speakers
    ):
        return "QUIET_FLAG_MISMATCH"
    col = {"members": 1, "said": 2, "speakers": 3}[q.rank_by]
    order = sorted(
        q.doors_for_rank, key=lambda row: (row[col] is None, -(row[col] or 0))
    )
    return (
        "TALK_RANK_VERIFIED"
        if list(q.claimed_rank_order) == [r[0] for r in order]
        else "RANK_ORDER_MISMATCH"
    )


def consent(q):
    if q.qtype == "CONSENT_CONTACT":
        if q.current_revision >= q.new_revision:
            return "STALE_REVISION_ROLLBACK"
        if q.pending_invites > q.max_pending_invites:
            return "INVITATION_BOUND_EXCEEDED"
        if q.contact_action == "ignore" and q.resulting_state == "accepted":
            return "IGNORE_IMPLICIT_ACCEPT_DENIED"
        if q.contact_action == "message":
            if q.prior_state == "disconnected":
                return "DISCONNECTED_EDGE_PUSH_DENIED"
            if (
                q.prior_state != "accepted"
                or q.message_destination != q.attention_focus_target
            ):
                return "ATTENTION_FOCUS_VIOLATION"
        if q.contact_action == "disconnect" and q.resulting_state != "disconnected":
            return "DISCONNECT_STATE_MISMATCH"
        return "CONSENT_CONTACT_VERIFIED"
    if q.qtype == "ZERO_TRAIL_HANDOFF":
        if len(q.participants) > 2:
            return "HANDOFF_PARTICIPANT_CAP_EXCEEDED"
        if q.elapsed_ticks > q.ttl_ticks:
            return "HANDOFF_TTL_EXPIRED"
        if q.accepting_actor != q.recipient_id:
            return "NON_RECIPIENT_ACCEPT_DENIED"
        if q.roster_leaked_in_attestation:
            return "ATTESTATION_ROSTER_LEAK_DENIED"
        return (
            "DELIVERED_ITEM_TRAIL_LEAK"
            if q.handoff_metadata_retained
            else "ZERO_TRAIL_HANDOFF_VERIFIED"
        )
    if q.qtype == "EDITION_LIBRARY":
        if q.target_edition_id != q.representation_edition_id:
            return "EDITION_REPRESENTATION_MISMATCH"
        if q.encrypted and q.vetting_label == "PlaintextInspected":
            return "ENCRYPTED_PLAINTEXT_VETTING_LIE"
        if q.read_granted and not q.has_access_grant:
            return "DISCOVERABILITY_ACCESS_CONFLATION"
        if (
            q.annotation_edition_id != q.displayed_edition_id
            and not q.annotation_reanchored
        ):
            return "UNANCHORED_ANNOTATION_DRIFT"
        return "EDITION_LIBRARY_VERIFIED"
    if q.qtype != "PROJECT_WORKSPACE":
        raise ValueError(q.qtype)
    if not q.capture_source_id or q.capture_rev < 0:
        return "MISSING_CAPTURE_PROVENANCE"
    if q.proposal_base_rev < q.workspace_head_rev:
        return "STALE_PROPOSAL_REFUSED"
    if set(q.changed_items) - set(q.reviewed_items):
        return "INCOMPLETE_REVIEW_COVERAGE"
    return (
        "HIDDEN_DRAFT_DEPENDENCY"
        if q.claims_independent and q.draft_dependencies
        else "PROJECT_WORKSPACE_VERIFIED"
    )


def inquiry(q):
    if q.qtype == "TRANSFORMATION_WORLD":
        if q.uses_undo_last and not q.law_admits_undo:
            return "UNDO_LAW_FORBIDDEN"
        if set(q.ops) - set(q.admitted_ops):
            return "UNADMITTED_OP_DENIED"
        value = q.start_word % 64
        for op in q.ops:
            if op == "flip_lo":
                value ^= 7
            else:
                shift = {"rotl1": 1, "rotr1": 5, "swap_halves": 3}[op]
                value = ((value << shift) | (value >> (6 - shift))) % 64
        return (
            "TRANSFORMATION_VERIFIED"
            if value == q.claimed_end_word % 64
            else "HEXWORD_STATE_MISMATCH"
        )
    if q.qtype == "OBSERVATION_WORLD":
        digest = hashlib.sha256(f"{q.salt}:{q.secret_value}".encode()).hexdigest()
        if digest[:16] != q.commitment_hex:
            return "COMMITMENT_MISMATCH_DENIED"
        if q.queries_used > q.query_budget:
            return "OBSERVATION_BUDGET_EXCEEDED"
        if (abs(q.v1 - q.v2) > 2 * q.error_radius) != q.claimed_distinct:
            return "BOUNDED_ERROR_SEPARATION_ERROR"
        if any(abs(s - q.secret_value) > q.error_radius for s in q.observed_samples):
            return "RETROACTIVE_AUDIT_FAILED"
        return "OBSERVATION_VERIFIED"
    if q.qtype == "REPAIR_WORLD":
        if q.routing_view_leaks_timing or q.timing_view_leaks_routing:
            return "STATION_VIEW_LEAK_DENIED"
        if q.live_hash_before != q.live_hash_after_trial:
            return "TRIAL_BRANCH_MUTATED_LIVE"
        if (
            not q.root_cause_in_model
            and q.claimed_report_status != "UNRESOLVED_REPORTED"
        ):
            return "DISHONEST_UNRESOLVED_CLAIM"
        return "REPAIR_VERIFIED"
    if q.qtype != "PATTERN_LEDGER":
        raise ValueError(q.qtype)
    active, lost, names = set(q.initial_caps), set(), set()
    for step in q.pattern_steps:
        if names.intersection(step.exclusions):
            return "PATTERN_EXCLUSION_CONFLICT"
        for need in step.requires:
            if need not in active:
                return (
                    "PATTERN_DESTROYED_DEPENDENCY"
                    if need in lost
                    else "PATTERN_MISSING_REQUIREMENT"
                )
        active.difference_update(step.destroys)
        lost.update(step.destroys)
        active.update(step.provides)
        lost.difference_update(step.provides)
        names.add(step.name)
    if q.evidence_revision != q.current_revision and not q.evidence_reverified:
        return "EVIDENCE_SILENT_MIGRATION_DENIED"
    return "PATTERN_LEDGER_VERIFIED"


def trinet(q):
    if q.qtype == "RECEPTOR_SHUNTING":
        receptor = 1000 * q.x // (q.x + q.k) if q.x > 0 and q.x + q.k > 0 else 0
        if q.claimed_receptor != receptor:
            return "RECEPTOR_MM_MISMATCH"
        if q.claimed_400x_receptor != receptor:
            return "SCALE_INVARIANCE_BROKEN"
        denominator = q.g0 + q.g_inh
        shunt = 1000 * q.exc // denominator if denominator > 0 else 0
        return (
            "RECEPTOR_SHUNTING_VERIFIED"
            if q.claimed_shunt == shunt
            else "BLUE_SHUNTING_MISMATCH"
        )
    if q.qtype == "DELAY_LINE_PURKINJE":
        if q.t_left + q.claimed_coincidence_lag != q.t_right:
            return "JEFFRESS_LAG_MISMATCH"
        if q.purkinje_cancel_lag != q.true_reafferent_lag:
            return "PURKINJE_SHIFT_LAG_MISMATCH"
        if abs(q.reafferent_amp - q.purkinje_cancel_amp) > q.residual_tol:
            return "PURKINJE_RESIDUAL_UNCANCELLED"
        return "DELAY_LINE_VERIFIED"
    if q.qtype == "YELLOW_MESU_GATE":
        quiet = abs(q.surprise_fp) <= q.dead_zone_fp
        if quiet and q.write_emitted:
            return "DEAD_ZONE_WRITE_LEAK"
        if quiet and q.stored_val_fp != q.old_val_fp:
            return "DEAD_ZONE_STATE_MUTATED"
        if not quiet and not q.write_emitted:
            return "SUPRATHRESHOLD_WRITE_MISSED"
        if not quiet and q.stored_val_fp != q.target_val_fp:
            return "DELTA_OVERWRITE_VIOLATED"
        if not 100 <= q.new_precision_fp <= 1000:
            return "MESU_PRECISION_OUT_OF_BOUNDS"
        return "YELLOW_MESU_VERIFIED"
    if q.qtype != "BICAMERAL_CONSOLIDATION":
        raise ValueError(q.qtype)
    if not q.viability_ok and q.delta:
        return "UNVIABLE_CONSOLIDATION_DENIED"
    if q.other_ctx_b_before != q.other_ctx_b_after:
        return "UNSCOPED_CONTEXT_BLEED_DENIED"
    if (q.b_after - q.b_before, q.f_before - q.f_after) != (q.delta, q.delta):
        return "LOSSLESS_TRANSFER_VIOLATED"
    return "BICAMERAL_CONSOLIDATION_VERIFIED"
