"""Finite solvers for musical transformations, constrained repair and evidence-preserving revision."""

from collections import defaultdict
from itertools import pairwise
from math import hypot


def pitch_relation(subject, answer, degrees, answer_degrees):
    if (
        not subject
        or len({len(x) for x in (subject, answer, degrees, answer_degrees)}) != 1
    ):
        raise ValueError("supply aligned, nonempty pitch and scale-degree sequences")
    shifts = {b - a for a, b in zip(subject, answer)}
    if len(shifts) == 1 and 0 not in shifts:
        return "REAL_TRANSPOSITION"
    if len(shifts) > 1 and all(
        (b - a) * (d - c) > 0
        for (a, b), (c, d) in zip(pairwise(subject), pairwise(answer))
    ):
        return "TONAL_ADJUSTMENT"
    for seq, other, label in (
        (subject, answer, "EXACT_CHROMATIC_REFLECTION"),
        (degrees, answer_degrees, "EXACT_DIATONIC_INVERSION"),
    ):
        if len({a + b for a, b in zip(seq, other)}) == 1:
            return label
    return "CHROMATIC_FIXED_POINT_MISMATCH"


def passing(events, weak):
    (s0, a0), (s1, a1), (s2, a2) = events

    def consonance(interval):
        return interval <= 24 and interval % 12 in {0, 3, 4, 7, 8, 9}

    if consonance(abs(s1 - a1)):
        return "STATIC_CONSONANT_NO_PASS"
    if not weak or not consonance(abs(s2 - a2)):
        return "UNRESOLVED_DISSONANCE"
    intervals = (a1 - a0, a2 - a1)
    if all(x in (1, 2) for x in intervals) or all(x in (-1, -2) for x in intervals):
        return "VALID_PASSING_MOTION"
    return "LEAP_DISSONANCE"


def arts(q):
    if q.qtype == "COORD_REL":
        return pitch_relation(q.subj_semi, q.cand_semi, q.subj_diat, q.cand_diat)
    if q.qtype == "PASSING_RES":
        return passing(q.events, q.weak_subdivision)
    if q.qtype == "PITCH_NONCOMM":
        reflected = tuple(q.k_axis - p for p in q.seq)
        if q.pitch_order == "RETRO_OF_R":
            return reflected[::-1]
        offset = {"R_AFTER_T": -q.c_shift, "T_AFTER_R": q.c_shift}[q.pitch_order]
        return tuple(p + offset for p in reflected)
    if q.qtype == "MOD_FILTER":
        frequencies = {
            "MULT_THEN_FILTER": (q.f_c - q.f_m, q.f_c + q.f_m),
            "FILTER_THEN_MULT": (q.f_c, q.f_c),
        }[q.route]
        return tuple(
            round(0.5 * q.amp * q.f_0 / hypot(q.f_0, f), 3) for f in frequencies
        )
    raise ValueError(q.qtype)


def repair(q):
    if q.qtype == "EX06_REPAIR":
        # The task first tests the unfloored target. The extra floor constrains the edit.
        if q.r_budget < 2 - 1e-9:
            return "NO_TARGET"
        if q.a0 + q.b0 > q.r_budget + 1e-9:
            return "START_INFEASIBLE"
        addition = max(q.b0, q.a0 / 2)
        if q.a0 + addition <= q.r_budget + 1e-9:
            return "ADDITION_OR_REDUCTION"
        return (
            "REDUCTION_ONLY"
            if min(q.a0, 2 * q.b0) >= q.a_min - 1e-9
            else "NO_REPAIR_UNDER_FLOOR"
        )
    if q.qtype == "G17_ROLES":
        pair = (q.role1, q.role2)
        if pair.count("speak") == 2:
            return "INCOMPATIBLE_SLOT_CONFLICT"
        return (
            "COMPATIBLE_AND_GOAL_MET"
            if set(pair) == {"speak", "listen"}
            else "COMPATIBLE_GOAL_UNMET"
        )
    if q.qtype == "EX20_PAYOFF":
        return {
            (False, False): "DOMINANT_D_DILEMMA",
            (True, False): "COORDINATION_TWO_EQUILIBRIA",
            (True, True): "DOMINANT_C_HARMONY",
            (False, True): "ANTI_COORDINATION",
        }[q.r_cc > q.t_dc, q.s_cd > q.p_dd]
    if q.qtype == "EX20_REPEATED":
        if not q.infinite_horizon:
            return "DEFECT_FINITE_HORIZON"
        gain = q.r_cc - ((1 - q.delta) * q.t_dc + q.delta * q.p_dd)
        if abs(gain) <= 1e-9 * abs(q.t_dc - q.p_dd):
            return "INDIFFERENT_THRESHOLD"
        return "STRICT_COOPERATE" if gain > 0 else "STRICT_DEVIATE"
    raise ValueError(q.qtype)


def composition(q):
    if q.qtype == "DEP_RECOV":
        mapping = dict(q.f_table)
        by_a, by_b = defaultdict(set), defaultdict(set)
        for (a, b), value in mapping.items():
            by_a[a].add(value)
            by_b[b].add(value)
        return (
            any(len(v) > 1 for v in by_b.values()),
            any(len(v) > 1 for v in by_a.values()),
            len(set(mapping.values())) == len(mapping),
        )
    if q.qtype == "ADD_CONTRAST":
        interaction = (q.f11 - q.f01) - (q.f10 - q.f00)
        return abs(interaction) <= 1e-9, round(interaction, 3)
    if q.qtype == "FIBER_RECOV":
        targets = dict(q.q_table)
        report_sets = defaultdict(set)
        for key, report in q.f_table:
            report_sets[report].add(targets[key])
        return all(len(v) == 1 for v in report_sets.values())
    if q.qtype == "G04_SORT":
        if q.control_kind == "COMPLEMENT_HAS_FIXED_SUBSET":
            return q.carrier_size == 0
        if q.control_kind == "NEW_SORT_DEPENDS_ON_INPUT":
            return len(set(q.output_values)) > 1
    raise ValueError(q.qtype)


def inquiry(q):
    if q.qtype == "TRANSFER_BOUND":
        mean = q.w_target / q.t_horizon
        if q.v_max + 1e-9 < mean:
            return "RECEIVING_INFEASIBLE"
        return (
            "TRANSFER_VALID_OPTIMAL"
            if 1.5 * mean <= q.v_max + 1e-9
            else "TRANSFER_VIOLATES_BOUND_FEASIBLE"
        )
    if q.qtype == "CYCLE_BINARY":
        return q.cycle_len >= 2 and q.cycle_len % 2 == 0
    if q.qtype == "LENS_LIMIT":
        checks = (
            (q.witness_contradicts, "CONTRADICTED_CLAIM"),
            (q.merges_distinct_answers, "INADEQUATE_REPORT"),
            (q.missing_interpretation, "UNDERSPECIFIED_APPLICATION"),
            (q.simpler_model_suffices, "DISPROPORTIONATE_APPARATUS"),
        )
        default = "LENS_FIT_VERIFIED"
    elif q.qtype == "REVISION_AUDIT":
        checks = (
            (
                not (q.has_acceptance and q.artifact_updated),
                "UNINCORPORATED_ACCEPTANCE",
            ),
            (not q.overstatement_removed, "OVERSTATEMENT_REGRESSION"),
            (not q.witness_retained, "WITNESS_LOST_IN_COMPRESSION"),
            (not q.dependents_aligned, "UNPROPAGATED_DEPENDENTS"),
        )
        default = "COMPLETE_VERIFIED_REVISION"
    else:
        raise ValueError(q.qtype)
    return next((label for issue, label in checks if issue), default)
