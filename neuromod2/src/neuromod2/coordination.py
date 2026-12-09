"""Native verdicts for the sixteen types of generated coordination questions."""

import math
import numpy as np


def result(success, *failures):
    return next((label for failed, label in failures if failed), success)


def root(func, hi):
    low = 0.0
    for _ in range(64):
        mid = (low + hi) / 2
        if func(mid) > 0:
            hi = mid
        else:
            low = mid
    return (low + hi) / 2


def dwell(gamma, beta):
    ratio = beta / (2 * gamma)
    if ratio <= 1:
        return 0.0
    hi = 1
    while math.sinh(hi) / hi < ratio:
        hi *= 2
    return root(lambda x: math.sinh(x) / x - ratio, hi) / gamma


def churn(q):
    if q.qtype == "CHURN_LYAPUNOV_DICHOTOMY":
        immune = q.b1 * q.b2 < 4 * q.g1 * q.g2
        symmetric = (q.g1, q.b1) == (q.g2, q.b2)
        tau = dwell(q.g1, q.b1) if symmetric else 0
        return result(
            "CHURN_DICHOTOMY_VERIFIED",
            (q.claimed_cqlf_immune != immune, "CQLF_IMMUNITY_MISMATCH"),
            (
                immune
                and (q.claimed_tau_crit != 0 or abs(q.claimed_theta_crit - 1) > 1e-9),
                "IMMUNE_THRESHOLD_MISMATCH",
            ),
            (symmetric and abs(q.claimed_tau_crit - tau) > 1e-4, "TAU_CRIT_MISMATCH"),
            (
                symmetric and abs(q.claimed_theta_crit - math.exp(q.g1 * tau)) > 1e-3,
                "THETA_CRIT_IDENTITY_BROKEN",
            ),
        )
    if q.qtype == "DELAYED_RELAY_SPECTRUM":
        n = 2 * q.branch_n
        shift = q.theta + q.beta * q.lag_l
        branch = (shift + math.hypot(shift, 2 * math.sqrt(n * (n + 1)))) / (2 * (n + 1))
        a, g, b = q.drift_a, q.cure_g, q.spill_b
        c = b / (a + g)
        z = math.acosh((g * g - a * a - b * b) / (2 * a * b))
        mu = g / (a + g) * math.log((math.exp(z) + c) / (math.exp(-z) + c)) - z
        return result(
            "RELAY_SPECTRUM_VERIFIED",
            (branch <= q.theta, "BRANCH_NOT_ADMISSIBLE"),
            (abs(q.claimed_q - branch) > 1e-6, "RELAY_BRANCH_Q_MISMATCH"),
            (q.claimed_attracting != (n == 0), "BRANCH_STABILITY_MISMATCH"),
            (abs(q.claimed_mu_crit - mu) > 1e-6, "MU_CRIT_MISMATCH"),
        )
    if q.qtype == "ROLE_PLACED_POLYPHONY":
        degrees = [0] * len(q.roles)
        for i, j in q.edges:
            if q.roles[i] != q.roles[j]:
                degrees[i] += 1
                degrees[j] += 1
        e = q.kappa * degrees[0]
        a, g, b = q.poly_a, q.poly_g, q.poly_b
        exponent = (a - g) / 2 - e + math.sqrt(((a + g) / 2) ** 2 + e * (e + b))
        return result(
            "ROLE_POLYPHONY_VERIFIED",
            (len(set(degrees)) != 1, "NON_UNIFORM_OPPOSITE_DEGREE"),
            (
                abs(q.claimed_lambda_max - exponent) > 1e-6,
                "POLYPHONY_EXPONENT_MISMATCH",
            ),
            (
                q.claimed_stable != (e > a * g / (g - a - b)),
                "ROLE_PLACEMENT_STABILITY_MISMATCH",
            ),
        )
    if q.qtype != "STIGMERGIC_MEMORY_RECOVERY":
        raise ValueError(q.qtype)
    memory = q.init_mem_i
    stress = q.init_stress_s
    gain = (q.mem_beta / (2 * q.gamma0 * memory)) ** 2
    recover = (
        stress <= 1e-9
        or q.tau_safe > dwell(q.gamma0 * memory, q.mem_beta)
        or (stress < 0.02 and q.kappa_mem * stress < 0.25 * q.r_i * (1 - memory))
    )
    return result(
        "STIGMERGIC_MEMORY_VERIFIED",
        (abs(q.claimed_g_of_i - gain) > 1e-6, "MEMORY_LOOP_GAIN_MISMATCH"),
        (q.claimed_irreversible_from_frozen_only, "FROZEN_PONR_OVERCLAIM"),
        (recover != q.claimed_recovers, "RECOVERY_BOUNDARY_MISMATCH"),
    )


def workloads(q):
    c = q.b / (q.a + q.g)
    return np.linalg.solve([[1, -c], [-c, 1]], [q.x1 + c * q.y2, q.x2 + c * q.y1])


def routing(q):
    if q.qtype == "DIRECTED_VS_GRADIENT_WORKLOAD":
        demand = max(workloads(q))
        capacity = q.cap_c / q.a
        return result(
            "DIRECTED_WORKLOAD_VERIFIED",
            (abs(q.claimed_z_max - demand) > 1e-5, "WORKLOAD_Z_MISMATCH"),
            (
                q.claimed_directed_recovers != (demand < capacity),
                "DIRECTED_RECOVERY_MISMATCH",
            ),
            (
                q.claimed_outage_survives
                != (demand * math.exp(q.a * q.outage_t) < capacity),
                "OUTAGE_DEADLINE_MISMATCH",
            ),
            (
                q.claimed_gradient_safe_from_total_decay,
                "GRADIENT_REVERSE_TRANSFER_TRAP",
            ),
        )
    if q.qtype == "NETWORK_COMPATIBILITY_BC":
        c = np.array(q.cap_vec)
        head = min(q.net_g * c - np.array(q.b_mat) @ c)
        return result(
            "NETWORK_COMPAT_VERIFIED",
            (abs(q.claimed_min_headroom - head) > 1e-6, "HEADROOM_MISMATCH"),
            (q.claimed_compatible != (head > 1e-12), "BC_COMPATIBILITY_MISMATCH"),
        )
    a, g, b = q.a, q.g, q.beta
    k0 = a * g / (g - b)
    if q.qtype == "ROBUST_UNCERTAIN_QUANTIFIERS":
        k, d = q.gain_k, q.gain_d
        ks = a * (a + g) / (a + g - b)
        ds = ks - a
        universal = (
            d <= q.ell + 1e-12
            and k >= ks - 1e-12
            and d >= ds - 1e-12
            and max(abs(k - ks), abs(d - ds)) > 1e-9
        )
        return result(
            "UNCERTAIN_QUANTIFIER_VERIFIED",
            (
                q.claimed_universal_full_region != universal,
                "UNIVERSAL_QUANTIFIER_MISMATCH",
            ),
            (
                q.claimed_pointwise_box_possible != (k > k0 + 1e-12),
                "POINTWISE_BOX_MISMATCH",
            ),
        )
    if q.qtype != "FIXED_GAIN_RESERVE_DEADLINE":
        raise ValueError(q.qtype)
    k = q.fg_k
    budget = q.cap_c / a
    if abs(q.claimed_p_v_y - (a + g - b) * q.sublevel_v / b) > 1e-5:
        return "DOMINATING_STATE_PV_MISMATCH"
    if k <= k0:
        return result(
            "FIXED_GAIN_RESERVE_VERIFIED",
            (q.claimed_v_star_recovers, "BELOW_K0_STABILITY_FLOOR"),
            (abs(q.claimed_delta_star - budget) > 1e-5, "BELOW_K0_RESERVE_MISMATCH"),
        )
    upper = (k + g - a + math.hypot(k - a - g, 2 * math.sqrt(b * k))) / 2
    lower = (k * (g - b) - a * g) / upper
    f = lambda v: v * math.log1p(a / v)
    limit = budget * math.exp(-(f(upper) - f(lower)) / (upper - lower))
    return result(
        "FIXED_GAIN_RESERVE_VERIFIED",
        (
            abs(q.claimed_delta_star - (budget - limit)) > 1e-5,
            "EXACT_DELTA_STAR_MISMATCH",
        ),
        (
            q.claimed_v_star_recovers != (q.sublevel_v < limit),
            "V_STAR_THRESHOLD_MISMATCH",
        ),
    )


def delay(q):
    if q.qtype == "POOLED_VOLUME_DUAL_NET":
        c = q.b / (q.g + q.a)
        w = np.array(q.alpha)
        return result(
            "POOLED_DUAL_VERIFIED",
            (
                abs(q.claimed_vol_ratio - 8 / ((1 + c) * (3 + c))) > 1e-6,
                "POOLING_VOLUME_RATIO_MISMATCH",
            ),
            (abs(q.claimed_burst_ratio - 2 / (1 + c)) > 1e-6, "BURST_RATIO_MISMATCH"),
            (
                q.claimed_dual_compatible
                != all(q.g * w - w @ np.array(q.b_mat) > 1e-12),
                "DUAL_COMPATIBILITY_MISMATCH",
            ),
        )
    if q.qtype == "POLYMATROID_SLIVER_COMPAT":
        same = q.c_tot + 1e-12 >= (1 + q.b / q.g) * max(q.c1, q.c2)
        z = workloads(q)
        inside = all(z < np.array([q.c1, q.c2]) / q.a) and sum(z) < q.c_tot / q.a
        return result(
            "POLYMATROID_SLIVER_VERIFIED",
            (same != q.claimed_r_equals_d, "POLYMATROID_COMPAT_MISMATCH"),
            (inside != q.claimed_in_nominal_d, "NOMINAL_POLYTOPE_MISMATCH"),
            (q.claimed_sliver_impossible and not same, "PHYSICALITY_SLIVER_IGNORED"),
        )
    if q.qtype == "TRANSPORT_DELAY_RAZUMIKHIN":
        ell = q.ell_tr
        limit = math.log(q.g / q.b) / q.a_tr
        stable = q.b * math.exp(q.a_tr * ell) < q.g
        rate = (
            root(lambda x: x + q.b * math.exp((q.a_tr + x) * ell) - q.g, q.g)
            if stable
            else 0
        )
        return result(
            "TRANSPORT_RAZUMIKHIN_VERIFIED",
            (abs(q.claimed_ell_max - limit) > 1e-5, "ELL_MAX_CLIFF_MISMATCH"),
            (q.claimed_tr_stable != stable, "COMPOUNDING_BREAKDOWN_MISMATCH"),
            (
                stable and abs(q.claimed_lambda_star - rate) > 1e-5,
                "RAZUMIKHIN_LAMBDA_MISMATCH",
            ),
            (
                not stable and abs(q.claimed_lambda_star) > 1e-9,
                "UNSTABLE_LAMBDA_NONZERO",
            ),
        )
    if q.qtype != "ACTUATION_DELAY_SMITH":
        raise ValueError(q.qtype)
    factor = math.exp(-q.a * q.ell_act)
    return result(
        "ACTUATION_SMITH_VERIFIED",
        (abs(q.claimed_budget_factor - factor) > 1e-6, "SMITH_SHRINKAGE_MISMATCH"),
        (q.claimed_finite_delay_cliff, "M3_FALSE_CLIFF_CLAIM"),
        (
            q.claimed_act_recovers != (q.z0 - q.p_cmd0 < factor * q.cap_c / q.a),
            "SMITH_RECOVERY_MISMATCH",
        ),
    )


def common_potential(matrices):
    low, high = 0.0, math.inf
    for (a, b), (c, d) in matrices:
        if max(a, d) >= 1 - 1e-12:
            return False
        low = max(low, b / (1 - d))
        if c:
            high = min(high, (1 - a) / c)
    return low < high - 1e-12


def cleanup(q):
    if q.qtype == "AFFINE_SEEDED_CLOSURE":
        rounds = {"A_EQ_Y": 0, "MUX_PART": 1, "FG0": 2, "F0G": -1}[q.placement]
        return result(
            "AFFINE_CLOSURE_VERIFIED",
            (q.claimed_order_invariant, "PLACEMENT_ORDER_COUNTEREXAMPLE"),
            (
                q.claimed_quad_dim != (1 if rounds < 0 else 3),
                "QUADRATIC_SUBSPACE_DIM_MISMATCH",
            ),
            (q.claimed_cleanup_succeeds != (rounds >= 0), "CLEANUP_SUCCESS_MISMATCH"),
            (q.claimed_rounds != rounds, "CLOSURE_ROUNDS_MISMATCH"),
        )
    if q.qtype == "SAMPLING_DEGREE_CERT":
        bound = 2**q.degree_d * (q.log2_family_s * math.log(2) - math.log(q.delta))
        return result(
            "SAMPLING_DEGREE_VERIFIED",
            (
                q.claimed_cert_sufficient != (q.samples_m >= bound - 1e-9),
                "SAMPLE_DEGREE_BOUND_MISMATCH",
            ),
            (
                q.claimed_q2t_improves != (q.q_new**2 * q.t_new < q.q_old**2 * q.t_old),
                "Q2T_FILTER_MISMATCH",
            ),
            (
                q.claimed_pair_count != math.comb(q.support_k, 2),
                "NORM_SUBSPACE_PAIRS_MISMATCH",
            ),
        )
    if q.qtype == "QEC_FLUID_ADAPTIVE_POTENTIAL":
        h = q.backlog_b + q.lam * q.latency_l
        return result(
            "QEC_ADAPTIVE_VERIFIED",
            (abs(q.claimed_h_min - h) > 1e-6, "FLUID_H_MIN_MISMATCH"),
            (
                abs(q.claimed_t_clear - (q.latency_l + h / (q.mu - q.lam))) > 1e-6,
                "FLUID_T_CLEAR_MISMATCH",
            ),
            (
                q.x_error_weight == 3 and q.claimed_trivial_syndrome_means_no_error,
                "TRIVIAL_SYNDROME_LOGICAL_ERROR",
            ),
            (
                q.claimed_common_cert_exists != common_potential((q.r1, q.r2)),
                "ADAPTIVE_POTENTIAL_CERT_MISMATCH",
            ),
        )
    if q.qtype != "TWO_REPAIR_SHOPS_HEARING":
        raise ValueError(q.qtype)
    return result(
        "REPAIR_SHOPS_VERIFIED",
        (
            q.claimed_tools_match != (set(q.required_tools) <= set(q.shop_tools)),
            "TICKET_TOOLS_MISMATCH",
        ),
        (
            q.claimed_hearing_refutes_clerk
            != bool(
                q.clerk_claims_repaired
                and q.owner_has_valid_receipt
                and q.town_ledger_repaired == 0
            ),
            "RECEIPT_HEARING_MISMATCH",
        ),
        (
            q.claimed_shift_feasible
            != (sum(q.order_hours) <= q.shift_capacity_hours + 1e-9),
            "COMPETING_ORDER_CAPACITY_MISMATCH",
        ),
    )
