"""Classical verdicts for the finite quantum-compilation exercises in release 21."""

import math
from functools import lru_cache
import numpy as np


def invsqrt(q):
    if q.qtype == "GEOM_EVEN_NORM":
        if not 1 <= q.x <= 3133452:
            return "INPUT_OUT_OF_DOMAIN"
        k = (q.x.bit_length() - 1) // 2
        if q.claimed_k != k or abs(q.claimed_m - q.x / 4**k) > 1e-12:
            return "EVEN_NORM_MISMATCH"
        if q.partition_kind == "geometric_24":
            ratio = 2 ** (1 / 12)
            radius = (ratio - 1) / (ratio + 1)
        elif q.partition_kind == "equal_24":
            radius = 1 / 17
        else:
            radius = 1 / (2 ** (q.leaf_depth + 1) + 2 * q.leaf_index + 1)
        return (
            "RELATIVE_RADIUS_EXCEEDED"
            if radius > q.max_allowed_r + 1e-15
            else "GEOM_EVEN_NORM_VERIFIED"
        )
    if q.qtype == "COUPLED_T3_ROUNDING":
        p, s = q.base_p, q.shift_s
        if tuple(q.claimed_profile) != (p, p - s, p - 2 * s - 1, p - 3 * s - 2):
            return "COUPLED_PROFILE_MISMATCH"
        if abs(q.const_comp + q.eps2 * q.h**2 / 2) > 1e-12:
            return "QUAD_COMPENSATION_ERROR"
        if abs(q.slope_comp + 3 * q.eps3 * q.h**2 / 4) > 1e-12:
            return "CUBIC_COMPENSATION_ERROR"
        if (
            q.claimed_quad_bound + 1e-15 < abs(q.eps2) * q.h**2 / 2
            or q.claimed_cubic_bound + 1e-15 < abs(q.eps3) * q.h**3 / 4
        ):
            return "ERROR_BOUND_UNDERSTATED"
        return "COUPLED_T3_VERIFIED"
    if q.qtype == "RELATIVE_MINIMAX_4PT":
        s, w, h = q.s_center, q.half_step_w, q.radius_h
        if h * h > 4 * w * (s - h) + 1e-15:
            return "ATTAINMENT_CONDITION_FAILED"
        ew, eh = [(1 / math.sqrt(s - z) + 1 / math.sqrt(s + z)) / 2 for z in (w, h)]
        if abs(q.claimed_const - 2 / (1 / ew + 1 / eh)) > 1e-10:
            return "HARMONIC_CONSTANT_MISMATCH"
        if abs(q.claimed_rho - (eh - ew) / (ew + eh)) > 1e-12:
            return "MINIMAX_RHO_MISMATCH"
        # Independently enumerate the finite odd grid used by the small teaching cases.
        limit = math.floor(h / w)
        points = [-h, h] + [
            i * w for i in range(-limit, limit + 1) if i % 2 and abs(i * w) <= h
        ]
        lo, hi = (1 - q.rho_tol) ** 2 - 1e-15, (1 + q.rho_tol) ** 2 + 1e-15
        good = all(
            (a := q.cand_a + q.cand_b * z) > 0 and lo <= a * a * (s + z) <= hi
            for z in points
        )
        return (
            "RELATIVE_MINIMAX_VERIFIED"
            if good == q.claimed_4pt_accept
            else "FOUR_POINT_TEST_MISMATCH"
        )
    if q.qtype != "PHASE_BIPOLAR_AUDIT":
        raise ValueError(q.qtype)
    if min(q.n_rot, q.margin_turns) <= 0:
        return "NONPOSITIVE_PHASE_MARGIN"
    cost = (
        1 + q.n_rot * (0.56 * math.log2(q.n_rot / (math.pi * q.margin_turns)) + 5.3)
    ) / 4
    if abs(q.claimed_c_rot - cost) > 1e-3:
        return "SYNTHESIS_COST_MISMATCH"
    if (
        q.uses_direct_carry_phasing
        and abs(math.remainder(q.omega_hi - 2 * q.omega_lo, 1)) > 1e-12
    ):
        return "CARRY_DOUBLING_BROKEN"
    return (
        "PHASE_BIPOLAR_VERIFIED"
        if q.claimed_bipolar_sub == (q.a_val - q.b_val) % 2**q.word_bits
        else "BIPOLAR_SUB_MISMATCH"
    )


def product(a, b):
    if a < 0 or b < 0:
        raise ValueError("Binary polynomial encodings must be nonnegative")
    value = 0
    while b:
        bit = b & -b
        value ^= a << (bit.bit_length() - 1)
        b -= bit
    return value


def field_mul(a, b, mod):
    result = product(a, b)
    while result.bit_length() >= mod.bit_length():
        result ^= mod << (result.bit_length() - mod.bit_length())
    return result


@lru_cache(maxsize=4096)
def power(a, n, mod):
    if not n:
        return 1
    half = power(a, n // 2, mod)
    square = field_mul(half, half, mod)
    return field_mul(square, a, mod) if n % 2 else square


# Resource prices are explicit givens of the historical exercise.
CHAIN_COST = {
    (1, 3, 6, 12): 66,
    (1, 2, 6, 12): 69,
    (1, 2, 4, 12): 72,
    (1, 4, 12): 74,
    (1, 6, 12): 75,
    (1, 3, 12): 76,
    (1, 2, 12): 81,
    (1, 12): 90,
}


def tower(q):
    mod = 0x1053
    if q.qtype == "TOWER_CHAIN_ARITH":
        a, b = q.a & 4095, q.b & 4095
        if field_mul(a, b, mod) != q.claimed_prod:
            return "GF4096_MUL_MISMATCH"
        if power(a, 4094, mod) != q.claimed_inv_a:
            return "GF4096_INV_MISMATCH"
        price = CHAIN_COST.get(tuple(q.divisor_chain))
        if price is None:
            return "INVALID_DIVISOR_CHAIN"
        if q.claimed_ands < price:
            return "AND_COUNT_UNDERSTATED"
        if q.require_optimal and (
            price != min(CHAIN_COST.values()) or q.claimed_ands != price
        ):
            return "SUBOPTIMAL_TOWER_CHAIN"
        return "TOWER_CHAIN_VERIFIED"
    if q.qtype == "BILINEAR_RANK_BOUNDS":
        if sum(-(-q.code_d // (1 << i)) for i in range(q.code_k)) != q.claimed_griesmer:
            return "GRIESMER_BOUND_MISMATCH"
        if q.claimed_chudnovsky != 42:
            return "CHUDNOVSKY_BOUND_MISMATCH"
        if 0 in q.triple_a:
            return "ZERO_EVALUATION_POINT"
        x, y, z = (power(a & 4095, 4094, mod) for a in q.triple_a)
        return (
            "BILINEAR_RANK_VERIFIED"
            if bool(x ^ y ^ z) == q.claimed_rank_ok
            else "RECIPROCAL_TRIPLE_COLLISION"
        )
    if q.qtype == "DUAL_NORM_KERNEL":
        d, a = q.d_val & 63, q.a_val & 63
        if not d:
            return "SINGULAR_DUAL_BASE"
        # Expand (d + a epsilon)(d^8 + a^8 epsilon) directly.
        conjugate = power(d, 8, 0x43)
        linear = field_mul(a, conjugate, 0x43) ^ field_mul(d, power(a, 8, 0x43), 0x43)
        if (q.claimed_norm_const, q.claimed_norm_eps) != (
            field_mul(d, conjugate, 0x43),
            linear,
        ):
            return "DUAL_NORM_DERIVATIVE_MISMATCH"
        if q.kernel_products > 42:
            return "KERNEL_PRODUCT_BUDGET_EXCEEDED"
        v = q.f8_in & 7
        return (
            "DUAL_NORM_KERNEL_VERIFIED"
            if q.claimed_ctrl_f8_out == (power(v, 6, 0xB) if q.ctrl_bit else v)
            else "CTRL_F8_INV_MISMATCH"
        )
    if q.qtype != "MEASUREMENT_ERASURE_HMR":
        raise ValueError(q.qtype)
    if q.max_ancilla_degree >= 3 and q.uses_clifford_hmr_only:
        return "CUBIC_NONCLIFFORD_OBSTRUCTION"
    if q.max_ancilla_degree <= 2 and q.claimed_blanket_15c_required:
        return "BLANKET_15C_REFUTED"
    return (
        "CHECKPOINT_CYCLE_BOUND_EXCEEDED"
        if q.claimed_cycle_cost > q.ancilla_budget_a + q.checkpoint_size_i
        else "HMR_ERASURE_VERIFIED"
    )


def decoder(q):
    if q.qtype == "BM_RESCALED_INVARIANTS":
        if q.p_r + q.q_r != q.step_r:
            return "BM_SUM_INVARIANT_BROKEN"
        if q.q_r - q.p_r not in (q.d_r, q.d_r - 1):
            return "BM_DIFF_INVARIANT_BROKEN"
        if q.zero_retain_mode and q.d_prev >= 3:
            return "ZERO_RETAIN_CUTOFF_FAILURE"
        return (
            "BM_RESCALED_VERIFIED"
            if q.claimed_tau_safe == (q.d_prime <= 0 and q.weight_w <= 35)
            else "WRAPPED_TAU_SAFETY_MISMATCH"
        )
    if q.qtype == "FROBENIUS_BLOCK_TOEPLITZ":
        if not q.u_poly & 1:
            return "NON_UNIT_TOEPLITZ_SERIES"
        g = q.g_prev
        if product(q.u_poly, g) % 2**q.k_prev != 1:
            return "PRECONDITION_INV_INVALID"
        if product(q.u_poly, product(g, g)) % 2 ** (2 * q.k_prev) != q.claimed_g_next:
            return "FROBENIUS_NEWTON_MISMATCH"
        if q.block_b >= 4 and q.claimed_ainv_regs > q.block_b - 3:
            return "AINV_REGISTER_BUDGET_EXCEEDED"
        return (
            "FROBENIUS_TOEPLITZ_VERIFIED"
            if q.hmr_phase_cancel
            else "HMR_PHASE_CANCEL_MISSING"
        )
    if q.qtype == "STATELESS_CYCLIC_RING":
        if q.claimed_m != min(3, q.r_loc, q.r_glob):
            return "DEFERRED_DONE_CAP_MISMATCH"
        r = product(q.t00_poly, q.f1_poly) >> q.b_act
        if r != q.claimed_r_n:
            return "CYCLIC_RING_RN_MISMATCH"
        return (
            "STATELESS_CYCLIC_VERIFIED"
            if q.claimed_mu_parity == (r ^ q.syndrome_s).bit_count() % 2
            else "MU_SYNDROME_RECOVERY_MISMATCH"
        )
    if q.qtype != "DQI_REPETITION_DEGREE":
        raise ValueError(q.qtype)
    if not 0 <= q.eps < 1 / 16:
        return "EPSILON_OUT_OF_CONVERGENCE_REGION"
    if abs(q.claimed_r_eps + 1 / math.log2(0.5 + 2 * math.sqrt(q.eps))) > 1e-6:
        return "REPETITION_PENALTY_MISMATCH"
    if q.claimed_q2t_win != (q.q_new**2 * q.t_new < q.q_base**2 * q.t_base):
        return "Q2T_BREAKEVEN_MISMATCH"
    return (
        "BOOLEAN_DEGREE_SEPARATION_VIOLATED"
        if q.syndrome_deg < 64 or q.locator_deg > 12
        else "DQI_REPETITION_DEGREE_VERIFIED"
    )


def chemistry(q):
    if q.qtype == "SOS_GAUGE_INVARIANCE":
        if q.big_lambda <= 49 or q.gap_g <= 3.914898:
            return "CHEM_THRESHOLD_VIOLATED"
        if 2 * q.big_lambda <= q.gap_g:
            return "INVALID_LAMBDA_GAP_DOMAIN"
        w, x = q.omega_pair, q.x_pair
        if (
            abs(sum(a * a for a in w) - q.claimed_rot_w_sq_sum) > 1e-9
            or abs(sum(a * b for a, b in zip(w, x)) - q.claimed_rot_wx_sum) > 1e-9
        ):
            return "ORTHOGONAL_GAUGE_BROKEN"
        expected = math.sqrt(q.gap_g * (2 * q.big_lambda - q.gap_g))
        return (
            "SOS_GAUGE_VERIFIED"
            if abs(expected - q.claimed_lambda_eff) <= 1e-9
            else "LAMBDA_EFF_MISMATCH"
        )
    if q.qtype == "PLANE_ROTATION_CONCAVITY":
        if not q.claimed_second_deriv_nonpos:
            return "CONCAVITY_SIGN_VIOLATED"
        period = math.pi / 2
        vertices = [math.atan2(y, x) / 2 for x, y in q.pairs]
        if all(
            abs(math.remainder(q.claimed_t_opt - v, period)) >= 1e-7 for v in vertices
        ):
            return "NON_SIGN_CHANGE_ANGLE"

        def score(t):
            return sum(
                abs(x * math.sin(2 * t) - y * math.cos(2 * t)) for x, y in q.pairs
            )

        return (
            "PLANE_CONCAVITY_VERIFIED"
            if score(q.claimed_t_opt) <= min(map(score, vertices)) + 1e-8
            else "SUBOPTIMAL_ROTATION_ANGLE"
        )
    if q.qtype == "MIXED_DIFF_ANGLE_XOR":
        if q.claimed_separable != (abs((q.f00 - q.f10) - (q.f01 - q.f11)) < 1e-10):
            return "MIXED_DIFF_SEPARABILITY_MISMATCH"
        phase = (-1) ** (
            (q.bits_a.bit_count() + q.bits_b.bit_count()) % 2
        ) * q.base_angle
        return (
            "MIXED_DIFF_XOR_VERIFIED"
            if abs(q.claimed_xor_angle - phase) <= 1e-10
            else "ANGLE_XOR_PHASE_MISMATCH"
        )
    if q.qtype != "QIS_SUBSYSTEM_RECOVERY":
        raise ValueError(q.qtype)
    norm = q.d_path**2 + q.visibility_v**2
    if q.is_pure_state and abs(norm - 1) > 1e-9:
        return "ENGLERT_PURE_DUALITY_BROKEN"
    if not q.is_pure_state and norm > 1 + 1e-9:
        return "ENGLERT_INEQUALITY_VIOLATED"
    if q.dephasing_eps + 1e-12 < (1 - q.visibility_v) / 2:
        return "DEPHASING_LOWER_BOUND_VIOLATED"
    if q.log_q_k > q.n_qudits - 2 * q.errors_e + 1e-12:
        return "QUANTUM_SINGLETON_VIOLATED"
    a, b = (np.reshape(m, (2, 2)) for m in (q.m_op, q.o_obs))
    return (
        "QIS_SUBSYSTEM_VERIFIED"
        if np.abs(a @ b - b @ a).max() <= 1e-9
        else "SUBSYSTEM_KL_COMMUTATOR_NONZERO"
    )
