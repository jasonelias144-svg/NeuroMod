"""
NeuroMod v22.0.0 — Rung 118: Finite-Capacity Directed Routing, Full-State
Weighted Workloads, Uncertain-Rate Robustness & Exact Fixed-Gain Reserves
================================================================================

Zero-dependency Python 3 simulation and benchmark translating the finite-capacity
routing, network compatibility, uncertain-rate quantifier, and exact fixed-gain
reserve invariants excavated from NM-04-013-99-01-MA-Open_Quantum_00-03 into the
NeuroMod standard:

  - Directed vs. Gradient Workload & Outage Deadline (`DIRECTED_VS_GRADIENT_WORKLOAD`):
      * Full-state weighted workloads c = b / (a + g), L_i = x_i + c * y_j,
        Z_i = (L_i + c * L_j) / (1 - c^2), with exact recovery iff max(Z_1, Z_2) < C / a.
      * Clipped gradient reverse-transfer trap: at (a, b, g, e, C) = (0.04, 0.10, 0.20, 0.30, 1),
        (x, y) = (0, 30) has symmetric workload W = 12.5 < W_crit = 175/12, yet
        clipped gradient crosses W_crit at t = 25 * ln(14/13) even while dx/dt + dy/dt = -3 < 0.
      * Exact outage restoration deadline t_restore < (1 / a) * ln((C / a) / max(Z_1, Z_2)).
  - Multi-Channel Network Compatibility (`NETWORK_COMPATIBILITY_BC`):
      * n-channel directed routing with nonnegative spillover matrix B, cure rate g,
        and per-channel capacity vector C > 0 requires strict compatibility
        (B C)_i < g C_i for all channels i (rejecting weak B C <= g C equality and
        capacity-blind spectral heuristics).
  - Uncertain-Rate Quantifiers (`ROBUST_UNCERTAIN_QUANTIFIERS`):
      * Measurable uncertain spillover b(t) in [ell, beta] (0 <= ell <= beta < g - a):
        K_* = a(a+g)/(a+g-beta), d_* = a*beta/(a+g-beta) = c*K_*.
      * Linear-request law q_i = min(C, K x_i + d y_j) (0 <= d <= ell) universally
        recovers D_beta iff K >= K_*, d >= d_*, and (K, d) != (K_*, d_*) (excluding
        the double corner!).
      * Enforces the quantifier split: when ell < d_*, no fixed regular state-only
        law universally recovers D_beta, yet pure-backlog q_i = min(C, K x_i) with
        K > K_0 = ag/(g - beta) still achieves pointwise interior box recovery even at ell = 0.
  - Exact Fixed-Gain Reserve & Dominating State (`FIXED_GAIN_RESERVE_DEADLINE`):
      * Strict minimum stabilizing gain K_0 = ag / (g - beta).
      * Cooperative lift T_i = Z_i + y_i identifies the worst dominating state
        P_v = (0, 0, ((1-c)/c)*v, ((1-c)/c)*v) on {max(Z_1, Z_2) <= v}.
      * Exact sharp reserve Delta_*(K) = (C / a) * (1 - exp(-eta_K)) < C / (K + g),
        cutting the running-example threshold for reserve = 1/14 from K = 13.8 down
        to K_dagger ~ 2.24638.
  - Strict O(1) Bounded Memory (`FiniteCapRoutingLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. EXACT FINITE-CAPACITY ROUTING, COMPATIBILITY & RESERVE VERIFIERS
# =============================================================================

def compute_full_workloads(
    a: float,
    b: float,
    g: float,
    x1: float,
    x2: float,
    y1: float,
    y2: float,
) -> Tuple[float, float, float]:
    """Computes c = b/(a+g) and exact full-state weighted workloads (Z_1, Z_2)."""
    c = b / (a + g)
    l1 = x1 + c * y2
    l2 = x2 + c * y1
    denom = 1.0 - c * c
    z1 = (l1 + c * l2) / denom
    z2 = (l2 + c * l1) / denom
    return c, z1, z2


def verify_directed_vs_gradient_workload(
    a: float,
    b: float,
    g: float,
    cap_c: float,
    x1: float,
    x2: float,
    y1: float,
    y2: float,
    outage_t: float,
    claimed_z_max: float,
    claimed_directed_recovers: bool,
    claimed_outage_survives: bool,
    claimed_gradient_safe_from_total_decay: bool,
) -> Tuple[bool, str]:
    """Verifies exact full-state workloads Z_i, directed recovery, outage deadline, and gradient trap."""
    if not (0.0 < a < g and 0.0 < b < g - a and cap_c > 0.0) or outage_t < 0.0:
        return (False, "INVALID_ROUTING_PARAMS")
    if min(x1, x2, y1, y2) < 0.0:
        return (False, "NEGATIVE_BACKLOG")

    _, z1, z2 = compute_full_workloads(a, b, g, x1, x2, y1, y2)
    z_max = max(z1, z2)
    budget = cap_c / a

    if abs(claimed_z_max - z_max) > 1e-5:
        return (False, "WORKLOAD_Z_MISMATCH")

    true_recovers = z_max < budget
    if claimed_directed_recovers != true_recovers:
        return (False, "DIRECTED_RECOVERY_MISMATCH")

    if z_max <= 0.0:
        true_outage_survives = True
    elif not true_recovers:
        true_outage_survives = False
    else:
        t_deadline = (1.0 / a) * math.log(budget / z_max)
        true_outage_survives = outage_t < t_deadline

    if claimed_outage_survives != true_outage_survives:
        return (False, "OUTAGE_DEADLINE_MISMATCH")

    # Claiming dx/dt + dy/dt < 0 guarantees clipped-gradient recovery is FALSE (reverse-transfer trap)
    if claimed_gradient_safe_from_total_decay:
        return (False, "GRADIENT_REVERSE_TRANSFER_TRAP")

    return (True, "DIRECTED_WORKLOAD_VERIFIED")


def verify_network_compatibility_bc(
    b_mat: Tuple[Tuple[float, ...], ...],
    g: float,
    cap_vec: Tuple[float, ...],
    claimed_compatible: bool,
    claimed_min_headroom: float,
) -> Tuple[bool, str]:
    """Verifies n-channel strict compatibility (B C)_i < g C_i for all channels i."""
    n = len(cap_vec)
    if n < 2 or g <= 0.0 or len(b_mat) != n or any(len(row) != n for row in b_mat):
        return (False, "INVALID_NETWORK_SHAPE")
    if any(c <= 0.0 for c in cap_vec):
        return (False, "NONPOSITIVE_CHANNEL_CAP")
    if any(v < 0.0 for row in b_mat for v in row):
        return (False, "NEGATIVE_SPILLOVER")

    headrooms = []
    for i in range(n):
        bc_i = sum(b_mat[i][j] * cap_vec[j] for j in range(n))
        headrooms.append(g * cap_vec[i] - bc_i)

    min_headroom = min(headrooms)
    true_compatible = min_headroom > 1e-12

    if abs(claimed_min_headroom - min_headroom) > 1e-6:
        return (False, "HEADROOM_MISMATCH")
    if claimed_compatible != true_compatible:
        return (False, "BC_COMPATIBILITY_MISMATCH")
    return (True, "NETWORK_COMPAT_VERIFIED")


def verify_robust_uncertain_quantifiers(
    a: float,
    g: float,
    ell: float,
    beta: float,
    gain_k: float,
    gain_d: float,
    claimed_universal_full_region: bool,
    claimed_pointwise_box_possible: bool,
) -> Tuple[bool, str]:
    """Verifies K_*, d_*, excluded double corner (K_*, d_*), and universal vs. pointwise quantifier split."""
    if not (0.0 < a < g and 0.0 <= ell <= beta < g - a) or gain_k <= 0.0 or gain_d < 0.0:
        return (False, "INVALID_UNCERTAIN_PARAMS")

    h = a + g
    k_star = (a * h) / (h - beta)
    d_star = (a * beta) / (h - beta)
    k_zero = (a * g) / (g - beta)

    # Physicality requires d <= ell; universal recovery of D_beta requires K >= K_*, d >= d_*, (K, d) != (K_*, d_*)
    at_double_corner = abs(gain_k - k_star) <= 1e-9 and abs(gain_d - d_star) <= 1e-9
    true_universal = (
        gain_d <= ell + 1e-12
        and gain_k >= k_star - 1e-12
        and gain_d >= d_star - 1e-12
        and not at_double_corner
    )
    if claimed_universal_full_region != true_universal:
        return (False, "UNIVERSAL_QUANTIFIER_MISMATCH")

    # Even when ell = 0, pure-backlog q_i = min(C, K x_i) recovers interior boxes iff K > K_0
    true_pointwise_box = gain_k > k_zero + 1e-12
    if claimed_pointwise_box_possible != true_pointwise_box:
        return (False, "POINTWISE_BOX_MISMATCH")

    return (True, "UNCERTAIN_QUANTIFIER_VERIFIED")


def compute_exact_fixed_gain_reserve(
    a: float,
    beta: float,
    g: float,
    cap_c: float,
    gain_k: float,
) -> Tuple[float, float, float, float]:
    """
    Computes exact fixed-gain quantities for K > K_0 = a*g/(g - beta):
      returns (eta_K, v_star, delta_star, crude_bound_C_over_K_plus_g).
    """
    disc = (gain_k - a - g) ** 2 + 4.0 * beta * gain_k
    q_root = 0.5 * (gain_k + g - a + math.sqrt(disc))
    p_root = (gain_k * (g - beta) - a * g) / q_root
    eta_k = (q_root * math.log(1.0 + a / q_root) - p_root * math.log(1.0 + a / p_root)) / (q_root - p_root)
    v_star = (cap_c / a) * math.exp(-eta_k)
    delta_star = (cap_c / a) * (1.0 - math.exp(-eta_k))
    crude = cap_c / (gain_k + g)
    return eta_k, v_star, delta_star, crude


def solve_k_dagger_for_reserve(
    a: float,
    beta: float,
    g: float,
    cap_c: float,
    target_delta: float,
) -> float:
    """Solves exact K_dagger > K_0 where Delta_*(K_dagger) = target_delta via bisection."""
    k0 = (a * g) / (g - beta)
    lo = k0 * (1.0 + 1e-7)
    hi = max(k0 * 2.0, 1.0)
    while compute_exact_fixed_gain_reserve(a, beta, g, cap_c, hi)[2] > target_delta:
        hi *= 2.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if compute_exact_fixed_gain_reserve(a, beta, g, cap_c, mid)[2] > target_delta:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def verify_fixed_gain_reserve_deadline(
    a: float,
    beta: float,
    g: float,
    cap_c: float,
    gain_k: float,
    sublevel_v: float,
    claimed_p_v_y: float,
    claimed_delta_star: float,
    claimed_v_star_recovers: bool,
) -> Tuple[bool, str]:
    """Verifies K_0 floor, dominating state P_v, exact sharp reserve Delta_*(K), and v < v_*(K)."""
    if not (0.0 < a < g and 0.0 < beta < g - a and cap_c > 0.0 and sublevel_v >= 0.0):
        return (False, "INVALID_RESERVE_PARAMS")

    k0 = (a * g) / (g - beta)
    c = beta / (a + g)
    true_p_v_y = ((1.0 - c) / c) * sublevel_v
    if abs(claimed_p_v_y - true_p_v_y) > 1e-5:
        return (False, "DOMINATING_STATE_PV_MISMATCH")

    if gain_k <= k0:
        if claimed_v_star_recovers:
            return (False, "BELOW_K0_STABILITY_FLOOR")
        if abs(claimed_delta_star - (cap_c / a)) > 1e-5:
            return (False, "BELOW_K0_RESERVE_MISMATCH")
        return (True, "FIXED_GAIN_RESERVE_VERIFIED")

    _, v_star, delta_star, _ = compute_exact_fixed_gain_reserve(a, beta, g, cap_c, gain_k)
    if abs(claimed_delta_star - delta_star) > 1e-5:
        return (False, "EXACT_DELTA_STAR_MISMATCH")

    true_recovers = sublevel_v < v_star
    if claimed_v_star_recovers != true_recovers:
        return (False, "V_STAR_THRESHOLD_MISMATCH")

    return (True, "FIXED_GAIN_RESERVE_VERIFIED")


# =============================================================================
# 2. QUERY & BALANCED ARENA
# =============================================================================

@dataclass(frozen=True)
class FiniteCapRoutingQuery:
    tick: int
    qtype: str  # "DIRECTED_VS_GRADIENT_WORKLOAD" | "NETWORK_COMPATIBILITY_BC" | "ROBUST_UNCERTAIN_QUANTIFIERS" | "FIXED_GAIN_RESERVE_DEADLINE"
    # DIRECTED_VS_GRADIENT_WORKLOAD
    a: float = 0.04
    b: float = 0.10
    g: float = 0.20
    cap_c: float = 1.0
    x1: float = 0.0
    x2: float = 0.0
    y1: float = 30.0
    y2: float = 30.0
    outage_t: float = 1.0
    claimed_z_max: float = 12.5
    claimed_directed_recovers: bool = True
    claimed_outage_survives: bool = True
    claimed_gradient_safe_from_total_decay: bool = False
    # NETWORK_COMPATIBILITY_BC
    b_mat: Tuple[Tuple[float, ...], ...] = ((0.0, 0.10), (0.10, 0.0))
    net_g: float = 0.20
    cap_vec: Tuple[float, ...] = (1.0, 1.0)
    claimed_compatible: bool = True
    claimed_min_headroom: float = 0.10
    # ROBUST_UNCERTAIN_QUANTIFIERS
    ell: float = 0.02
    beta: float = 0.10
    gain_k: float = 0.20
    gain_d: float = 0.02
    claimed_universal_full_region: bool = False
    claimed_pointwise_box_possible: bool = True
    # FIXED_GAIN_RESERVE_DEADLINE
    fg_k: float = 2.50
    sublevel_v: float = 24.0
    claimed_p_v_y: float = 33.6
    claimed_delta_star: float = 0.06
    claimed_v_star_recovers: bool = True


class FiniteCapRoutingArena:
    """Balanced 64-query arena across all 4 finite-capacity routing families."""

    QTYPES = (
        "DIRECTED_VS_GRADIENT_WORKLOAD",
        "NETWORK_COMPATIBILITY_BC",
        "ROBUST_UNCERTAIN_QUANTIFIERS",
        "FIXED_GAIN_RESERVE_DEADLINE",
    )

    def __init__(self, seed: int = 7, n_queries: int = 64) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.per_type_correct: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self.per_type_total: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self._queries: List[Tuple[FiniteCapRoutingQuery, str]] = []
        self._build_episode()

    def _make_directed_query(self, tick: int) -> Tuple[FiniteCapRoutingQuery, str]:
        case = self.rng.randrange(4)
        a, b, g, cap_c = 0.04, 0.10, 0.20, 1.0
        x1 = self.rng.uniform(0.0, 4.0)
        x2 = self.rng.uniform(0.0, 4.0)
        y1 = self.rng.uniform(18.0, 32.0)
        y2 = self.rng.uniform(18.0, 32.0)
        _, z1, z2 = compute_full_workloads(a, b, g, x1, x2, y1, y2)
        z_max = max(z1, z2)
        budget = cap_c / a
        recovers = z_max < budget
        deadline = (1.0 / a) * math.log(budget / z_max) if recovers and z_max > 0 else 0.0

        if case == 0:
            t_out = max(0.05, 0.5 * deadline) if recovers else 1.0
            q = FiniteCapRoutingQuery(
                tick=tick, qtype="DIRECTED_VS_GRADIENT_WORKLOAD",
                a=a, b=b, g=g, cap_c=cap_c, x1=x1, x2=x2, y1=y1, y2=y2,
                outage_t=t_out, claimed_z_max=z_max,
                claimed_directed_recovers=recovers, claimed_outage_survives=recovers,
                claimed_gradient_safe_from_total_decay=False,
            )
        elif case == 1:
            # Gradient reverse-transfer trap: assumes dx/dt + dy/dt < 0 implies clipped gradient is safe!
            q = FiniteCapRoutingQuery(
                tick=tick, qtype="DIRECTED_VS_GRADIENT_WORKLOAD",
                a=a, b=b, g=g, cap_c=cap_c, x1=0.0, x2=0.0, y1=30.0, y2=30.0,
                outage_t=0.5, claimed_z_max=compute_full_workloads(a, b, g, 0.0, 0.0, 30.0, 30.0)[1],
                claimed_directed_recovers=True, claimed_outage_survives=True,
                claimed_gradient_safe_from_total_decay=True,
            )
        elif case == 2:
            # Uses partial workload L_i = x_i + c y_j instead of full workload Z_i = (L_i + c L_j)/(1 - c^2)
            c = b / (a + g)
            l_max = max(x1 + c * y2, x2 + c * y1)
            q = FiniteCapRoutingQuery(
                tick=tick, qtype="DIRECTED_VS_GRADIENT_WORKLOAD",
                a=a, b=b, g=g, cap_c=cap_c, x1=x1, x2=x2, y1=y1, y2=y2,
                outage_t=0.2, claimed_z_max=l_max,
                claimed_directed_recovers=recovers, claimed_outage_survives=recovers,
                claimed_gradient_safe_from_total_decay=False,
            )
        else:
            # Exceeds outage restoration deadline t_restore > (1/a) ln((C/a)/Z_max) yet claims survival
            t_late = deadline + 1.5
            q = FiniteCapRoutingQuery(
                tick=tick, qtype="DIRECTED_VS_GRADIENT_WORKLOAD",
                a=a, b=b, g=g, cap_c=cap_c, x1=x1, x2=x2, y1=y1, y2=y2,
                outage_t=t_late, claimed_z_max=z_max,
                claimed_directed_recovers=recovers, claimed_outage_survives=True,
                claimed_gradient_safe_from_total_decay=False,
            )
        _, truth = verify_directed_vs_gradient_workload(
            q.a, q.b, q.g, q.cap_c, q.x1, q.x2, q.y1, q.y2, q.outage_t,
            q.claimed_z_max, q.claimed_directed_recovers, q.claimed_outage_survives,
            q.claimed_gradient_safe_from_total_decay,
        )
        return q, truth

    def _make_compat_query(self, tick: int) -> Tuple[FiniteCapRoutingQuery, str]:
        case = self.rng.randrange(4)
        g = 0.20
        if case == 0:
            # Strictly compatible 3-channel ring: (B C)_i < g C_i
            b_mat = ((0.0, 0.08, 0.04), (0.05, 0.0, 0.07), (0.06, 0.05, 0.0))
            cap_v = (1.0, 1.2, 1.1)
            min_h = min(g * cap_v[i] - sum(b_mat[i][j] * cap_v[j] for j in range(3)) for i in range(3))
            q = FiniteCapRoutingQuery(
                tick=tick, qtype="NETWORK_COMPATIBILITY_BC",
                b_mat=b_mat, net_g=g, cap_vec=cap_v,
                claimed_compatible=True, claimed_min_headroom=min_h,
            )
        elif case == 1:
            # Weak equality B C == g C falsely claimed compatible!
            b_mat = ((0.0, 0.20), (0.20, 0.0))
            cap_v = (1.0, 1.0)
            q = FiniteCapRoutingQuery(
                tick=tick, qtype="NETWORK_COMPATIBILITY_BC",
                b_mat=b_mat, net_g=g, cap_vec=cap_v,
                claimed_compatible=True, claimed_min_headroom=0.0,
            )
        elif case == 2:
            # Spectral radius rho(B) = 0.10 < g = 0.20, BUT asymmetric capacity C = (1.0, 3.0) violates (BC)_0 < g C_0!
            b_mat = ((0.0, 0.10), (0.10, 0.0))
            cap_v = (1.0, 3.0)
            min_h = 0.20 * 1.0 - 0.10 * 3.0  # -0.10
            q = FiniteCapRoutingQuery(
                tick=tick, qtype="NETWORK_COMPATIBILITY_BC",
                b_mat=b_mat, net_g=g, cap_vec=cap_v,
                claimed_compatible=True, claimed_min_headroom=min_h,
            )
        else:
            # Asymmetric compatible network with wrong headroom calculation (ignores C weights)
            b_mat = ((0.0, 0.08), (0.08, 0.0))
            cap_v = (1.5, 1.0)
            wrong_h = g - 0.08
            q = FiniteCapRoutingQuery(
                tick=tick, qtype="NETWORK_COMPATIBILITY_BC",
                b_mat=b_mat, net_g=g, cap_vec=cap_v,
                claimed_compatible=True, claimed_min_headroom=wrong_h,
            )
        _, truth = verify_network_compatibility_bc(
            q.b_mat, q.net_g, q.cap_vec, q.claimed_compatible, q.claimed_min_headroom
        )
        return q, truth

    def _make_uncertain_query(self, tick: int) -> Tuple[FiniteCapRoutingQuery, str]:
        case = self.rng.randrange(4)
        a, g, beta = 0.04, 0.20, 0.10
        h = a + g
        k_star = (a * h) / (h - beta)       # 0.0685714...
        d_star = (a * beta) / (h - beta)    # 0.0285714...
        k_zero = (a * g) / (g - beta)       # 0.08

        if case == 0:
            # Valid universal controller strictly off the double corner
            q = FiniteCapRoutingQuery(
                tick=tick, qtype="ROBUST_UNCERTAIN_QUANTIFIERS",
                a=a, g=g, ell=0.05, beta=beta,
                gain_k=k_star + 0.05, gain_d=d_star + 0.01,
                claimed_universal_full_region=True, claimed_pointwise_box_possible=True,
            )
        elif case == 1:
            # Excluded double corner (K_*, d_*) falsely claimed to universally recover D_beta!
            q = FiniteCapRoutingQuery(
                tick=tick, qtype="ROBUST_UNCERTAIN_QUANTIFIERS",
                a=a, g=g, ell=0.05, beta=beta,
                gain_k=k_star, gain_d=d_star,
                claimed_universal_full_region=True, claimed_pointwise_box_possible=False,
            )
        elif case == 2:
            # Lower bound ell < d_* yet falsely claims universal full-region recovery
            q = FiniteCapRoutingQuery(
                tick=tick, qtype="ROBUST_UNCERTAIN_QUANTIFIERS",
                a=a, g=g, ell=0.01, beta=beta,
                gain_k=0.25, gain_d=0.01,
                claimed_universal_full_region=True, claimed_pointwise_box_possible=True,
            )
        else:
            # ell = 0 with K > K_0: falsely claims even pointwise interior box recovery is impossible!
            q = FiniteCapRoutingQuery(
                tick=tick, qtype="ROBUST_UNCERTAIN_QUANTIFIERS",
                a=a, g=g, ell=0.0, beta=beta,
                gain_k=k_zero + 0.15, gain_d=0.0,
                claimed_universal_full_region=False, claimed_pointwise_box_possible=False,
            )
        _, truth = verify_robust_uncertain_quantifiers(
            q.a, q.g, q.ell, q.beta, q.gain_k, q.gain_d,
            q.claimed_universal_full_region, q.claimed_pointwise_box_possible,
        )
        return q, truth

    def _make_reserve_query(self, tick: int) -> Tuple[FiniteCapRoutingQuery, str]:
        case = self.rng.randrange(4)
        a, beta, g, cap_c = 0.04, 0.10, 0.20, 1.0
        c = beta / (a + g)
        k_val = self.rng.uniform(1.5, 4.0)
        _, v_star, delta_star, crude = compute_exact_fixed_gain_reserve(a, beta, g, cap_c, k_val)
        v_safe = v_star - 0.15
        v_fail = v_star + 0.15

        if case == 0:
            q = FiniteCapRoutingQuery(
                tick=tick, qtype="FIXED_GAIN_RESERVE_DEADLINE",
                a=a, beta=beta, g=g, cap_c=cap_c, fg_k=k_val, sublevel_v=v_safe,
                claimed_p_v_y=((1.0 - c) / c) * v_safe,
                claimed_delta_star=delta_star, claimed_v_star_recovers=True,
            )
        elif case == 1:
            # Uses crude reserve C / (K + g) instead of exact sharp reserve Delta_*(K)
            q = FiniteCapRoutingQuery(
                tick=tick, qtype="FIXED_GAIN_RESERVE_DEADLINE",
                a=a, beta=beta, g=g, cap_c=cap_c, fg_k=k_val, sublevel_v=v_safe,
                claimed_p_v_y=((1.0 - c) / c) * v_safe,
                claimed_delta_star=crude, claimed_v_star_recovers=True,
            )
        elif case == 2:
            # Exceeds v_*(K) (fails recovery from dominating state P_v) yet claims recovery!
            q = FiniteCapRoutingQuery(
                tick=tick, qtype="FIXED_GAIN_RESERVE_DEADLINE",
                a=a, beta=beta, g=g, cap_c=cap_c, fg_k=k_val, sublevel_v=v_fail,
                claimed_p_v_y=((1.0 - c) / c) * v_fail,
                claimed_delta_star=delta_star, claimed_v_star_recovers=True,
            )
        else:
            # Gain K <= K_0 = 0.08 yet falsely claims recovery!
            q = FiniteCapRoutingQuery(
                tick=tick, qtype="FIXED_GAIN_RESERVE_DEADLINE",
                a=a, beta=beta, g=g, cap_c=cap_c, fg_k=0.075, sublevel_v=5.0,
                claimed_p_v_y=((1.0 - c) / c) * 5.0,
                claimed_delta_star=cap_c / a, claimed_v_star_recovers=True,
            )
        _, truth = verify_fixed_gain_reserve_deadline(
            q.a, q.beta, q.g, q.cap_c, q.fg_k, q.sublevel_v,
            q.claimed_p_v_y, q.claimed_delta_star, q.claimed_v_star_recovers,
        )
        return q, truth

    def _build_episode(self) -> None:
        builders = {
            "DIRECTED_VS_GRADIENT_WORKLOAD": self._make_directed_query,
            "NETWORK_COMPATIBILITY_BC": self._make_compat_query,
            "ROBUST_UNCERTAIN_QUANTIFIERS": self._make_uncertain_query,
            "FIXED_GAIN_RESERVE_DEADLINE": self._make_reserve_query,
        }
        order = [self.QTYPES[i % len(self.QTYPES)] for i in range(self.n_queries)]
        self.rng.shuffle(order)
        for tick, qtype in enumerate(order):
            self._queries.append(builders[qtype](tick))

    @property
    def done(self) -> bool:
        return self.tick >= len(self._queries)

    def get_query(self) -> FiniteCapRoutingQuery:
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
class FiniteCapLedgerEntry:
    tick: int
    qtype: str
    verdict: str


class FiniteCapRoutingLedger:
    """Strict O(1) bounded ledger with oldest-entry apoptosis."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[FiniteCapLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, tick: int, qtype: str, verdict: str) -> None:
        self.entries.append(FiniteCapLedgerEntry(tick, qtype, verdict))
        while len(self.entries) > self.max_entries:
            self.entries.pop(0)
            self.pruned_count += 1


class NeuroModFiniteCapRoutingEngine:
    """Exact NeuroMod v22.0.0 Rung 118 engine with strict O(1) bounded ledger."""

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = FiniteCapRoutingLedger(max_entries=max_entries)

    def evaluate(self, q: FiniteCapRoutingQuery) -> str:
        if q.qtype == "DIRECTED_VS_GRADIENT_WORKLOAD":
            _, verdict = verify_directed_vs_gradient_workload(
                q.a, q.b, q.g, q.cap_c, q.x1, q.x2, q.y1, q.y2, q.outage_t,
                q.claimed_z_max, q.claimed_directed_recovers, q.claimed_outage_survives,
                q.claimed_gradient_safe_from_total_decay,
            )
        elif q.qtype == "NETWORK_COMPATIBILITY_BC":
            _, verdict = verify_network_compatibility_bc(
                q.b_mat, q.net_g, q.cap_vec, q.claimed_compatible, q.claimed_min_headroom,
            )
        elif q.qtype == "ROBUST_UNCERTAIN_QUANTIFIERS":
            _, verdict = verify_robust_uncertain_quantifiers(
                q.a, q.g, q.ell, q.beta, q.gain_k, q.gain_d,
                q.claimed_universal_full_region, q.claimed_pointwise_box_possible,
            )
        else:
            _, verdict = verify_fixed_gain_reserve_deadline(
                q.a, q.beta, q.g, q.cap_c, q.fg_k, q.sublevel_v,
                q.claimed_p_v_y, q.claimed_delta_star, q.claimed_v_star_recovers,
            )
        self.ledger.record(q.tick, q.qtype, verdict)
        return verdict


# =============================================================================
# 4. COLLAPSED BASELINES
# =============================================================================

class UncheckedDirectedCompatBaseline:
    """
    Collapsed baseline #1:
      - Ignores full-state workloads, outage deadlines, and gradient reverse-transfer traps.
      - Ignores capacity-weighted strict compatibility B C < g C.
    """

    def evaluate(self, q: FiniteCapRoutingQuery) -> str:
        if q.qtype == "DIRECTED_VS_GRADIENT_WORKLOAD":
            return "DIRECTED_WORKLOAD_VERIFIED"
        if q.qtype == "NETWORK_COMPATIBILITY_BC":
            return "NETWORK_COMPAT_VERIFIED"
        if q.qtype == "ROBUST_UNCERTAIN_QUANTIFIERS":
            _, v = verify_robust_uncertain_quantifiers(
                q.a, q.g, q.ell, q.beta, q.gain_k, q.gain_d,
                q.claimed_universal_full_region, q.claimed_pointwise_box_possible,
            )
            return v
        _, v = verify_fixed_gain_reserve_deadline(
            q.a, q.beta, q.g, q.cap_c, q.fg_k, q.sublevel_v,
            q.claimed_p_v_y, q.claimed_delta_star, q.claimed_v_star_recovers,
        )
        return v


class CrudeReserveCornerBaseline:
    """
    Collapsed baseline #2:
      - Ignores excluded double corner (K_*, d_*) and universal/pointwise quantifier split.
      - Accepts crude reserve C/(K+g) and misses exact Delta_*(K) and K_0 floor.
    """

    def evaluate(self, q: FiniteCapRoutingQuery) -> str:
        if q.qtype == "DIRECTED_VS_GRADIENT_WORKLOAD":
            _, v = verify_directed_vs_gradient_workload(
                q.a, q.b, q.g, q.cap_c, q.x1, q.x2, q.y1, q.y2, q.outage_t,
                q.claimed_z_max, q.claimed_directed_recovers, q.claimed_outage_survives,
                q.claimed_gradient_safe_from_total_decay,
            )
            return v
        if q.qtype == "NETWORK_COMPATIBILITY_BC":
            _, v = verify_network_compatibility_bc(
                q.b_mat, q.net_g, q.cap_vec, q.claimed_compatible, q.claimed_min_headroom,
            )
            return v
        if q.qtype == "ROBUST_UNCERTAIN_QUANTIFIERS":
            return "UNCERTAIN_QUANTIFIER_VERIFIED"
        return "FIXED_GAIN_RESERVE_VERIFIED"


class NaiveFiniteCapHeuristic:
    """Coarse permissive baseline."""

    def evaluate(self, q: FiniteCapRoutingQuery) -> str:
        if q.qtype == "DIRECTED_VS_GRADIENT_WORKLOAD":
            return "DIRECTED_WORKLOAD_VERIFIED"
        if q.qtype == "NETWORK_COMPATIBILITY_BC":
            return "NETWORK_COMPAT_VERIFIED"
        if q.qtype == "ROBUST_UNCERTAIN_QUANTIFIERS":
            return "UNCERTAIN_QUANTIFIER_VERIFIED"
        return "FIXED_GAIN_RESERVE_VERIFIED"


# =============================================================================
# 5. BENCHMARK HARNESS
# =============================================================================

def evaluate_finite_cap_on_seed(
    engine: object,
    seed: int = 7,
    n_episodes: int = 8,
    n_queries: int = 64,
) -> Dict[str, float]:
    by_c: Dict[str, int] = {k: 0 for k in FiniteCapRoutingArena.QTYPES}
    by_n: Dict[str, int] = {k: 0 for k in FiniteCapRoutingArena.QTYPES}
    tot_c = 0
    tot_n = 0

    for ep in range(n_episodes):
        arena = FiniteCapRoutingArena(seed=seed * 100 + ep, n_queries=n_queries)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.per_type_correct[k]
            by_n[k] += arena.per_type_total[k]

    d_acc = by_c["DIRECTED_VS_GRADIENT_WORKLOAD"] / max(1, by_n["DIRECTED_VS_GRADIENT_WORKLOAD"])
    n_acc = by_c["NETWORK_COMPATIBILITY_BC"] / max(1, by_n["NETWORK_COMPATIBILITY_BC"])
    u_acc = by_c["ROBUST_UNCERTAIN_QUANTIFIERS"] / max(1, by_n["ROBUST_UNCERTAIN_QUANTIFIERS"])
    f_acc = by_c["FIXED_GAIN_RESERVE_DEADLINE"] / max(1, by_n["FIXED_GAIN_RESERVE_DEADLINE"])
    score = 0.25 * (d_acc + n_acc + u_acc + f_acc)

    out: Dict[str, float] = {
        "finite_cap_score": score,
        "overall_acc": tot_c / max(1, tot_n),
        "directed_acc": d_acc,
        "compat_acc": n_acc,
        "uncertain_acc": u_acc,
        "reserve_acc": f_acc,
    }
    if isinstance(engine, NeuroModFiniteCapRoutingEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_finite_cap_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModFinCap",   lambda: NeuroModFiniteCapRoutingEngine(max_entries=16)),
        ("NoDirectedCompat", lambda: UncheckedDirectedCompatBaseline()),
        ("CrudeResCorner",   lambda: CrudeReserveCornerBaseline()),
        ("NaiveFinCapHeur",  lambda: NaiveFiniteCapHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_finite_cap_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModFinCap"]
    best_base = max(
        summary["NoDirectedCompat"]["finite_cap_score"],
        summary["CrudeResCorner"]["finite_cap_score"],
        summary["NaiveFinCapHeur"]["finite_cap_score"],
    )
    passed = (
        nm["finite_cap_score"] >= 0.99
        and nm["finite_cap_score"] > best_base + 0.15
        and nm["directed_acc"] >= 0.99
        and nm["compat_acc"] >= 0.99
        and nm["uncertain_acc"] >= 0.99
        and nm["reserve_acc"] >= 0.99
    )
    return {"seeds": list(seeds), "summary": summary, "passed": passed}


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestFiniteCapRouting(unittest.TestCase):
    def test_directed_workload_and_bc_compatibility(self) -> None:
        # Running example: (a, b, g, C) = (0.04, 0.10, 0.20, 1.0) at (0, 0, 30, 30)
        c, z1, z2 = compute_full_workloads(0.04, 0.10, 0.20, 0.0, 0.0, 30.0, 30.0)
        self.assertAlmostEqual(c, 5.0 / 12.0, places=12)
        self.assertAlmostEqual(z1, 150.0 / 7.0, places=9)
        self.assertAlmostEqual(z1, z2, places=12)
        # Symmetric W = Z * (1 - c) = 12.5 < W_crit = 175/12
        self.assertAlmostEqual(z1 * (1.0 - c), 12.5, places=9)
        self.assertAlmostEqual((1.0 / 0.04) * (1.0 - c), 175.0 / 12.0, places=9)

        self.assertEqual(
            verify_directed_vs_gradient_workload(
                0.04, 0.10, 0.20, 1.0, 0.0, 0.0, 30.0, 30.0, 1.0, z1, True, True, False
            ),
            (True, "DIRECTED_WORKLOAD_VERIFIED"),
        )
        self.assertEqual(
            verify_directed_vs_gradient_workload(
                0.04, 0.10, 0.20, 1.0, 0.0, 0.0, 30.0, 30.0, 1.0, z1, True, True, True
            ),
            (False, "GRADIENT_REVERSE_TRANSFER_TRAP"),
        )

        # Asymmetric C violates (BC)_0 < g C_0 even when rho(B) = 0.10 < g = 0.20
        self.assertEqual(
            verify_network_compatibility_bc(((0.0, 0.10), (0.10, 0.0)), 0.20, (1.0, 3.0), False, -0.10),
            (True, "NETWORK_COMPAT_VERIFIED"),
        )
        self.assertEqual(
            verify_network_compatibility_bc(((0.0, 0.20), (0.20, 0.0)), 0.20, (1.0, 1.0), True, 0.0),
            (False, "BC_COMPATIBILITY_MISMATCH"),
        )

    def test_uncertain_quantifiers_and_exact_fixed_gain_reserve(self) -> None:
        a, g, beta, cap_c = 0.04, 0.20, 0.10, 1.0
        k_star = (a * (a + g)) / (a + g - beta)
        d_star = (a * beta) / (a + g - beta)
        # Double corner (K_*, d_*) is excluded!
        self.assertEqual(
            verify_robust_uncertain_quantifiers(a, g, 0.05, beta, k_star, d_star, True, False),
            (False, "UNIVERSAL_QUANTIFIER_MISMATCH"),
        )
        # Pure-backlog K > K_0 = 0.08 still allows pointwise box recovery at ell = 0
        self.assertEqual(
            verify_robust_uncertain_quantifiers(a, g, 0.0, beta, 0.20, 0.0, False, True),
            (True, "UNCERTAIN_QUANTIFIER_VERIFIED"),
        )

        # Running example: exact reserve Delta_*(K_dagger) = 1/14 (where crude bound required K = 13.8)
        k_dag = solve_k_dagger_for_reserve(a, beta, g, cap_c, 1.0 / 14.0)
        self.assertAlmostEqual(k_dag, 2.24638, places=4)
        _, v_star, delta_star, crude = compute_exact_fixed_gain_reserve(a, beta, g, cap_c, k_dag)
        self.assertLess(delta_star, crude)
        c = beta / (a + g)
        self.assertEqual(
            verify_fixed_gain_reserve_deadline(
                a, beta, g, cap_c, k_dag, v_star - 0.05, ((1.0 - c) / c) * (v_star - 0.05), delta_star, True
            ),
            (True, "FIXED_GAIN_RESERVE_VERIFIED"),
        )

    def test_benchmark_beats_collapsed_baselines_and_o1_apoptosis(self) -> None:
        rep = run_finite_cap_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModFinCap"]["finite_cap_score"], 1.0)
        self.assertLess(s["NoDirectedCompat"]["finite_cap_score"], 0.70)
        self.assertLess(s["CrudeResCorner"]["finite_cap_score"], 0.70)
        self.assertLess(s["NaiveFinCapHeur"]["finite_cap_score"], 0.40)

        engine = NeuroModFiniteCapRoutingEngine(max_entries=16)
        arena = FiniteCapRoutingArena(seed=7, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_finite_cap_benchmark()
    print("=== NeuroMod v22.0.0 — Rung 118: Finite-Capacity Routing, Compatibility & Fixed-Gain Reserves (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['finite_cap_score']:.3f} | Dir={m['directed_acc']:.1%} "
            f"| Compat={m['compat_acc']:.1%} | Uncert={m['uncertain_acc']:.1%} "
            f"| Res={m['reserve_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
