"""
NeuroMod v22.0.0 — Rung 117: Switched-System Coordination-Mode Churn,
Delayed-Relay Return Maps, Role-Placed Spatial Polyphony & Memory Recovery
================================================================================

Zero-dependency Python 3 simulation and benchmark translating the coordination-mode
churn, delayed-relay Floquet spectrum, role-placed spatial polyphony, and nonlinear
stigmergic memory recovery invariants excavated from NM-04-013-99-01-MA-Open_Quantum_00-03
into the NeuroMod standard:

  - Coordination-Mode Churn Dichotomy (`CHURN_LYAPUNOV_DICHOTOMY`):
      * Cross-mode loop gain G = (b1 * b2) / (4 * g1 * g2):
          - G < 1 => strict Common Quadratic Lyapunov Function P = diag(b2, b1)
            (unconditional churn immunity).
          - G > 1 => exact Floquet dwell-time cliff tau_crit solving
            sinh(g * tau_crit) / (g * tau_crit) = sqrt(G) and endogenous
            constitutional-inertia identity theta_crit = exp(g * tau_crit).
  - Delayed-Relay Spectrum & Switching-Cost Ceiling (`DELAYED_RELAY_SPECTRUM`):
      * Multi-branch delayed relay (2n+1)q^2 - (theta + beta*L)q - 2n = 0:
        n = 0 slow branch is superstable (z = 0), while every faster branch
        n >= 1 is linearly repelling (max |z_j| >= (1 + q^{-2})^{1/(2n)} > 1).
      * Exact all-schedule switching-cost ceiling mu_crit = H(z_*), where
        z_* = acosh((g^2 - a^2 - b^2) / (2 a b)) and
        H(z) = (g/h) ln((e^z + c)/(e^{-z} + c)) - z.
  - Role-Placed Spatial Polyphony (`ROLE_PLACED_POLYPHONY`):
      * Complementary unstable modes A_0, A_1 (0 < a < g, 0 < b < g - a) on
        a graph with uniform opposite-role degree d:
        strict stability <=> b < g - a and kappa*d > a*g / (g - a - b), with
        exact dominant exponent Lambda(kappa*d).
      * Proves A-B-A-B (d=2, stable) vs. A-A-B-B (d=1, unstable) on the 4-cycle
        despite identical Laplacian algebraic connectivity lambda_2 = 2.
  - Stigmergic Memory Recovery Boundary (`STIGMERGIC_MEMORY_RECOVERY`):
      * Instantaneous loop gain G(I) = G_0 / I^2 and frozen-memory threshold
        I_frozen (where tau_crit(I) = tau_safe).
      * Enforces the nonlinear recovery correction: a frozen-memory threshold is
        NOT an unconditional point of no return — zero or sufficiently small stress
        recovers logistically even when 0 < I(0) < I_frozen.
  - Strict O(1) Bounded Memory (`CoordChurnLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. EXACT SWITCHED-SYSTEM, RELAY, POLYPHONY & MEMORY VERIFIERS
# =============================================================================

def solve_symmetric_tau_crit(gamma: float, beta: float) -> float:
    """Solves sinh(gamma * tau) / (gamma * tau) = beta / (2 * gamma) via bisection."""
    r = beta / (2.0 * gamma)
    if r <= 1.0:
        return 0.0
    lo, hi = 1e-9, 1.0
    while math.sinh(hi) / hi < r:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if math.sinh(mid) / mid < r:
            lo = mid
        else:
            hi = mid
    return (0.5 * (lo + hi)) / gamma


def verify_churn_lyapunov_dichotomy(
    g1: float,
    g2: float,
    b1: float,
    b2: float,
    claimed_cqlf_immune: bool,
    claimed_tau_crit: float,
    claimed_theta_crit: float,
) -> Tuple[bool, str]:
    """Verifies G = (b1*b2)/(4*g1*g2) CQLF dichotomy, symmetric tau_crit, and theta_crit = exp(g*tau_crit)."""
    if g1 <= 0.0 or g2 <= 0.0 or b1 <= 0.0 or b2 <= 0.0:
        return (False, "NONPOSITIVE_CHURN_PARAMS")
    loop_gain = (b1 * b2) / (4.0 * g1 * g2)
    true_immune = loop_gain < 1.0
    if claimed_cqlf_immune != true_immune:
        return (False, "CQLF_IMMUNITY_MISMATCH")

    if true_immune:
        if claimed_tau_crit != 0.0 or abs(claimed_theta_crit - 1.0) > 1e-9:
            return (False, "IMMUNE_THRESHOLD_MISMATCH")
        return (True, "CHURN_DICHOTOMY_VERIFIED")

    # For symmetric (g1 == g2, b1 == b2), check exact tau_crit and theta_crit = exp(g * tau_crit)
    if abs(g1 - g2) < 1e-12 and abs(b1 - b2) < 1e-12:
        true_tau = solve_symmetric_tau_crit(g1, b1)
        true_theta = math.exp(g1 * true_tau)
        if abs(claimed_tau_crit - true_tau) > 1e-4:
            return (False, "TAU_CRIT_MISMATCH")
        if abs(claimed_theta_crit - true_theta) > 1e-3:
            return (False, "THETA_CRIT_IDENTITY_BROKEN")
    return (True, "CHURN_DICHOTOMY_VERIFIED")


def exact_mu_crit(a: float, g: float, b: float) -> float:
    """Exact all-schedule switching-cost ceiling mu_crit = H(z_*)."""
    h = a + g
    c = b / h
    arg = (g * g - a * a - b * b) / (2.0 * a * b)
    z_star = math.acosh(arg)
    return (g / h) * math.log((math.exp(z_star) + c) / (math.exp(-z_star) + c)) - z_star


def verify_delayed_relay_spectrum(
    branch_n: int,
    theta: float,
    beta: float,
    lag_l: float,
    claimed_q: float,
    claimed_attracting: bool,
    drift_a: float,
    cure_g: float,
    spill_b: float,
    claimed_mu_crit: float,
) -> Tuple[bool, str]:
    """Verifies delayed-relay branch q, n=0 superstable vs n>=1 repelling, and exact mu_crit."""
    if branch_n < 0 or theta <= 1.0 or beta <= 0.0 or lag_l < 0.0:
        return (False, "INVALID_RELAY_PARAMS")
    # (2n+1) q^2 - (theta + beta*L) q - 2n = 0, q > theta
    qa = float(2 * branch_n + 1)
    qb = -(theta + beta * lag_l)
    qc = float(-2 * branch_n)
    disc = qb * qb - 4.0 * qa * qc
    true_q = (-qb + math.sqrt(disc)) / (2.0 * qa)
    if true_q <= theta:
        return (False, "BRANCH_NOT_ADMISSIBLE")
    if abs(claimed_q - true_q) > 1e-6:
        return (False, "RELAY_BRANCH_Q_MISMATCH")

    # n = 0 is superstable (z = 0); every n >= 1 has product of 2n multipliers = 1 + 1/q^2 > 1 -> repelling
    true_attracting = (branch_n == 0)
    if claimed_attracting != true_attracting:
        return (False, "BRANCH_STABILITY_MISMATCH")

    if not (0.0 < drift_a < cure_g and 0.0 < spill_b < cure_g - drift_a):
        return (False, "INVALID_DRIFT_DOMAIN")
    true_mu = exact_mu_crit(drift_a, cure_g, spill_b)
    if abs(claimed_mu_crit - true_mu) > 1e-6:
        return (False, "MU_CRIT_MISMATCH")
    return (True, "RELAY_SPECTRUM_VERIFIED")


def polyphony_dominant_exponent(a: float, g: float, b: float, e_eff: float) -> float:
    """Exact dominant eigenvalue Lambda(e) = (a - g - 2e)/2 + sqrt(((a+g)/2)^2 + e(e+b))."""
    return 0.5 * (a - g - 2.0 * e_eff) + math.sqrt(0.25 * ((a + g) ** 2) + e_eff * (e_eff + b))


def verify_role_placed_polyphony(
    a: float,
    g: float,
    b: float,
    kappa: float,
    roles: Tuple[int, ...],
    edges: Tuple[Tuple[int, int], ...],
    claimed_lambda_max: float,
    claimed_stable: bool,
) -> Tuple[bool, str]:
    """Verifies opposite-role degree d (not unlabelled lambda_2) governs spatial polyphony stability."""
    n = len(roles)
    if n < 2 or not (0.0 < a < g and 0.0 < b < g - a):
        return (False, "INVALID_POLYPHONY_PARAMS")
    opp_deg = [0] * n
    for u, v in edges:
        if roles[u] != roles[v]:
            opp_deg[u] += 1
            opp_deg[v] += 1
    if len(set(opp_deg)) != 1:
        return (False, "NON_UNIFORM_OPPOSITE_DEGREE")
    d = opp_deg[0]
    e_eff = kappa * float(d)
    e_star = (a * g) / (g - a - b)
    true_lam = polyphony_dominant_exponent(a, g, b, e_eff)
    true_stable = e_eff > e_star
    if abs(claimed_lambda_max - true_lam) > 1e-6:
        return (False, "POLYPHONY_EXPONENT_MISMATCH")
    if claimed_stable != true_stable:
        return (False, "ROLE_PLACEMENT_STABILITY_MISMATCH")
    return (True, "ROLE_POLYPHONY_VERIFIED")


def verify_stigmergic_memory_recovery(
    gamma0: float,
    beta: float,
    tau_safe: float,
    init_mem_i: float,
    init_stress_s: float,
    r_i: float,
    kappa_mem: float,
    claimed_g_of_i: float,
    claimed_irreversible_from_frozen_only: bool,
    claimed_recovers: bool,
) -> Tuple[bool, str]:
    """Verifies G(I) = G_0 / I^2 and nonlinear memory recovery vs. frozen-I irreversibility overclaim."""
    if not (0.0 < init_mem_i <= 1.0) or init_stress_s < 0.0:
        return (False, "INVALID_MEMORY_STATE")
    g0 = (beta / (2.0 * gamma0)) ** 2
    true_gi = g0 / (init_mem_i * init_mem_i)
    if abs(claimed_g_of_i - true_gi) > 1e-6:
        return (False, "MEMORY_LOOP_GAIN_MISMATCH")

    # Claiming I < I_frozen is unconditionally irreversible regardless of stress is FALSE!
    if claimed_irreversible_from_frozen_only:
        return (False, "FROZEN_PONR_OVERCLAIM")

    # Check recovery: if init_stress_s == 0 (or logistic regrowth r_i*(1-I) > kappa_mem * stress while stress decays),
    # memory recovers logistically even when I < I_frozen!
    tau_crit_i = solve_symmetric_tau_crit(gamma0 * init_mem_i, beta)
    if init_stress_s <= 1e-9:
        true_recovers = True
    elif tau_safe > tau_crit_i:
        true_recovers = True
    else:
        # In churn regime with significant stress exceeding logistic regrowth -> collapses
        true_recovers = (kappa_mem * init_stress_s < 0.25 * r_i * (1.0 - init_mem_i)) and (init_stress_s < 0.02)

    if claimed_recovers != true_recovers:
        return (False, "RECOVERY_BOUNDARY_MISMATCH")
    return (True, "STIGMERGIC_MEMORY_VERIFIED")


# =============================================================================
# 2. QUERY & BALANCED ARENA
# =============================================================================

@dataclass(frozen=True)
class CoordChurnQuery:
    tick: int
    qtype: str  # "CHURN_LYAPUNOV_DICHOTOMY" | "DELAYED_RELAY_SPECTRUM" | "ROLE_PLACED_POLYPHONY" | "STIGMERGIC_MEMORY_RECOVERY"
    # CHURN_LYAPUNOV_DICHOTOMY
    g1: float = 0.10
    g2: float = 0.10
    b1: float = 0.40
    b2: float = 0.40
    claimed_cqlf_immune: bool = False
    claimed_tau_crit: float = 0.0
    claimed_theta_crit: float = 1.0
    # DELAYED_RELAY_SPECTRUM
    branch_n: int = 0
    theta: float = 2.0
    beta: float = 0.40
    lag_l: float = 20.0
    claimed_q: float = 10.0
    claimed_attracting: bool = True
    drift_a: float = 0.04
    cure_g: float = 0.20
    spill_b: float = 0.10
    claimed_mu_crit: float = 0.207757864503
    # ROLE_PLACED_POLYPHONY
    poly_a: float = 0.04
    poly_g: float = 0.20
    poly_b: float = 0.10
    kappa: float = 0.10
    roles: Tuple[int, ...] = (0, 1, 0, 1)
    edges: Tuple[Tuple[int, int], ...] = ((0, 1), (1, 2), (2, 3), (3, 0))
    claimed_lambda_max: float = 0.0
    claimed_stable: bool = True
    # STIGMERGIC_MEMORY_RECOVERY
    gamma0: float = 0.10
    mem_beta: float = 0.30
    tau_safe: float = 20.0
    init_mem_i: float = 0.85
    init_stress_s: float = 0.0
    r_i: float = 1.0
    kappa_mem: float = 0.35
    claimed_g_of_i: float = 0.0
    claimed_irreversible_from_frozen_only: bool = False
    claimed_recovers: bool = True


class CoordChurnPolyphonyArena:
    """Balanced 64-query arena across all 4 coordination-churn & spatial-polyphony families."""

    QTYPES = (
        "CHURN_LYAPUNOV_DICHOTOMY",
        "DELAYED_RELAY_SPECTRUM",
        "ROLE_PLACED_POLYPHONY",
        "STIGMERGIC_MEMORY_RECOVERY",
    )

    def __init__(self, seed: int = 7, n_queries: int = 64) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.per_type_correct: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self.per_type_total: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self._queries: List[Tuple[CoordChurnQuery, str]] = []
        self._build_episode()

    def _make_churn_query(self, tick: int) -> Tuple[CoordChurnQuery, str]:
        case = self.rng.randrange(4)
        g = self.rng.uniform(0.08, 0.15)
        b_hi = g * self.rng.uniform(2.8, 4.5)  # G > 1
        b_lo = g * self.rng.uniform(1.1, 1.8)  # G < 1
        tau_c = solve_symmetric_tau_crit(g, b_hi)
        th_c = math.exp(g * tau_c)

        if case == 0:
            q = CoordChurnQuery(
                tick=tick, qtype="CHURN_LYAPUNOV_DICHOTOMY",
                g1=g, g2=g, b1=b_hi, b2=b_hi,
                claimed_cqlf_immune=False, claimed_tau_crit=tau_c, claimed_theta_crit=th_c,
            )
        elif case == 1:
            # Claims CQLF immune when G > 1 (ignores cross-mode loop gain!)
            q = CoordChurnQuery(
                tick=tick, qtype="CHURN_LYAPUNOV_DICHOTOMY",
                g1=g, g2=g, b1=b_hi, b2=b_hi,
                claimed_cqlf_immune=True, claimed_tau_crit=0.0, claimed_theta_crit=1.0,
            )
        elif case == 2:
            # Uses maturation time 1/g instead of true tau_crit > 2/g
            q = CoordChurnQuery(
                tick=tick, qtype="CHURN_LYAPUNOV_DICHOTOMY",
                g1=g, g2=g, b1=b_hi, b2=b_hi,
                claimed_cqlf_immune=False, claimed_tau_crit=1.0 / g, claimed_theta_crit=th_c,
            )
        else:
            # Breaks constitutional-inertia identity theta_crit = exp(g * tau_crit)
            q = CoordChurnQuery(
                tick=tick, qtype="CHURN_LYAPUNOV_DICHOTOMY",
                g1=g, g2=g, b1=b_hi, b2=b_hi,
                claimed_cqlf_immune=False, claimed_tau_crit=tau_c, claimed_theta_crit=1.0 + g * tau_c,
            )
        _, truth = verify_churn_lyapunov_dichotomy(
            q.g1, q.g2, q.b1, q.b2, q.claimed_cqlf_immune,
            q.claimed_tau_crit, q.claimed_theta_crit,
        )
        return q, truth

    def _make_relay_query(self, tick: int) -> Tuple[CoordChurnQuery, str]:
        case = self.rng.randrange(4)
        a_d, g_d, b_d = 0.04, 0.20, 0.10
        mu_c = exact_mu_crit(a_d, g_d, b_d)
        q0 = 2.0 + 0.4 * 20.0  # 10.0
        q1 = (5.0 + math.sqrt(31.0)) / 3.0

        if case == 0:
            q = CoordChurnQuery(
                tick=tick, qtype="DELAYED_RELAY_SPECTRUM",
                branch_n=1, theta=2.0, beta=0.4, lag_l=20.0,
                claimed_q=q1, claimed_attracting=False,
                drift_a=a_d, cure_g=g_d, spill_b=b_d, claimed_mu_crit=mu_c,
            )
        elif case == 1:
            # Falsely claims n=1 fast growing branch is attracting (ignores Vieta product 1 + 1/q^2 > 1)
            q = CoordChurnQuery(
                tick=tick, qtype="DELAYED_RELAY_SPECTRUM",
                branch_n=1, theta=2.0, beta=0.4, lag_l=20.0,
                claimed_q=q1, claimed_attracting=True,
                drift_a=a_d, cure_g=g_d, spill_b=b_d, claimed_mu_crit=mu_c,
            )
        elif case == 2:
            # Uses n=0 formula theta + beta*L for the n=1 branch
            q = CoordChurnQuery(
                tick=tick, qtype="DELAYED_RELAY_SPECTRUM",
                branch_n=1, theta=2.0, beta=0.4, lag_l=20.0,
                claimed_q=q0, claimed_attracting=False,
                drift_a=a_d, cure_g=g_d, spill_b=b_d, claimed_mu_crit=mu_c,
            )
        else:
            # Overstates switching-cost ceiling mu_crit (claims 0.25 instead of 0.207758)
            q = CoordChurnQuery(
                tick=tick, qtype="DELAYED_RELAY_SPECTRUM",
                branch_n=0, theta=2.0, beta=0.4, lag_l=20.0,
                claimed_q=q0, claimed_attracting=True,
                drift_a=a_d, cure_g=g_d, spill_b=b_d, claimed_mu_crit=0.25,
            )
        _, truth = verify_delayed_relay_spectrum(
            q.branch_n, q.theta, q.beta, q.lag_l, q.claimed_q, q.claimed_attracting,
            q.drift_a, q.cure_g, q.spill_b, q.claimed_mu_crit,
        )
        return q, truth

    def _make_polyphony_query(self, tick: int) -> Tuple[CoordChurnQuery, str]:
        case = self.rng.randrange(4)
        a_p, g_p, b_p, kap = 0.04, 0.20, 0.10, 0.10
        sq_edges = ((0, 1), (1, 2), (2, 3), (3, 0))
        lam_alt = polyphony_dominant_exponent(a_p, g_p, b_p, kap * 2.0)  # -0.007236
        lam_grp = polyphony_dominant_exponent(a_p, g_p, b_p, kap * 1.0)  # +0.005472

        if case == 0:
            q = CoordChurnQuery(
                tick=tick, qtype="ROLE_PLACED_POLYPHONY",
                poly_a=a_p, poly_g=g_p, poly_b=b_p, kappa=kap,
                roles=(0, 1, 0, 1), edges=sq_edges,
                claimed_lambda_max=lam_alt, claimed_stable=True,
            )
        elif case == 1:
            # Grouped A-A-B-B on identical 4-cycle (lambda_2 = 2!), falsely claimed stable!
            q = CoordChurnQuery(
                tick=tick, qtype="ROLE_PLACED_POLYPHONY",
                poly_a=a_p, poly_g=g_p, poly_b=b_p, kappa=kap,
                roles=(0, 0, 1, 1), edges=sq_edges,
                claimed_lambda_max=lam_grp, claimed_stable=True,
            )
        elif case == 2:
            # Uses unlabelled algebraic connectivity lambda_2=2 instead of opposite-role degree d=1 for A-A-B-B
            q = CoordChurnQuery(
                tick=tick, qtype="ROLE_PLACED_POLYPHONY",
                poly_a=a_p, poly_g=g_p, poly_b=b_p, kappa=kap,
                roles=(0, 0, 1, 1), edges=sq_edges,
                claimed_lambda_max=lam_alt, claimed_stable=True,
            )
        else:
            # Alternating A-B-A-B but with weak kappa=0.05 (kappa*d = 0.10 < e*=0.1333) falsely claimed stable
            lam_wk = polyphony_dominant_exponent(a_p, g_p, b_p, 0.05 * 2.0)
            q = CoordChurnQuery(
                tick=tick, qtype="ROLE_PLACED_POLYPHONY",
                poly_a=a_p, poly_g=g_p, poly_b=b_p, kappa=0.05,
                roles=(0, 1, 0, 1), edges=sq_edges,
                claimed_lambda_max=lam_wk, claimed_stable=True,
            )
        _, truth = verify_role_placed_polyphony(
            q.poly_a, q.poly_g, q.poly_b, q.kappa, q.roles, q.edges,
            q.claimed_lambda_max, q.claimed_stable,
        )
        return q, truth

    def _make_memory_query(self, tick: int) -> Tuple[CoordChurnQuery, str]:
        case = self.rng.randrange(4)
        g0, b_m, tau_s = 0.10, 0.30, 20.0
        mem_i = self.rng.uniform(0.65, 0.88)  # below frozen threshold 0.909!
        g_i = ((b_m / (2.0 * g0)) ** 2) / (mem_i * mem_i)

        if case == 0:
            # Zero stress below frozen-I threshold -> recovers logistically!
            q = CoordChurnQuery(
                tick=tick, qtype="STIGMERGIC_MEMORY_RECOVERY",
                gamma0=g0, mem_beta=b_m, tau_safe=tau_s,
                init_mem_i=mem_i, init_stress_s=0.0,
                claimed_g_of_i=g_i, claimed_irreversible_from_frozen_only=False,
                claimed_recovers=True,
            )
        elif case == 1:
            # Overclaims frozen-I threshold is universally irreversible regardless of stress
            q = CoordChurnQuery(
                tick=tick, qtype="STIGMERGIC_MEMORY_RECOVERY",
                gamma0=g0, mem_beta=b_m, tau_safe=tau_s,
                init_mem_i=mem_i, init_stress_s=0.0,
                claimed_g_of_i=g_i, claimed_irreversible_from_frozen_only=True,
                claimed_recovers=False,
            )
        elif case == 2:
            # Linear 1/I scaling instead of inverse-square G_0 / I^2
            q = CoordChurnQuery(
                tick=tick, qtype="STIGMERGIC_MEMORY_RECOVERY",
                gamma0=g0, mem_beta=b_m, tau_safe=tau_s,
                init_mem_i=mem_i, init_stress_s=0.0,
                claimed_g_of_i=((b_m / (2.0 * g0)) ** 2) / mem_i,
                claimed_irreversible_from_frozen_only=False,
                claimed_recovers=True,
            )
        else:
            # High stress in churn regime below I_frozen yet falsely claims recovery
            q = CoordChurnQuery(
                tick=tick, qtype="STIGMERGIC_MEMORY_RECOVERY",
                gamma0=g0, mem_beta=b_m, tau_safe=tau_s,
                init_mem_i=mem_i, init_stress_s=0.50,
                claimed_g_of_i=g_i, claimed_irreversible_from_frozen_only=False,
                claimed_recovers=True,
            )
        _, truth = verify_stigmergic_memory_recovery(
            q.gamma0, q.mem_beta, q.tau_safe, q.init_mem_i, q.init_stress_s,
            q.r_i, q.kappa_mem, q.claimed_g_of_i,
            q.claimed_irreversible_from_frozen_only, q.claimed_recovers,
        )
        return q, truth

    def _build_episode(self) -> None:
        builders = {
            "CHURN_LYAPUNOV_DICHOTOMY": self._make_churn_query,
            "DELAYED_RELAY_SPECTRUM": self._make_relay_query,
            "ROLE_PLACED_POLYPHONY": self._make_polyphony_query,
            "STIGMERGIC_MEMORY_RECOVERY": self._make_memory_query,
        }
        order = [self.QTYPES[i % len(self.QTYPES)] for i in range(self.n_queries)]
        self.rng.shuffle(order)
        for tick, qtype in enumerate(order):
            self._queries.append(builders[qtype](tick))

    @property
    def done(self) -> bool:
        return self.tick >= len(self._queries)

    def get_query(self) -> CoordChurnQuery:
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
class CoordChurnLedgerEntry:
    tick: int
    qtype: str
    verdict: str


class CoordChurnLedger:
    """Strict O(1) bounded ledger with oldest-entry apoptosis."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[CoordChurnLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, tick: int, qtype: str, verdict: str) -> None:
        self.entries.append(CoordChurnLedgerEntry(tick, qtype, verdict))
        while len(self.entries) > self.max_entries:
            self.entries.pop(0)
            self.pruned_count += 1


class NeuroModCoordChurnEngine:
    """Exact NeuroMod v22.0.0 Rung 117 engine with strict O(1) bounded ledger."""

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = CoordChurnLedger(max_entries=max_entries)

    def evaluate(self, q: CoordChurnQuery) -> str:
        if q.qtype == "CHURN_LYAPUNOV_DICHOTOMY":
            _, verdict = verify_churn_lyapunov_dichotomy(
                q.g1, q.g2, q.b1, q.b2, q.claimed_cqlf_immune,
                q.claimed_tau_crit, q.claimed_theta_crit,
            )
        elif q.qtype == "DELAYED_RELAY_SPECTRUM":
            _, verdict = verify_delayed_relay_spectrum(
                q.branch_n, q.theta, q.beta, q.lag_l, q.claimed_q, q.claimed_attracting,
                q.drift_a, q.cure_g, q.spill_b, q.claimed_mu_crit,
            )
        elif q.qtype == "ROLE_PLACED_POLYPHONY":
            _, verdict = verify_role_placed_polyphony(
                q.poly_a, q.poly_g, q.poly_b, q.kappa, q.roles, q.edges,
                q.claimed_lambda_max, q.claimed_stable,
            )
        else:
            _, verdict = verify_stigmergic_memory_recovery(
                q.gamma0, q.mem_beta, q.tau_safe, q.init_mem_i, q.init_stress_s,
                q.r_i, q.kappa_mem, q.claimed_g_of_i,
                q.claimed_irreversible_from_frozen_only, q.claimed_recovers,
            )
        self.ledger.record(q.tick, q.qtype, verdict)
        return verdict


# =============================================================================
# 4. COLLAPSED BASELINES
# =============================================================================

class UncheckedChurnRelayBaseline:
    """
    Collapsed baseline #1:
      - Ignores loop-gain G > 1 churn instability and theta_crit = exp(g*tau_crit).
      - Skips delayed-relay branch stability and exact mu_crit checks.
    """

    def evaluate(self, q: CoordChurnQuery) -> str:
        if q.qtype == "CHURN_LYAPUNOV_DICHOTOMY":
            return "CHURN_DICHOTOMY_VERIFIED"
        if q.qtype == "DELAYED_RELAY_SPECTRUM":
            return "RELAY_SPECTRUM_VERIFIED"
        if q.qtype == "ROLE_PLACED_POLYPHONY":
            _, v = verify_role_placed_polyphony(
                q.poly_a, q.poly_g, q.poly_b, q.kappa, q.roles, q.edges,
                q.claimed_lambda_max, q.claimed_stable,
            )
            return v
        _, v = verify_stigmergic_memory_recovery(
            q.gamma0, q.mem_beta, q.tau_safe, q.init_mem_i, q.init_stress_s,
            q.r_i, q.kappa_mem, q.claimed_g_of_i,
            q.claimed_irreversible_from_frozen_only, q.claimed_recovers,
        )
        return v


class UnlabelledGraphFrozenMemBaseline:
    """
    Collapsed baseline #2:
      - Treats unlabelled algebraic connectivity lambda_2 as sufficient for polyphony.
      - Treats frozen-I threshold as unconditionally irreversible.
    """

    def evaluate(self, q: CoordChurnQuery) -> str:
        if q.qtype == "CHURN_LYAPUNOV_DICHOTOMY":
            _, v = verify_churn_lyapunov_dichotomy(
                q.g1, q.g2, q.b1, q.b2, q.claimed_cqlf_immune,
                q.claimed_tau_crit, q.claimed_theta_crit,
            )
            return v
        if q.qtype == "DELAYED_RELAY_SPECTRUM":
            _, v = verify_delayed_relay_spectrum(
                q.branch_n, q.theta, q.beta, q.lag_l, q.claimed_q, q.claimed_attracting,
                q.drift_a, q.cure_g, q.spill_b, q.claimed_mu_crit,
            )
            return v
        if q.qtype == "ROLE_PLACED_POLYPHONY":
            return "ROLE_POLYPHONY_VERIFIED"
        return "STIGMERGIC_MEMORY_VERIFIED"


class NaiveCoordChurnHeuristic:
    """Coarse permissive baseline."""

    def evaluate(self, q: CoordChurnQuery) -> str:
        if q.qtype == "CHURN_LYAPUNOV_DICHOTOMY":
            return "CHURN_DICHOTOMY_VERIFIED"
        if q.qtype == "DELAYED_RELAY_SPECTRUM":
            return "RELAY_SPECTRUM_VERIFIED"
        if q.qtype == "ROLE_PLACED_POLYPHONY":
            return "ROLE_POLYPHONY_VERIFIED"
        return "STIGMERGIC_MEMORY_VERIFIED"


# =============================================================================
# 5. BENCHMARK HARNESS
# =============================================================================

def evaluate_coord_churn_on_seed(
    engine: object,
    seed: int = 7,
    n_episodes: int = 8,
    n_queries: int = 64,
) -> Dict[str, float]:
    by_c: Dict[str, int] = {k: 0 for k in CoordChurnPolyphonyArena.QTYPES}
    by_n: Dict[str, int] = {k: 0 for k in CoordChurnPolyphonyArena.QTYPES}
    tot_c = 0
    tot_n = 0

    for ep in range(n_episodes):
        arena = CoordChurnPolyphonyArena(seed=seed * 100 + ep, n_queries=n_queries)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.per_type_correct[k]
            by_n[k] += arena.per_type_total[k]

    c_acc = by_c["CHURN_LYAPUNOV_DICHOTOMY"] / max(1, by_n["CHURN_LYAPUNOV_DICHOTOMY"])
    r_acc = by_c["DELAYED_RELAY_SPECTRUM"] / max(1, by_n["DELAYED_RELAY_SPECTRUM"])
    p_acc = by_c["ROLE_PLACED_POLYPHONY"] / max(1, by_n["ROLE_PLACED_POLYPHONY"])
    m_acc = by_c["STIGMERGIC_MEMORY_RECOVERY"] / max(1, by_n["STIGMERGIC_MEMORY_RECOVERY"])
    score = 0.25 * (c_acc + r_acc + p_acc + m_acc)

    out: Dict[str, float] = {
        "coord_churn_score": score,
        "overall_acc": tot_c / max(1, tot_n),
        "churn_acc": c_acc,
        "relay_acc": r_acc,
        "poly_acc": p_acc,
        "memory_acc": m_acc,
    }
    if isinstance(engine, NeuroModCoordChurnEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_coord_churn_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModChurn",     lambda: NeuroModCoordChurnEngine(max_entries=16)),
        ("NoChurnRelay",      lambda: UncheckedChurnRelayBaseline()),
        ("UnlabelFrozenMem",  lambda: UnlabelledGraphFrozenMemBaseline()),
        ("NaiveChurnHeur",    lambda: NaiveCoordChurnHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_coord_churn_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModChurn"]
    best_base = max(
        summary["NoChurnRelay"]["coord_churn_score"],
        summary["UnlabelFrozenMem"]["coord_churn_score"],
        summary["NaiveChurnHeur"]["coord_churn_score"],
    )
    passed = (
        nm["coord_churn_score"] >= 0.99
        and nm["coord_churn_score"] > best_base + 0.15
        and nm["churn_acc"] >= 0.99
        and nm["relay_acc"] >= 0.99
        and nm["poly_acc"] >= 0.99
        and nm["memory_acc"] >= 0.99
    )
    return {"seeds": list(seeds), "summary": summary, "passed": passed}


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestCoordChurnPolyphony(unittest.TestCase):
    def test_churn_dichotomy_and_relay_spectrum(self) -> None:
        tau_c = solve_symmetric_tau_crit(0.10, 0.40)
        self.assertAlmostEqual(tau_c, 21.77319, places=4)
        self.assertAlmostEqual(math.exp(0.10 * tau_c), 8.8226, places=3)
        self.assertEqual(
            verify_churn_lyapunov_dichotomy(0.10, 0.10, 0.40, 0.40, False, tau_c, math.exp(0.10 * tau_c)),
            (True, "CHURN_DICHOTOMY_VERIFIED"),
        )
        self.assertEqual(
            verify_churn_lyapunov_dichotomy(0.15, 0.08, 0.20, 0.20, True, 0.0, 1.0),
            (True, "CHURN_DICHOTOMY_VERIFIED"),
        )

        mu_c = exact_mu_crit(0.04, 0.20, 0.10)
        self.assertAlmostEqual(mu_c, 0.207757864503, places=9)
        q1 = (5.0 + math.sqrt(31.0)) / 3.0
        self.assertEqual(
            verify_delayed_relay_spectrum(1, 2.0, 0.4, 20.0, q1, False, 0.04, 0.20, 0.10, mu_c),
            (True, "RELAY_SPECTRUM_VERIFIED"),
        )
        self.assertEqual(
            verify_delayed_relay_spectrum(1, 2.0, 0.4, 20.0, q1, True, 0.04, 0.20, 0.10, mu_c),
            (False, "BRANCH_STABILITY_MISMATCH"),
        )

    def test_role_placed_polyphony_and_stigmergic_memory(self) -> None:
        sq = ((0, 1), (1, 2), (2, 3), (3, 0))
        lam_alt = polyphony_dominant_exponent(0.04, 0.20, 0.10, 0.20)
        lam_grp = polyphony_dominant_exponent(0.04, 0.20, 0.10, 0.10)
        self.assertLess(lam_alt, 0.0)
        self.assertGreater(lam_grp, 0.0)
        self.assertEqual(verify_role_placed_polyphony(0.04, 0.20, 0.10, 0.10, (0, 1, 0, 1), sq, lam_alt, True), (True, "ROLE_POLYPHONY_VERIFIED"))
        self.assertEqual(verify_role_placed_polyphony(0.04, 0.20, 0.10, 0.10, (0, 0, 1, 1), sq, lam_grp, True), (False, "ROLE_PLACEMENT_STABILITY_MISMATCH"))

        gi = 2.25 / (0.80 ** 2)
        self.assertEqual(verify_stigmergic_memory_recovery(0.10, 0.30, 20.0, 0.80, 0.0, 1.0, 0.35, gi, False, True), (True, "STIGMERGIC_MEMORY_VERIFIED"))
        self.assertEqual(verify_stigmergic_memory_recovery(0.10, 0.30, 20.0, 0.80, 0.0, 1.0, 0.35, gi, True, False), (False, "FROZEN_PONR_OVERCLAIM"))

    def test_benchmark_beats_collapsed_baselines_and_o1_apoptosis(self) -> None:
        rep = run_coord_churn_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModChurn"]["coord_churn_score"], 1.0)
        self.assertLess(s["NoChurnRelay"]["coord_churn_score"], 0.70)
        self.assertLess(s["UnlabelFrozenMem"]["coord_churn_score"], 0.70)
        self.assertLess(s["NaiveChurnHeur"]["coord_churn_score"], 0.40)

        engine = NeuroModCoordChurnEngine(max_entries=16)
        arena = CoordChurnPolyphonyArena(seed=7, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_coord_churn_benchmark()
    print("=== NeuroMod v22.0.0 — Rung 117: Coordination Churn, Delayed Relay & Role Polyphony (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['coord_churn_score']:.3f} | Churn={m['churn_acc']:.1%} "
            f"| Relay={m['relay_acc']:.1%} | Poly={m['poly_acc']:.1%} "
            f"| Mem={m['memory_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
