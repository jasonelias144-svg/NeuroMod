"""
NeuroMod v21.0.0 — Rung 112: Inverse-Square-Root Phasing, Geometric/Prefix
Minimax, Coupled Chebyshev Rounding & Bipolar Parity Synthesis
================================================================================

Zero-dependency Python 3 simulation and benchmark translating the inverse-square-root
approximation, coupled rounding, relative minimax, and phase-synthesis invariants
excavated from NM-03-013-99-00-MA-Quantum_AI_00-06 into the NeuroMod standard:

  - Geometric Partition & Even-Only Normalization (`GEOM_EVEN_NORM`):
      * Exact x = 4^k m (m in [1, 4)), geometric ratio q = 2^(1/12) giving
        relative half-width r = (q - 1) / (q + 1) < 1/34 (vs. 1/17 equal-width),
        and binary-prefix leaf radius r_{q,j} = 1 / (2^(q+1) + 2j + 1) <= 1/35.
  - Coupled Chebyshev Rounding & T_3 Error-Shaping (`COUPLED_T3_ROUNDING`):
      * Top-down monic Chebyshev compensation M_j(d) = 2^(1-j) h^j T_j(d/h)
        halving quadratic rounding error (2x) and quartering cubic error (4x),
        coupled precision profile (p, p-s, p-2s-1, p-3s-2), and slope-first
        T_3 shaping (3x linear quantization reduction).
  - True-Target Relative Minimax & 4-Point Rational Test (`RELATIVE_MINIMAX_4PT`):
      * Harmonic-mean optimal constant A* = 2 E(H) E(w) / (E(H) + E(w)) (vs.
        arithmetic midpoint for absolute error), exact relative minimax error
        rho* = (E(H) - E(w)) / (E(H) + E(w)) under H^2 <= 4 w (s - H), and
        exact 4-point rational acceptance test (1-rho)^2 <= (a+bz)^2(s+z) <= (1+rho)^2.
  - Phase Synthesis Margin & Bipolar Parity Identities (`PHASE_BIPOLAR_AUDIT`):
      * Mixed-fallback rotation synthesis pricing
        C_rot = 0.25 * (1 + n_rot * (0.56 * log2(n_rot / (pi * margin)) + 5.3)),
        direct carry-phasing doubling constraint omega_{j+1} = 2*omega_j (mod 1),
        and bipolar complement add/subtract + parity squarer identity.
  - Strict O(1) Bounded Memory (`InvSqrtPhaseLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. EXACT INVSQRT APPROXIMATION, MINIMAX & PHASE-SYNTHESIS VERIFIERS
# =============================================================================

X_MAX = 3_133_452
TOL_REL = 2.0 ** -24


def verify_geom_even_norm(
    x: int,
    claimed_k: int,
    claimed_m: float,
    partition_kind: str,  # "geometric_24" | "equal_24" | "prefix_leaf"
    leaf_depth: int,
    leaf_index: int,
    max_allowed_r: float,
) -> Tuple[bool, str]:
    """Verifies exact x = 4^k m normalization and partition relative half-width bound."""
    if not (1 <= x <= X_MAX):
        return (False, "INPUT_OUT_OF_DOMAIN")
    true_k = (x.bit_length() - 1) // 2
    true_m = x / float(1 << (2 * true_k))
    if claimed_k != true_k or abs(claimed_m - true_m) > 1e-12:
        return (False, "EVEN_NORM_MISMATCH")
    if not (1.0 <= true_m < 4.0):
        return (False, "EVEN_NORM_MISMATCH")

    if partition_kind == "geometric_24":
        q = 2.0 ** (1.0 / 12.0)
        r = (q - 1.0) / (q + 1.0)
    elif partition_kind == "equal_24":
        # Leftmost equal-width bin [1, 1 + 1/8) has center 17/16, half-width 1/16 -> r = 1/17
        r = 1.0 / 17.0
    else:
        r = 1.0 / float((1 << (leaf_depth + 1)) + 2 * leaf_index + 1)

    if r > max_allowed_r + 1e-15:
        return (False, "RELATIVE_RADIUS_EXCEEDED")
    return (True, "GEOM_EVEN_NORM_VERIFIED")


def verify_coupled_t3_rounding(
    base_p: int,
    shift_s: int,
    claimed_profile: Tuple[int, int, int, int],
    eps2: float,
    eps3: float,
    h: float,
    const_comp: float,
    slope_comp: float,
    claimed_quad_bound: float,
    claimed_cubic_bound: float,
) -> Tuple[bool, str]:
    """Verifies coupled Chebyshev rounding profile (p, p-s, p-2s-1, p-3s-2) and compensations."""
    expected_profile = (base_p, base_p - shift_s, base_p - 2 * shift_s - 1, base_p - 3 * shift_s - 2)
    if tuple(claimed_profile) != expected_profile:
        return (False, "COUPLED_PROFILE_MISMATCH")
    expected_const_comp = -0.5 * eps2 * (h ** 2)
    expected_slope_comp = -0.75 * eps3 * (h ** 2)
    if abs(const_comp - expected_const_comp) > 1e-12:
        return (False, "QUAD_COMPENSATION_ERROR")
    if abs(slope_comp - expected_slope_comp) > 1e-12:
        return (False, "CUBIC_COMPENSATION_ERROR")
    true_q_bound = 0.5 * abs(eps2) * (h ** 2)
    true_c_bound = 0.25 * abs(eps3) * (h ** 3)
    if claimed_quad_bound < true_q_bound - 1e-15 or claimed_cubic_bound < true_c_bound - 1e-15:
        return (False, "ERROR_BOUND_UNDERSTATED")
    return (True, "COUPLED_T3_VERIFIED")


def verify_relative_minimax_4pt(
    s_center: float,
    half_step_w: float,
    radius_h: float,
    claimed_const: float,
    claimed_rho: float,
    cand_a: float,
    cand_b: float,
    rho_tol: float,
    claimed_4pt_accept: bool,
) -> Tuple[bool, str]:
    """Verifies harmonic-mean relative minimax (vs. arithmetic midpoint) and 4-point rational test."""
    if radius_h ** 2 > 4.0 * half_step_w * (s_center - radius_h) + 1e-15:
        return (False, "ATTAINMENT_CONDITION_FAILED")
    ew = 0.5 * ((s_center + half_step_w) ** -0.5 + (s_center - half_step_w) ** -0.5)
    eh = 0.5 * ((s_center + radius_h) ** -0.5 + (s_center - radius_h) ** -0.5)
    a_star = (2.0 * eh * ew) / (eh + ew)
    rho_star = (eh - ew) / (eh + ew)
    if abs(claimed_const - a_star) > 1e-10:
        return (False, "HARMONIC_CONSTANT_MISMATCH")
    if abs(claimed_rho - rho_star) > 1e-12:
        return (False, "MINIMAX_RHO_MISMATCH")

    # Exact 4-point rational acceptance test on centered antipodal grid {-H, ..., -w, w, ..., H}
    pts = [-radius_h, radius_h]
    if abs(cand_b) > 1e-18:
        z_star = -(cand_a + 2.0 * cand_b * s_center) / (3.0 * cand_b)
        if -radius_h < z_star < radius_h:
            # Snap to nearest odd multiples of half_step_w
            k_lo = math.floor((z_star / half_step_w - 1.0) / 2.0) * 2 + 1
            for k in (k_lo, k_lo + 2):
                zk = k * half_step_w
                if -radius_h <= zk <= radius_h:
                    pts.append(zk)

    lo_sq = (1.0 - rho_tol) ** 2
    hi_sq = (1.0 + rho_tol) ** 2
    true_accept = True
    for z in pts:
        val = cand_a + cand_b * z
        if val <= 0.0:
            true_accept = False
            break
        q = (val ** 2) * (s_center + z)
        if not (lo_sq - 1e-15 <= q <= hi_sq + 1e-15):
            true_accept = False
            break

    if claimed_4pt_accept != true_accept:
        return (False, "FOUR_POINT_TEST_MISMATCH")
    return (True, "RELATIVE_MINIMAX_VERIFIED")


def verify_phase_bipolar_audit(
    n_rot: int,
    margin_turns: float,
    claimed_c_rot: float,
    omega_lo: float,
    omega_hi: float,
    uses_direct_carry_phasing: bool,
    word_bits: int,
    a_val: int,
    b_val: int,
    claimed_bipolar_sub: int,
) -> Tuple[bool, str]:
    """Verifies mixed-fallback Z_POW pricing, carry-phasing doubling law, and bipolar subtraction."""
    if margin_turns <= 0.0 or n_rot <= 0:
        return (False, "NONPOSITIVE_PHASE_MARGIN")
    eps_synth = (math.pi * margin_turns) / float(n_rot)
    true_c_rot = 0.25 * (1.0 + n_rot * (0.56 * math.log2(1.0 / eps_synth) + 5.3))
    if abs(claimed_c_rot - true_c_rot) > 1e-3:
        return (False, "SYNTHESIS_COST_MISMATCH")

    if uses_direct_carry_phasing:
        diff_mod1 = abs(((omega_hi - 2.0 * omega_lo) + 0.5) % 1.0 - 0.5)
        if diff_mod1 > 1e-12:
            return (False, "CARRY_DOUBLING_BROKEN")

    mask = (1 << word_bits) - 1
    ja = mask - (a_val & mask)
    true_sub = mask - ((ja + (b_val & mask)) & mask)
    if claimed_bipolar_sub != true_sub:
        return (False, "BIPOLAR_SUB_MISMATCH")
    return (True, "PHASE_BIPOLAR_VERIFIED")


# =============================================================================
# 2. QUERY & BALANCED ARENA
# =============================================================================

@dataclass(frozen=True)
class InvSqrtPhaseQuery:
    tick: int
    qtype: str  # "GEOM_EVEN_NORM" | "COUPLED_T3_ROUNDING" | "RELATIVE_MINIMAX_4PT" | "PHASE_BIPOLAR_AUDIT"
    # GEOM_EVEN_NORM
    x: int = 256
    claimed_k: int = 4
    claimed_m: float = 1.0
    partition_kind: str = "geometric_24"
    leaf_depth: int = 4
    leaf_index: int = 1
    max_allowed_r: float = 1.0 / 34.0
    # COUPLED_T3_ROUNDING
    base_p: int = 31
    shift_s: int = 4
    claimed_profile: Tuple[int, int, int, int] = (31, 27, 22, 17)
    eps2: float = 1e-7
    eps3: float = 1e-5
    h: float = 1.0 / 16.0
    const_comp: float = 0.0
    slope_comp: float = 0.0
    claimed_quad_bound: float = 0.0
    claimed_cubic_bound: float = 0.0
    # RELATIVE_MINIMAX_4PT
    s_center: float = 1.25
    half_step_w: float = 2.0 ** -22
    radius_h: float = 1023.0 * (2.0 ** -22)
    claimed_const: float = 0.0
    claimed_rho: float = 0.0
    cand_a: float = 0.0
    cand_b: float = 0.0
    rho_tol: float = TOL_REL
    claimed_4pt_accept: bool = True
    # PHASE_BIPOLAR_AUDIT
    n_rot: int = 32
    margin_turns: float = 2.0 ** -36
    claimed_c_rot: float = 0.0
    omega_lo: float = 0.0625
    omega_hi: float = 0.125
    uses_direct_carry_phasing: bool = True
    word_bits: int = 6
    a_val: int = 15
    b_val: int = 9
    claimed_bipolar_sub: int = 6


class InvSqrtPhaseArena:
    """Balanced 64-query arena across all 4 inverse-square-root & phase-synthesis families."""

    QTYPES = (
        "GEOM_EVEN_NORM",
        "COUPLED_T3_ROUNDING",
        "RELATIVE_MINIMAX_4PT",
        "PHASE_BIPOLAR_AUDIT",
    )

    def __init__(self, seed: int = 7, n_queries: int = 64) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.per_type_correct: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self.per_type_total: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self._queries: List[Tuple[InvSqrtPhaseQuery, str]] = []
        self._build_episode()

    def _make_geom_query(self, tick: int) -> Tuple[InvSqrtPhaseQuery, str]:
        case = self.rng.randrange(4)
        x = self.rng.randint(16, X_MAX)
        k = (x.bit_length() - 1) // 2
        m = x / float(1 << (2 * k))
        if case == 0:
            q = InvSqrtPhaseQuery(
                tick=tick, qtype="GEOM_EVEN_NORM", x=x, claimed_k=k, claimed_m=m,
                partition_kind="geometric_24", max_allowed_r=1.0 / 34.0,
            )
        elif case == 1:
            # Equal-width 24 bins fail r <= 1/34 (r = 1/17)
            q = InvSqrtPhaseQuery(
                tick=tick, qtype="GEOM_EVEN_NORM", x=x, claimed_k=k, claimed_m=m,
                partition_kind="equal_24", max_allowed_r=1.0 / 34.0,
            )
        elif case == 2:
            # Depth-4 leaf 0 ([1, 17/16)) has r = 1/33 > 1/34 (must split to depth 5!)
            q = InvSqrtPhaseQuery(
                tick=tick, qtype="GEOM_EVEN_NORM", x=x, claimed_k=k, claimed_m=m,
                partition_kind="prefix_leaf", leaf_depth=4, leaf_index=0, max_allowed_r=1.0 / 34.0,
            )
        else:
            # Wrong even-only normalization k (used bit-level log2 instead of floor(log2/2))
            q = InvSqrtPhaseQuery(
                tick=tick, qtype="GEOM_EVEN_NORM", x=x, claimed_k=k + 1, claimed_m=m / 4.0,
                partition_kind="geometric_24", max_allowed_r=1.0 / 34.0,
            )
        _, truth = verify_geom_even_norm(
            q.x, q.claimed_k, q.claimed_m, q.partition_kind,
            q.leaf_depth, q.leaf_index, q.max_allowed_r,
        )
        return q, truth

    def _make_coupled_query(self, tick: int) -> Tuple[InvSqrtPhaseQuery, str]:
        case = self.rng.randrange(4)
        p, s = 31, 4
        h = 1.0 / 16.0
        eps2 = 2.0 ** -23
        eps3 = 2.0 ** -18
        cc = -0.5 * eps2 * (h ** 2)
        sc = -0.75 * eps3 * (h ** 2)
        qb = 0.5 * abs(eps2) * (h ** 2)
        cb = 0.25 * abs(eps3) * (h ** 3)
        if case == 0:
            q = InvSqrtPhaseQuery(
                tick=tick, qtype="COUPLED_T3_ROUNDING", base_p=p, shift_s=s,
                claimed_profile=(31, 27, 22, 17), eps2=eps2, eps3=eps3, h=h,
                const_comp=cc, slope_comp=sc, claimed_quad_bound=qb, claimed_cubic_bound=cb,
            )
        elif case == 1:
            # Uncoupled independent profile (31, 27, 23, 19) instead of coupled (31, 27, 22, 17)
            q = InvSqrtPhaseQuery(
                tick=tick, qtype="COUPLED_T3_ROUNDING", base_p=p, shift_s=s,
                claimed_profile=(31, 27, 23, 19), eps2=eps2, eps3=eps3, h=h,
                const_comp=cc, slope_comp=sc, claimed_quad_bound=qb, claimed_cubic_bound=cb,
            )
        elif case == 2:
            # Missing cubic-to-slope Chebyshev compensation (0 instead of -0.75 * eps3 * h^2)
            q = InvSqrtPhaseQuery(
                tick=tick, qtype="COUPLED_T3_ROUNDING", base_p=p, shift_s=s,
                claimed_profile=(31, 27, 22, 17), eps2=eps2, eps3=eps3, h=h,
                const_comp=cc, slope_comp=0.0, claimed_quad_bound=qb, claimed_cubic_bound=cb,
            )
        else:
            # Understated error bound (claims half of true Chebyshev bound)
            q = InvSqrtPhaseQuery(
                tick=tick, qtype="COUPLED_T3_ROUNDING", base_p=p, shift_s=s,
                claimed_profile=(31, 27, 22, 17), eps2=eps2, eps3=eps3, h=h,
                const_comp=cc, slope_comp=sc, claimed_quad_bound=qb * 0.5, claimed_cubic_bound=cb,
            )
        _, truth = verify_coupled_t3_rounding(
            q.base_p, q.shift_s, q.claimed_profile, q.eps2, q.eps3, q.h,
            q.const_comp, q.slope_comp, q.claimed_quad_bound, q.claimed_cubic_bound,
        )
        return q, truth

    def _make_minimax_query(self, tick: int) -> Tuple[InvSqrtPhaseQuery, str]:
        case = self.rng.randrange(4)
        # Use larger cell radius H = 0.05 (w = 0.05/7) so harmonic vs. arithmetic midpoint differs by > 1e-8!
        s_c = 1.25
        w = 0.05 / 7.0
        h = 0.05
        ew = 0.5 * ((s_c + w) ** -0.5 + (s_c - w) ** -0.5)
        eh = 0.5 * ((s_c + h) ** -0.5 + (s_c - h) ** -0.5)
        a_harm = (2.0 * eh * ew) / (eh + ew)
        a_arith = 0.5 * (eh + ew)
        rho_star = (eh - ew) / (eh + ew)
        g = s_c ** -0.5
        a_good = g + (3.0 / 16.0) * (h ** 2 + w ** 2) * (g ** 5)
        b_good = -0.5 * (g ** 3)
        rho_tol = rho_star * 1.15

        if case == 0:
            q = InvSqrtPhaseQuery(
                tick=tick, qtype="RELATIVE_MINIMAX_4PT", s_center=s_c, half_step_w=w,
                radius_h=h, claimed_const=a_harm, claimed_rho=rho_star,
                cand_a=a_good, cand_b=b_good, rho_tol=rho_tol, claimed_4pt_accept=True,
            )
        elif case == 1:
            # Uses arithmetic midpoint (absolute minimax) instead of harmonic mean (relative minimax)
            q = InvSqrtPhaseQuery(
                tick=tick, qtype="RELATIVE_MINIMAX_4PT", s_center=s_c, half_step_w=w,
                radius_h=h, claimed_const=a_arith, claimed_rho=rho_star,
                cand_a=a_good, cand_b=b_good, rho_tol=rho_tol, claimed_4pt_accept=True,
            )
        elif case == 2:
            # Attainment condition H^2 <= 4 w (s - H) violated (H=0.3, w=0.005)
            q = InvSqrtPhaseQuery(
                tick=tick, qtype="RELATIVE_MINIMAX_4PT", s_center=1.25, half_step_w=0.005,
                radius_h=0.30, claimed_const=a_harm, claimed_rho=rho_star,
                cand_a=a_good, cand_b=b_good, rho_tol=rho_tol, claimed_4pt_accept=True,
            )
        else:
            # Bad slope fails 4-point rational test, yet claims accept=True
            q = InvSqrtPhaseQuery(
                tick=tick, qtype="RELATIVE_MINIMAX_4PT", s_center=s_c, half_step_w=w,
                radius_h=h, claimed_const=a_harm, claimed_rho=rho_star,
                cand_a=a_good, cand_b=b_good * 0.5, rho_tol=rho_tol, claimed_4pt_accept=True,
            )
        _, truth = verify_relative_minimax_4pt(
            q.s_center, q.half_step_w, q.radius_h, q.claimed_const, q.claimed_rho,
            q.cand_a, q.cand_b, q.rho_tol, q.claimed_4pt_accept,
        )
        return q, truth

    def _make_phase_query(self, tick: int) -> Tuple[InvSqrtPhaseQuery, str]:
        case = self.rng.randrange(4)
        n_rot = 32
        margin = 2.0 ** -36
        eps = (math.pi * margin) / n_rot
        c_rot = 0.25 * (1.0 + n_rot * (0.56 * math.log2(1.0 / eps) + 5.3))
        a_v = self.rng.randint(10, 50)
        b_v = self.rng.randint(1, 20)
        wb = 6
        mask = (1 << wb) - 1
        true_sub = (a_v - b_v) & mask
        if case == 0:
            q = InvSqrtPhaseQuery(
                tick=tick, qtype="PHASE_BIPOLAR_AUDIT", n_rot=n_rot, margin_turns=margin,
                claimed_c_rot=c_rot, omega_lo=0.0625, omega_hi=0.125,
                uses_direct_carry_phasing=True, word_bits=wb, a_val=a_v, b_val=b_v,
                claimed_bipolar_sub=true_sub,
            )
        elif case == 1:
            # Independent LP refit broke carry-phasing doubling constraint omega_hi == 2*omega_lo
            q = InvSqrtPhaseQuery(
                tick=tick, qtype="PHASE_BIPOLAR_AUDIT", n_rot=n_rot, margin_turns=margin,
                claimed_c_rot=c_rot, omega_lo=0.0625, omega_hi=0.130,
                uses_direct_carry_phasing=True, word_bits=wb, a_val=a_v, b_val=b_v,
                claimed_bipolar_sub=true_sub,
            )
        elif case == 2:
            # Non-positive remaining phase margin (infeasible synthesis)
            q = InvSqrtPhaseQuery(
                tick=tick, qtype="PHASE_BIPOLAR_AUDIT", n_rot=n_rot, margin_turns=-1e-12,
                claimed_c_rot=c_rot, omega_lo=0.0625, omega_hi=0.125,
                uses_direct_carry_phasing=True, word_bits=wb, a_val=a_v, b_val=b_v,
                claimed_bipolar_sub=true_sub,
            )
        else:
            # Wrong bipolar subtraction (forgot outer complement J)
            q = InvSqrtPhaseQuery(
                tick=tick, qtype="PHASE_BIPOLAR_AUDIT", n_rot=n_rot, margin_turns=margin,
                claimed_c_rot=c_rot, omega_lo=0.0625, omega_hi=0.125,
                uses_direct_carry_phasing=True, word_bits=wb, a_val=a_v, b_val=b_v,
                claimed_bipolar_sub=(true_sub ^ 1),
            )
        _, truth = verify_phase_bipolar_audit(
            q.n_rot, q.margin_turns, q.claimed_c_rot, q.omega_lo, q.omega_hi,
            q.uses_direct_carry_phasing, q.word_bits, q.a_val, q.b_val, q.claimed_bipolar_sub,
        )
        return q, truth

    def _build_episode(self) -> None:
        builders = {
            "GEOM_EVEN_NORM": self._make_geom_query,
            "COUPLED_T3_ROUNDING": self._make_coupled_query,
            "RELATIVE_MINIMAX_4PT": self._make_minimax_query,
            "PHASE_BIPOLAR_AUDIT": self._make_phase_query,
        }
        order = [self.QTYPES[i % len(self.QTYPES)] for i in range(self.n_queries)]
        self.rng.shuffle(order)
        for tick, qtype in enumerate(order):
            self._queries.append(builders[qtype](tick))

    @property
    def done(self) -> bool:
        return self.tick >= len(self._queries)

    def get_query(self) -> InvSqrtPhaseQuery:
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
class InvSqrtLedgerEntry:
    tick: int
    qtype: str
    verdict: str


class InvSqrtPhaseLedger:
    """Strict O(1) bounded ledger with oldest-entry apoptosis."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[InvSqrtLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, tick: int, qtype: str, verdict: str) -> None:
        self.entries.append(InvSqrtLedgerEntry(tick, qtype, verdict))
        while len(self.entries) > self.max_entries:
            self.entries.pop(0)
            self.pruned_count += 1


class NeuroModInvSqrtPhaseEngine:
    """Exact NeuroMod v21.0.0 Rung 112 engine with strict O(1) bounded ledger."""

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = InvSqrtPhaseLedger(max_entries=max_entries)

    def evaluate(self, q: InvSqrtPhaseQuery) -> str:
        if q.qtype == "GEOM_EVEN_NORM":
            _, verdict = verify_geom_even_norm(
                q.x, q.claimed_k, q.claimed_m, q.partition_kind,
                q.leaf_depth, q.leaf_index, q.max_allowed_r,
            )
        elif q.qtype == "COUPLED_T3_ROUNDING":
            _, verdict = verify_coupled_t3_rounding(
                q.base_p, q.shift_s, q.claimed_profile, q.eps2, q.eps3, q.h,
                q.const_comp, q.slope_comp, q.claimed_quad_bound, q.claimed_cubic_bound,
            )
        elif q.qtype == "RELATIVE_MINIMAX_4PT":
            _, verdict = verify_relative_minimax_4pt(
                q.s_center, q.half_step_w, q.radius_h, q.claimed_const, q.claimed_rho,
                q.cand_a, q.cand_b, q.rho_tol, q.claimed_4pt_accept,
            )
        else:
            _, verdict = verify_phase_bipolar_audit(
                q.n_rot, q.margin_turns, q.claimed_c_rot, q.omega_lo, q.omega_hi,
                q.uses_direct_carry_phasing, q.word_bits, q.a_val, q.b_val, q.claimed_bipolar_sub,
            )
        self.ledger.record(q.tick, q.qtype, verdict)
        return verdict


# =============================================================================
# 4. COLLAPSED BASELINES
# =============================================================================

class UncoupledEqualWidthBaseline:
    """
    Collapsed baseline #1:
      - Ignores relative-radius cap on equal-width / unsplit depth-4 leaves.
      - Accepts uncoupled rounding and missing cubic compensation.
    """

    def evaluate(self, q: InvSqrtPhaseQuery) -> str:
        if q.qtype == "GEOM_EVEN_NORM":
            _, v = verify_geom_even_norm(
                q.x, q.claimed_k, q.claimed_m, q.partition_kind,
                q.leaf_depth, q.leaf_index, 1.0,
            )
            return v
        if q.qtype == "COUPLED_T3_ROUNDING":
            return "COUPLED_T3_VERIFIED"
        if q.qtype == "RELATIVE_MINIMAX_4PT":
            _, v = verify_relative_minimax_4pt(
                q.s_center, q.half_step_w, q.radius_h, q.claimed_const, q.claimed_rho,
                q.cand_a, q.cand_b, q.rho_tol, q.claimed_4pt_accept,
            )
            return v
        _, v = verify_phase_bipolar_audit(
            q.n_rot, q.margin_turns, q.claimed_c_rot, q.omega_lo, q.omega_hi,
            q.uses_direct_carry_phasing, q.word_bits, q.a_val, q.b_val, q.claimed_bipolar_sub,
        )
        return v


class ArithMidpointUncheckedLPBaseline:
    """
    Collapsed baseline #2:
      - Accepts arithmetic midpoint instead of harmonic mean and skips attainment check.
      - Ignores direct carry-phasing doubling constraint omega_hi == 2*omega_lo.
    """

    def evaluate(self, q: InvSqrtPhaseQuery) -> str:
        if q.qtype == "GEOM_EVEN_NORM":
            _, v = verify_geom_even_norm(
                q.x, q.claimed_k, q.claimed_m, q.partition_kind,
                q.leaf_depth, q.leaf_index, q.max_allowed_r,
            )
            return v
        if q.qtype == "COUPLED_T3_ROUNDING":
            _, v = verify_coupled_t3_rounding(
                q.base_p, q.shift_s, q.claimed_profile, q.eps2, q.eps3, q.h,
                q.const_comp, q.slope_comp, q.claimed_quad_bound, q.claimed_cubic_bound,
            )
            return v
        if q.qtype == "RELATIVE_MINIMAX_4PT":
            return "RELATIVE_MINIMAX_VERIFIED"
        _, v = verify_phase_bipolar_audit(
            q.n_rot, q.margin_turns, q.claimed_c_rot, q.omega_lo, q.omega_hi,
            False, q.word_bits, q.a_val, q.b_val, q.claimed_bipolar_sub,
        )
        return v


class NaiveInvSqrtHeuristic:
    """Coarse permissive baseline."""

    def evaluate(self, q: InvSqrtPhaseQuery) -> str:
        if q.qtype == "GEOM_EVEN_NORM":
            return "GEOM_EVEN_NORM_VERIFIED"
        if q.qtype == "COUPLED_T3_ROUNDING":
            return "COUPLED_T3_VERIFIED"
        if q.qtype == "RELATIVE_MINIMAX_4PT":
            return "RELATIVE_MINIMAX_VERIFIED"
        return "PHASE_BIPOLAR_VERIFIED"


# =============================================================================
# 5. BENCHMARK HARNESS
# =============================================================================

def evaluate_invsqrt_phase_on_seed(
    engine: object,
    seed: int = 7,
    n_episodes: int = 8,
    n_queries: int = 64,
) -> Dict[str, float]:
    by_c: Dict[str, int] = {k: 0 for k in InvSqrtPhaseArena.QTYPES}
    by_n: Dict[str, int] = {k: 0 for k in InvSqrtPhaseArena.QTYPES}
    tot_c = 0
    tot_n = 0

    for ep in range(n_episodes):
        arena = InvSqrtPhaseArena(seed=seed * 100 + ep, n_queries=n_queries)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.per_type_correct[k]
            by_n[k] += arena.per_type_total[k]

    g_acc = by_c["GEOM_EVEN_NORM"] / max(1, by_n["GEOM_EVEN_NORM"])
    c_acc = by_c["COUPLED_T3_ROUNDING"] / max(1, by_n["COUPLED_T3_ROUNDING"])
    m_acc = by_c["RELATIVE_MINIMAX_4PT"] / max(1, by_n["RELATIVE_MINIMAX_4PT"])
    p_acc = by_c["PHASE_BIPOLAR_AUDIT"] / max(1, by_n["PHASE_BIPOLAR_AUDIT"])
    score = 0.25 * (g_acc + c_acc + m_acc + p_acc)

    out: Dict[str, float] = {
        "invsqrt_phase_score": score,
        "overall_acc": tot_c / max(1, tot_n),
        "geom_acc": g_acc,
        "coupled_acc": c_acc,
        "minimax_acc": m_acc,
        "phase_acc": p_acc,
    }
    if isinstance(engine, NeuroModInvSqrtPhaseEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_invsqrt_phase_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModInvSqrt",  lambda: NeuroModInvSqrtPhaseEngine(max_entries=16)),
        ("UncoupledEqualW",  lambda: UncoupledEqualWidthBaseline()),
        ("ArithUncheckedLP", lambda: ArithMidpointUncheckedLPBaseline()),
        ("NaiveInvSqrtHeur", lambda: NaiveInvSqrtHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_invsqrt_phase_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModInvSqrt"]
    best_base = max(
        summary["UncoupledEqualW"]["invsqrt_phase_score"],
        summary["ArithUncheckedLP"]["invsqrt_phase_score"],
        summary["NaiveInvSqrtHeur"]["invsqrt_phase_score"],
    )
    passed = (
        nm["invsqrt_phase_score"] >= 0.99
        and nm["invsqrt_phase_score"] > best_base + 0.15
        and nm["geom_acc"] >= 0.99
        and nm["coupled_acc"] >= 0.99
        and nm["minimax_acc"] >= 0.99
        and nm["phase_acc"] >= 0.99
    )
    return {"seeds": list(seeds), "summary": summary, "passed": passed}


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestInvSqrtMinimaxPhase(unittest.TestCase):
    def test_geom_even_norm_and_coupled_t3(self) -> None:
        self.assertEqual(verify_geom_even_norm(25, 2, 25 / 16, "geometric_24", 4, 1, 1 / 34), (True, "GEOM_EVEN_NORM_VERIFIED"))
        self.assertEqual(verify_geom_even_norm(25, 2, 25 / 16, "equal_24", 4, 1, 1 / 34), (False, "RELATIVE_RADIUS_EXCEEDED"))
        self.assertEqual(verify_geom_even_norm(25, 2, 25 / 16, "prefix_leaf", 4, 0, 1 / 34), (False, "RELATIVE_RADIUS_EXCEEDED"))
        self.assertEqual(verify_geom_even_norm(25, 2, 25 / 16, "prefix_leaf", 5, 0, 1 / 34), (True, "GEOM_EVEN_NORM_VERIFIED"))

        h = 1 / 16
        e2, e3 = 2.0 ** -23, 2.0 ** -18
        self.assertEqual(
            verify_coupled_t3_rounding(31, 4, (31, 27, 22, 17), e2, e3, h, -0.5 * e2 * h * h, -0.75 * e3 * h * h, 0.5 * e2 * h * h, 0.25 * e3 * h ** 3),
            (True, "COUPLED_T3_VERIFIED"),
        )
        self.assertEqual(
            verify_coupled_t3_rounding(31, 4, (31, 27, 23, 19), e2, e3, h, -0.5 * e2 * h * h, -0.75 * e3 * h * h, 0.5 * e2 * h * h, 0.25 * e3 * h ** 3),
            (False, "COUPLED_PROFILE_MISMATCH"),
        )

    def test_relative_minimax_and_phase_bipolar(self) -> None:
        s_c, w, h = 1.25, 0.05 / 7.0, 0.05
        ew = 0.5 * ((s_c + w) ** -0.5 + (s_c - w) ** -0.5)
        eh = 0.5 * ((s_c + h) ** -0.5 + (s_c - h) ** -0.5)
        a_harm = 2 * eh * ew / (eh + ew)
        a_arith = 0.5 * (eh + ew)
        rho = (eh - ew) / (eh + ew)
        g = s_c ** -0.5
        a_g = g + (3 / 16) * (h * h + w * w) * (g ** 5)
        b_g = -0.5 * (g ** 3)
        self.assertEqual(verify_relative_minimax_4pt(s_c, w, h, a_harm, rho, a_g, b_g, rho * 1.2, True), (True, "RELATIVE_MINIMAX_VERIFIED"))
        self.assertEqual(verify_relative_minimax_4pt(s_c, w, h, a_arith, rho, a_g, b_g, rho * 1.2, True), (False, "HARMONIC_CONSTANT_MISMATCH"))

        margin = 2.0 ** -36
        eps = math.pi * margin / 32
        c_rot = 0.25 * (1 + 32 * (0.56 * math.log2(1 / eps) + 5.3))
        self.assertEqual(verify_phase_bipolar_audit(32, margin, c_rot, 0.0625, 0.125, True, 6, 20, 7, 13), (True, "PHASE_BIPOLAR_VERIFIED"))
        self.assertEqual(verify_phase_bipolar_audit(32, margin, c_rot, 0.0625, 0.130, True, 6, 20, 7, 13), (False, "CARRY_DOUBLING_BROKEN"))

    def test_benchmark_beats_collapsed_baselines_and_o1_apoptosis(self) -> None:
        rep = run_invsqrt_phase_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModInvSqrt"]["invsqrt_phase_score"], 1.0)
        self.assertLess(s["UncoupledEqualW"]["invsqrt_phase_score"], 0.85)
        self.assertLess(s["ArithUncheckedLP"]["invsqrt_phase_score"], 0.85)
        self.assertLess(s["NaiveInvSqrtHeur"]["invsqrt_phase_score"], 0.40)

        engine = NeuroModInvSqrtPhaseEngine(max_entries=16)
        arena = InvSqrtPhaseArena(seed=7, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_invsqrt_phase_benchmark()
    print("=== NeuroMod v21.0.0 — Rung 112: InvSqrt Minimax, Coupled Rounding & Bipolar Phase Synthesis (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['invsqrt_phase_score']:.3f} | Geom={m['geom_acc']:.1%} "
            f"| Coupled={m['coupled_acc']:.1%} | Minimax={m['minimax_acc']:.1%} "
            f"| Phase={m['phase_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
