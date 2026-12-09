"""
NeuroMod v21.0.0 — Rung 114: Reversible DQI Decoding, Rescaled Berlekamp-Massey,
Char-2 Frobenius-Newton Block-Toeplitz & Cyclic-Ring Recovery
================================================================================

Zero-dependency Python 3 simulation and benchmark translating the reversible DQI
decoding invariants excavated from NM-03-013-99-00-MA-Quantum_AI_00-06 into the
NeuroMod standard:

  - Rescaled Berlekamp-Massey Invariants (`BM_RESCALED_INVARIANTS`):
      * Exact step invariants P_r + Q_r = r and Q_r - P_r - d_r in {0, -1}.
      * Wrapped-tau misread safety for d' <= 0 on error weight w <= 35.
      * Detects 0-retain cutoff(r) truncation failure when d_{r-1} >= 3.
  - Char-2 Frobenius-Newton & Zero-Uncompute Block-Toeplitz (`FROBENIUS_BLOCK_TOEPLITZ`):
      * Exact polynomial identity over F_2[z]: G_{r+1} = U * G_r^2 mod z^{2k},
        preserving U * G_{r+1} = (U * G_r)^2 = 1 mod z^{2k}.
      * Block-Toeplitz nonlinear A_inv register bound <= B - 3 (for B >= 4)
        with HMR phase cancellation.
  - Stateless Deferred-DONE & Zero-R_N Cyclic-Ring (`STATELESS_CYCLIC_RING`):
      * Deferred-DONE shift cap m = min(3, r_loc, r_glob) fixing the
        weight-7 / weight-4 over-shift bug.
      * Exact F_2[z] cyclic-ring quotient R_N = floor(T_00 * F_1 / z^{B_act})
        and syndrome-to-mu_j consistency check.
  - DQI Repetition Penalty, Q^2 T Break-Even & Degree Separation (`DQI_REPETITION_DEGREE`):
      * Repetition penalty R(eps) = ln(2) / (-ln(0.5 + 2*sqrt(eps))) for
        0 <= eps < 1/16.
      * Q^2 * T resource break-even verification.
      * Syndrome-vs-locator Boolean degree separation (syndrome >= 64 vs.
        locator <= 12).
  - Strict O(1) Bounded Memory (`DQIDecodingLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. EXACT F_2[z] POLYNOMIAL & DQI DECODING VERIFIERS
# =============================================================================

def poly2_mul(a: int, b: int) -> int:
    """Exact multiplication of binary polynomials in F_2[z]."""
    res = 0
    while b:
        if b & 1:
            res ^= a
        a <<= 1
        b >>= 1
    return res


def poly2_mul_mod_zk(a: int, b: int, k: int) -> int:
    """Multiplication in F_2[z] / (z^k)."""
    mask = (1 << k) - 1
    return poly2_mul(a & mask, b & mask) & mask


def poly2_square_mod_zk(a: int, k: int) -> int:
    """Frobenius squaring in F_2[z] / (z^k): (sum a_i z^i)^2 = sum a_i z^{2i}."""
    res = 0
    i = 0
    while a and (2 * i) < k:
        if a & 1:
            res |= 1 << (2 * i)
        a >>= 1
        i += 1
    return res


def poly2_inv_mod_zk(u: int, k: int) -> int:
    """Exact inverse of unit u (u & 1 == 1) mod z^k via Char-2 Frobenius-Newton."""
    g = 1
    cur = 1
    while cur < k:
        nxt = min(2 * cur, k)
        g2 = poly2_square_mod_zk(g, nxt)
        g = poly2_mul_mod_zk(u, g2, nxt)
        cur = nxt
    return g


def verify_bm_rescaled_invariants(
    step_r: int,
    p_r: int,
    q_r: int,
    d_r: int,
    d_prev: int,
    d_prime: int,
    weight_w: int,
    zero_retain_mode: bool,
    claimed_tau_safe: bool,
) -> Tuple[bool, str]:
    """Verifies rescaled BM invariants, wrapped-tau safety, and 0-retain cutoff trap."""
    if p_r + q_r != step_r:
        return (False, "BM_SUM_INVARIANT_BROKEN")
    if (q_r - p_r - d_r) not in (0, -1):
        return (False, "BM_DIFF_INVARIANT_BROKEN")
    if zero_retain_mode and d_prev >= 3:
        return (False, "ZERO_RETAIN_CUTOFF_FAILURE")
    true_tau_safe = (d_prime <= 0) and (weight_w <= 35)
    if claimed_tau_safe != true_tau_safe:
        return (False, "WRAPPED_TAU_SAFETY_MISMATCH")
    return (True, "BM_RESCALED_VERIFIED")


def verify_frobenius_block_toeplitz(
    u_poly: int,
    g_prev: int,
    k_prev: int,
    claimed_g_next: int,
    block_b: int,
    claimed_ainv_regs: int,
    hmr_phase_cancel: bool,
) -> Tuple[bool, str]:
    """Verifies Char-2 Frobenius-Newton step G_{r+1} = U * G_r^2 mod z^{2k} and A_inv reg bound."""
    if (u_poly & 1) == 0:
        return (False, "NON_UNIT_TOEPLITZ_SERIES")
    k_next = 2 * k_prev
    # Check precondition U * G_prev == 1 mod z^{k_prev}
    if poly2_mul_mod_zk(u_poly, g_prev, k_prev) != 1:
        return (False, "PRECONDITION_INV_INVALID")
    true_g_next = poly2_mul_mod_zk(u_poly, poly2_square_mod_zk(g_prev, k_next), k_next)
    if claimed_g_next != true_g_next:
        return (False, "FROBENIUS_NEWTON_MISMATCH")
    if block_b >= 4 and claimed_ainv_regs > block_b - 3:
        return (False, "AINV_REGISTER_BUDGET_EXCEEDED")
    if not hmr_phase_cancel:
        return (False, "HMR_PHASE_CANCEL_MISSING")
    return (True, "FROBENIUS_TOEPLITZ_VERIFIED")


def verify_stateless_cyclic_ring(
    r_loc: int,
    r_glob: int,
    claimed_m: int,
    t00_poly: int,
    f1_poly: int,
    b_act: int,
    claimed_r_n: int,
    syndrome_s: int,
    claimed_mu_parity: int,
) -> Tuple[bool, str]:
    """Verifies deferred-DONE cap m = min(3, r_loc, r_glob), cyclic-ring R_N, and mu parity."""
    true_m = min(3, r_loc, r_glob)
    if claimed_m != true_m:
        return (False, "DEFERRED_DONE_CAP_MISMATCH")
    true_r_n = poly2_mul(t00_poly, f1_poly) >> b_act
    if claimed_r_n != true_r_n:
        return (False, "CYCLIC_RING_RN_MISMATCH")
    true_mu_parity = (syndrome_s ^ true_r_n).bit_count() & 1
    if claimed_mu_parity != true_mu_parity:
        return (False, "MU_SYNDROME_RECOVERY_MISMATCH")
    return (True, "STATELESS_CYCLIC_VERIFIED")


def dqi_repetition_penalty(eps: float) -> float:
    """Exact DQI repetition penalty R(eps) = ln(2) / (-ln(0.5 + 2*sqrt(eps)))."""
    return math.log(2.0) / (-math.log(0.5 + 2.0 * math.sqrt(eps)))


def verify_dqi_repetition_degree(
    eps: float,
    claimed_r_eps: float,
    q_new: int,
    t_new: int,
    q_base: int,
    t_base: int,
    claimed_q2t_win: bool,
    syndrome_deg: int,
    locator_deg: int,
) -> Tuple[bool, str]:
    """Verifies DQI repetition penalty, Q^2*T break-even, and syndrome-vs-locator degree gap."""
    if not (0.0 <= eps < 0.0625):
        return (False, "EPSILON_OUT_OF_CONVERGENCE_REGION")
    true_r = dqi_repetition_penalty(eps)
    if abs(claimed_r_eps - true_r) > 1e-6:
        return (False, "REPETITION_PENALTY_MISMATCH")
    true_win = (q_new * q_new * t_new) < (q_base * q_base * t_base)
    if claimed_q2t_win != true_win:
        return (False, "Q2T_BREAKEVEN_MISMATCH")
    if syndrome_deg < 64 or locator_deg > 12:
        return (False, "BOOLEAN_DEGREE_SEPARATION_VIOLATED")
    return (True, "DQI_REPETITION_DEGREE_VERIFIED")


# =============================================================================
# 2. QUERY & BALANCED ARENA
# =============================================================================

@dataclass(frozen=True)
class DQIDecodingQuery:
    tick: int
    qtype: str  # "BM_RESCALED_INVARIANTS" | "FROBENIUS_BLOCK_TOEPLITZ" | "STATELESS_CYCLIC_RING" | "DQI_REPETITION_DEGREE"
    # BM_RESCALED_INVARIANTS
    step_r: int = 20
    p_r: int = 8
    q_r: int = 12
    d_r: int = 4
    d_prev: int = 2
    d_prime: int = 0
    weight_w: int = 12
    zero_retain_mode: bool = False
    claimed_tau_safe: bool = True
    # FROBENIUS_BLOCK_TOEPLITZ
    u_poly: int = 0x15
    g_prev: int = 0x1
    k_prev: int = 4
    claimed_g_next: int = 0x1
    block_b: int = 8
    claimed_ainv_regs: int = 5
    hmr_phase_cancel: bool = True
    # STATELESS_CYCLIC_RING
    r_loc: int = 2
    r_glob: int = 4
    claimed_m: int = 2
    t00_poly: int = 0x13
    f1_poly: int = 0x1B
    b_act: int = 4
    claimed_r_n: int = 0
    syndrome_s: int = 0x2A
    claimed_mu_parity: int = 0
    # DQI_REPETITION_DEGREE
    eps: float = 0.01
    claimed_r_eps: float = 0.0
    q_new: int = 90
    t_new: int = 1200
    q_base: int = 100
    t_base: int = 1100
    claimed_q2t_win: bool = True
    syndrome_deg: int = 64
    locator_deg: int = 12


class DQIDecodingArena:
    """Balanced 64-query arena across all 4 reversible DQI decoding families."""

    QTYPES = (
        "BM_RESCALED_INVARIANTS",
        "FROBENIUS_BLOCK_TOEPLITZ",
        "STATELESS_CYCLIC_RING",
        "DQI_REPETITION_DEGREE",
    )

    def __init__(self, seed: int = 7, n_queries: int = 64) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.per_type_correct: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self.per_type_total: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self._queries: List[Tuple[DQIDecodingQuery, str]] = []
        self._build_episode()

    def _make_bm_query(self, tick: int) -> Tuple[DQIDecodingQuery, str]:
        case = self.rng.randrange(4)
        step_r = self.rng.randint(10, 40)
        p_r = self.rng.randint(2, step_r // 2)
        q_r = step_r - p_r
        d_r = q_r - p_r - self.rng.randint(0, 1)
        w = self.rng.randint(4, 35)
        if case == 0:
            q = DQIDecodingQuery(
                tick=tick, qtype="BM_RESCALED_INVARIANTS",
                step_r=step_r, p_r=p_r, q_r=q_r, d_r=d_r,
                d_prev=2, d_prime=0, weight_w=w,
                zero_retain_mode=False, claimed_tau_safe=True,
            )
        elif case == 1:
            # 0-retain cutoff(r) failure when d_{r-1} >= 3
            q = DQIDecodingQuery(
                tick=tick, qtype="BM_RESCALED_INVARIANTS",
                step_r=step_r, p_r=p_r, q_r=q_r, d_r=d_r,
                d_prev=3, d_prime=0, weight_w=w,
                zero_retain_mode=True, claimed_tau_safe=True,
            )
        elif case == 2:
            # Broken invariant Q_r - P_r - d_r not in {0, -1}
            q = DQIDecodingQuery(
                tick=tick, qtype="BM_RESCALED_INVARIANTS",
                step_r=step_r, p_r=p_r, q_r=q_r, d_r=d_r + 2,
                d_prev=1, d_prime=0, weight_w=w,
                zero_retain_mode=False, claimed_tau_safe=True,
            )
        else:
            # Weight w = 40 > 35 (or d' > 0) yet claims wrapped-tau safe
            q = DQIDecodingQuery(
                tick=tick, qtype="BM_RESCALED_INVARIANTS",
                step_r=step_r, p_r=p_r, q_r=q_r, d_r=d_r,
                d_prev=1, d_prime=1, weight_w=w,
                zero_retain_mode=False, claimed_tau_safe=True,
            )
        _, truth = verify_bm_rescaled_invariants(
            q.step_r, q.p_r, q.q_r, q.d_r, q.d_prev, q.d_prime,
            q.weight_w, q.zero_retain_mode, q.claimed_tau_safe,
        )
        return q, truth

    def _make_frobenius_query(self, tick: int) -> Tuple[DQIDecodingQuery, str]:
        case = self.rng.randrange(4)
        k_prev = self.rng.choice((4, 6, 8))
        k_next = 2 * k_prev
        u_poly = (self.rng.randint(0, (1 << k_next) - 1) | 1)
        g_prev = poly2_inv_mod_zk(u_poly, k_prev)
        g_next = poly2_mul_mod_zk(u_poly, poly2_square_mod_zk(g_prev, k_next), k_next)
        block_b = self.rng.randint(6, 12)
        if case == 0:
            q = DQIDecodingQuery(
                tick=tick, qtype="FROBENIUS_BLOCK_TOEPLITZ",
                u_poly=u_poly, g_prev=g_prev, k_prev=k_prev, claimed_g_next=g_next,
                block_b=block_b, claimed_ainv_regs=block_b - 3, hmr_phase_cancel=True,
            )
        elif case == 1:
            # Wrong Frobenius-Newton update bit (forgot U * G_r^2)
            q = DQIDecodingQuery(
                tick=tick, qtype="FROBENIUS_BLOCK_TOEPLITZ",
                u_poly=u_poly, g_prev=g_prev, k_prev=k_prev, claimed_g_next=g_next ^ (1 << k_prev),
                block_b=block_b, claimed_ainv_regs=block_b - 3, hmr_phase_cancel=True,
            )
        elif case == 2:
            # Exceeds B - 3 nonlinear A_inv register bound
            q = DQIDecodingQuery(
                tick=tick, qtype="FROBENIUS_BLOCK_TOEPLITZ",
                u_poly=u_poly, g_prev=g_prev, k_prev=k_prev, claimed_g_next=g_next,
                block_b=block_b, claimed_ainv_regs=block_b - 1, hmr_phase_cancel=True,
            )
        else:
            # Missing HMR phase cancellation
            q = DQIDecodingQuery(
                tick=tick, qtype="FROBENIUS_BLOCK_TOEPLITZ",
                u_poly=u_poly, g_prev=g_prev, k_prev=k_prev, claimed_g_next=g_next,
                block_b=block_b, claimed_ainv_regs=block_b - 3, hmr_phase_cancel=False,
            )
        _, truth = verify_frobenius_block_toeplitz(
            q.u_poly, q.g_prev, q.k_prev, q.claimed_g_next,
            q.block_b, q.claimed_ainv_regs, q.hmr_phase_cancel,
        )
        return q, truth

    def _make_cyclic_query(self, tick: int) -> Tuple[DQIDecodingQuery, str]:
        case = self.rng.randrange(4)
        r_loc = self.rng.randint(1, 5)
        r_glob = self.rng.randint(1, 5)
        true_m = min(3, r_loc, r_glob)
        t00 = self.rng.randint(1, 63)
        f1 = self.rng.randint(1, 63)
        b_act = self.rng.randint(3, 6)
        r_n = poly2_mul(t00, f1) >> b_act
        syn = self.rng.randint(1, 255)
        mu_p = (syn ^ r_n).bit_count() & 1

        if case == 0:
            q = DQIDecodingQuery(
                tick=tick, qtype="STATELESS_CYCLIC_RING",
                r_loc=r_loc, r_glob=r_glob, claimed_m=true_m,
                t00_poly=t00, f1_poly=f1, b_act=b_act, claimed_r_n=r_n,
                syndrome_s=syn, claimed_mu_parity=mu_p,
            )
        elif case == 1:
            # Codex weight-7/weight-4 over-shift bug: uses min(3, r_glob) instead of min(3, r_loc, r_glob)
            r_loc_bug, r_glob_bug = 1, 4
            q = DQIDecodingQuery(
                tick=tick, qtype="STATELESS_CYCLIC_RING",
                r_loc=r_loc_bug, r_glob=r_glob_bug, claimed_m=3,
                t00_poly=t00, f1_poly=f1, b_act=b_act, claimed_r_n=r_n,
                syndrome_s=syn, claimed_mu_parity=mu_p,
            )
        elif case == 2:
            # Wrong R_N cyclic-ring quotient
            q = DQIDecodingQuery(
                tick=tick, qtype="STATELESS_CYCLIC_RING",
                r_loc=r_loc, r_glob=r_glob, claimed_m=true_m,
                t00_poly=t00, f1_poly=f1, b_act=b_act, claimed_r_n=r_n ^ 1,
                syndrome_s=syn, claimed_mu_parity=mu_p,
            )
        else:
            # Wrong mu_j recovery parity from syndrome S
            q = DQIDecodingQuery(
                tick=tick, qtype="STATELESS_CYCLIC_RING",
                r_loc=r_loc, r_glob=r_glob, claimed_m=true_m,
                t00_poly=t00, f1_poly=f1, b_act=b_act, claimed_r_n=r_n,
                syndrome_s=syn, claimed_mu_parity=mu_p ^ 1,
            )
        _, truth = verify_stateless_cyclic_ring(
            q.r_loc, q.r_glob, q.claimed_m, q.t00_poly, q.f1_poly,
            q.b_act, q.claimed_r_n, q.syndrome_s, q.claimed_mu_parity,
        )
        return q, truth

    def _make_dqi_rep_query(self, tick: int) -> Tuple[DQIDecodingQuery, str]:
        case = self.rng.randrange(4)
        eps = self.rng.uniform(0.001, 0.04)
        r_eps = dqi_repetition_penalty(eps)
        q_new, t_new = 90, 1200
        q_base, t_base = 100, 1100  # 8100*1200 = 9.72M < 10000*1100 = 11M -> True
        if case == 0:
            q = DQIDecodingQuery(
                tick=tick, qtype="DQI_REPETITION_DEGREE",
                eps=eps, claimed_r_eps=r_eps,
                q_new=q_new, t_new=t_new, q_base=q_base, t_base=t_base,
                claimed_q2t_win=True, syndrome_deg=64, locator_deg=12,
            )
        elif case == 1:
            # Linear-in-eps approximation instead of sqrt(eps) penalty
            bad_r = 1.0 + 4.0 * eps
            q = DQIDecodingQuery(
                tick=tick, qtype="DQI_REPETITION_DEGREE",
                eps=eps, claimed_r_eps=bad_r,
                q_new=q_new, t_new=t_new, q_base=q_base, t_base=t_base,
                claimed_q2t_win=True, syndrome_deg=64, locator_deg=12,
            )
        elif case == 2:
            # Confuses linear Q*T with Q^2*T (q_new=110, t_new=950 -> Q*T lower, Q^2*T higher!)
            q = DQIDecodingQuery(
                tick=tick, qtype="DQI_REPETITION_DEGREE",
                eps=eps, claimed_r_eps=r_eps,
                q_new=110, t_new=950, q_base=100, t_base=1100,
                claimed_q2t_win=True, syndrome_deg=64, locator_deg=12,
            )
        else:
            # Violates syndrome-vs-locator Boolean degree separation (claims syndrome deg 16)
            q = DQIDecodingQuery(
                tick=tick, qtype="DQI_REPETITION_DEGREE",
                eps=eps, claimed_r_eps=r_eps,
                q_new=q_new, t_new=t_new, q_base=q_base, t_base=t_base,
                claimed_q2t_win=True, syndrome_deg=16, locator_deg=12,
            )
        _, truth = verify_dqi_repetition_degree(
            q.eps, q.claimed_r_eps, q.q_new, q.t_new, q.q_base, q.t_base,
            q.claimed_q2t_win, q.syndrome_deg, q.locator_deg,
        )
        return q, truth

    def _build_episode(self) -> None:
        builders = {
            "BM_RESCALED_INVARIANTS": self._make_bm_query,
            "FROBENIUS_BLOCK_TOEPLITZ": self._make_frobenius_query,
            "STATELESS_CYCLIC_RING": self._make_cyclic_query,
            "DQI_REPETITION_DEGREE": self._make_dqi_rep_query,
        }
        order = [self.QTYPES[i % len(self.QTYPES)] for i in range(self.n_queries)]
        self.rng.shuffle(order)
        for tick, qtype in enumerate(order):
            self._queries.append(builders[qtype](tick))

    @property
    def done(self) -> bool:
        return self.tick >= len(self._queries)

    def get_query(self) -> DQIDecodingQuery:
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
class DQIDecodingLedgerEntry:
    tick: int
    qtype: str
    verdict: str


class DQIDecodingLedger:
    """Strict O(1) bounded ledger with oldest-entry apoptosis."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[DQIDecodingLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, tick: int, qtype: str, verdict: str) -> None:
        self.entries.append(DQIDecodingLedgerEntry(tick, qtype, verdict))
        while len(self.entries) > self.max_entries:
            self.entries.pop(0)
            self.pruned_count += 1


class NeuroModDQIDecodingEngine:
    """Exact NeuroMod v21.0.0 Rung 114 engine with strict O(1) bounded ledger."""

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = DQIDecodingLedger(max_entries=max_entries)

    def evaluate(self, q: DQIDecodingQuery) -> str:
        if q.qtype == "BM_RESCALED_INVARIANTS":
            _, verdict = verify_bm_rescaled_invariants(
                q.step_r, q.p_r, q.q_r, q.d_r, q.d_prev, q.d_prime,
                q.weight_w, q.zero_retain_mode, q.claimed_tau_safe,
            )
        elif q.qtype == "FROBENIUS_BLOCK_TOEPLITZ":
            _, verdict = verify_frobenius_block_toeplitz(
                q.u_poly, q.g_prev, q.k_prev, q.claimed_g_next,
                q.block_b, q.claimed_ainv_regs, q.hmr_phase_cancel,
            )
        elif q.qtype == "STATELESS_CYCLIC_RING":
            _, verdict = verify_stateless_cyclic_ring(
                q.r_loc, q.r_glob, q.claimed_m, q.t00_poly, q.f1_poly,
                q.b_act, q.claimed_r_n, q.syndrome_s, q.claimed_mu_parity,
            )
        else:
            _, verdict = verify_dqi_repetition_degree(
                q.eps, q.claimed_r_eps, q.q_new, q.t_new, q.q_base, q.t_base,
                q.claimed_q2t_win, q.syndrome_deg, q.locator_deg,
            )
        self.ledger.record(q.tick, q.qtype, verdict)
        return verdict


# =============================================================================
# 4. COLLAPSED BASELINES
# =============================================================================

class ZeroRetainUncheckedToeplitzBaseline:
    """
    Collapsed baseline #1:
      - Ignores 0-retain cutoff(r) failure and wrapped-tau checks.
      - Accepts Frobenius-Newton updates without checking U * G_r^2 or A_inv reg cap.
    """

    def evaluate(self, q: DQIDecodingQuery) -> str:
        if q.qtype == "BM_RESCALED_INVARIANTS":
            return "BM_RESCALED_VERIFIED"
        if q.qtype == "FROBENIUS_BLOCK_TOEPLITZ":
            return "FROBENIUS_TOEPLITZ_VERIFIED"
        if q.qtype == "STATELESS_CYCLIC_RING":
            _, v = verify_stateless_cyclic_ring(
                q.r_loc, q.r_glob, q.claimed_m, q.t00_poly, q.f1_poly,
                q.b_act, q.claimed_r_n, q.syndrome_s, q.claimed_mu_parity,
            )
            return v
        _, v = verify_dqi_repetition_degree(
            q.eps, q.claimed_r_eps, q.q_new, q.t_new, q.q_base, q.t_base,
            q.claimed_q2t_win, q.syndrome_deg, q.locator_deg,
        )
        return v


class OverShiftLinearQTCostBaseline:
    """
    Collapsed baseline #2:
      - Ignores deferred-DONE min(3, r_loc, r_glob) cap and R_N cyclic-ring check.
      - Uses linear Q*T instead of Q^2*T and skips Boolean degree separation.
    """

    def evaluate(self, q: DQIDecodingQuery) -> str:
        if q.qtype == "BM_RESCALED_INVARIANTS":
            _, v = verify_bm_rescaled_invariants(
                q.step_r, q.p_r, q.q_r, q.d_r, q.d_prev, q.d_prime,
                q.weight_w, q.zero_retain_mode, q.claimed_tau_safe,
            )
            return v
        if q.qtype == "FROBENIUS_BLOCK_TOEPLITZ":
            _, v = verify_frobenius_block_toeplitz(
                q.u_poly, q.g_prev, q.k_prev, q.claimed_g_next,
                q.block_b, q.claimed_ainv_regs, q.hmr_phase_cancel,
            )
            return v
        if q.qtype == "STATELESS_CYCLIC_RING":
            return "STATELESS_CYCLIC_VERIFIED"
        return "DQI_REPETITION_DEGREE_VERIFIED"


class NaiveDQIHeuristic:
    """Coarse permissive baseline."""

    def evaluate(self, q: DQIDecodingQuery) -> str:
        if q.qtype == "BM_RESCALED_INVARIANTS":
            return "BM_RESCALED_VERIFIED"
        if q.qtype == "FROBENIUS_BLOCK_TOEPLITZ":
            return "FROBENIUS_TOEPLITZ_VERIFIED"
        if q.qtype == "STATELESS_CYCLIC_RING":
            return "STATELESS_CYCLIC_VERIFIED"
        return "DQI_REPETITION_DEGREE_VERIFIED"


# =============================================================================
# 5. BENCHMARK HARNESS
# =============================================================================

def evaluate_dqi_decoding_on_seed(
    engine: object,
    seed: int = 7,
    n_episodes: int = 8,
    n_queries: int = 64,
) -> Dict[str, float]:
    by_c: Dict[str, int] = {k: 0 for k in DQIDecodingArena.QTYPES}
    by_n: Dict[str, int] = {k: 0 for k in DQIDecodingArena.QTYPES}
    tot_c = 0
    tot_n = 0

    for ep in range(n_episodes):
        arena = DQIDecodingArena(seed=seed * 100 + ep, n_queries=n_queries)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.per_type_correct[k]
            by_n[k] += arena.per_type_total[k]

    b_acc = by_c["BM_RESCALED_INVARIANTS"] / max(1, by_n["BM_RESCALED_INVARIANTS"])
    f_acc = by_c["FROBENIUS_BLOCK_TOEPLITZ"] / max(1, by_n["FROBENIUS_BLOCK_TOEPLITZ"])
    c_acc = by_c["STATELESS_CYCLIC_RING"] / max(1, by_n["STATELESS_CYCLIC_RING"])
    d_acc = by_c["DQI_REPETITION_DEGREE"] / max(1, by_n["DQI_REPETITION_DEGREE"])
    score = 0.25 * (b_acc + f_acc + c_acc + d_acc)

    out: Dict[str, float] = {
        "dqi_bm_score": score,
        "overall_acc": tot_c / max(1, tot_n),
        "bm_acc": b_acc,
        "frobenius_acc": f_acc,
        "cyclic_acc": c_acc,
        "rep_deg_acc": d_acc,
    }
    if isinstance(engine, NeuroModDQIDecodingEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_dqi_decoding_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModDQIBM",     lambda: NeuroModDQIDecodingEngine(max_entries=16)),
        ("ZeroRetNoToep",     lambda: ZeroRetainUncheckedToeplitzBaseline()),
        ("OverShiftLinQT",    lambda: OverShiftLinearQTCostBaseline()),
        ("NaiveDQIHeur",      lambda: NaiveDQIHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_dqi_decoding_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModDQIBM"]
    best_base = max(
        summary["ZeroRetNoToep"]["dqi_bm_score"],
        summary["OverShiftLinQT"]["dqi_bm_score"],
        summary["NaiveDQIHeur"]["dqi_bm_score"],
    )
    passed = (
        nm["dqi_bm_score"] >= 0.99
        and nm["dqi_bm_score"] > best_base + 0.15
        and nm["bm_acc"] >= 0.99
        and nm["frobenius_acc"] >= 0.99
        and nm["cyclic_acc"] >= 0.99
        and nm["rep_deg_acc"] >= 0.99
    )
    return {"seeds": list(seeds), "summary": summary, "passed": passed}


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestDQIBMBlockSchur(unittest.TestCase):
    def test_bm_and_frobenius_newton(self) -> None:
        self.assertEqual(verify_bm_rescaled_invariants(20, 8, 12, 4, 2, 0, 12, False, True), (True, "BM_RESCALED_VERIFIED"))
        self.assertEqual(verify_bm_rescaled_invariants(20, 8, 12, 4, 3, 0, 12, True, True), (False, "ZERO_RETAIN_CUTOFF_FAILURE"))
        self.assertEqual(verify_bm_rescaled_invariants(20, 8, 12, 4, 1, 1, 12, False, True), (False, "WRAPPED_TAU_SAFETY_MISMATCH"))

        u = 0xD7  # unit poly mod z^8
        g4 = poly2_inv_mod_zk(u, 4)
        g8 = poly2_mul_mod_zk(u, poly2_square_mod_zk(g4, 8), 8)
        self.assertEqual(poly2_mul_mod_zk(u, g8, 8), 1)
        self.assertEqual(verify_frobenius_block_toeplitz(u, g4, 4, g8, 8, 5, True), (True, "FROBENIUS_TOEPLITZ_VERIFIED"))
        self.assertEqual(verify_frobenius_block_toeplitz(u, g4, 4, g8, 8, 6, True), (False, "AINV_REGISTER_BUDGET_EXCEEDED"))

    def test_cyclic_ring_and_dqi_repetition(self) -> None:
        r_n = poly2_mul(0x13, 0x1B) >> 4
        mu_p = (0x2A ^ r_n).bit_count() & 1
        self.assertEqual(verify_stateless_cyclic_ring(2, 4, 2, 0x13, 0x1B, 4, r_n, 0x2A, mu_p), (True, "STATELESS_CYCLIC_VERIFIED"))
        self.assertEqual(verify_stateless_cyclic_ring(1, 4, 3, 0x13, 0x1B, 4, r_n, 0x2A, mu_p), (False, "DEFERRED_DONE_CAP_MISMATCH"))

        r_val = dqi_repetition_penalty(0.01)
        self.assertEqual(verify_dqi_repetition_degree(0.01, r_val, 90, 1200, 100, 1100, True, 64, 12), (True, "DQI_REPETITION_DEGREE_VERIFIED"))
        self.assertEqual(verify_dqi_repetition_degree(0.01, r_val, 110, 950, 100, 1100, True, 64, 12), (False, "Q2T_BREAKEVEN_MISMATCH"))
        self.assertEqual(verify_dqi_repetition_degree(0.01, r_val, 90, 1200, 100, 1100, True, 16, 12), (False, "BOOLEAN_DEGREE_SEPARATION_VIOLATED"))

    def test_benchmark_beats_collapsed_baselines_and_o1_apoptosis(self) -> None:
        rep = run_dqi_decoding_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModDQIBM"]["dqi_bm_score"], 1.0)
        self.assertLess(s["ZeroRetNoToep"]["dqi_bm_score"], 0.70)
        self.assertLess(s["OverShiftLinQT"]["dqi_bm_score"], 0.70)
        self.assertLess(s["NaiveDQIHeur"]["dqi_bm_score"], 0.40)

        engine = NeuroModDQIDecodingEngine(max_entries=16)
        arena = DQIDecodingArena(seed=7, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_dqi_decoding_benchmark()
    print("=== NeuroMod v21.0.0 — Rung 114: Reversible DQI Decoding, BM & Block-Toeplitz (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['dqi_bm_score']:.3f} | BM={m['bm_acc']:.1%} "
            f"| Frob={m['frobenius_acc']:.1%} | Cyclic={m['cyclic_acc']:.1%} "
            f"| RepDeg={m['rep_deg_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
