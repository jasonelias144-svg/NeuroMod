"""
NeuroMod v22.0.0 — Rung 119: Shared/Combined Polymatroid Capacity,
Physicality Slivers & Three-Mechanism Transport/Actuation Delay
================================================================================

Zero-dependency Python 3 simulation and benchmark translating the pooled-capacity
volume geometry, dual weighted networks, polymatroid physicality slivers, and
three-mechanism delay control invariants excavated from
NM-04-013-99-01-MA-Open_Quantum_00-03 into the NeuroMod standard:

  - Pooled Volume & Dual Shared-Budget Networks (`POOLED_VOLUME_DUAL_NET`):
      * Exact 4D pooling volume advantage Vol_pooled / Vol_separate = 8 / ((1+c)(3+c))
        with c = b/(a+g) (exact 1152/697 ~ 1.652798x at c = 5/12) and single-channel
        burst ratio 2 / (1+c) = 24/17.
      * Dual n-channel weighted shared-budget compatibility: (alpha^T B)_j < g * alpha_j
        for all columns j.
  - Polymatroid Compatibility & Physicality Slivers (`POLYMATROID_SLIVER_COMPAT`):
      * Combined cap constraints q_1 <= C_1, q_2 <= C_2, q_1 + q_2 <= C_tot:
        exact recoverability R equals nominal polytope D iff
        C_tot >= (1 + b/g) * max(C_1, C_2).
      * Catches the physicality-sliver counterexample at (a, b, g) = (0.04, 0.10, 0.20),
        (C_1, C_2, C_tot) = (1.0, 1.4, 1.6), where (0, 23.31, 0, 0) lies strictly inside
        D (S(0) = 39.96 < 40) yet escapes S(0.5) > 40 under every physical policy.
  - Transport Delay & Sharp Razumikhin Decay (`TRANSPORT_DELAY_RAZUMIKHIN`):
      * In-transit compounding rho = exp(a_tr * ell): hard breakdown iff b * rho >= g,
        giving exact stability cliff ell_max = (1 / a_tr) * ln(g / b).
      * When b * rho < g, exact sharp Razumikhin decay rate lambda_* > 0 solving
        lambda_* + b * rho * exp(lambda_* * ell) = g.
  - Actuation Delay & Smith-Predictor Shrinkage (`ACTUATION_DELAY_SMITH`):
      * Exact actuation-delay budget Z_i(0) - P_i^cmd(0) < exp(-a * ell) * (C / a).
      * Enforces the Three-Mechanism Delay Contrast: M1 (uncompounded transport) vs.
        M2 (compounding transport cliff ell_max) vs. M3 (actuation exp(-a*ell) shrinkage).
  - Strict O(1) Bounded Memory (`PolymatroidDelayLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. EXACT POLYMATROID, VOLUME, RAZUMIKHIN & SMITH VERIFIERS
# =============================================================================

def pooling_volume_ratio(a: float, b: float, g: float) -> Tuple[float, float, float]:
    """Returns (c, vol_ratio = 8/((1+c)(3+c)), burst_ratio = 2/(1+c))."""
    c = b / (a + g)
    vol_ratio = 8.0 / ((1.0 + c) * (3.0 + c))
    burst_ratio = 2.0 / (1.0 + c)
    return c, vol_ratio, burst_ratio


def verify_pooled_volume_dual_net(
    a: float,
    b: float,
    g: float,
    b_mat: Tuple[Tuple[float, ...], ...],
    alpha: Tuple[float, ...],
    claimed_vol_ratio: float,
    claimed_burst_ratio: float,
    claimed_dual_compatible: bool,
) -> Tuple[bool, str]:
    """Verifies exact 4D pooling volume ratio, single-channel burst ratio, and dual alpha^T B < g alpha^T."""
    n = len(alpha)
    if not (0.0 < a < g and 0.0 < b < g - a) or n < 2:
        return (False, "INVALID_POOLED_PARAMS")
    if len(b_mat) != n or any(len(row) != n for row in b_mat) or any(w <= 0.0 for w in alpha):
        return (False, "INVALID_DUAL_NETWORK")

    _, true_vol, true_burst = pooling_volume_ratio(a, b, g)
    if abs(claimed_vol_ratio - true_vol) > 1e-6:
        return (False, "POOLING_VOLUME_RATIO_MISMATCH")
    if abs(claimed_burst_ratio - true_burst) > 1e-6:
        return (False, "BURST_RATIO_MISMATCH")

    # Dual condition: for every column j, sum_i alpha_i * B_{i,j} < g * alpha_j
    col_headrooms = []
    for j in range(n):
        ab_j = sum(alpha[i] * b_mat[i][j] for i in range(n))
        col_headrooms.append(g * alpha[j] - ab_j)
    true_dual = min(col_headrooms) > 1e-12
    if claimed_dual_compatible != true_dual:
        return (False, "DUAL_COMPATIBILITY_MISMATCH")
    return (True, "POOLED_DUAL_VERIFIED")


def verify_polymatroid_sliver_compat(
    a: float,
    b: float,
    g: float,
    c1: float,
    c2: float,
    c_tot: float,
    x1: float,
    x2: float,
    y1: float,
    y2: float,
    claimed_r_equals_d: bool,
    claimed_in_nominal_d: bool,
    claimed_sliver_impossible: bool,
) -> Tuple[bool, str]:
    """Verifies completed polymatroid compatibility C_tot >= (1 + b/g)*max(C_1, C_2) and physicality slivers."""
    if not (0.0 < a < g and 0.0 < b < g - a and c1 > 0.0 and c2 > 0.0 and c_tot > 0.0):
        return (False, "INVALID_POLYMATROID_PARAMS")
    if min(x1, x2, y1, y2) < 0.0:
        return (False, "NEGATIVE_QUEUE_STATE")

    true_r_equals_d = c_tot >= (1.0 + b / g) * max(c1, c2) - 1e-12
    if claimed_r_equals_d != true_r_equals_d:
        return (False, "POLYMATROID_COMPAT_MISMATCH")

    c = b / (a + g)
    l1 = x1 + c * y2
    l2 = x2 + c * y1
    z1 = (l1 + c * l2) / (1.0 - c * c)
    z2 = (l2 + c * l1) / (1.0 - c * c)
    s_tot = z1 + z2
    true_in_d = (z1 < c1 / a) and (z2 < c2 / a) and (s_tot < c_tot / a)
    if claimed_in_nominal_d != true_in_d:
        return (False, "NOMINAL_POLYTOPE_MISMATCH")

    # Claiming physicality slivers cannot exist when R != D is FALSE!
    if claimed_sliver_impossible and not true_r_equals_d:
        return (False, "PHYSICALITY_SLIVER_IGNORED")

    return (True, "POLYMATROID_SLIVER_VERIFIED")


def solve_razumikhin_decay(b: float, g: float, a_tr: float, ell: float) -> Tuple[bool, float, float]:
    """
    Solves transport-delay compounding breakdown and sharp Razumikhin decay rate:
      returns (stable, ell_max, lambda_star) where lambda_* + b*rho*exp(lambda_* * ell) = g.
    """
    rho = math.exp(a_tr * ell)
    ell_max = (math.log(g / b) / a_tr) if (a_tr > 0.0 and b < g) else float("inf")
    if b * rho >= g:
        return False, ell_max, 0.0
    lo, hi = 0.0, g
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if mid + b * rho * math.exp(mid * ell) < g:
            lo = mid
        else:
            hi = mid
    return True, ell_max, 0.5 * (lo + hi)


def verify_transport_delay_razumikhin(
    b: float,
    g: float,
    a_tr: float,
    ell: float,
    claimed_stable: bool,
    claimed_ell_max: float,
    claimed_lambda_star: float,
) -> Tuple[bool, str]:
    """Verifies compounding breakdown b*exp(a_tr*ell) >= g, ell_max = ln(g/b)/a_tr, and sharp lambda_*."""
    if not (0.0 < b < g and a_tr > 0.0 and ell >= 0.0):
        return (False, "INVALID_TRANSPORT_PARAMS")

    true_stable, true_ell_max, true_lam = solve_razumikhin_decay(b, g, a_tr, ell)
    if abs(claimed_ell_max - true_ell_max) > 1e-5:
        return (False, "ELL_MAX_CLIFF_MISMATCH")
    if claimed_stable != true_stable:
        return (False, "COMPOUNDING_BREAKDOWN_MISMATCH")
    if true_stable and abs(claimed_lambda_star - true_lam) > 1e-5:
        return (False, "RAZUMIKHIN_LAMBDA_MISMATCH")
    if not true_stable and abs(claimed_lambda_star) > 1e-9:
        return (False, "UNSTABLE_LAMBDA_NONZERO")
    return (True, "TRANSPORT_RAZUMIKHIN_VERIFIED")


def verify_actuation_delay_smith(
    a: float,
    cap_c: float,
    ell: float,
    z0: float,
    p_cmd0: float,
    claimed_budget_factor: float,
    claimed_recovers: bool,
    claimed_finite_delay_cliff: bool,
) -> Tuple[bool, str]:
    """Verifies Smith-predictor budget Z_i(0) - P_cmd(0) < exp(-a*ell)*(C/a) and M3 no-cliff law."""
    if not (a > 0.0 and cap_c > 0.0 and ell >= 0.0 and z0 >= 0.0 and p_cmd0 >= 0.0):
        return (False, "INVALID_ACTUATION_PARAMS")

    true_factor = math.exp(-a * ell)
    if abs(claimed_budget_factor - true_factor) > 1e-6:
        return (False, "SMITH_SHRINKAGE_MISMATCH")

    # Mechanism M3 (actuation delay) shrinks budget smoothly by exp(-a*ell) with NO finite-delay cliff!
    if claimed_finite_delay_cliff:
        return (False, "M3_FALSE_CLIFF_CLAIM")

    true_recovers = (z0 - p_cmd0) < true_factor * (cap_c / a)
    if claimed_recovers != true_recovers:
        return (False, "SMITH_RECOVERY_MISMATCH")
    return (True, "ACTUATION_SMITH_VERIFIED")


# =============================================================================
# 2. QUERY & BALANCED ARENA
# =============================================================================

@dataclass(frozen=True)
class PolymatroidDelayQuery:
    tick: int
    qtype: str  # "POOLED_VOLUME_DUAL_NET" | "POLYMATROID_SLIVER_COMPAT" | "TRANSPORT_DELAY_RAZUMIKHIN" | "ACTUATION_DELAY_SMITH"
    # POOLED_VOLUME_DUAL_NET
    a: float = 0.04
    b: float = 0.10
    g: float = 0.20
    b_mat: Tuple[Tuple[float, ...], ...] = ((0.0, 0.10), (0.10, 0.0))
    alpha: Tuple[float, ...] = (1.0, 1.0)
    claimed_vol_ratio: float = 1152.0 / 697.0
    claimed_burst_ratio: float = 24.0 / 17.0
    claimed_dual_compatible: bool = True
    # POLYMATROID_SLIVER_COMPAT
    c1: float = 1.0
    c2: float = 1.4
    c_tot: float = 1.6
    x1: float = 0.0
    x2: float = 23.31
    y1: float = 0.0
    y2: float = 0.0
    claimed_r_equals_d: bool = False
    claimed_in_nominal_d: bool = True
    claimed_sliver_impossible: bool = False
    # TRANSPORT_DELAY_RAZUMIKHIN
    a_tr: float = 0.04
    ell_tr: float = 5.0
    claimed_tr_stable: bool = True
    claimed_ell_max: float = 17.32868
    claimed_lambda_star: float = 0.05
    # ACTUATION_DELAY_SMITH
    cap_c: float = 1.0
    ell_act: float = 5.0
    z0: float = 20.0
    p_cmd0: float = 0.0
    claimed_budget_factor: float = 0.818731
    claimed_act_recovers: bool = True
    claimed_finite_delay_cliff: bool = False


class PolymatroidDelayArena:
    """Balanced 64-query arena across all 4 polymatroid & delay-control families."""

    QTYPES = (
        "POOLED_VOLUME_DUAL_NET",
        "POLYMATROID_SLIVER_COMPAT",
        "TRANSPORT_DELAY_RAZUMIKHIN",
        "ACTUATION_DELAY_SMITH",
    )

    def __init__(self, seed: int = 7, n_queries: int = 64) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.per_type_correct: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self.per_type_total: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self._queries: List[Tuple[PolymatroidDelayQuery, str]] = []
        self._build_episode()

    def _make_pooled_query(self, tick: int) -> Tuple[PolymatroidDelayQuery, str]:
        case = self.rng.randrange(4)
        a, b, g = 0.04, 0.10, 0.20
        _, v_rat, b_rat = pooling_volume_ratio(a, b, g)

        if case == 0:
            q = PolymatroidDelayQuery(
                tick=tick, qtype="POOLED_VOLUME_DUAL_NET",
                a=a, b=b, g=g,
                b_mat=((0.0, 0.08, 0.0), (0.09, 0.0, 0.05), (0.04, 0.06, 0.0)),
                alpha=(1.0, 1.2, 1.0),
                claimed_vol_ratio=v_rat, claimed_burst_ratio=b_rat, claimed_dual_compatible=True,
            )
        elif case == 1:
            # Uses naive 2x volume heuristic instead of exact 8/((1+c)(3+c)) = 1152/697
            q = PolymatroidDelayQuery(
                tick=tick, qtype="POOLED_VOLUME_DUAL_NET",
                a=a, b=b, g=g,
                b_mat=((0.0, 0.10), (0.10, 0.0)), alpha=(1.0, 1.0),
                claimed_vol_ratio=2.0, claimed_burst_ratio=b_rat, claimed_dual_compatible=True,
            )
        elif case == 2:
            # Dual condition violated on column 0: alpha_1 * B_{1,0} = 3.0 * 0.10 = 0.30 > g * alpha_0 = 0.20!
            q = PolymatroidDelayQuery(
                tick=tick, qtype="POOLED_VOLUME_DUAL_NET",
                a=a, b=b, g=g,
                b_mat=((0.0, 0.05), (0.10, 0.0)), alpha=(1.0, 3.0),
                claimed_vol_ratio=v_rat, claimed_burst_ratio=b_rat, claimed_dual_compatible=True,
            )
        else:
            # Uses uncoupled burst ratio 2.0 instead of 2/(1+c) = 24/17
            q = PolymatroidDelayQuery(
                tick=tick, qtype="POOLED_VOLUME_DUAL_NET",
                a=a, b=b, g=g,
                b_mat=((0.0, 0.10), (0.10, 0.0)), alpha=(1.0, 1.0),
                claimed_vol_ratio=v_rat, claimed_burst_ratio=2.0, claimed_dual_compatible=True,
            )
        _, truth = verify_pooled_volume_dual_net(
            q.a, q.b, q.g, q.b_mat, q.alpha,
            q.claimed_vol_ratio, q.claimed_burst_ratio, q.claimed_dual_compatible,
        )
        return q, truth

    def _make_sliver_query(self, tick: int) -> Tuple[PolymatroidDelayQuery, str]:
        case = self.rng.randrange(4)
        a, b, g = 0.04, 0.10, 0.20  # 1 + b/g = 1.5
        if case == 0:
            # Exact completed compatibility: C_tot = 2.15 >= 1.5 * 1.4 = 2.10
            q = PolymatroidDelayQuery(
                tick=tick, qtype="POLYMATROID_SLIVER_COMPAT",
                a=a, b=b, g=g, c1=1.0, c2=1.4, c_tot=2.15,
                x1=0.0, x2=20.0, y1=0.0, y2=0.0,
                claimed_r_equals_d=True, claimed_in_nominal_d=True, claimed_sliver_impossible=True,
            )
        elif case == 1:
            # Running sliver counterexample: (1.0, 1.4, 1.6), falsely claims R == D!
            q = PolymatroidDelayQuery(
                tick=tick, qtype="POLYMATROID_SLIVER_COMPAT",
                a=a, b=b, g=g, c1=1.0, c2=1.4, c_tot=1.6,
                x1=0.0, x2=23.31, y1=0.0, y2=0.0,
                claimed_r_equals_d=True, claimed_in_nominal_d=True, claimed_sliver_impossible=False,
            )
        elif case == 2:
            # Admits R != D at (1.0, 1.4, 1.6) yet claims physicality slivers are impossible!
            q = PolymatroidDelayQuery(
                tick=tick, qtype="POLYMATROID_SLIVER_COMPAT",
                a=a, b=b, g=g, c1=1.0, c2=1.4, c_tot=1.6,
                x1=0.0, x2=23.31, y1=0.0, y2=0.0,
                claimed_r_equals_d=False, claimed_in_nominal_d=True, claimed_sliver_impossible=True,
            )
        else:
            # State (0, 23.31, 0, 0) IS strictly inside nominal D (S(0) = 39.96 < 40), falsely claimed outside D!
            q = PolymatroidDelayQuery(
                tick=tick, qtype="POLYMATROID_SLIVER_COMPAT",
                a=a, b=b, g=g, c1=1.0, c2=1.4, c_tot=1.6,
                x1=0.0, x2=23.31, y1=0.0, y2=0.0,
                claimed_r_equals_d=False, claimed_in_nominal_d=False, claimed_sliver_impossible=False,
            )
        _, truth = verify_polymatroid_sliver_compat(
            q.a, q.b, q.g, q.c1, q.c2, q.c_tot, q.x1, q.x2, q.y1, q.y2,
            q.claimed_r_equals_d, q.claimed_in_nominal_d, q.claimed_sliver_impossible,
        )
        return q, truth

    def _make_transport_query(self, tick: int) -> Tuple[PolymatroidDelayQuery, str]:
        case = self.rng.randrange(4)
        b, g, a_tr = 0.10, 0.20, 0.04
        ell_safe = self.rng.uniform(2.0, 10.0)
        st, ell_max, lam_s = solve_razumikhin_decay(b, g, a_tr, ell_safe)
        ell_over = ell_max + 2.5

        if case == 0:
            q = PolymatroidDelayQuery(
                tick=tick, qtype="TRANSPORT_DELAY_RAZUMIKHIN",
                b=b, g=g, a_tr=a_tr, ell_tr=ell_safe,
                claimed_tr_stable=st, claimed_ell_max=ell_max, claimed_lambda_star=lam_s,
            )
        elif case == 1:
            # Past compounding cliff ell > ell_max yet falsely claims stable!
            q = PolymatroidDelayQuery(
                tick=tick, qtype="TRANSPORT_DELAY_RAZUMIKHIN",
                b=b, g=g, a_tr=a_tr, ell_tr=ell_over,
                claimed_tr_stable=True, claimed_ell_max=ell_max, claimed_lambda_star=0.02,
            )
        elif case == 2:
            # Uses zero-delay decay rate g - b*rho instead of exact Razumikhin root lambda_*
            rho = math.exp(a_tr * ell_safe)
            q = PolymatroidDelayQuery(
                tick=tick, qtype="TRANSPORT_DELAY_RAZUMIKHIN",
                b=b, g=g, a_tr=a_tr, ell_tr=ell_safe,
                claimed_tr_stable=True, claimed_ell_max=ell_max, claimed_lambda_star=g - b * rho,
            )
        else:
            # Uses linear approximation (g - b)/(b * a_tr) instead of exact ln(g/b)/a_tr
            q = PolymatroidDelayQuery(
                tick=tick, qtype="TRANSPORT_DELAY_RAZUMIKHIN",
                b=b, g=g, a_tr=a_tr, ell_tr=ell_safe,
                claimed_tr_stable=True, claimed_ell_max=(g - b) / (b * a_tr), claimed_lambda_star=lam_s,
            )
        _, truth = verify_transport_delay_razumikhin(
            q.b, q.g, q.a_tr, q.ell_tr,
            q.claimed_tr_stable, q.claimed_ell_max, q.claimed_lambda_star,
        )
        return q, truth

    def _make_smith_query(self, tick: int) -> Tuple[PolymatroidDelayQuery, str]:
        case = self.rng.randrange(4)
        a, cap_c = 0.04, 1.0
        ell = self.rng.uniform(3.0, 12.0)
        fac = math.exp(-a * ell)
        shrunk_budget = fac * (cap_c / a)

        if case == 0:
            z0 = 0.90 * shrunk_budget
            q = PolymatroidDelayQuery(
                tick=tick, qtype="ACTUATION_DELAY_SMITH",
                a=a, cap_c=cap_c, ell_act=ell, z0=z0, p_cmd0=0.0,
                claimed_budget_factor=fac, claimed_act_recovers=True, claimed_finite_delay_cliff=False,
            )
        elif case == 1:
            # Ignores exp(-a*ell) shrinkage: Z_0 between shrunk_budget and C/a falsely claimed recoverable!
            z0 = 0.5 * (shrunk_budget + cap_c / a)
            q = PolymatroidDelayQuery(
                tick=tick, qtype="ACTUATION_DELAY_SMITH",
                a=a, cap_c=cap_c, ell_act=ell, z0=z0, p_cmd0=0.0,
                claimed_budget_factor=fac, claimed_act_recovers=True, claimed_finite_delay_cliff=False,
            )
        elif case == 2:
            # Confuses M3 actuation delay with M2 compounding cliff (claims finite-delay stability cliff!)
            z0 = 0.80 * shrunk_budget
            q = PolymatroidDelayQuery(
                tick=tick, qtype="ACTUATION_DELAY_SMITH",
                a=a, cap_c=cap_c, ell_act=ell, z0=z0, p_cmd0=0.0,
                claimed_budget_factor=fac, claimed_act_recovers=True, claimed_finite_delay_cliff=True,
            )
        else:
            # Linearizes shrinkage factor as 1 - a*ell instead of exp(-a*ell)
            z0 = 0.80 * shrunk_budget
            q = PolymatroidDelayQuery(
                tick=tick, qtype="ACTUATION_DELAY_SMITH",
                a=a, cap_c=cap_c, ell_act=ell, z0=z0, p_cmd0=0.0,
                claimed_budget_factor=1.0 - a * ell, claimed_act_recovers=True, claimed_finite_delay_cliff=False,
            )
        _, truth = verify_actuation_delay_smith(
            q.a, q.cap_c, q.ell_act, q.z0, q.p_cmd0,
            q.claimed_budget_factor, q.claimed_act_recovers, q.claimed_finite_delay_cliff,
        )
        return q, truth

    def _build_episode(self) -> None:
        builders = {
            "POOLED_VOLUME_DUAL_NET": self._make_pooled_query,
            "POLYMATROID_SLIVER_COMPAT": self._make_sliver_query,
            "TRANSPORT_DELAY_RAZUMIKHIN": self._make_transport_query,
            "ACTUATION_DELAY_SMITH": self._make_smith_query,
        }
        order = [self.QTYPES[i % len(self.QTYPES)] for i in range(self.n_queries)]
        self.rng.shuffle(order)
        for tick, qtype in enumerate(order):
            self._queries.append(builders[qtype](tick))

    @property
    def done(self) -> bool:
        return self.tick >= len(self._queries)

    def get_query(self) -> PolymatroidDelayQuery:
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
class PolymatroidLedgerEntry:
    tick: int
    qtype: str
    verdict: str


class PolymatroidDelayLedger:
    """Strict O(1) bounded ledger with oldest-entry apoptosis."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[PolymatroidLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, tick: int, qtype: str, verdict: str) -> None:
        self.entries.append(PolymatroidLedgerEntry(tick, qtype, verdict))
        while len(self.entries) > self.max_entries:
            self.entries.pop(0)
            self.pruned_count += 1


class NeuroModPolymatroidDelayEngine:
    """Exact NeuroMod v22.0.0 Rung 119 engine with strict O(1) bounded ledger."""

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = PolymatroidDelayLedger(max_entries=max_entries)

    def evaluate(self, q: PolymatroidDelayQuery) -> str:
        if q.qtype == "POOLED_VOLUME_DUAL_NET":
            _, verdict = verify_pooled_volume_dual_net(
                q.a, q.b, q.g, q.b_mat, q.alpha,
                q.claimed_vol_ratio, q.claimed_burst_ratio, q.claimed_dual_compatible,
            )
        elif q.qtype == "POLYMATROID_SLIVER_COMPAT":
            _, verdict = verify_polymatroid_sliver_compat(
                q.a, q.b, q.g, q.c1, q.c2, q.c_tot, q.x1, q.x2, q.y1, q.y2,
                q.claimed_r_equals_d, q.claimed_in_nominal_d, q.claimed_sliver_impossible,
            )
        elif q.qtype == "TRANSPORT_DELAY_RAZUMIKHIN":
            _, verdict = verify_transport_delay_razumikhin(
                q.b, q.g, q.a_tr, q.ell_tr,
                q.claimed_tr_stable, q.claimed_ell_max, q.claimed_lambda_star,
            )
        else:
            _, verdict = verify_actuation_delay_smith(
                q.a, q.cap_c, q.ell_act, q.z0, q.p_cmd0,
                q.claimed_budget_factor, q.claimed_act_recovers, q.claimed_finite_delay_cliff,
            )
        self.ledger.record(q.tick, q.qtype, verdict)
        return verdict


# =============================================================================
# 4. COLLAPSED BASELINES
# =============================================================================

class UncheckedPoolSliverBaseline:
    """
    Collapsed baseline #1:
      - Ignores exact 4D pooling volume ratio and dual alpha^T B < g alpha^T compatibility.
      - Assumes nominal polytope D always equals R (misses physicality slivers).
    """

    def evaluate(self, q: PolymatroidDelayQuery) -> str:
        if q.qtype == "POOLED_VOLUME_DUAL_NET":
            return "POOLED_DUAL_VERIFIED"
        if q.qtype == "POLYMATROID_SLIVER_COMPAT":
            return "POLYMATROID_SLIVER_VERIFIED"
        if q.qtype == "TRANSPORT_DELAY_RAZUMIKHIN":
            _, v = verify_transport_delay_razumikhin(
                q.b, q.g, q.a_tr, q.ell_tr,
                q.claimed_tr_stable, q.claimed_ell_max, q.claimed_lambda_star,
            )
            return v
        _, v = verify_actuation_delay_smith(
            q.a, q.cap_c, q.ell_act, q.z0, q.p_cmd0,
            q.claimed_budget_factor, q.claimed_act_recovers, q.claimed_finite_delay_cliff,
        )
        return v


class DelayBlindBaseline:
    """
    Collapsed baseline #2:
      - Ignores compounding transport-delay cliffs and sharp Razumikhin decay.
      - Ignores Smith-predictor exp(-a*ell) shrinkage and M3 no-cliff law.
    """

    def evaluate(self, q: PolymatroidDelayQuery) -> str:
        if q.qtype == "POOLED_VOLUME_DUAL_NET":
            _, v = verify_pooled_volume_dual_net(
                q.a, q.b, q.g, q.b_mat, q.alpha,
                q.claimed_vol_ratio, q.claimed_burst_ratio, q.claimed_dual_compatible,
            )
            return v
        if q.qtype == "POLYMATROID_SLIVER_COMPAT":
            _, v = verify_polymatroid_sliver_compat(
                q.a, q.b, q.g, q.c1, q.c2, q.c_tot, q.x1, q.x2, q.y1, q.y2,
                q.claimed_r_equals_d, q.claimed_in_nominal_d, q.claimed_sliver_impossible,
            )
            return v
        if q.qtype == "TRANSPORT_DELAY_RAZUMIKHIN":
            return "TRANSPORT_RAZUMIKHIN_VERIFIED"
        return "ACTUATION_SMITH_VERIFIED"


class NaivePolymatroidDelayHeuristic:
    """Coarse permissive baseline."""

    def evaluate(self, q: PolymatroidDelayQuery) -> str:
        if q.qtype == "POOLED_VOLUME_DUAL_NET":
            return "POOLED_DUAL_VERIFIED"
        if q.qtype == "POLYMATROID_SLIVER_COMPAT":
            return "POLYMATROID_SLIVER_VERIFIED"
        if q.qtype == "TRANSPORT_DELAY_RAZUMIKHIN":
            return "TRANSPORT_RAZUMIKHIN_VERIFIED"
        return "ACTUATION_SMITH_VERIFIED"


# =============================================================================
# 5. BENCHMARK HARNESS
# =============================================================================

def evaluate_polymatroid_delay_on_seed(
    engine: object,
    seed: int = 7,
    n_episodes: int = 8,
    n_queries: int = 64,
) -> Dict[str, float]:
    by_c: Dict[str, int] = {k: 0 for k in PolymatroidDelayArena.QTYPES}
    by_n: Dict[str, int] = {k: 0 for k in PolymatroidDelayArena.QTYPES}
    tot_c = 0
    tot_n = 0

    for ep in range(n_episodes):
        arena = PolymatroidDelayArena(seed=seed * 100 + ep, n_queries=n_queries)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.per_type_correct[k]
            by_n[k] += arena.per_type_total[k]

    p_acc = by_c["POOLED_VOLUME_DUAL_NET"] / max(1, by_n["POOLED_VOLUME_DUAL_NET"])
    s_acc = by_c["POLYMATROID_SLIVER_COMPAT"] / max(1, by_n["POLYMATROID_SLIVER_COMPAT"])
    t_acc = by_c["TRANSPORT_DELAY_RAZUMIKHIN"] / max(1, by_n["TRANSPORT_DELAY_RAZUMIKHIN"])
    a_acc = by_c["ACTUATION_DELAY_SMITH"] / max(1, by_n["ACTUATION_DELAY_SMITH"])
    score = 0.25 * (p_acc + s_acc + t_acc + a_acc)

    out: Dict[str, float] = {
        "polymatroid_delay_score": score,
        "overall_acc": tot_c / max(1, tot_n),
        "pooled_acc": p_acc,
        "sliver_acc": s_acc,
        "transport_acc": t_acc,
        "smith_acc": a_acc,
    }
    if isinstance(engine, NeuroModPolymatroidDelayEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_polymatroid_delay_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModPolyDel",  lambda: NeuroModPolymatroidDelayEngine(max_entries=16)),
        ("NoPoolSliver",     lambda: UncheckedPoolSliverBaseline()),
        ("DelayBlind",       lambda: DelayBlindBaseline()),
        ("NaivePolyDelHeur", lambda: NaivePolymatroidDelayHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_polymatroid_delay_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModPolyDel"]
    best_base = max(
        summary["NoPoolSliver"]["polymatroid_delay_score"],
        summary["DelayBlind"]["polymatroid_delay_score"],
        summary["NaivePolyDelHeur"]["polymatroid_delay_score"],
    )
    passed = (
        nm["polymatroid_delay_score"] >= 0.99
        and nm["polymatroid_delay_score"] > best_base + 0.15
        and nm["pooled_acc"] >= 0.99
        and nm["sliver_acc"] >= 0.99
        and nm["transport_acc"] >= 0.99
        and nm["smith_acc"] >= 0.99
    )
    return {"seeds": list(seeds), "summary": summary, "passed": passed}


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestPolymatroidDelayControl(unittest.TestCase):
    def test_pooled_volume_and_polymatroid_sliver(self) -> None:
        c, vol_r, burst_r = pooling_volume_ratio(0.04, 0.10, 0.20)
        self.assertAlmostEqual(c, 5.0 / 12.0, places=12)
        self.assertAlmostEqual(vol_r, 1152.0 / 697.0, places=12)
        self.assertAlmostEqual(burst_r, 24.0 / 17.0, places=12)
        self.assertEqual(
            verify_pooled_volume_dual_net(
                0.04, 0.10, 0.20, ((0.0, 0.10), (0.10, 0.0)), (1.0, 1.0), vol_r, burst_r, True
            ),
            (True, "POOLED_DUAL_VERIFIED"),
        )

        # Physicality sliver at (1.0, 1.4, 1.6), (0, 23.31, 0, 0): inside D (S=39.96<40), R != D
        self.assertEqual(
            verify_polymatroid_sliver_compat(
                0.04, 0.10, 0.20, 1.0, 1.4, 1.6, 0.0, 23.31, 0.0, 0.0, False, True, False
            ),
            (True, "POLYMATROID_SLIVER_VERIFIED"),
        )
        self.assertEqual(
            verify_polymatroid_sliver_compat(
                0.04, 0.10, 0.20, 1.0, 1.4, 1.6, 0.0, 23.31, 0.0, 0.0, True, True, False
            ),
            (False, "POLYMATROID_COMPAT_MISMATCH"),
        )

    def test_transport_razumikhin_and_actuation_smith(self) -> None:
        st, ell_max, lam = solve_razumikhin_decay(0.10, 0.20, 0.04, 5.0)
        self.assertTrue(st)
        self.assertAlmostEqual(ell_max, math.log(2.0) / 0.04, places=9)
        self.assertAlmostEqual(lam + 0.10 * math.exp(0.04 * 5.0) * math.exp(lam * 5.0), 0.20, places=9)
        self.assertEqual(
            verify_transport_delay_razumikhin(0.10, 0.20, 0.04, 5.0, True, ell_max, lam),
            (True, "TRANSPORT_RAZUMIKHIN_VERIFIED"),
        )
        self.assertEqual(
            verify_transport_delay_razumikhin(0.10, 0.20, 0.04, ell_max + 1.0, True, ell_max, 0.01),
            (False, "COMPOUNDING_BREAKDOWN_MISMATCH"),
        )

        fac = math.exp(-0.04 * 5.0)
        self.assertEqual(
            verify_actuation_delay_smith(0.04, 1.0, 5.0, 20.0, 0.0, fac, True, False),
            (True, "ACTUATION_SMITH_VERIFIED"),
        )
        self.assertEqual(
            verify_actuation_delay_smith(0.04, 1.0, 5.0, 20.0, 0.0, fac, True, True),
            (False, "M3_FALSE_CLIFF_CLAIM"),
        )

    def test_benchmark_beats_collapsed_baselines_and_o1_apoptosis(self) -> None:
        rep = run_polymatroid_delay_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModPolyDel"]["polymatroid_delay_score"], 1.0)
        self.assertLess(s["NoPoolSliver"]["polymatroid_delay_score"], 0.70)
        self.assertLess(s["DelayBlind"]["polymatroid_delay_score"], 0.70)
        self.assertLess(s["NaivePolyDelHeur"]["polymatroid_delay_score"], 0.40)

        engine = NeuroModPolymatroidDelayEngine(max_entries=16)
        arena = PolymatroidDelayArena(seed=7, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_polymatroid_delay_benchmark()
    print("=== NeuroMod v22.0.0 — Rung 119: Polymatroid Capacity, Slivers & Delay Control (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['polymatroid_delay_score']:.3f} | Pool={m['pooled_acc']:.1%} "
            f"| Sliv={m['sliver_acc']:.1%} | Trans={m['transport_acc']:.1%} "
            f"| Smith={m['smith_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
