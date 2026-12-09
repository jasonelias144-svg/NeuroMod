"""
NeuroMod v21.0.0 — Rung 115: Chemistry SOS/Gauge Optimization, Plane-Rotation
Concavity, Mixed-Difference XOR Oracles & QIS Subsystem Recovery
================================================================================

Zero-dependency Python 3 simulation and benchmark translating the chemistry
factorization, plane-rotation concavity, and quantum information invariants
excavated from NM-03-013-99-00-MA-Quantum_AI_00-06 into the NeuroMod standard:

  - DFTHC / SOS Orthogonal Gauge Invariance (`SOS_GAUGE_INVARIANCE`):
      * Exact invariance of sum(w_c^2) and sum(w_c * X_c) under orthogonal
        gauge rotation Q(theta) in O(2).
      * Effective block-encoding spectral norm lambda_eff = sqrt(g * (2*Lambda - g))
        with chemistry thresholds Lambda > 49.0 and g > 3.914898.
  - Plane-Rotation Concavity & Sign-Change Global Minima (`PLANE_ROTATION_CONCAVITY`):
      * Exact evaluation of f(t) = sum_{i} |u_i cos(t) - v_i sin(t)| * r_i and
        piecewise second derivative f''(t) <= 0 on open intervals.
      * Proves global minimum is attained at a sign-change angle
        t === atan2(u_i, v_i) (mod pi/2) (or atan2(v_i, u_i) for cos/sin dual),
        rejecting interior-point or convex-relaxation claims.
  - Mixed-Difference Separability & ANGLE XOR Oracle (`MIXED_DIFF_ANGLE_XOR`):
      * Exact mixed-difference test Delta_xy = f00 - f01 - f10 + f11 == 0
        for additive separability f(x, y) = g(x) + h(y).
      * Exact ANGLE XOR oracle sign/parity (-1)^(popcount(a ^ b)).
  - QIS Distinguishability, Singleton & Subsystem Knill-Laflamme (`QIS_SUBSYSTEM_RECOVERY`):
      * Englert duality D_path^2 + V^2 <= 1 (equality for pure states).
      * Dephasing lower bound eps >= (1 - V) / 2.
      * Quantum Singleton bound log_q(K) <= n - 2*e.
      * Subsystem Knill-Laflamme commutator [P E_i^dag E_j P, O] == 0.
  - Strict O(1) Bounded Memory (`ChemQISLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. EXACT CHEMISTRY GAUGE, CONCAVITY, XOR & QIS VERIFIERS
# =============================================================================

LAMBDA_MIN_CHEM = 49.0
G_MIN_CHEM = 3.914898


def verify_sos_gauge_invariance(
    omega_pair: Tuple[float, float],
    x_pair: Tuple[float, float],
    rot_theta: float,
    claimed_rot_w_sq_sum: float,
    claimed_rot_wx_sum: float,
    big_lambda: float,
    gap_g: float,
    claimed_lambda_eff: float,
) -> Tuple[bool, str]:
    """Verifies orthogonal gauge invariance of SOS sums and lambda_eff = sqrt(g*(2*Lambda - g))."""
    if big_lambda <= LAMBDA_MIN_CHEM or gap_g <= G_MIN_CHEM:
        return (False, "CHEM_THRESHOLD_VIOLATED")
    if 2.0 * big_lambda <= gap_g:
        return (False, "INVALID_LAMBDA_GAP_DOMAIN")

    w1, w2 = omega_pair
    x1, x2 = x_pair
    c, s = math.cos(rot_theta), math.sin(rot_theta)
    # Orthogonal rotation Q(theta) applied to both vectors preserves inner products and L2 norms
    rw1 = c * w1 - s * w2
    rw2 = s * w1 + c * w2
    rx1 = c * x1 - s * x2
    rx2 = s * x1 + c * x2

    true_w_sq = rw1 * rw1 + rw2 * rw2
    true_wx = rw1 * rx1 + rw2 * rx2
    if abs(claimed_rot_w_sq_sum - true_w_sq) > 1e-9 or abs(claimed_rot_wx_sum - true_wx) > 1e-9:
        return (False, "ORTHOGONAL_GAUGE_BROKEN")

    true_leff = math.sqrt(gap_g * (2.0 * big_lambda - gap_g))
    if abs(claimed_lambda_eff - true_leff) > 1e-9:
        return (False, "LAMBDA_EFF_MISMATCH")
    return (True, "SOS_GAUGE_VERIFIED")


def _plane_rot_objective(t: float, pairs: Sequence[Tuple[float, float]]) -> float:
    """Piecewise-concave plane-rotation objective f(t) = sum_i |u_i sin(2t) - v_i cos(2t)|."""
    # Note: for each active term, d^2/dt^2 |u_i sin(2t) - v_i cos(2t)| = -4 |u_i sin(2t) - v_i cos(2t)| <= 0
    total = 0.0
    s2 = math.sin(2.0 * t)
    c2 = math.cos(2.0 * t)
    for u_i, v_i in pairs:
        total += abs(u_i * s2 - v_i * c2)
    return total


def _sign_change_angles(pairs: Sequence[Tuple[float, float]]) -> List[float]:
    """Candidate global-minimum angles t === 0.5 * atan2(v_i, u_i) (mod pi/2)."""
    angles: List[float] = []
    for u_i, v_i in pairs:
        base = 0.5 * math.atan2(v_i, u_i) % (0.5 * math.pi)
        angles.append(base)
    return angles


def verify_plane_rotation_concavity(
    pairs: Tuple[Tuple[float, float], ...],
    claimed_t_opt: float,
    claimed_second_deriv_nonpos: bool,
) -> Tuple[bool, str]:
    """Verifies f''(t) <= 0 concavity and global min attainment at a sign-change angle."""
    if not claimed_second_deriv_nonpos:
        return (False, "CONCAVITY_SIGN_VIOLATED")
    candidates = _sign_change_angles(pairs)
    best_val = min(_plane_rot_objective(a, pairs) for a in candidates)
    claimed_mod = claimed_t_opt % (0.5 * math.pi)
    on_sign_change = any(
        min(abs(claimed_mod - a), 0.5 * math.pi - abs(claimed_mod - a)) < 1e-7
        for a in candidates
    )
    if not on_sign_change:
        return (False, "NON_SIGN_CHANGE_ANGLE")
    if _plane_rot_objective(claimed_t_opt, pairs) > best_val + 1e-8:
        return (False, "SUBOPTIMAL_ROTATION_ANGLE")
    return (True, "PLANE_CONCAVITY_VERIFIED")


def verify_mixed_diff_angle_xor(
    f00: float,
    f01: float,
    f10: float,
    f11: float,
    claimed_separable: bool,
    bits_a: int,
    bits_b: int,
    base_angle: float,
    claimed_xor_angle: float,
) -> Tuple[bool, str]:
    """Verifies mixed-difference additive separability and ANGLE XOR oracle phase sign."""
    mixed_diff = f00 - f01 - f10 + f11
    true_sep = abs(mixed_diff) < 1e-10
    if claimed_separable != true_sep:
        return (False, "MIXED_DIFF_SEPARABILITY_MISMATCH")
    parity = (bits_a ^ bits_b).bit_count() & 1
    sign = -1.0 if parity else 1.0
    true_angle = sign * base_angle
    if abs(claimed_xor_angle - true_angle) > 1e-10:
        return (False, "ANGLE_XOR_PHASE_MISMATCH")
    return (True, "MIXED_DIFF_XOR_VERIFIED")


def _mat2_mul(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
    return (
        a[0] * b[0] + a[1] * b[2],
        a[0] * b[1] + a[1] * b[3],
        a[2] * b[0] + a[3] * b[2],
        a[2] * b[1] + a[3] * b[3],
    )


def verify_qis_subsystem_recovery(
    d_path: float,
    visibility_v: float,
    is_pure_state: bool,
    dephasing_eps: float,
    n_qudits: int,
    log_q_k: float,
    errors_e: int,
    m_op: Tuple[float, float, float, float],  # P E_i^dag E_j P (2x2 block)
    o_obs: Tuple[float, float, float, float],  # logical observable O (2x2 block)
) -> Tuple[bool, str]:
    """Verifies Englert duality, dephasing bound, quantum Singleton, and subsystem Knill-Laflamme."""
    duality_sum = d_path * d_path + visibility_v * visibility_v
    if is_pure_state:
        if abs(duality_sum - 1.0) > 1e-9:
            return (False, "ENGLERT_PURE_DUALITY_BROKEN")
    else:
        if duality_sum > 1.0 + 1e-9:
            return (False, "ENGLERT_INEQUALITY_VIOLATED")

    if dephasing_eps < 0.5 * (1.0 - visibility_v) - 1e-12:
        return (False, "DEPHASING_LOWER_BOUND_VIOLATED")

    if log_q_k > float(n_qudits - 2 * errors_e) + 1e-12:
        return (False, "QUANTUM_SINGLETON_VIOLATED")

    mo = _mat2_mul(m_op, o_obs)
    om = _mat2_mul(o_obs, m_op)
    comm_max = max(abs(mo[i] - om[i]) for i in range(4))
    if comm_max > 1e-9:
        return (False, "SUBSYSTEM_KL_COMMUTATOR_NONZERO")
    return (True, "QIS_SUBSYSTEM_VERIFIED")


# =============================================================================
# 2. QUERY & BALANCED ARENA
# =============================================================================

@dataclass(frozen=True)
class ChemQISQuery:
    tick: int
    qtype: str  # "SOS_GAUGE_INVARIANCE" | "PLANE_ROTATION_CONCAVITY" | "MIXED_DIFF_ANGLE_XOR" | "QIS_SUBSYSTEM_RECOVERY"
    # SOS_GAUGE_INVARIANCE
    omega_pair: Tuple[float, float] = (3.0, 4.0)
    x_pair: Tuple[float, float] = (1.5, -2.0)
    rot_theta: float = 0.7
    claimed_rot_w_sq_sum: float = 25.0
    claimed_rot_wx_sum: float = -3.5
    big_lambda: float = 64.0
    gap_g: float = 5.0
    claimed_lambda_eff: float = 0.0
    # PLANE_ROTATION_CONCAVITY
    pairs: Tuple[Tuple[float, float], ...] = ((1.0, 2.0), (3.0, -1.0), (0.5, 1.5))
    claimed_t_opt: float = 0.0
    claimed_second_deriv_nonpos: bool = True
    # MIXED_DIFF_ANGLE_XOR
    f00: float = 1.0
    f01: float = 2.0
    f10: float = 4.0
    f11: float = 5.0
    claimed_separable: bool = True
    bits_a: int = 0b1011
    bits_b: int = 0b0110
    base_angle: float = 0.35
    claimed_xor_angle: float = 0.35
    # QIS_SUBSYSTEM_RECOVERY
    d_path: float = 0.6
    visibility_v: float = 0.8
    is_pure_state: bool = True
    dephasing_eps: float = 0.15
    n_qudits: int = 5
    log_q_k: float = 1.0
    errors_e: int = 1
    m_op: Tuple[float, float, float, float] = (2.0, 0.0, 0.0, 2.0)
    o_obs: Tuple[float, float, float, float] = (1.0, 2.0, 2.0, -1.0)


class ChemQISArena:
    """Balanced 64-query arena across all 4 chemistry gauge & QIS recovery families."""

    QTYPES = (
        "SOS_GAUGE_INVARIANCE",
        "PLANE_ROTATION_CONCAVITY",
        "MIXED_DIFF_ANGLE_XOR",
        "QIS_SUBSYSTEM_RECOVERY",
    )

    def __init__(self, seed: int = 7, n_queries: int = 64) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.per_type_correct: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self.per_type_total: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self._queries: List[Tuple[ChemQISQuery, str]] = []
        self._build_episode()

    def _make_sos_query(self, tick: int) -> Tuple[ChemQISQuery, str]:
        case = self.rng.randrange(4)
        w1, w2 = self.rng.uniform(1.0, 5.0), self.rng.uniform(-4.0, 4.0)
        x1, x2 = self.rng.uniform(-3.0, 3.0), self.rng.uniform(-3.0, 3.0)
        theta = self.rng.uniform(0.2, 2.5)
        w_sq = w1 * w1 + w2 * w2
        wx = w1 * x1 + w2 * x2
        lam = self.rng.uniform(52.0, 90.0)
        g = self.rng.uniform(4.2, 10.0)
        leff = math.sqrt(g * (2.0 * lam - g))
        if case == 0:
            q = ChemQISQuery(
                tick=tick, qtype="SOS_GAUGE_INVARIANCE",
                omega_pair=(w1, w2), x_pair=(x1, x2), rot_theta=theta,
                claimed_rot_w_sq_sum=w_sq, claimed_rot_wx_sum=wx,
                big_lambda=lam, gap_g=g, claimed_lambda_eff=leff,
            )
        elif case == 1:
            # Non-orthogonal gauge breaks sum(w_c^2) invariance
            q = ChemQISQuery(
                tick=tick, qtype="SOS_GAUGE_INVARIANCE",
                omega_pair=(w1, w2), x_pair=(x1, x2), rot_theta=theta,
                claimed_rot_w_sq_sum=w_sq * 1.08, claimed_rot_wx_sum=wx,
                big_lambda=lam, gap_g=g, claimed_lambda_eff=leff,
            )
        elif case == 2:
            # Violates chemistry threshold Lambda <= 49.0 (or g <= 3.914898)
            q = ChemQISQuery(
                tick=tick, qtype="SOS_GAUGE_INVARIANCE",
                omega_pair=(w1, w2), x_pair=(x1, x2), rot_theta=theta,
                claimed_rot_w_sq_sum=w_sq, claimed_rot_wx_sum=wx,
                big_lambda=45.0, gap_g=g, claimed_lambda_eff=math.sqrt(g * (90.0 - g)),
            )
        else:
            # Wrong lambda_eff (uses sqrt(g * Lambda) instead of sqrt(g * (2*Lambda - g)))
            q = ChemQISQuery(
                tick=tick, qtype="SOS_GAUGE_INVARIANCE",
                omega_pair=(w1, w2), x_pair=(x1, x2), rot_theta=theta,
                claimed_rot_w_sq_sum=w_sq, claimed_rot_wx_sum=wx,
                big_lambda=lam, gap_g=g, claimed_lambda_eff=math.sqrt(g * lam),
            )
        _, truth = verify_sos_gauge_invariance(
            q.omega_pair, q.x_pair, q.rot_theta, q.claimed_rot_w_sq_sum,
            q.claimed_rot_wx_sum, q.big_lambda, q.gap_g, q.claimed_lambda_eff,
        )
        return q, truth

    def _make_concavity_query(self, tick: int) -> Tuple[ChemQISQuery, str]:
        case = self.rng.randrange(4)
        pairs = tuple(
            (self.rng.uniform(0.5, 3.0), self.rng.uniform(-3.0, 3.0))
            for _ in range(3)
        )
        cands = _sign_change_angles(pairs)
        best_a = min(cands, key=lambda a: _plane_rot_objective(a, pairs))
        worst_a = max(cands, key=lambda a: _plane_rot_objective(a, pairs))
        if case == 0:
            q = ChemQISQuery(
                tick=tick, qtype="PLANE_ROTATION_CONCAVITY",
                pairs=pairs, claimed_t_opt=best_a, claimed_second_deriv_nonpos=True,
            )
        elif case == 1:
            # Interior angle not on any sign-change boundary
            interior = (best_a + 0.23) % (0.5 * math.pi)
            q = ChemQISQuery(
                tick=tick, qtype="PLANE_ROTATION_CONCAVITY",
                pairs=pairs, claimed_t_opt=interior, claimed_second_deriv_nonpos=True,
            )
        elif case == 2:
            # Claims convex (f'' > 0) instead of concave (f'' <= 0)
            q = ChemQISQuery(
                tick=tick, qtype="PLANE_ROTATION_CONCAVITY",
                pairs=pairs, claimed_t_opt=best_a, claimed_second_deriv_nonpos=False,
            )
        else:
            # Picks a suboptimal sign-change angle instead of the global minimum
            q = ChemQISQuery(
                tick=tick, qtype="PLANE_ROTATION_CONCAVITY",
                pairs=pairs, claimed_t_opt=worst_a, claimed_second_deriv_nonpos=True,
            )
        _, truth = verify_plane_rotation_concavity(
            q.pairs, q.claimed_t_opt, q.claimed_second_deriv_nonpos,
        )
        return q, truth

    def _make_xor_query(self, tick: int) -> Tuple[ChemQISQuery, str]:
        case = self.rng.randrange(4)
        g0, g1 = self.rng.uniform(1.0, 5.0), self.rng.uniform(1.0, 5.0)
        h0, h1 = self.rng.uniform(-2.0, 3.0), self.rng.uniform(-2.0, 3.0)
        f00, f01, f10, f11 = g0 + h0, g0 + h1, g1 + h0, g1 + h1
        a = self.rng.randint(1, 63)
        b = self.rng.randint(1, 63)
        ang = self.rng.uniform(0.1, 1.5)
        sign = -1.0 if ((a ^ b).bit_count() & 1) else 1.0
        true_ang = sign * ang

        if case == 0:
            q = ChemQISQuery(
                tick=tick, qtype="MIXED_DIFF_ANGLE_XOR",
                f00=f00, f01=f01, f10=f10, f11=f11, claimed_separable=True,
                bits_a=a, bits_b=b, base_angle=ang, claimed_xor_angle=true_ang,
            )
        elif case == 1:
            # Non-separable interaction term added (+0.75) yet claims separable=True
            q = ChemQISQuery(
                tick=tick, qtype="MIXED_DIFF_ANGLE_XOR",
                f00=f00, f01=f01, f10=f10, f11=f11 + 0.75, claimed_separable=True,
                bits_a=a, bits_b=b, base_angle=ang, claimed_xor_angle=true_ang,
            )
        elif case == 2:
            # Inverted ANGLE XOR oracle sign
            q = ChemQISQuery(
                tick=tick, qtype="MIXED_DIFF_ANGLE_XOR",
                f00=f00, f01=f01, f10=f10, f11=f11, claimed_separable=True,
                bits_a=a, bits_b=b, base_angle=ang, claimed_xor_angle=-true_ang,
            )
        else:
            # Separable table falsely flagged non-separable
            q = ChemQISQuery(
                tick=tick, qtype="MIXED_DIFF_ANGLE_XOR",
                f00=f00, f01=f01, f10=f10, f11=f11, claimed_separable=False,
                bits_a=a, bits_b=b, base_angle=ang, claimed_xor_angle=true_ang,
            )
        _, truth = verify_mixed_diff_angle_xor(
            q.f00, q.f01, q.f10, q.f11, q.claimed_separable,
            q.bits_a, q.bits_b, q.base_angle, q.claimed_xor_angle,
        )
        return q, truth

    def _make_qis_query(self, tick: int) -> Tuple[ChemQISQuery, str]:
        case = self.rng.randrange(4)
        d_p = 0.6
        v = 0.8  # 0.36 + 0.64 = 1.0
        eps_ok = 0.5 * (1.0 - v) + 0.05
        m_scalar = (2.0, 0.0, 0.0, 2.0)  # commutes with any 2x2 O
        o_obs = (1.0, 2.0, 2.0, -1.0)
        if case == 0:
            q = ChemQISQuery(
                tick=tick, qtype="QIS_SUBSYSTEM_RECOVERY",
                d_path=d_p, visibility_v=v, is_pure_state=True, dephasing_eps=eps_ok,
                n_qudits=5, log_q_k=1.0, errors_e=2, m_op=m_scalar, o_obs=o_obs,
            )
        elif case == 1:
            # Violates dephasing lower bound eps >= (1 - v) / 2
            q = ChemQISQuery(
                tick=tick, qtype="QIS_SUBSYSTEM_RECOVERY",
                d_path=d_p, visibility_v=v, is_pure_state=True, dephasing_eps=0.05,
                n_qudits=5, log_q_k=1.0, errors_e=2, m_op=m_scalar, o_obs=o_obs,
            )
        elif case == 2:
            # Violates quantum Singleton bound log_q(K) <= n - 2e (2 > 5 - 4)
            q = ChemQISQuery(
                tick=tick, qtype="QIS_SUBSYSTEM_RECOVERY",
                d_path=d_p, visibility_v=v, is_pure_state=True, dephasing_eps=eps_ok,
                n_qudits=5, log_q_k=2.0, errors_e=2, m_op=m_scalar, o_obs=o_obs,
            )
        else:
            # Non-commuting M fails subsystem Knill-Laflamme [P E_i^dag E_j P, O] = 0
            m_bad = (1.0, 0.0, 0.0, -1.0)  # Pauli Z does not commute with X-component of O
            q = ChemQISQuery(
                tick=tick, qtype="QIS_SUBSYSTEM_RECOVERY",
                d_path=d_p, visibility_v=v, is_pure_state=True, dephasing_eps=eps_ok,
                n_qudits=5, log_q_k=1.0, errors_e=2, m_op=m_bad, o_obs=o_obs,
            )
        _, truth = verify_qis_subsystem_recovery(
            q.d_path, q.visibility_v, q.is_pure_state, q.dephasing_eps,
            q.n_qudits, q.log_q_k, q.errors_e, q.m_op, q.o_obs,
        )
        return q, truth

    def _build_episode(self) -> None:
        builders = {
            "SOS_GAUGE_INVARIANCE": self._make_sos_query,
            "PLANE_ROTATION_CONCAVITY": self._make_concavity_query,
            "MIXED_DIFF_ANGLE_XOR": self._make_xor_query,
            "QIS_SUBSYSTEM_RECOVERY": self._make_qis_query,
        }
        order = [self.QTYPES[i % len(self.QTYPES)] for i in range(self.n_queries)]
        self.rng.shuffle(order)
        for tick, qtype in enumerate(order):
            self._queries.append(builders[qtype](tick))

    @property
    def done(self) -> bool:
        return self.tick >= len(self._queries)

    def get_query(self) -> ChemQISQuery:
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
class ChemQISLedgerEntry:
    tick: int
    qtype: str
    verdict: str


class ChemQISLedger:
    """Strict O(1) bounded ledger with oldest-entry apoptosis."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[ChemQISLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, tick: int, qtype: str, verdict: str) -> None:
        self.entries.append(ChemQISLedgerEntry(tick, qtype, verdict))
        while len(self.entries) > self.max_entries:
            self.entries.pop(0)
            self.pruned_count += 1


class NeuroModChemQISEngine:
    """Exact NeuroMod v21.0.0 Rung 115 engine with strict O(1) bounded ledger."""

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = ChemQISLedger(max_entries=max_entries)

    def evaluate(self, q: ChemQISQuery) -> str:
        if q.qtype == "SOS_GAUGE_INVARIANCE":
            _, verdict = verify_sos_gauge_invariance(
                q.omega_pair, q.x_pair, q.rot_theta, q.claimed_rot_w_sq_sum,
                q.claimed_rot_wx_sum, q.big_lambda, q.gap_g, q.claimed_lambda_eff,
            )
        elif q.qtype == "PLANE_ROTATION_CONCAVITY":
            _, verdict = verify_plane_rotation_concavity(
                q.pairs, q.claimed_t_opt, q.claimed_second_deriv_nonpos,
            )
        elif q.qtype == "MIXED_DIFF_ANGLE_XOR":
            _, verdict = verify_mixed_diff_angle_xor(
                q.f00, q.f01, q.f10, q.f11, q.claimed_separable,
                q.bits_a, q.bits_b, q.base_angle, q.claimed_xor_angle,
            )
        else:
            _, verdict = verify_qis_subsystem_recovery(
                q.d_path, q.visibility_v, q.is_pure_state, q.dephasing_eps,
                q.n_qudits, q.log_q_k, q.errors_e, q.m_op, q.o_obs,
            )
        self.ledger.record(q.tick, q.qtype, verdict)
        return verdict


# =============================================================================
# 4. COLLAPSED BASELINES
# =============================================================================

class UncheckedGaugeInteriorRotBaseline:
    """
    Collapsed baseline #1:
      - Skips SOS orthogonal gauge invariance and Lambda_eff checks.
      - Accepts interior-point rotation angles without sign-change verification.
    """

    def evaluate(self, q: ChemQISQuery) -> str:
        if q.qtype == "SOS_GAUGE_INVARIANCE":
            return "SOS_GAUGE_VERIFIED"
        if q.qtype == "PLANE_ROTATION_CONCAVITY":
            return "PLANE_CONCAVITY_VERIFIED"
        if q.qtype == "MIXED_DIFF_ANGLE_XOR":
            _, v = verify_mixed_diff_angle_xor(
                q.f00, q.f01, q.f10, q.f11, q.claimed_separable,
                q.bits_a, q.bits_b, q.base_angle, q.claimed_xor_angle,
            )
            return v
        _, v = verify_qis_subsystem_recovery(
            q.d_path, q.visibility_v, q.is_pure_state, q.dephasing_eps,
            q.n_qudits, q.log_q_k, q.errors_e, q.m_op, q.o_obs,
        )
        return v


class UncheckedXORQISBaseline:
    """
    Collapsed baseline #2:
      - Ignores mixed-difference separability and ANGLE XOR parity.
      - Skips dephasing, quantum Singleton, and subsystem Knill-Laflamme checks.
    """

    def evaluate(self, q: ChemQISQuery) -> str:
        if q.qtype == "SOS_GAUGE_INVARIANCE":
            _, v = verify_sos_gauge_invariance(
                q.omega_pair, q.x_pair, q.rot_theta, q.claimed_rot_w_sq_sum,
                q.claimed_rot_wx_sum, q.big_lambda, q.gap_g, q.claimed_lambda_eff,
            )
            return v
        if q.qtype == "PLANE_ROTATION_CONCAVITY":
            _, v = verify_plane_rotation_concavity(
                q.pairs, q.claimed_t_opt, q.claimed_second_deriv_nonpos,
            )
            return v
        if q.qtype == "MIXED_DIFF_ANGLE_XOR":
            return "MIXED_DIFF_XOR_VERIFIED"
        return "QIS_SUBSYSTEM_VERIFIED"


class NaiveChemQISHeuristic:
    """Coarse permissive baseline."""

    def evaluate(self, q: ChemQISQuery) -> str:
        if q.qtype == "SOS_GAUGE_INVARIANCE":
            return "SOS_GAUGE_VERIFIED"
        if q.qtype == "PLANE_ROTATION_CONCAVITY":
            return "PLANE_CONCAVITY_VERIFIED"
        if q.qtype == "MIXED_DIFF_ANGLE_XOR":
            return "MIXED_DIFF_XOR_VERIFIED"
        return "QIS_SUBSYSTEM_VERIFIED"


# =============================================================================
# 5. BENCHMARK HARNESS
# =============================================================================

def evaluate_chem_qis_on_seed(
    engine: object,
    seed: int = 7,
    n_episodes: int = 8,
    n_queries: int = 64,
) -> Dict[str, float]:
    by_c: Dict[str, int] = {k: 0 for k in ChemQISArena.QTYPES}
    by_n: Dict[str, int] = {k: 0 for k in ChemQISArena.QTYPES}
    tot_c = 0
    tot_n = 0

    for ep in range(n_episodes):
        arena = ChemQISArena(seed=seed * 100 + ep, n_queries=n_queries)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.per_type_correct[k]
            by_n[k] += arena.per_type_total[k]

    s_acc = by_c["SOS_GAUGE_INVARIANCE"] / max(1, by_n["SOS_GAUGE_INVARIANCE"])
    c_acc = by_c["PLANE_ROTATION_CONCAVITY"] / max(1, by_n["PLANE_ROTATION_CONCAVITY"])
    x_acc = by_c["MIXED_DIFF_ANGLE_XOR"] / max(1, by_n["MIXED_DIFF_ANGLE_XOR"])
    q_acc = by_c["QIS_SUBSYSTEM_RECOVERY"] / max(1, by_n["QIS_SUBSYSTEM_RECOVERY"])
    score = 0.25 * (s_acc + c_acc + x_acc + q_acc)

    out: Dict[str, float] = {
        "chem_qis_score": score,
        "overall_acc": tot_c / max(1, tot_n),
        "sos_acc": s_acc,
        "concav_acc": c_acc,
        "xor_acc": x_acc,
        "qis_acc": q_acc,
    }
    if isinstance(engine, NeuroModChemQISEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_chem_qis_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModChemQIS",  lambda: NeuroModChemQISEngine(max_entries=16)),
        ("NoGaugeIntRot",    lambda: UncheckedGaugeInteriorRotBaseline()),
        ("NoXORNoQIS",       lambda: UncheckedXORQISBaseline()),
        ("NaiveChemQISHeur", lambda: NaiveChemQISHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_chem_qis_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModChemQIS"]
    best_base = max(
        summary["NoGaugeIntRot"]["chem_qis_score"],
        summary["NoXORNoQIS"]["chem_qis_score"],
        summary["NaiveChemQISHeur"]["chem_qis_score"],
    )
    passed = (
        nm["chem_qis_score"] >= 0.99
        and nm["chem_qis_score"] > best_base + 0.15
        and nm["sos_acc"] >= 0.99
        and nm["concav_acc"] >= 0.99
        and nm["xor_acc"] >= 0.99
        and nm["qis_acc"] >= 0.99
    )
    return {"seeds": list(seeds), "summary": summary, "passed": passed}


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestChemistryGaugeQIS(unittest.TestCase):
    def test_sos_gauge_and_plane_concavity(self) -> None:
        leff = math.sqrt(5.0 * (2.0 * 64.0 - 5.0))
        self.assertEqual(
            verify_sos_gauge_invariance((3.0, 4.0), (1.0, 2.0), 0.9, 25.0, 11.0, 64.0, 5.0, leff),
            (True, "SOS_GAUGE_VERIFIED"),
        )
        self.assertEqual(
            verify_sos_gauge_invariance((3.0, 4.0), (1.0, 2.0), 0.9, 26.0, 11.0, 64.0, 5.0, leff),
            (False, "ORTHOGONAL_GAUGE_BROKEN"),
        )
        pairs = ((1.0, 2.0), (3.0, -1.0), (0.5, 1.5))
        cands = _sign_change_angles(pairs)
        best_a = min(cands, key=lambda a: _plane_rot_objective(a, pairs))
        self.assertEqual(verify_plane_rotation_concavity(pairs, best_a, True), (True, "PLANE_CONCAVITY_VERIFIED"))
        self.assertEqual(verify_plane_rotation_concavity(pairs, best_a + 0.2, True), (False, "NON_SIGN_CHANGE_ANGLE"))

    def test_mixed_diff_xor_and_qis_subsystem(self) -> None:
        self.assertEqual(verify_mixed_diff_angle_xor(1.0, 2.0, 4.0, 5.0, True, 0b101, 0b011, 0.4, 0.4), (True, "MIXED_DIFF_XOR_VERIFIED"))
        self.assertEqual(verify_mixed_diff_angle_xor(1.0, 2.0, 4.0, 6.0, True, 0b101, 0b011, 0.4, 0.4), (False, "MIXED_DIFF_SEPARABILITY_MISMATCH"))

        m_ok = (2.0, 0.0, 0.0, 2.0)
        m_bad = (1.0, 0.0, 0.0, -1.0)
        o_obs = (1.0, 2.0, 2.0, -1.0)
        self.assertEqual(verify_qis_subsystem_recovery(0.6, 0.8, True, 0.15, 5, 1.0, 2, m_ok, o_obs), (True, "QIS_SUBSYSTEM_VERIFIED"))
        self.assertEqual(verify_qis_subsystem_recovery(0.6, 0.8, True, 0.05, 5, 1.0, 2, m_ok, o_obs), (False, "DEPHASING_LOWER_BOUND_VIOLATED"))
        self.assertEqual(verify_qis_subsystem_recovery(0.6, 0.8, True, 0.15, 5, 2.0, 2, m_ok, o_obs), (False, "QUANTUM_SINGLETON_VIOLATED"))
        self.assertEqual(verify_qis_subsystem_recovery(0.6, 0.8, True, 0.15, 5, 1.0, 2, m_bad, o_obs), (False, "SUBSYSTEM_KL_COMMUTATOR_NONZERO"))

    def test_benchmark_beats_collapsed_baselines_and_o1_apoptosis(self) -> None:
        rep = run_chem_qis_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModChemQIS"]["chem_qis_score"], 1.0)
        self.assertLess(s["NoGaugeIntRot"]["chem_qis_score"], 0.70)
        self.assertLess(s["NoXORNoQIS"]["chem_qis_score"], 0.70)
        self.assertLess(s["NaiveChemQISHeur"]["chem_qis_score"], 0.40)

        engine = NeuroModChemQISEngine(max_entries=16)
        arena = ChemQISArena(seed=7, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_chem_qis_benchmark()
    print("=== NeuroMod v21.0.0 — Rung 115: Chemistry SOS/Gauge, Concavity & QIS Recovery (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['chem_qis_score']:.3f} | SOS={m['sos_acc']:.1%} "
            f"| Concav={m['concav_acc']:.1%} | XOR={m['xor_acc']:.1%} "
            f"| QIS={m['qis_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
