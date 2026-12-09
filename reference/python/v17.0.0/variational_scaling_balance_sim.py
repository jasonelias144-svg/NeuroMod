"""
NeuroMod v12.0.0 — Rung 70: Electrostatic Cancellation, Variational Fluid
Dissipation & Critical Scaling Rate-Amplitude Balance (Part VIII, EX13–EX18, G21–G22)
================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
Part VIII & Scaling Results (Chapters 20.7, 30.8, 31.3, 80, 113.3, 118.8, 121.7,
127.5; EX13, EX14, EX18; Results G21–G22, R9) of *A Mathematical Theory of Opposites*
(`A_Mathematical_Theory_of_Opposites_20.md`):

  - EX13 Electrostatic Midpoint Separation (Ch. 31.3 & 121.7):
      * Opposite charges (+q at +a, -q at -a): net charge = 0 and potential V(0) = 0,
        yet electric field ADDS to E_x(0) = -2*k_e*q / a^2 != 0.
      * Like charges (+q at +a, +q at -a): field E_x(0) = 0, yet potential ADDS
        to V(0) = 2*k_e*q / a != 0.
  - EX14 Fixed-Flux Fluid Dissipation Variational Minimum (Ch. 80 & 127.5):
      * Steady no-slip flow on [-h, h] with fixed flux J0 > 0 and viscosity mu > 0:
        D[U] = mu * integral_{-h}^h (U'(y))^2 dy.
      * Exact unique minimizer is parabolic Poiseuille flow U_par(y) = 3*J0*(h^2-y^2)/(4*h^3)
        with D* = 3*mu*J0^2 / (2*h^3), strictly beating triangular (2.0), cosine (~1.522),
        and quartic (~2.143) admissible profiles of identical flux J0.
  - G21 / EX18 Canceling Rates Leaves Amplitudes (Ch. 113.3):
      * For a(t) ~ A*t^alpha and b(t) ~ B*t^(-beta) as t -> 0+:
        a(t)^r * b(t) -> 0 if r*alpha > beta, +inf if r*alpha < beta, and
        A^(beta/alpha) * B (retaining amplitudes A, B!) iff r = beta / alpha.
  - G22 Normalization Retains Residual Parameters (Ch. 118.8):
      * Rescaling EX07 (u = r/sqrt(mu/g), tau = mu*t) yields universal du/dtau = u(1-u^2)
        while RETAINING the dimensionless residual ratio dtheta/dtau = omega / mu.
  - Strict O(1) Bounded Memory (`ScalingVariationalLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. EXACT PART VIII / SCALING PRIMITIVES (EX13, EX14, G21, G22)
# =============================================================================

def midpoint_field_and_potential(q_pos: float, q_neg_side: float, a: float, k_e: float = 1.0) -> Tuple[float, float]:
    """
    EX13: Charge q_pos at +a, charge q_neg_side at -a (a > 0).
    Returns (V(0), E_x(0)):
      V(0)   = k_e * (q_pos + q_neg_side) / a
      E_x(0) = k_e * (q_neg_side - q_pos) / a^2
    """
    v0 = k_e * (q_pos + q_neg_side) / a
    ex0 = k_e * (q_neg_side - q_pos) / (a * a)
    return (v0, ex0)


def dissipation_coefficient(profile: str) -> float:
    """
    EX14: Exact dimensionless coefficient c such that D[U] = c * mu * J0^2 / h^3
    for admissible no-slip profiles on [-h, h] with identical fixed flux J0:
      - PARABOLIC:  3/2 = 1.500000  (unique global Euler-Lagrange minimizer)
      - COSINE:     pi^4 / 64 ~= 1.522017
      - TRIANGULAR: 2.000000
      - QUARTIC:    15/7 ~= 2.142857
    """
    if profile == "PARABOLIC":
        return 1.5
    if profile == "COSINE":
        return (math.pi ** 4) / 64.0
    if profile == "TRIANGULAR":
        return 2.0
    return 15.0 / 7.0


def exact_profile_dissipation(profile: str, mu: float, j0: float, h: float) -> float:
    return dissipation_coefficient(profile) * mu * (j0 * j0) / (h ** 3)


def critical_scaling_limit(
    a_amp: float,
    b_amp: float,
    alpha: float,
    beta: float,
    r_exp: float,
) -> Tuple[str, float]:
    """
    G21 / EX18: Exact limit of a(t)^r * b(t) as t -> 0+ where
    a(t) ~ A * t^alpha and b(t) ~ B * t^(-beta).
    Returns (regime, limit_value).
    """
    net_exp = r_exp * alpha - beta
    if abs(net_exp) <= 1e-9:
        return ("FINITE_POSITIVE", (a_amp ** (beta / alpha)) * b_amp)
    if net_exp > 0.0:
        return ("ZERO", 0.0)
    return ("DIVERGES", float("inf"))


def normalized_dynamics_equivalent(
    mu1: float, g1: float, omega1: float,
    mu2: float, g2: float, omega2: float,
) -> Tuple[bool, float]:
    """
    G22: Rescaling u = r/sqrt(mu/g), tau = mu*t leaves residual parameter omega/mu.
    Returns (full_normalized_equivalent, omega1/mu1).
    """
    res1 = omega1 / mu1
    res2 = omega2 / mu2
    return (abs(res1 - res2) <= 1e-6, res1)


# =============================================================================
# 2. PART VIII VARIATIONAL & SCALING ARENA
# =============================================================================

@dataclass
class PhysicsScalingQuery:
    query_idx: int
    kind: str                       # EX13_MIDPOINT, EX14_VARIATIONAL, G21_SCALING, G22_RESIDUAL
    q_right: float
    q_left: float
    a_dist: float
    mu: float
    j0: float
    h_half: float
    candidates: Tuple[str, ...]
    a_amp: float
    b_amp: float
    alpha: float
    beta: float
    r_exp: float
    p1: Tuple[float, float, float]  # (mu1, g1, omega1)
    p2: Tuple[float, float, float]  # (mu2, g2, omega2)


class VariationalScalingArena:
    """
    48-query benchmark covering all four pillars of Part VIII & Scaling (G21–G22):
      - EX13_MIDPOINT: Separating scalar potential cancellation V(0)=0 from vector
        field cancellation E_x(0)=0 across dipoles and like-charge pairs.
      - EX14_VARIATIONAL: Selecting the minimum-dissipation admissible fixed-flux
        profile and computing its exact dissipation D[U].
      - G21_SCALING: Determining regime (ZERO, FINITE_POSITIVE, DIVERGES) and exact
        amplitude-dependent limit A^(beta/alpha)*B when r = beta/alpha.
      - G22_RESIDUAL: Testing whether two normalized Stuart-Landau systems share
        identical full normalized dynamics (requiring omega1/mu1 == omega2/mu2).
    """

    def __init__(self, seed: int = 7, n_queries: int = 48) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.query_idx: int = 0
        self.done: bool = False

        self.total = 0
        self.correct = 0
        self.ex13_total = 0
        self.ex13_correct = 0
        self.ex14_total = 0
        self.ex14_correct = 0
        self.g21_total = 0
        self.g21_correct = 0
        self.g22_total = 0
        self.g22_correct = 0

        self._current: PhysicsScalingQuery = self._spawn_query()
        self._truth: object = self._compute_truth(self._current)

    @staticmethod
    def _compute_truth(q: PhysicsScalingQuery) -> object:
        if q.kind == "EX13_MIDPOINT":
            v0, ex0 = midpoint_field_and_potential(q.q_right, q.q_left, q.a_dist)
            return (abs(v0) < 1e-9, abs(ex0) < 1e-9, round(ex0, 4))
        if q.kind == "EX14_VARIATIONAL":
            best_p = min(q.candidates, key=dissipation_coefficient)
            return (best_p, exact_profile_dissipation(best_p, q.mu, q.j0, q.h_half))
        if q.kind == "G21_SCALING":
            return critical_scaling_limit(q.a_amp, q.b_amp, q.alpha, q.beta, q.r_exp)
        return normalized_dynamics_equivalent(*q.p1, *q.p2)

    def _spawn_query(self) -> PhysicsScalingQuery:
        r = self.rng.random()

        if r < 0.25:
            kind = "EX13_MIDPOINT"
            q_mag = self.rng.uniform(1.0, 4.0)
            a_dist = self.rng.uniform(0.5, 2.0)
            if self.rng.random() < 0.60:
                # Dipole: (+q, -q) -> V(0)=0, E_x(0) = -2q/a^2 != 0
                q_right, q_left = q_mag, -q_mag
            else:
                # Like charges: (+q, +q) -> V(0) != 0, E_x(0) = 0
                q_right, q_left = q_mag, q_mag
            return PhysicsScalingQuery(
                self.query_idx, kind, q_right, q_left, a_dist, 1.0, 1.0, 1.0, (),
                1.0, 1.0, 1.0, 1.0, 1.0, (1.0, 1.0, 1.0), (1.0, 1.0, 1.0),
            )

        if r < 0.50:
            kind = "EX14_VARIATIONAL"
            mu = self.rng.uniform(0.5, 2.5)
            j0 = self.rng.uniform(1.0, 3.0)
            h_half = self.rng.uniform(0.5, 1.5)
            # Always include PARABOLIC among 3 shuffled admissible candidates
            others = self.rng.sample(("COSINE", "TRIANGULAR", "QUARTIC"), 2)
            cands = ["PARABOLIC", others[0], others[1]]
            self.rng.shuffle(cands)
            return PhysicsScalingQuery(
                self.query_idx, kind, 0.0, 0.0, 1.0, mu, j0, h_half, tuple(cands),
                1.0, 1.0, 1.0, 1.0, 1.0, (1.0, 1.0, 1.0), (1.0, 1.0, 1.0),
            )

        if r < 0.78:
            kind = "G21_SCALING"
            a_amp = self.rng.uniform(1.5, 4.0)
            b_amp = self.rng.uniform(1.5, 4.0)
            alpha = self.rng.choice((0.5, 1.0, 1.5, 2.0))
            beta = self.rng.choice((1.0, 1.5, 2.0, 3.0))
            r_crit = beta / alpha
            # 60% exact critical balance r = beta/alpha (exposing amplitude retention!)
            sub = self.rng.random()
            if sub < 0.60:
                r_exp = r_crit
            elif sub < 0.80:
                r_exp = r_crit + 0.5
            else:
                r_exp = max(0.1, r_crit - 0.5)
            return PhysicsScalingQuery(
                self.query_idx, kind, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, (),
                a_amp, b_amp, alpha, beta, r_exp, (1.0, 1.0, 1.0), (1.0, 1.0, 1.0),
            )

        # G22_RESIDUAL
        kind = "G22_RESIDUAL"
        mu1 = self.rng.uniform(0.5, 2.0)
        g1 = self.rng.uniform(0.5, 3.0)
        w1 = self.rng.uniform(1.0, 4.0)
        mu2 = self.rng.uniform(0.5, 2.0)
        g2 = self.rng.uniform(0.5, 3.0)
        # 40% share exact omega/mu ratio; 60% differ in omega/mu despite same radial ODE!
        if self.rng.random() < 0.40:
            w2 = (w1 / mu1) * mu2
        else:
            w2 = (w1 / mu1) * mu2 * self.rng.choice((0.6, 1.5, 2.0))
        return PhysicsScalingQuery(
            self.query_idx, kind, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, (),
            1.0, 1.0, 1.0, 1.0, 1.0, (mu1, g1, w1), (mu2, g2, w2),
        )

    def get_query(self) -> PhysicsScalingQuery:
        return self._current

    def step(self, prediction: object) -> bool:
        if self.done:
            return False
        if self._current.kind == "EX13_MIDPOINT":
            pv, pe, pval = prediction  # type: ignore[misc]
            tv, te, tval = self._truth  # type: ignore[misc]
            ok = (pv == tv) and (pe == te) and (abs(float(pval) - float(tval)) <= 0.02)
        elif self._current.kind == "EX14_VARIATIONAL":
            pp, pd = prediction  # type: ignore[misc]
            tp, td = self._truth  # type: ignore[misc]
            ok = (pp == tp) and (abs(float(pd) - float(td)) <= 0.02)
        elif self._current.kind == "G21_SCALING":
            pr, pv = prediction  # type: ignore[misc]
            tr, tv = self._truth  # type: ignore[misc]
            if tr == "DIVERGES":
                ok = (pr == tr)
            else:
                ok = (pr == tr) and (abs(float(pv) - float(tv)) <= 0.02)
        else:
            peq, pres = prediction  # type: ignore[misc]
            teq, tres = self._truth  # type: ignore[misc]
            ok = (peq == teq) and (abs(float(pres) - float(tres)) <= 0.02)

        self.total += 1
        if ok:
            self.correct += 1
        if self._current.kind == "EX13_MIDPOINT":
            self.ex13_total += 1
            if ok:
                self.ex13_correct += 1
        elif self._current.kind == "EX14_VARIATIONAL":
            self.ex14_total += 1
            if ok:
                self.ex14_correct += 1
        elif self._current.kind == "G21_SCALING":
            self.g21_total += 1
            if ok:
                self.g21_correct += 1
        else:
            self.g22_total += 1
            if ok:
                self.g22_correct += 1

        self.query_idx += 1
        if self.query_idx >= self.n_queries:
            self.done = True
        else:
            self._current = self._spawn_query()
            self._truth = self._compute_truth(self._current)
        return ok


# =============================================================================
# 3. O(1) BOUNDED SCALING & VARIATIONAL LEDGER (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class ScalingLedgerEntry:
    query_idx: int
    kind: str
    tag: str
    salience: float


class ScalingVariationalLedger:
    """Strict O(1)-bounded ledger of variational minima and scaling invariants."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[ScalingLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, entry: ScalingLedgerEntry) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (e.salience, e.query_idx))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 4. NEUROMOD VARIATIONAL-SCALING ENGINE VS. THREE BASELINES
# =============================================================================

class BaseScalingEngine:
    name: str = "Base"

    def evaluate(self, q: PhysicsScalingQuery) -> object:
        raise NotImplementedError


class NeuroModScalingEngine(BaseScalingEngine):
    """
    Operationalizes Part VIII & Scaling Results (EX13, EX14, G21, G22):
      1. Separates scalar potential cancellation V(0)=0 from vector field E_x(0) (EX13).
      2. Selects the exact parabolic Poiseuille dissipation minimizer D* = 3*mu*J0^2/(2*h^3) (EX14).
      3. Retains amplitudes A^(beta/alpha)*B when rates cancel at r = beta/alpha (G21).
      4. Retains residual dimensionless ratio omega/mu after normalization (G22).
      5. Maintains strict O(1) `ScalingVariationalLedger` (`max_entries=16`).
    """

    name = "NeuroModScaling"

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = ScalingVariationalLedger(max_entries=max_entries)

    def evaluate(self, q: PhysicsScalingQuery) -> object:
        if q.kind == "EX13_MIDPOINT":
            v0, ex0 = midpoint_field_and_potential(q.q_right, q.q_left, q.a_dist)
            ans: object = (abs(v0) < 1e-9, abs(ex0) < 1e-9, round(ex0, 4))
            self.ledger.record(ScalingLedgerEntry(q.query_idx, q.kind, f"EX13:{ex0:.2f}", 0.88))
            return ans
        if q.kind == "EX14_VARIATIONAL":
            best_p = min(q.candidates, key=dissipation_coefficient)
            d_val = exact_profile_dissipation(best_p, q.mu, q.j0, q.h_half)
            ans = (best_p, d_val)
            self.ledger.record(ScalingLedgerEntry(q.query_idx, q.kind, f"EX14:{best_p}", 0.90))
            return ans
        if q.kind == "G21_SCALING":
            ans = critical_scaling_limit(q.a_amp, q.b_amp, q.alpha, q.beta, q.r_exp)
            self.ledger.record(ScalingLedgerEntry(q.query_idx, q.kind, f"G21:{ans[0]}", 0.95))
            return ans
        ans = normalized_dynamics_equivalent(*q.p1, *q.p2)
        self.ledger.record(ScalingLedgerEntry(q.query_idx, q.kind, f"G22:{int(ans[0])}", 0.92))
        return ans


class ExponentOnlyBaseline(BaseScalingEngine):
    """
    Baseline 1 (Violates G21 amplitude retention & G22 residual parameter):
      - Sets critical limit to 1.0 whenever exponents cancel (forgetting A^(beta/alpha)*B).
      - Assumes normalization collapses all positive (mu, g, omega) triples to equivalent dynamics.
    """

    name = "ExponentOnly"

    def evaluate(self, q: PhysicsScalingQuery) -> object:
        if q.kind == "EX13_MIDPOINT":
            v0, ex0 = midpoint_field_and_potential(q.q_right, q.q_left, q.a_dist)
            return (abs(v0) < 1e-9, abs(ex0) < 1e-9, round(ex0, 4))
        if q.kind == "EX14_VARIATIONAL":
            best_p = min(q.candidates, key=dissipation_coefficient)
            return (best_p, exact_profile_dissipation(best_p, q.mu, q.j0, q.h_half))
        if q.kind == "G21_SCALING":
            reg, _ = critical_scaling_limit(q.a_amp, q.b_amp, q.alpha, q.beta, q.r_exp)
            val = 1.0 if reg == "FINITE_POSITIVE" else (0.0 if reg == "ZERO" else float("inf"))
            return (reg, val)
        # Ignores residual omega/mu after radial normalization
        return (True, 1.0)


class CancellationLinearBaseline(BaseScalingEngine):
    """
    Baseline 2 (Violates EX13 field-vs-potential & EX14 parabolic minimizer):
      - Assumes zero net charge implies zero midpoint field (and vice versa).
      - Picks triangular or first-listed non-parabolic profile for fixed-flux flow.
    """

    name = "CancellationLinear"

    def evaluate(self, q: PhysicsScalingQuery) -> object:
        if q.kind == "EX13_MIDPOINT":
            net_zero = abs(q.q_right + q.q_left) < 1e-9
            return (net_zero, net_zero, 0.0 if net_zero else 1.0)
        if q.kind == "EX14_VARIATIONAL":
            # Picks piecewise-linear triangular / non-parabolic candidate
            pick = "TRIANGULAR" if "TRIANGULAR" in q.candidates else q.candidates[0]
            return (pick, exact_profile_dissipation(pick, q.mu, q.j0, q.h_half))
        if q.kind == "G21_SCALING":
            return critical_scaling_limit(q.a_amp, q.b_amp, q.alpha, q.beta, q.r_exp)
        return normalized_dynamics_equivalent(*q.p1, *q.p2)


class NaivePhysicsHeuristic(BaseScalingEngine):
    """Baseline 3 (Violates EX13, EX14, G21, and G22 simultaneously)."""

    name = "NaivePhysics"

    def evaluate(self, q: PhysicsScalingQuery) -> object:
        if q.kind == "EX13_MIDPOINT":
            net_zero = abs(q.q_right + q.q_left) < 1e-9
            return (net_zero, net_zero, 0.0)
        if q.kind == "EX14_VARIATIONAL":
            pick = q.candidates[0]
            return (pick, exact_profile_dissipation(pick, q.mu, q.j0, q.h_half))
        if q.kind == "G21_SCALING":
            reg, _ = critical_scaling_limit(q.a_amp, q.b_amp, q.alpha, q.beta, q.r_exp)
            return (reg, 1.0 if reg == "FINITE_POSITIVE" else 0.0)
        return (True, 1.0)


# =============================================================================
# 5. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_scaling_on_seed(
    engine: BaseScalingEngine,
    seed: int,
    n_episodes: int = 12,
) -> Dict[str, float]:
    acc_sum = 0.0
    e13_sum = 0.0
    e14_sum = 0.0
    g21_sum = 0.0
    g22_sum = 0.0

    for ep in range(n_episodes):
        arena = VariationalScalingArena(seed=seed * 100 + ep, n_queries=48)
        while not arena.done:
            q = arena.get_query()
            pred = engine.evaluate(q)
            arena.step(pred)
        acc_sum += arena.correct / max(1, arena.total)
        e13_sum += arena.ex13_correct / max(1, arena.ex13_total)
        e14_sum += arena.ex14_correct / max(1, arena.ex14_total)
        g21_sum += arena.g21_correct / max(1, arena.g21_total)
        g22_sum += arena.g22_correct / max(1, arena.g22_total)

    n = max(1, n_episodes)
    e13_acc = e13_sum / n
    e14_acc = e14_sum / n
    g21_acc = g21_sum / n
    g22_acc = g22_sum / n
    scaling_score = 0.25 * e13_acc + 0.25 * e14_acc + 0.25 * g21_acc + 0.25 * g22_acc

    out: Dict[str, float] = {
        "scaling_score": scaling_score,
        "overall_acc": acc_sum / n,
        "ex13_acc": e13_acc,
        "ex14_acc": e14_acc,
        "g21_acc": g21_acc,
        "g22_acc": g22_acc,
    }
    if isinstance(engine, NeuroModScalingEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_variational_scaling_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModScaling",    lambda: NeuroModScalingEngine(max_entries=16)),
        ("ExponentOnly",       lambda: ExponentOnlyBaseline()),
        ("CancellationLinear", lambda: CancellationLinearBaseline()),
        ("NaivePhysics",       lambda: NaivePhysicsHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_scaling_on_seed(fac(), seed=s, n_episodes=12))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModScaling"]
    best_base = max(
        summary["ExponentOnly"]["scaling_score"],
        summary["CancellationLinear"]["scaling_score"],
        summary["NaivePhysics"]["scaling_score"],
    )
    passed = (
        nm["scaling_score"] >= 0.99
        and nm["scaling_score"] > best_base + 0.20
        and nm["ex13_acc"] >= 0.99
        and nm["ex14_acc"] >= 0.99
        and nm["g21_acc"] >= 0.99
        and nm["g22_acc"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestVariationalScalingBalance(unittest.TestCase):
    def test_exact_part_viii_ex13_ex14_g21_g22_laws(self) -> None:
        # EX13 dipole: V(0)=0, E_x(0) = -2q/a^2 != 0
        v0, ex0 = midpoint_field_and_potential(2.0, -2.0, 1.0)
        self.assertAlmostEqual(v0, 0.0, places=9)
        self.assertAlmostEqual(ex0, -4.0, places=9)

        # EX14: parabolic strictly beats cosine, triangular, and quartic
        self.assertLess(dissipation_coefficient("PARABOLIC"), dissipation_coefficient("COSINE"))
        self.assertLess(dissipation_coefficient("COSINE"), dissipation_coefficient("TRIANGULAR"))
        self.assertLess(dissipation_coefficient("TRIANGULAR"), dissipation_coefficient("QUARTIC"))

        # G21: a(t) ~ 2*t^1, b(t) ~ 3*t^(-2), r=2 -> 2^2 * 3 = 12.0
        reg, val = critical_scaling_limit(2.0, 3.0, 1.0, 2.0, 2.0)
        self.assertEqual(reg, "FINITE_POSITIVE")
        self.assertAlmostEqual(val, 12.0, places=6)

        # G22: same omega/mu -> equivalent; different omega/mu -> not equivalent
        self.assertTrue(normalized_dynamics_equivalent(1.0, 2.0, 3.0, 2.0, 5.0, 6.0)[0])
        self.assertFalse(normalized_dynamics_equivalent(1.0, 2.0, 3.0, 2.0, 5.0, 4.0)[0])

    def test_scaling_engine_beats_exponent_and_cancellation_baselines(self) -> None:
        rep = run_variational_scaling_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModScaling"]["scaling_score"], 1.0)
        self.assertLess(s["ExponentOnly"]["g21_acc"], 0.50)
        self.assertLess(s["ExponentOnly"]["g22_acc"], 0.10)
        self.assertLess(s["CancellationLinear"]["ex13_acc"], 0.10)
        self.assertLess(s["CancellationLinear"]["ex14_acc"], 0.30)

    def test_strict_o1_scaling_variational_ledger_apoptosis(self) -> None:
        led = ScalingVariationalLedger(max_entries=12)
        for i in range(48):
            led.record(ScalingLedgerEntry(i, "G21_SCALING", "G21:FINITE", 0.95))
        self.assertLessEqual(len(led.entries), 12)
        self.assertEqual(led.pruned_count, 36)


if __name__ == "__main__":
    report = run_variational_scaling_benchmark()
    print("=== NeuroMod v12.0.0 — Rung 70: Electrostatic Midpoint, Fluid Dissipation & Scaling Balance (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:19s} | Score={m['scaling_score']:.3f} | EX13={m['ex13_acc']:.1%} "
            f"| EX14={m['ex14_acc']:.1%} | G21={m['g21_acc']:.1%} "
            f"| G22={m['g22_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
