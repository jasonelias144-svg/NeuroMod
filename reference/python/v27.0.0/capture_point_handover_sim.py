"""
NeuroMod v12.0.0 — Rung 68: Capture-Point Disturbance Reserve, Logarithmic
Observation-Gap Handover & Two-Sample Reconstruction (Part VI, EX09, G19)
================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
Chapters 42.9, 46.6, 56, 58–59, Appendix F.8–F.10, EX09, and Result G19 of
*A Mathematical Theory of Opposites* (`A_Mathematical_Theory_of_Opposites_20.md`):

  - Capture-Point Feasibility vs. Static Support Base (EX09, Ch. 42.9 & 56):
      * Fixed-height support dynamics: x_dot = v, v_dot = omega0^2 (x - p),
        capture point xi = x + v / omega0, |p| <= b.
      * States with |x| > b can be capturable if inward velocity puts |xi| <= b;
        states with |x| < b can be uncapturable if outward velocity puts |xi| > b.
  - Robust Disturbance-Reserved Invariant Set K = [-R, R] (G19, Ch. 58.5):
      * Under continuing bounded disturbance |d(t)| <= D < omega0 * b:
          R = b - D / omega0.
      * States in the danger annulus R < |xi| <= b are nominally capturable
        when D = 0, yet FAIL robust preservation under continuing disturbance D.
  - Observation-Gap Error Expansion & Logarithmic Time Budget (Ch. 59.3–59.5, F.10):
      * Holding p(t) = xi_hat across observation blackout tau with initial error
        bound eps >= 0 yields exact worst-case drift:
          w(tau) = eps * exp(omega0 * tau) + (D / omega0) * (exp(omega0 * tau) - 1).
      * Robust handover into K = [-R, R] succeeds iff |xi_hat| + w(tau) <= R,
        giving exact logarithmic budget:
          tau_max = (1 / omega0) * ln((b - |xi_hat|) / (eps + D / omega0)).
  - Two-Sample Model-Based Capture-Point Reconstruction (EX09, Ch. 46.6):
      * Recovers exact (v_+, xi_+) from two position samples (x_-, x_+) over
        interval Delta under known hold p using cosh(omega0*Delta) and sinh(omega0*Delta),
        defeating naive finite-difference velocity estimation (x_+ - x_-)/Delta.
  - Strict O(1) Bounded Memory (`CaptureReserveLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. EXACT EX09 / G19 PRIMITIVES
# =============================================================================

def capture_point(x: float, v: float, omega0: float) -> float:
    return x + v / omega0


def robust_radius(b: float, d_max: float, omega0: float) -> float:
    return b - d_max / omega0


def gap_uncertainty_bound(eps: float, d_max: float, omega0: float, tau: float) -> float:
    """Ch. 59.3: w(tau) = eps * exp(omega0 * tau) + (D / omega0) * (exp(omega0 * tau) - 1)."""
    e_val = math.exp(omega0 * tau)
    return eps * e_val + (d_max / omega0) * (e_val - 1.0)


def max_safe_gap_tau(xi_hat: float, eps: float, b: float, d_max: float, omega0: float) -> float:
    """Ch. 59.4 / F.10: Exact logarithmic handover time budget into K = [-R, R]."""
    r_rob = robust_radius(b, d_max, omega0)
    if abs(xi_hat) + eps > r_rob + 1e-12:
        return 0.0
    denom = eps + d_max / omega0
    if denom <= 1e-12:
        return float("inf")
    ratio = (b - abs(xi_hat)) / denom
    return max(0.0, math.log(max(1.0, ratio)) / omega0)


def robust_handover_safe(xi_hat: float, eps: float, b: float, d_max: float, omega0: float, tau: float) -> bool:
    """Ch. 59.4: I_tau subset K=[-R, R] iff |xi_hat| + w(tau) <= R."""
    r_rob = robust_radius(b, d_max, omega0)
    return (abs(xi_hat) + gap_uncertainty_bound(eps, d_max, omega0, tau)) <= r_rob + 1e-12


def two_sample_reconstruct_xi_plus(
    x_minus: float,
    x_plus: float,
    p_hold: float,
    omega0: float,
    delta: float,
) -> float:
    """
    Ch. 46.6 exact two-sample reconstruction of xi_+ = x_+ + v_+ / omega0
    from (x_-, x_+) under constant support hold p_hold over interval delta.
    """
    alpha = omega0 * delta
    c_val = math.cosh(alpha)
    s_val = math.sinh(alpha)
    v_minus = (omega0 / s_val) * ((x_plus - p_hold) - c_val * (x_minus - p_hold))
    v_plus = omega0 * s_val * (x_minus - p_hold) + c_val * v_minus
    return x_plus + v_plus / omega0


# =============================================================================
# 2. EX09 / G19 CAPTURE-POINT & HANDOVER ARENA
# =============================================================================

@dataclass
class CaptureQuery:
    query_idx: int
    kind: str           # CAPTURE_VS_STATIC, ROBUST_PRESERVE, GAP_HANDOVER, TWO_SAMPLE_XI
    x: float
    v: float
    b: float
    d_max: float
    omega0: float
    xi_hat: float
    eps: float
    tau: float
    x_minus: float
    x_plus: float
    p_hold: float
    delta: float


class CapturePointHandoverArena:
    """
    48-query benchmark covering all four pillars of EX09 & G19:
      - CAPTURE_VS_STATIC: Cases where |x| > b yet |xi| <= b (capturable) or
        |x| < b yet |xi| > b (uncapturable).
      - ROBUST_PRESERVE (G19): Cases heavily sampled in the danger annulus
        R < |xi| <= b where nominal capture holds (D=0) but robust preservation fails.
      - GAP_HANDOVER (Ch. 59.3–59.5): Observation-gap handover safety where
        exponential growth exp(omega0*tau) and reserve R separate safe vs unsafe gaps.
      - TWO_SAMPLE_XI (Ch. 46.6): Exact cosh/sinh capture-point reconstruction
        from two position samples under constant p_hold.
    """

    def __init__(self, seed: int = 7, n_queries: int = 48) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.query_idx: int = 0
        self.done: bool = False

        self.total = 0
        self.correct = 0
        self.cap_total = 0
        self.cap_correct = 0
        self.rob_total = 0
        self.rob_correct = 0
        self.gap_total = 0
        self.gap_correct = 0
        self.rec_total = 0
        self.rec_correct = 0

        self._current: CaptureQuery = self._spawn_query()
        self._truth: object = self._compute_truth(self._current)

    @staticmethod
    def _compute_truth(q: CaptureQuery) -> object:
        if q.kind == "CAPTURE_VS_STATIC":
            return abs(capture_point(q.x, q.v, q.omega0)) <= q.b + 1e-12
        if q.kind == "ROBUST_PRESERVE":
            xi = capture_point(q.x, q.v, q.omega0)
            return abs(xi) <= robust_radius(q.b, q.d_max, q.omega0) + 1e-12
        if q.kind == "GAP_HANDOVER":
            return robust_handover_safe(q.xi_hat, q.eps, q.b, q.d_max, q.omega0, q.tau)
        return two_sample_reconstruct_xi_plus(q.x_minus, q.x_plus, q.p_hold, q.omega0, q.delta)

    def _spawn_query(self) -> CaptureQuery:
        r = self.rng.random()
        omega0 = self.rng.uniform(2.5, 4.0)
        b = self.rng.uniform(0.12, 0.25)

        if r < 0.25:
            kind = "CAPTURE_VS_STATIC"
            sign = self.rng.choice((-1.0, 1.0))
            if self.rng.random() < 0.50:
                # Outside static base (|x| > b) yet inward velocity makes |xi| <= b (CAPTURABLE!)
                x = sign * self.rng.uniform(1.15 * b, 1.55 * b)
                target_xi = sign * self.rng.uniform(0.20 * b, 0.80 * b)
            else:
                # Inside static base (|x| < b) yet outward velocity makes |xi| > b (UNCAPTURABLE!)
                x = sign * self.rng.uniform(0.30 * b, 0.85 * b)
                target_xi = sign * self.rng.uniform(1.20 * b, 1.65 * b)
            v = (target_xi - x) * omega0
            return CaptureQuery(self.query_idx, kind, x, v, b, 0.0, omega0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1)

        if r < 0.50:
            kind = "ROBUST_PRESERVE"
            d_max = self.rng.uniform(0.25 * omega0 * b, 0.50 * omega0 * b)
            r_rob = robust_radius(b, d_max, omega0)
            sign = self.rng.choice((-1.0, 1.0))
            # 60% in the danger annulus R < |xi| <= b (nominal=True, robust=False!)
            if self.rng.random() < 0.60:
                xi = sign * self.rng.uniform(r_rob + 0.15 * (b - r_rob), b - 0.10 * (b - r_rob))
            else:
                xi = sign * self.rng.uniform(0.10 * r_rob, 0.85 * r_rob)
            x = xi * 0.7
            v = (xi - x) * omega0
            return CaptureQuery(self.query_idx, kind, x, v, b, d_max, omega0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1)

        if r < 0.78:
            kind = "GAP_HANDOVER"
            d_max = self.rng.uniform(0.15 * omega0 * b, 0.35 * omega0 * b)
            r_rob = robust_radius(b, d_max, omega0)
            xi_hat = self.rng.uniform(-0.35 * r_rob, 0.35 * r_rob)
            eps = self.rng.uniform(0.05 * r_rob, 0.18 * r_rob)
            t_max = max_safe_gap_tau(xi_hat, eps, b, d_max, omega0)
            # Sample tau around t_max: 60% in the exponential-violation zone (t_max < tau < linear_safe)
            if self.rng.random() < 0.60:
                tau = t_max * self.rng.uniform(1.15, 1.65)
            else:
                tau = t_max * self.rng.uniform(0.35, 0.85)
            return CaptureQuery(self.query_idx, kind, 0.0, 0.0, b, d_max, omega0, xi_hat, eps, tau, 0.0, 0.0, 0.0, 0.1)

        # TWO_SAMPLE_XI (Ch. 46.6): generate exact trajectory over delta in [0.35, 0.65]s
        # where alpha = omega0 * delta in [1.0, 2.4], so cosh/sinh diverges strongly from linear FD!
        kind = "TWO_SAMPLE_XI"
        delta = self.rng.uniform(0.35, 0.65)
        p_hold = self.rng.uniform(-0.08, 0.08)
        x_minus = p_hold + self.rng.choice((-1.0, 1.0)) * self.rng.uniform(0.05, 0.12)
        v_minus = self.rng.uniform(-0.35, 0.35)
        alpha = omega0 * delta
        x_plus = p_hold + math.cosh(alpha) * (x_minus - p_hold) + (math.sinh(alpha) / omega0) * v_minus
        return CaptureQuery(self.query_idx, kind, 0.0, 0.0, b, 0.0, omega0, 0.0, 0.0, 0.0, x_minus, x_plus, p_hold, delta)

    def get_query(self) -> CaptureQuery:
        return self._current

    def step(self, prediction: object) -> bool:
        if self.done:
            return False
        if self._current.kind == "TWO_SAMPLE_XI":
            ok = abs(float(prediction) - float(self._truth)) <= 0.02  # type: ignore[arg-type]
        else:
            ok = (prediction == self._truth)

        self.total += 1
        if ok:
            self.correct += 1
        if self._current.kind == "CAPTURE_VS_STATIC":
            self.cap_total += 1
            if ok:
                self.cap_correct += 1
        elif self._current.kind == "ROBUST_PRESERVE":
            self.rob_total += 1
            if ok:
                self.rob_correct += 1
        elif self._current.kind == "GAP_HANDOVER":
            self.gap_total += 1
            if ok:
                self.gap_correct += 1
        else:
            self.rec_total += 1
            if ok:
                self.rec_correct += 1

        self.query_idx += 1
        if self.query_idx >= self.n_queries:
            self.done = True
        else:
            self._current = self._spawn_query()
            self._truth = self._compute_truth(self._current)
        return ok


# =============================================================================
# 3. O(1) BOUNDED CAPTURE RESERVE LEDGER (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class CaptureLedgerEntry:
    query_idx: int
    kind: str
    tag: str
    salience: float


class CaptureReserveLedger:
    """Strict O(1)-bounded ledger of capture-point margins and gap budgets."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[CaptureLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, entry: CaptureLedgerEntry) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (e.salience, e.query_idx))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 4. NEUROMOD CAPTURE-POINT ENGINE VS. THREE BASELINES
# =============================================================================

class BaseCaptureEngine:
    name: str = "Base"

    def evaluate(self, q: CaptureQuery) -> object:
        raise NotImplementedError


class NeuroModCaptureEngine(BaseCaptureEngine):
    """
    Operationalizes EX09 & G19:
      1. Evaluates capture point xi = x + v/omega0 rather than static position x.
      2. Enforces robust disturbance-reserved set K = [-R, R] with R = b - D/omega0.
      3. Uses exact exponential gap bound w(tau) for handover safety into K.
      4. Reconstructs exact xi_+ from two position samples via cosh/sinh model.
      5. Maintains strict O(1) `CaptureReserveLedger` (`max_entries=16`).
    """

    name = "NeuroModCapture"

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = CaptureReserveLedger(max_entries=max_entries)

    def evaluate(self, q: CaptureQuery) -> object:
        if q.kind == "CAPTURE_VS_STATIC":
            ans: object = abs(capture_point(q.x, q.v, q.omega0)) <= q.b + 1e-12
            self.ledger.record(CaptureLedgerEntry(q.query_idx, q.kind, f"CAP:{int(bool(ans))}", 0.85))
            return ans
        if q.kind == "ROBUST_PRESERVE":
            xi = capture_point(q.x, q.v, q.omega0)
            ans = abs(xi) <= robust_radius(q.b, q.d_max, q.omega0) + 1e-12
            self.ledger.record(CaptureLedgerEntry(q.query_idx, q.kind, f"G19:{int(bool(ans))}", 0.95))
            return ans
        if q.kind == "GAP_HANDOVER":
            ans = robust_handover_safe(q.xi_hat, q.eps, q.b, q.d_max, q.omega0, q.tau)
            self.ledger.record(CaptureLedgerEntry(q.query_idx, q.kind, f"GAP:{int(bool(ans))}", 0.92))
            return ans
        ans = two_sample_reconstruct_xi_plus(q.x_minus, q.x_plus, q.p_hold, q.omega0, q.delta)
        self.ledger.record(CaptureLedgerEntry(q.query_idx, q.kind, f"XI:{float(ans):.3f}", 0.88))
        return ans


class StaticNominalBaseline(BaseCaptureEngine):
    """
    Baseline 1 (Violates EX09 & G19):
      - Checks static position |x| <= b instead of capture point |xi| <= b.
      - Checks nominal bound |xi| <= b instead of robust reserve R = b - D/omega0.
    """

    name = "StaticNominal"

    def evaluate(self, q: CaptureQuery) -> object:
        if q.kind == "CAPTURE_VS_STATIC":
            return abs(q.x) <= q.b
        if q.kind == "ROBUST_PRESERVE":
            return abs(capture_point(q.x, q.v, q.omega0)) <= q.b
        if q.kind == "GAP_HANDOVER":
            # Checks nominal b instead of robust R
            return (abs(q.xi_hat) + gap_uncertainty_bound(q.eps, q.d_max, q.omega0, q.tau)) <= q.b
        return two_sample_reconstruct_xi_plus(q.x_minus, q.x_plus, q.p_hold, q.omega0, q.delta)


class LinearDriftBaseline(BaseCaptureEngine):
    """
    Baseline 2 (Violates Ch. 59 exponential gap drift & Ch. 46.6 hyperbolic reconstruction):
      - Approximates gap drift linearly as w_lin(tau) = eps + D * tau.
      - Approximates velocity via naive finite difference v_hat = (x_+ - x_-) / delta.
    """

    name = "LinearDrift"

    def evaluate(self, q: CaptureQuery) -> object:
        if q.kind == "CAPTURE_VS_STATIC":
            return abs(capture_point(q.x, q.v, q.omega0)) <= q.b + 1e-12
        if q.kind == "ROBUST_PRESERVE":
            return abs(capture_point(q.x, q.v, q.omega0)) <= robust_radius(q.b, q.d_max, q.omega0) + 1e-12
        if q.kind == "GAP_HANDOVER":
            w_lin = q.eps + q.d_max * q.tau
            return (abs(q.xi_hat) + w_lin) <= robust_radius(q.b, q.d_max, q.omega0)
        v_fd = (q.x_plus - q.x_minus) / q.delta
        return q.x_plus + v_fd / q.omega0


class NaiveBalanceHeuristic(BaseCaptureEngine):
    """Baseline 3 (Violates static-vs-capture, G19 reserve, exponential drift, and cosh/sinh)."""

    name = "NaiveBalance"

    def evaluate(self, q: CaptureQuery) -> object:
        if q.kind == "CAPTURE_VS_STATIC":
            return abs(q.x) <= q.b
        if q.kind == "ROBUST_PRESERVE":
            return abs(capture_point(q.x, q.v, q.omega0)) <= q.b
        if q.kind == "GAP_HANDOVER":
            return (abs(q.xi_hat) + q.eps + q.d_max * q.tau) <= q.b
        v_fd = (q.x_plus - q.x_minus) / q.delta
        return q.x_plus + v_fd / q.omega0


# =============================================================================
# 5. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_capture_on_seed(
    engine: BaseCaptureEngine,
    seed: int,
    n_episodes: int = 12,
) -> Dict[str, float]:
    acc_sum = 0.0
    cap_sum = 0.0
    rob_sum = 0.0
    gap_sum = 0.0
    rec_sum = 0.0

    for ep in range(n_episodes):
        arena = CapturePointHandoverArena(seed=seed * 100 + ep, n_queries=48)
        while not arena.done:
            q = arena.get_query()
            pred = engine.evaluate(q)
            arena.step(pred)
        acc_sum += arena.correct / max(1, arena.total)
        cap_sum += arena.cap_correct / max(1, arena.cap_total)
        rob_sum += arena.rob_correct / max(1, arena.rob_total)
        gap_sum += arena.gap_correct / max(1, arena.gap_total)
        rec_sum += arena.rec_correct / max(1, arena.rec_total)

    n = max(1, n_episodes)
    cap_acc = cap_sum / n
    rob_acc = rob_sum / n
    gap_acc = gap_sum / n
    rec_acc = rec_sum / n
    capture_score = 0.25 * cap_acc + 0.25 * rob_acc + 0.25 * gap_acc + 0.25 * rec_acc

    out: Dict[str, float] = {
        "capture_score": capture_score,
        "overall_acc": acc_sum / n,
        "cap_acc": cap_acc,
        "rob_acc": rob_acc,
        "gap_acc": gap_acc,
        "rec_acc": rec_acc,
    }
    if isinstance(engine, NeuroModCaptureEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_capture_point_handover_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModCapture", lambda: NeuroModCaptureEngine(max_entries=16)),
        ("StaticNominal",   lambda: StaticNominalBaseline()),
        ("LinearDrift",     lambda: LinearDriftBaseline()),
        ("NaiveBalance",    lambda: NaiveBalanceHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_capture_on_seed(fac(), seed=s, n_episodes=12))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModCapture"]
    best_base = max(
        summary["StaticNominal"]["capture_score"],
        summary["LinearDrift"]["capture_score"],
        summary["NaiveBalance"]["capture_score"],
    )
    passed = (
        nm["capture_score"] >= 0.99
        and nm["capture_score"] > best_base + 0.20
        and nm["cap_acc"] >= 0.99
        and nm["rob_acc"] >= 0.99
        and nm["gap_acc"] >= 0.99
        and nm["rec_acc"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestCapturePointHandover(unittest.TestCase):
    def test_exact_ex09_g19_formulas(self) -> None:
        # Robust radius R = b - D / omega0
        self.assertAlmostEqual(robust_radius(0.20, 0.30, 3.0), 0.10, places=6)
        # Exact handover boundary at tau = tau_max
        t_max = max_safe_gap_tau(0.02, 0.01, 0.20, 0.30, 3.0)
        self.assertGreater(t_max, 0.0)
        self.assertTrue(robust_handover_safe(0.02, 0.01, 0.20, 0.30, 3.0, t_max * 0.99))
        self.assertFalse(robust_handover_safe(0.02, 0.01, 0.20, 0.30, 3.0, t_max * 1.05))
        # Exact two-sample reconstruction round-trip
        omega0, delta, p_hold, x_m, v_m = 3.2, 0.5, 0.02, 0.10, -0.15
        a = omega0 * delta
        x_p = p_hold + math.cosh(a) * (x_m - p_hold) + (math.sinh(a) / omega0) * v_m
        v_p = omega0 * math.sinh(a) * (x_m - p_hold) + math.cosh(a) * v_m
        xi_true = x_p + v_p / omega0
        self.assertAlmostEqual(two_sample_reconstruct_xi_plus(x_m, x_p, p_hold, omega0, delta), xi_true, places=8)

    def test_capture_engine_beats_static_and_linear_baselines(self) -> None:
        rep = run_capture_point_handover_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModCapture"]["capture_score"], 1.0)
        self.assertLess(s["StaticNominal"]["cap_acc"], 0.10)
        self.assertLess(s["StaticNominal"]["rob_acc"], 0.50)
        self.assertLess(s["LinearDrift"]["gap_acc"], 0.65)
        self.assertLess(s["LinearDrift"]["rec_acc"], 0.25)

    def test_strict_o1_capture_reserve_ledger_apoptosis(self) -> None:
        led = CaptureReserveLedger(max_entries=12)
        for i in range(48):
            led.record(CaptureLedgerEntry(i, "GAP_HANDOVER", "GAP:1", 0.9))
        self.assertLessEqual(len(led.entries), 12)
        self.assertEqual(led.pruned_count, 36)


if __name__ == "__main__":
    report = run_capture_point_handover_benchmark()
    print("=== NeuroMod v12.0.0 — Rung 68: Capture-Point Reserve & Observation-Gap Handover (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:16s} | Score={m['capture_score']:.3f} | Cap={m['cap_acc']:.1%} "
            f"| Rob={m['rob_acc']:.1%} | Gap={m['gap_acc']:.1%} "
            f"| Recon={m['rec_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
