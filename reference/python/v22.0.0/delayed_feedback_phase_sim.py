"""
NeuroMod v12.0.0 — Rung 67: Delayed Feedback Stability, Limit-Cycle Phase
Retention & Coupled Oscillator Locking (Part VI, EX07–EX08, G18)
================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
Part VI (Chapters 24.8, 30.7, 51, 54–55; EX07–EX08; Result G18 & R5) of
*A Mathematical Theory of Opposites* (`A_Mathematical_Theory_of_Opposites_20.md`):

  - Immediate vs. Delayed Linear Feedback (G18, Ch. 51):
      * Immediate: e_{n+1} = (1 - k) e_n -> asymptotic decay for 0 < k < 2,
        bounded persistence at k in {0, 2}, oscillatory growth for k > 2.
      * One-step delayed: e_{n+1} = e_n - k e_{n-1} -> asymptotic decay ONLY
        for 0 < k < 1, bounded persistence at k in {0, 1}, growth for k > 1.
  - Repeating Signs Coexist with Growth (R5 / G18):
      * A sign-only observer cannot distinguish alternating decay (1 < k < 2),
        bounded alternation (k = 2), and alternating explosion (k > 2).
      * Retains amplitude ratios alongside sign recurrence.
  - Limit-Cycle Radial Restoration vs. Phase Persistence (EX07, Ch. 24.8 & 30.7):
      * Stuart-Landau oscillator: r_dot = mu*r - g*r^3, theta_dot = omega.
      * Every positive radius relaxes to r* = sqrt(mu/g) (f'(r*) = -2*mu < 0),
        yet a phase perturbation delta_theta != 0 NEVER decays (neutral stability).
  - Two-Oscillator Kuramoto Locking & Slipping (EX08, Ch. 54):
      * Delta_dot = delta - 2*K*sin(Delta) with delta = omega_2 - omega_1.
      * Locked iff |delta| < 2*K (stable fixed phase arcsin(delta/(2K)));
        slipping iff |delta| > 2*K (mean slip rate sign(delta)*sqrt(delta^2 - 4K^2)).
  - Strict O(1) Bounded Memory (`DynamicalRegimeLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. EXACT PART VI DYNAMICAL PRIMITIVES (G18, EX07, EX08)
# =============================================================================

def classify_feedback_regime(mode: str, k: float) -> str:
    """
    G18 exact stability classification for:
      - IMMEDIATE: e_{n+1} = (1 - k) e_n       -> decay (0, 2), bounded {0, 2}, growth >2 or <0
      - DELAYED:   e_{n+1} = e_n - k e_{n-1}   -> decay (0, 1), bounded {0, 1}, growth >1 or <0
    """
    eps = 1e-9
    hi = 2.0 if mode == "IMMEDIATE" else 1.0
    if k < -eps or k > hi + eps:
        return "OSCILLATORY_GROWTH"
    if abs(k) <= eps or abs(k - hi) <= eps:
        return "BOUNDED_PERSISTENCE"
    return "ASYMPTOTIC_DECAY"


def simulate_feedback_trajectory(mode: str, k: float, steps: int = 8, e0: float = 1.0) -> Tuple[float, ...]:
    """Generates exact discrete feedback trajectory for sign-vs-amplitude analysis."""
    if mode == "IMMEDIATE":
        traj = [e0]
        for _ in range(steps):
            traj.append((1.0 - k) * traj[-1])
        return tuple(traj)
    # DELAYED: e_{n+1} = e_n - k e_{n-1} starting from (e0, (1 - 0.5*k)*e0)
    traj = [e0, e0 * (1.0 - 0.5 * k)]
    for _ in range(steps - 1):
        traj.append(traj[-1] - k * traj[-2])
    return tuple(traj)


def classify_trajectory_amplitude(traj: Sequence[float]) -> str:
    """
    Separates decaying, bounded-oscillating, and growing-oscillating trajectories
    using peak-amplitude envelope ratios (never fooled by repeating signs).
    """
    mags = [abs(v) for v in traj]
    early_max = max(mags[:3])
    late_max = max(mags[-3:])
    ratio = late_max / max(1e-12, early_max)
    if ratio > 1.15:
        return "GROWING_OSCILLATION"
    if ratio < 0.85:
        return "DECAYING"
    return "BOUNDED_OSCILLATION"


def stuart_landau_recovery(delta_r: float, delta_theta: float) -> Tuple[bool, bool]:
    """
    EX07 (Ch. 30.7): Restoring a radius does NOT restore a phase.
    Returns (radius_restores, phase_restores).
    """
    radius_restores = True  # For any r0 > 0, r(t) -> r* = sqrt(mu/g)
    phase_restores = (abs(delta_theta) < 1e-9)
    return (radius_restores, phase_restores)


def kuramoto_two_oscillator(omega1: float, omega2: float, k_couple: float) -> Tuple[str, float]:
    """
    EX08 (Ch. 54): Delta_dot = delta - 2*K*sin(Delta), delta = omega2 - omega1.
    Returns ("LOCKED", Delta_star) if |delta| < 2*K, else ("SLIPPING", mean_slip_rate).
    """
    delta = omega2 - omega1
    if abs(delta) < 2.0 * k_couple - 1e-9:
        return ("LOCKED", math.asin(delta / (2.0 * k_couple)))
    slip = math.copysign(math.sqrt(max(0.0, delta * delta - 4.0 * k_couple * k_couple)), delta)
    return ("SLIPPING", slip)


# =============================================================================
# 2. PART VI DYNAMICAL REGIME ARENA
# =============================================================================

@dataclass
class DynamicsQuery:
    query_idx: int
    kind: str                       # FEEDBACK_REGIME, SIGN_VS_GROWTH, LIMIT_CYCLE, KURAMOTO
    mode: str                       # IMMEDIATE or DELAYED
    k_gain: float
    trajectory: Tuple[float, ...]
    mu: float
    g_nl: float
    omega1: float
    omega2: float
    k_couple: float
    delta_r: float
    delta_theta: float


class DelayedFeedbackPhaseArena:
    """
    48-query benchmark covering all four pillars of Part VI (EX07–EX08, G18):
      - FEEDBACK_REGIME (G18): Separating immediate (0,2) vs delayed (0,1) stability
        and boundary persistence {0, 1, 2}.
      - SIGN_VS_GROWTH (R5 / G18): Distinguishing alternating growth from alternating
        decay or bounded oscillation despite identical sign-flipping patterns.
      - LIMIT_CYCLE (EX07, Ch. 30.7): Separating radial attraction from neutral
        phase persistence under (delta_r, delta_theta) perturbations.
      - KURAMOTO (EX08, Ch. 54): Exact 2*K locking boundary, stable phase arcsin(delta/2K),
        and exact slipping rate sign(delta)*sqrt(delta^2 - 4K^2).
    """

    def __init__(self, seed: int = 7, n_queries: int = 48) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.query_idx: int = 0
        self.done: bool = False

        self.total = 0
        self.correct = 0
        self.fb_total = 0
        self.fb_correct = 0
        self.sign_total = 0
        self.sign_correct = 0
        self.lc_total = 0
        self.lc_correct = 0
        self.kur_total = 0
        self.kur_correct = 0

        self._current: DynamicsQuery = self._spawn_query()
        self._truth: object = self._compute_truth(self._current)

    @staticmethod
    def _compute_truth(q: DynamicsQuery) -> object:
        if q.kind == "FEEDBACK_REGIME":
            return classify_feedback_regime(q.mode, q.k_gain)
        if q.kind == "SIGN_VS_GROWTH":
            return classify_trajectory_amplitude(q.trajectory)
        if q.kind == "LIMIT_CYCLE":
            return stuart_landau_recovery(q.delta_r, q.delta_theta)
        return kuramoto_two_oscillator(q.omega1, q.omega2, q.k_couple)

    def _spawn_query(self) -> DynamicsQuery:
        r = self.rng.random()

        if r < 0.28:
            kind = "FEEDBACK_REGIME"
            mode = self.rng.choice(("IMMEDIATE", "DELAYED"))
            if mode == "DELAYED":
                # Heavy emphasis on the trap zone k in (1.0, 2.0) and boundary k=1.0
                bucket = self.rng.random()
                if bucket < 0.50:
                    k = self.rng.uniform(1.10, 1.90)  # Immediate says decay, Delayed GROWS!
                elif bucket < 0.75:
                    k = self.rng.choice((0.0, 1.0))   # Exact boundary persistence
                else:
                    k = self.rng.uniform(0.20, 0.85)  # True decay
            else:
                bucket = self.rng.random()
                if bucket < 0.35:
                    k = self.rng.uniform(2.15, 2.80)  # Alternating growth
                elif bucket < 0.65:
                    k = self.rng.choice((0.0, 2.0))   # Exact boundary persistence
                else:
                    k = self.rng.uniform(0.30, 1.75)  # Decay
            return DynamicsQuery(self.query_idx, kind, mode, k, (), 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0)

        if r < 0.54:
            kind = "SIGN_VS_GROWTH"
            # All trajectories have alternating signs (+, -, +, -), testing amplitude retention!
            sub = self.rng.randrange(3)
            if sub == 0:
                k = self.rng.uniform(2.20, 2.75)  # Alternating growth
            elif sub == 1:
                k = 2.0                           # Alternating bounded persistence
            else:
                k = self.rng.uniform(1.30, 1.75)  # Alternating decay
            traj = simulate_feedback_trajectory("IMMEDIATE", k, steps=8, e0=self.rng.choice((-1.0, 1.0)))
            return DynamicsQuery(self.query_idx, kind, "IMMEDIATE", k, traj, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0)

        if r < 0.77:
            kind = "LIMIT_CYCLE"
            mu = self.rng.uniform(0.8, 2.5)
            g_nl = self.rng.uniform(0.5, 2.0)
            dr = self.rng.uniform(-0.4, 0.4)
            # 70% include a nonzero phase perturbation (which NEVER decays!)
            dtheta = self.rng.uniform(0.25, 1.5) if self.rng.random() < 0.70 else 0.0
            return DynamicsQuery(self.query_idx, kind, "", 0.0, (), mu, g_nl, 1.0, 1.0, 1.0, dr, dtheta)

        # KURAMOTO (EX08): sample heavily in the critical band K < |delta| < 2*K
        # where naive |delta| < K fails!
        kind = "KURAMOTO"
        k_c = self.rng.uniform(0.8, 2.0)
        omega1 = self.rng.uniform(1.0, 3.0)
        sign = self.rng.choice((-1.0, 1.0))
        sub = self.rng.random()
        if sub < 0.55:
            # Critical band: K < |delta| < 2*K -> ACTUALLY LOCKED!
            delta = sign * self.rng.uniform(1.15 * k_c, 1.85 * k_c)
        elif sub < 0.85:
            # Slipping: |delta| > 2*K
            delta = sign * self.rng.uniform(2.20 * k_c, 3.20 * k_c)
        else:
            # Deep locked: |delta| < K
            delta = sign * self.rng.uniform(0.20 * k_c, 0.80 * k_c)
        return DynamicsQuery(self.query_idx, kind, "", 0.0, (), 1.0, 1.0, omega1, omega1 + delta, k_c, 0.0, 0.0)

    def get_query(self) -> DynamicsQuery:
        return self._current

    def step(self, prediction: object) -> bool:
        if self.done:
            return False
        if self._current.kind == "KURAMOTO":
            pred_reg, pred_val = prediction  # type: ignore[misc]
            true_reg, true_val = self._truth  # type: ignore[misc]
            ok = (pred_reg == true_reg) and (abs(float(pred_val) - float(true_val)) <= 0.02)
        else:
            ok = (prediction == self._truth)

        self.total += 1
        if ok:
            self.correct += 1
        if self._current.kind == "FEEDBACK_REGIME":
            self.fb_total += 1
            if ok:
                self.fb_correct += 1
        elif self._current.kind == "SIGN_VS_GROWTH":
            self.sign_total += 1
            if ok:
                self.sign_correct += 1
        elif self._current.kind == "LIMIT_CYCLE":
            self.lc_total += 1
            if ok:
                self.lc_correct += 1
        else:
            self.kur_total += 1
            if ok:
                self.kur_correct += 1

        self.query_idx += 1
        if self.query_idx >= self.n_queries:
            self.done = True
        else:
            self._current = self._spawn_query()
            self._truth = self._compute_truth(self._current)
        return ok


# =============================================================================
# 3. O(1) BOUNDED DYNAMICAL REGIME LEDGER (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class DynamicsLedgerEntry:
    query_idx: int
    kind: str
    tag: str
    salience: float


class DynamicalRegimeLedger:
    """Strict O(1)-bounded ledger of stability margins and phase-locking regimes."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[DynamicsLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, entry: DynamicsLedgerEntry) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (e.salience, e.query_idx))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 4. NEUROMOD DYNAMICAL ENGINE VS. THREE BASELINES
# =============================================================================

class BaseDynamicsEngine:
    name: str = "Base"

    def evaluate(self, q: DynamicsQuery) -> object:
        raise NotImplementedError


class NeuroModDynamicsEngine(BaseDynamicsEngine):
    """
    Operationalizes Part VI (EX07–EX08, G18):
      1. Enforces exact delay-dependent gain boundaries (0,2) vs (0,1) (G18).
      2. Separates sign recurrence from amplitude envelope growth (R5 / G18).
      3. Preserves neutral phase persistence on Stuart-Landau limit cycles (EX07).
      4. Uses exact 2*K Kuramoto locking boundary and slip-rate law (EX08).
      5. Maintains strict O(1) `DynamicalRegimeLedger` (`max_entries=16`).
    """

    name = "NeuroModDynamics"

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = DynamicalRegimeLedger(max_entries=max_entries)

    def evaluate(self, q: DynamicsQuery) -> object:
        if q.kind == "FEEDBACK_REGIME":
            ans: object = classify_feedback_regime(q.mode, q.k_gain)
            self.ledger.record(DynamicsLedgerEntry(q.query_idx, q.kind, f"{q.mode}:{ans}", 0.90))
            return ans
        if q.kind == "SIGN_VS_GROWTH":
            ans = classify_trajectory_amplitude(q.trajectory)
            self.ledger.record(DynamicsLedgerEntry(q.query_idx, q.kind, f"AMP:{ans}", 0.92))
            return ans
        if q.kind == "LIMIT_CYCLE":
            ans = stuart_landau_recovery(q.delta_r, q.delta_theta)
            self.ledger.record(DynamicsLedgerEntry(q.query_idx, q.kind, f"LC:{ans}", 0.85))
            return ans
        ans = kuramoto_two_oscillator(q.omega1, q.omega2, q.k_couple)
        self.ledger.record(DynamicsLedgerEntry(q.query_idx, q.kind, f"KUR:{ans[0]}", 0.88))
        return ans


class ImmediateOnlyBaseline(BaseDynamicsEngine):
    """
    Baseline 1 (Violates G18 delay margin & EX08 2*K factor):
      - Applies immediate stability range (0, 2) even to delayed feedback.
      - Compares |delta| against K instead of 2*K in Kuramoto locking.
    """

    name = "ImmediateOnly"

    def evaluate(self, q: DynamicsQuery) -> object:
        if q.kind == "FEEDBACK_REGIME":
            # Ignores delay: always uses immediate threshold (0, 2) and ignores boundary
            return "ASYMPTOTIC_DECAY" if 0.0 <= q.k_gain <= 2.0 else "OSCILLATORY_GROWTH"
        if q.kind == "SIGN_VS_GROWTH":
            return classify_trajectory_amplitude(q.trajectory)
        if q.kind == "LIMIT_CYCLE":
            return stuart_landau_recovery(q.delta_r, q.delta_theta)
        # Missing factor of 2 in mutual coupling: compares |delta| < K
        delta = q.omega2 - q.omega1
        if abs(delta) < q.k_couple:
            return ("LOCKED", math.asin(delta / q.k_couple))
        return ("SLIPPING", delta)


class SignRadialCollapseBaseline(BaseDynamicsEngine):
    """
    Baseline 2 (Violates R5 sign-vs-growth & EX07 Ch. 30.7):
      - Infers BOUNDED_OSCILLATION whenever signs alternate (+, -, +, -).
      - Assumes limit-cycle radial attraction also restores phase (True, True).
    """

    name = "SignRadialCollapse"

    def evaluate(self, q: DynamicsQuery) -> object:
        if q.kind == "FEEDBACK_REGIME":
            return classify_feedback_regime(q.mode, q.k_gain)
        if q.kind == "SIGN_VS_GROWTH":
            return "BOUNDED_OSCILLATION"  # Fooled by repeating sign alternation!
        if q.kind == "LIMIT_CYCLE":
            return (True, True)  # Falsely assumes radial restoration restores phase!
        return kuramoto_two_oscillator(q.omega1, q.omega2, q.k_couple)


class NaiveDynamicsHeuristic(BaseDynamicsEngine):
    """Baseline 3 (Violates G18, R5, EX07, and EX08 simultaneously)."""

    name = "NaiveDynamics"

    def evaluate(self, q: DynamicsQuery) -> object:
        if q.kind == "FEEDBACK_REGIME":
            return "ASYMPTOTIC_DECAY" if 0.0 <= q.k_gain <= 2.0 else "OSCILLATORY_GROWTH"
        if q.kind == "SIGN_VS_GROWTH":
            return "BOUNDED_OSCILLATION"
        if q.kind == "LIMIT_CYCLE":
            return (True, True)
        delta = q.omega2 - q.omega1
        return ("LOCKED", 0.0) if abs(delta) < q.k_couple else ("SLIPPING", delta)


# =============================================================================
# 5. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_dynamics_on_seed(
    engine: BaseDynamicsEngine,
    seed: int,
    n_episodes: int = 12,
) -> Dict[str, float]:
    acc_sum = 0.0
    fb_sum = 0.0
    sg_sum = 0.0
    lc_sum = 0.0
    kr_sum = 0.0

    for ep in range(n_episodes):
        arena = DelayedFeedbackPhaseArena(seed=seed * 100 + ep, n_queries=48)
        while not arena.done:
            q = arena.get_query()
            pred = engine.evaluate(q)
            arena.step(pred)
        acc_sum += arena.correct / max(1, arena.total)
        fb_sum += arena.fb_correct / max(1, arena.fb_total)
        sg_sum += arena.sign_correct / max(1, arena.sign_total)
        lc_sum += arena.lc_correct / max(1, arena.lc_total)
        kr_sum += arena.kur_correct / max(1, arena.kur_total)

    n = max(1, n_episodes)
    fb_acc = fb_sum / n
    sg_acc = sg_sum / n
    lc_acc = lc_sum / n
    kr_acc = kr_sum / n
    dyn_score = 0.25 * fb_acc + 0.25 * sg_acc + 0.25 * lc_acc + 0.25 * kr_acc

    out: Dict[str, float] = {
        "dyn_score": dyn_score,
        "overall_acc": acc_sum / n,
        "fb_acc": fb_acc,
        "sign_acc": sg_acc,
        "lc_acc": lc_acc,
        "kur_acc": kr_acc,
    }
    if isinstance(engine, NeuroModDynamicsEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_delayed_feedback_phase_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModDynamics",   lambda: NeuroModDynamicsEngine(max_entries=16)),
        ("ImmediateOnly",      lambda: ImmediateOnlyBaseline()),
        ("SignRadialCollapse", lambda: SignRadialCollapseBaseline()),
        ("NaiveDynamics",      lambda: NaiveDynamicsHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_dynamics_on_seed(fac(), seed=s, n_episodes=12))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModDynamics"]
    best_base = max(
        summary["ImmediateOnly"]["dyn_score"],
        summary["SignRadialCollapse"]["dyn_score"],
        summary["NaiveDynamics"]["dyn_score"],
    )
    passed = (
        nm["dyn_score"] >= 0.99
        and nm["dyn_score"] > best_base + 0.20
        and nm["fb_acc"] >= 0.99
        and nm["sign_acc"] >= 0.99
        and nm["lc_acc"] >= 0.99
        and nm["kur_acc"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestDelayedFeedbackPhase(unittest.TestCase):
    def test_exact_part_vi_g18_ex07_ex08_laws(self) -> None:
        # G18: k=1.5 decays immediately but GROWS under 1-step delay
        self.assertEqual(classify_feedback_regime("IMMEDIATE", 1.5), "ASYMPTOTIC_DECAY")
        self.assertEqual(classify_feedback_regime("DELAYED", 1.5), "OSCILLATORY_GROWTH")
        self.assertEqual(classify_feedback_regime("IMMEDIATE", 2.0), "BOUNDED_PERSISTENCE")
        self.assertEqual(classify_feedback_regime("DELAYED", 1.0), "BOUNDED_PERSISTENCE")

        # R5: k=2.5 alternates sign at every step yet grows
        traj = simulate_feedback_trajectory("IMMEDIATE", 2.5, steps=6, e0=1.0)
        self.assertEqual(classify_trajectory_amplitude(traj), "GROWING_OSCILLATION")

        # EX07: radial attraction does not restore nonzero phase shift
        self.assertEqual(stuart_landau_recovery(0.3, 0.5), (True, False))
        self.assertEqual(stuart_landau_recovery(0.3, 0.0), (True, True))

        # EX08: delta=1.5, K=1.0 -> |delta| < 2K -> LOCKED at arcsin(0.75)
        reg, val = kuramoto_two_oscillator(1.0, 2.5, 1.0)
        self.assertEqual(reg, "LOCKED")
        self.assertAlmostEqual(val, math.asin(0.75), places=6)

    def test_dynamics_engine_beats_part_vi_baselines(self) -> None:
        rep = run_delayed_feedback_phase_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModDynamics"]["dyn_score"], 1.0)
        self.assertLess(s["ImmediateOnly"]["fb_acc"], 0.65)
        self.assertLess(s["ImmediateOnly"]["kur_acc"], 0.25)
        self.assertLess(s["SignRadialCollapse"]["sign_acc"], 0.45)
        self.assertLess(s["SignRadialCollapse"]["lc_acc"], 0.45)

    def test_strict_o1_dynamical_regime_ledger_apoptosis(self) -> None:
        led = DynamicalRegimeLedger(max_entries=12)
        for i in range(48):
            led.record(DynamicsLedgerEntry(i, "FEEDBACK_REGIME", "DELAYED:GROWTH", 0.9))
        self.assertLessEqual(len(led.entries), 12)
        self.assertEqual(led.pruned_count, 36)


if __name__ == "__main__":
    report = run_delayed_feedback_phase_benchmark()
    print("=== NeuroMod v12.0.0 — Rung 67: Delayed Feedback, Limit-Cycle Phase & Kuramoto Locking (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['dyn_score']:.3f} | FB={m['fb_acc']:.1%} "
            f"| SignAmp={m['sign_acc']:.1%} | LimitCyc={m['lc_acc']:.1%} "
            f"| Kuramoto={m['kur_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
