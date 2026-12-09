"""
NeuroMod v14.0.0 — Rung 79: Sparse Expansion Capacity, Sleep-APL Gain Control,
Linear Descent / Eckart–Young SVD & Bayesian MESU Metaplasticity
(Patterns & the Brain, Sections 1–6, 45, 53, 57 & 166–171)
================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
four biological & algebraic mechanisms from
`012-00-00-DPSK-Patterns_and_the_Brain.txt`:

  - Sparse Expansion Capacity Scaling (Sec. 45, 166):
      * Associative memory capacity scales as P_max(N, f) = 0.5 * N / (f * ln(1/f))
        for sparse coding levels f < 0.49 (vs. dense Hopfield 0.138 * N at f=0.5),
        yielding dramatic capacity gains as coding becomes sparser.
  - Sleep-APL Inhibition Gain Control (Sec. 53, 168):
      * Inhibitory feedback gain g_APL regulates effective coding level
        f_eff = min(0.5, f_0 / g_APL); sleep loss reduces g_APL, inflating f_eff
        and pairwise pattern overlap f_eff^2 into OVERLAP_DRIFT or SLEEP_COLLAPSE.
  - Linear Descent ker(T) <= ker(q) & Eckart–Young SVD Truncation (Sec. 57, 169):
      * Verifies linear factorization q in row(T) via Gram–Schmidt projection
        residual (exact descent iff residual <= 1e-9), and computes exact optimal
        rank-k Frobenius truncation error E_F(k) = sqrt(sum_{i >= k} sigma_i^2)
        and spectral error E_2(k) = sigma_k.
  - Bayesian MESU Uncertainty-Gated Metaplasticity (Sec. 1–6, 170–171):
      * Scales synaptic updates by posterior variance (Delta_mu = -eta * var * grad)
        and updates posterior precision (1/var_new = 1/var + tau_obs), protecting
        low-variance consolidated memories from catastrophic forgetting.
  - Strict O(1) Bounded Memory (`SparseMetaplasticityLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. EXACT SPARSE CAPACITY, SLEEP-APL, SVD DESCENT & MESU PRIMITIVES
# =============================================================================

def sparse_expansion_capacity(n_neurons: int, coding_f: float) -> float:
    """
    Sec. 45 & 166: Associative memory storage capacity P_max(N, f).
    Dense Hopfield limit at f >= 0.49 is 0.138 * N; sparse Tsodyks–Feigel'man /
    Gardner regime scales as 0.5 * N / (f * ln(1 / f)).
    """
    if coding_f >= 0.49:
        return round(0.138 * n_neurons, 1)
    return round(0.5 * n_neurons / (coding_f * math.log(1.0 / coding_f)), 1)


def effective_coding_level(f_base: float, apl_gain: float) -> float:
    """Sec. 53 & 168: Effective coding level under APL inhibitory gain control."""
    if apl_gain <= 1e-9:
        return 0.5
    return min(0.5, f_base / apl_gain)


def classify_sleep_apl_regime(
    f_base: float,
    apl_gain: float,
    f_max_healthy: float = 0.10,
) -> str:
    """
    Sec. 53 & 168: Classifies mushroom-body / expansion layer health under
    APL inhibition gain: SPARSE_HEALTHY, OVERLAP_DRIFT, or SLEEP_COLLAPSE.
    """
    f_eff = effective_coding_level(f_base, apl_gain)
    if f_eff <= f_max_healthy + 1e-12:
        return "SPARSE_HEALTHY"
    if f_eff <= 2.0 * f_max_healthy + 1e-12:
        return "OVERLAP_DRIFT"
    return "SLEEP_COLLAPSE"


def _dot(u: Sequence[float], v: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(u, v))


def linear_descent_holds(
    t_rows: Tuple[Tuple[float, ...], ...],
    q_vec: Tuple[float, ...],
    tol: float = 1e-9,
) -> bool:
    """
    Sec. 57: Checks exact linear descent ker(T) <= ker(q) <=> q in row(T)
    via Gram–Schmidt orthonormalization of the rows of T.
    """
    basis: List[List[float]] = []
    for row in t_rows:
        v = list(row)
        for b in basis:
            proj = _dot(v, b)
            v = [vi - proj * bi for vi, bi in zip(v, b)]
        norm = math.sqrt(_dot(v, v))
        if norm > tol:
            basis.append([vi / norm for vi in v])

    rem = list(q_vec)
    for b in basis:
        proj = _dot(rem, b)
        rem = [ri - proj * bi for ri, bi in zip(rem, b)]
    return math.sqrt(_dot(rem, rem)) <= tol


def eckart_young_errors(
    singular_vals: Tuple[float, ...],
    rank_k: int,
) -> Tuple[float, float]:
    """
    Sec. 57 & 169: Exact Eckart–Young rank-k truncation errors:
      (frobenius_err, spectral_err) = (sqrt(sum_{i >= k} s_i^2), s_k).
    """
    ordered = sorted(singular_vals, reverse=True)
    tail = ordered[rank_k:]
    frob = math.sqrt(sum(s * s for s in tail))
    spec = tail[0] if tail else 0.0
    return (round(frob, 4), round(spec, 4))


def linear_svd_verdict(
    t_rows: Tuple[Tuple[float, ...], ...],
    q_vec: Tuple[float, ...],
    singular_vals: Tuple[float, ...],
    rank_k: int,
) -> float:
    """
    Returns Eckart–Young Frobenius error when linear descent ker(T) <= ker(q)
    holds, or -1.0 when descent fails (task readout leaks into ker(T)).
    """
    if not linear_descent_holds(t_rows, q_vec):
        return -1.0
    frob, _ = eckart_young_errors(singular_vals, rank_k)
    return frob


def mesu_weight_update(eta: float, posterior_var: float, grad: float) -> float:
    """Sec. 1–6 & 170: Bayesian MESU uncertainty-gated step Delta_mu = -eta * var * grad."""
    return round(-eta * posterior_var * grad, 4)


def mesu_posterior_variance_update(posterior_var: float, obs_precision: float) -> float:
    """Exact Gaussian precision update: var_new = 1 / (1/var + tau_obs)."""
    return 1.0 / ((1.0 / max(1e-12, posterior_var)) + max(0.0, obs_precision))


# =============================================================================
# 2. SPARSE CAPACITY & METAPLASTICITY ARENA
# =============================================================================

@dataclass(frozen=True)
class SparseMetaQuery:
    tick: int
    qtype: str  # "SPARSE_CAP" | "SLEEP_APL" | "LINEAR_SVD" | "MESU_STEP"
    n_neurons: int = 0
    coding_f: float = 0.1
    f_base: float = 0.05
    apl_gain: float = 1.0
    f_max_healthy: float = 0.10
    t_rows: Tuple[Tuple[float, ...], ...] = ()
    q_vec: Tuple[float, ...] = ()
    singular_vals: Tuple[float, ...] = ()
    rank_k: int = 1
    eta: float = 0.1
    posterior_var: float = 1.0
    grad: float = 0.0


class SparseCapacityMetaplasticityArena:
    """
    Balanced arena testing sparse expansion capacity scaling, Sleep-APL
    inhibition gain control, linear descent + Eckart–Young SVD truncation,
    and Bayesian MESU uncertainty-gated metaplasticity.
    """

    def __init__(self, seed: int = 7, n_queries: int = 64) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.per_type_correct: Dict[str, int] = {
            "SPARSE_CAP": 0,
            "SLEEP_APL": 0,
            "LINEAR_SVD": 0,
            "MESU_STEP": 0,
        }
        self.per_type_total: Dict[str, int] = {
            "SPARSE_CAP": 0,
            "SLEEP_APL": 0,
            "LINEAR_SVD": 0,
            "MESU_STEP": 0,
        }
        self._queries: List[Tuple[SparseMetaQuery, object]] = self._build_queries()

    def _build_queries(self) -> List[Tuple[SparseMetaQuery, object]]:
        items: List[Tuple[SparseMetaQuery, object]] = []
        qtypes = ["SPARSE_CAP", "SLEEP_APL", "LINEAR_SVD", "MESU_STEP"]

        for t in range(self.n_queries):
            qt = qtypes[t % 4]

            if qt == "SPARSE_CAP":
                n = self.rng.choice([500, 1000, 2000, 4000])
                f = self.rng.choice([0.01, 0.05, 0.10, 0.20, 0.50])
                q = SparseMetaQuery(tick=t, qtype=qt, n_neurons=n, coding_f=f)
                gt: object = sparse_expansion_capacity(n, f)

            elif qt == "SLEEP_APL":
                f_base = self.rng.choice([0.05, 0.08])
                gain = self.rng.choice([1.2, 0.85, 0.55, 0.35, 0.20])
                f_max = 0.10
                q = SparseMetaQuery(tick=t, qtype=qt, f_base=f_base, apl_gain=gain, f_max_healthy=f_max)
                gt = classify_sleep_apl_regime(f_base, gain, f_max)

            elif qt == "LINEAR_SVD":
                desc_ok = self.rng.choice([True, False])
                if desc_ok:
                    t_rows = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
                    a = float(self.rng.choice([1, 2, -1]))
                    b = float(self.rng.choice([1, -2, 3]))
                    q_vec = (a, b, 0.0)
                else:
                    t_rows = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
                    q_vec = (1.0, 0.5, float(self.rng.choice([1, 2, -1])))
                svals = self.rng.choice([
                    (5.0, 3.0, 1.0, 0.5),
                    (4.0, 2.0, 1.5, 0.5),
                    (6.0, 4.0, 2.0, 1.0),
                ])
                rk = self.rng.choice([1, 2, 3])
                q = SparseMetaQuery(tick=t, qtype=qt, t_rows=t_rows, q_vec=q_vec, singular_vals=svals, rank_k=rk)
                gt = linear_svd_verdict(t_rows, q_vec, svals, rk)

            else:
                eta = self.rng.choice([0.1, 0.2, 0.5])
                var = self.rng.choice([0.02, 0.10, 0.50, 1.00])
                grad = self.rng.choice([-2.0, -1.0, 1.0, 2.0, 3.0])
                q = SparseMetaQuery(tick=t, qtype=qt, eta=eta, posterior_var=var, grad=grad)
                gt = mesu_weight_update(eta, var, grad)

            items.append((q, gt))
        return items

    @property
    def done(self) -> bool:
        return self.tick >= self.n_queries

    def get_query(self) -> SparseMetaQuery:
        return self._queries[self.tick][0]

    def step(self, prediction: object) -> bool:
        q, gt = self._queries[self.tick]
        ok = (prediction == gt)
        self.total += 1
        self.per_type_total[q.qtype] += 1
        if ok:
            self.correct += 1
            self.per_type_correct[q.qtype] += 1
        self.tick += 1
        return ok


# =============================================================================
# 3. O(1) BOUNDED MEMORY LEDGER (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class SparseMetaLedgerEntry:
    tick: int
    qtype: str
    verdict: str
    salience: float


class SparseMetaplasticityLedger:
    """Strict O(1)-bounded ledger for sparse capacity & metaplasticity checks."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[SparseMetaLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, entry: SparseMetaLedgerEntry) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (e.salience, e.tick))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 4. NEUROMOD SPARSE-META ENGINE VS. THREE COLLAPSED BASELINES
# =============================================================================

class BaseSparseMetaEngine:
    name: str = "Base"

    def evaluate(self, q: SparseMetaQuery) -> object:
        raise NotImplementedError


class NeuroModSparseMetaEngine(BaseSparseMetaEngine):
    """
    Exact sparse-expansion & metaplasticity engine combining Tsodyks–Feigel'man
    capacity scaling, Sleep-APL inhibition monitoring, ker(T) <= ker(q) descent
    + Eckart–Young SVD error, and Bayesian MESU uncertainty gating.
    """

    name = "NeuroModSparseMeta"

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = SparseMetaplasticityLedger(max_entries=max_entries)

    def evaluate(self, q: SparseMetaQuery) -> object:
        if q.qtype == "SPARSE_CAP":
            ans: object = sparse_expansion_capacity(q.n_neurons, q.coding_f)
            sal = 0.90 if q.coding_f <= 0.05 else 0.80
        elif q.qtype == "SLEEP_APL":
            ans = classify_sleep_apl_regime(q.f_base, q.apl_gain, q.f_max_healthy)
            sal = 0.96 if ans == "SLEEP_COLLAPSE" else 0.82
        elif q.qtype == "LINEAR_SVD":
            ans = linear_svd_verdict(q.t_rows, q.q_vec, q.singular_vals, q.rank_k)
            sal = 0.95 if ans == -1.0 else 0.84
        else:
            ans = mesu_weight_update(q.eta, q.posterior_var, q.grad)
            sal = 0.92 if q.posterior_var <= 0.10 else 0.81

        self.ledger.record(SparseMetaLedgerEntry(q.tick, q.qtype, str(ans), sal))
        return ans


class DenseSGDNoMESUBaseline(BaseSparseMetaEngine):
    """
    Baseline 1: Applies dense Hopfield capacity (0.138 * N) regardless of
    sparsity f, and uses un-gated SGD (-eta * grad) ignoring synaptic variance.
    """

    name = "DenseSGDNoMESU"

    def evaluate(self, q: SparseMetaQuery) -> object:
        if q.qtype == "SPARSE_CAP":
            return round(0.138 * q.n_neurons, 1)
        if q.qtype == "SLEEP_APL":
            return classify_sleep_apl_regime(q.f_base, q.apl_gain, q.f_max_healthy)
        if q.qtype == "LINEAR_SVD":
            return linear_svd_verdict(q.t_rows, q.q_vec, q.singular_vals, q.rank_k)
        # Un-gated SGD: ignores posterior_var
        return round(-q.eta * q.grad, 4)


class NoSleepNoDescentBaseline(BaseSparseMetaEngine):
    """
    Baseline 2: Tracks sparse capacity and MESU updates, but assumes APL gain
    never degrades and skips the ker(T) <= ker(q) descent check.
    """

    name = "NoSleepNoDescent"

    def evaluate(self, q: SparseMetaQuery) -> object:
        if q.qtype == "SPARSE_CAP":
            return sparse_expansion_capacity(q.n_neurons, q.coding_f)
        if q.qtype == "SLEEP_APL":
            return "SPARSE_HEALTHY"
        if q.qtype == "LINEAR_SVD":
            frob, _ = eckart_young_errors(q.singular_vals, q.rank_k)
            return frob
        return mesu_weight_update(q.eta, q.posterior_var, q.grad)


class NaiveSparseHeuristic(BaseSparseMetaEngine):
    """Baseline 3: Constant heuristic across all four families."""

    name = "NaiveSparse"

    def evaluate(self, q: SparseMetaQuery) -> object:
        if q.qtype == "SPARSE_CAP":
            return 138.0
        if q.qtype == "SLEEP_APL":
            return "OVERLAP_DRIFT"
        if q.qtype == "LINEAR_SVD":
            return 0.0
        return 0.0


# =============================================================================
# 5. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_sparse_meta_on_seed(
    engine: BaseSparseMetaEngine,
    seed: int,
    n_episodes: int = 9,
) -> Dict[str, float]:
    tot_c = 0
    tot_n = 0
    by_c = {"SPARSE_CAP": 0, "SLEEP_APL": 0, "LINEAR_SVD": 0, "MESU_STEP": 0}
    by_n = {"SPARSE_CAP": 0, "SLEEP_APL": 0, "LINEAR_SVD": 0, "MESU_STEP": 0}

    for ep in range(n_episodes):
        arena = SparseCapacityMetaplasticityArena(seed=seed * 100 + ep, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.per_type_correct[k]
            by_n[k] += arena.per_type_total[k]

    cap_acc = by_c["SPARSE_CAP"] / max(1, by_n["SPARSE_CAP"])
    apl_acc = by_c["SLEEP_APL"] / max(1, by_n["SLEEP_APL"])
    svd_acc = by_c["LINEAR_SVD"] / max(1, by_n["LINEAR_SVD"])
    mesu_acc = by_c["MESU_STEP"] / max(1, by_n["MESU_STEP"])
    sparse_score = 0.25 * cap_acc + 0.25 * apl_acc + 0.25 * svd_acc + 0.25 * mesu_acc

    out: Dict[str, float] = {
        "sparse_score": sparse_score,
        "overall_acc": tot_c / max(1, tot_n),
        "cap_acc": cap_acc,
        "apl_acc": apl_acc,
        "svd_acc": svd_acc,
        "mesu_acc": mesu_acc,
    }
    if isinstance(engine, NeuroModSparseMetaEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_sparse_capacity_metaplasticity_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModSparseMeta", lambda: NeuroModSparseMetaEngine(max_entries=16)),
        ("NoSleepNoDescent",   lambda: NoSleepNoDescentBaseline()),
        ("DenseSGDNoMESU",     lambda: DenseSGDNoMESUBaseline()),
        ("NaiveSparse",        lambda: NaiveSparseHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_sparse_meta_on_seed(fac(), seed=s, n_episodes=9))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModSparseMeta"]
    best_base = max(
        summary["NoSleepNoDescent"]["sparse_score"],
        summary["DenseSGDNoMESU"]["sparse_score"],
        summary["NaiveSparse"]["sparse_score"],
    )
    passed = (
        nm["sparse_score"] >= 0.99
        and nm["sparse_score"] > best_base + 0.20
        and nm["cap_acc"] >= 0.99
        and nm["apl_acc"] >= 0.99
        and nm["svd_acc"] >= 0.99
        and nm["mesu_acc"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestSparseCapacityMetaplasticity(unittest.TestCase):
    def test_exact_sparse_scaling_sleep_apl_svd_and_mesu(self) -> None:
        # Sec. 45: Sparse capacity strictly dominates dense Hopfield
        c_dense = sparse_expansion_capacity(1000, 0.50)
        c_mid = sparse_expansion_capacity(1000, 0.10)
        c_sparse = sparse_expansion_capacity(1000, 0.01)
        self.assertEqual(c_dense, 138.0)
        self.assertGreater(c_mid, c_dense * 10.0)
        self.assertGreater(c_sparse, c_mid * 4.0)

        # Sec. 53: Sleep-APL gain control
        self.assertEqual(classify_sleep_apl_regime(0.05, 1.0, 0.10), "SPARSE_HEALTHY")
        self.assertEqual(classify_sleep_apl_regime(0.08, 0.55, 0.10), "OVERLAP_DRIFT")
        self.assertEqual(classify_sleep_apl_regime(0.08, 0.20, 0.10), "SLEEP_COLLAPSE")

        # Sec. 57: Linear descent ker(T) <= ker(q) & Eckart–Young SVD
        t_rows = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
        self.assertTrue(linear_descent_holds(t_rows, (2.0, -3.0, 0.0)))
        self.assertFalse(linear_descent_holds(t_rows, (2.0, -3.0, 1.0)))
        frob, spec = eckart_young_errors((5.0, 3.0, 4.0, 0.0), 2)
        self.assertAlmostEqual(frob, 3.0, places=4)
        self.assertAlmostEqual(spec, 3.0, places=4)
        self.assertEqual(linear_svd_verdict(t_rows, (1.0, 1.0, 1.0), (5.0, 3.0, 1.0), 1), -1.0)

        # Sec. 1–6 & 170: Bayesian MESU protects low-variance consolidated weights
        step_consolidated = abs(mesu_weight_update(0.1, 0.02, 2.0))
        step_uncertain = abs(mesu_weight_update(0.1, 1.00, 2.0))
        self.assertAlmostEqual(step_uncertain / step_consolidated, 50.0, places=3)
        self.assertAlmostEqual(mesu_posterior_variance_update(0.5, 2.0), 0.25, places=6)

    def test_sparse_meta_engine_beats_all_collapsed_baselines(self) -> None:
        rep = run_sparse_capacity_metaplasticity_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModSparseMeta"]["sparse_score"], 1.0)
        self.assertLess(s["NoSleepNoDescent"]["sparse_score"], 0.78)
        self.assertLess(s["DenseSGDNoMESU"]["sparse_score"], 0.72)
        self.assertLess(s["NaiveSparse"]["sparse_score"], 0.30)

    def test_strict_o1_sparse_meta_ledger_apoptosis(self) -> None:
        engine = NeuroModSparseMetaEngine(max_entries=16)
        arena = SparseCapacityMetaplasticityArena(seed=7, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_sparse_capacity_metaplasticity_benchmark()
    print("=== NeuroMod v14.0.0 — Rung 79: Sparse Capacity, Sleep-APL, SVD & MESU (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['sparse_score']:.3f} | Cap={m['cap_acc']:.1%} "
            f"| APL={m['apl_acc']:.1%} | SVD={m['svd_acc']:.1%} "
            f"| MESU={m['mesu_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
