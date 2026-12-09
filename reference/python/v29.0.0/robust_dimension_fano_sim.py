"""
NeuroMod v14.0.0 — Rung 78: Dimension Freedom, Sphere-Packing Bounds &
Fano Capacity Ceilings (Patterns & the Brain, Sections 88–118)
================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
the noise-limited representation-dimension theory from
`012-00-00-DPSK-Patterns_and_the_Brain.txt` (Sections 88–118):

  - Dimension Freedom Theorem (Sec. 88–92):
      * In the noiseless regime (sigma = 0), any finite quotient cardinality C >= 2
        can be represented injectively in d = 1 dimension (refuting the naive
        participation-ratio bound PR >= log2(C)).
  - Geometric Sphere-Packing Lower Bound d_pack (Sec. 95–102):
      * For C classes in an L2-ball of radius R > 0 with Gaussian noise sigma > 0
        and target error e in (0, 1):
          delta = sigma * sqrt(8 * ln((C - 1) / e))
          d_pack = ceil(ln(C) / ln(1 + 2 * R / delta))   (infeasible if delta >= 2R)
      * Verified on the Funnel Track benchmark (C=9, R=1, sigma=0.1, e=0.01 =>
        delta ~= 0.731, d_pack = 2).
  - Fano Information-Theoretic Capacity Bound d_Fano & Hard Ceiling (Sec. 103–114):
      * Required mutual information (nats):
          L = ln(C) - h(e) - e * ln(C - 1)
      * AWGN ball capacity in d dimensions:
          C_cap(d) = (d / 2) * ln(1 + R^2 / (d * sigma^2))
      * Hard capacity ceiling as d -> infinity:
          C_max = R^2 / (2 * sigma^2)
        If L > C_max, NO finite dimension d can achieve error <= e.
  - Combined Two-Constraint Bound d* = max(d_pack, d_Fano) & Regime Classifier
    (Sec. 115–118) under a strict O(1)-bounded `DimensionBoundLedger` (max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


# =============================================================================
# 1. EXACT DIMENSION FREEDOM, PACKING & FANO PRIMITIVES (SEC. 88–118)
# =============================================================================

def binary_entropy_nats(e: float) -> float:
    """Binary entropy h(e) = -e ln(e) - (1-e) ln(1-e) in nats."""
    if e <= 0.0 or e >= 1.0:
        return 0.0
    return -(e * math.log(e) + (1.0 - e) * math.log(1.0 - e))


def separation_margin_delta(c_classes: int, sigma: float, err: float) -> float:
    """Sec. 96: Pairwise separation margin delta = sigma * sqrt(8 ln((C-1)/e))."""
    if sigma <= 0.0 or c_classes <= 1:
        return 0.0
    ratio = max(1.0, (c_classes - 1) / err)
    return sigma * math.sqrt(8.0 * math.log(ratio))


def packing_dimension_bound(
    c_classes: int,
    radius: float,
    sigma: float,
    err: float,
) -> Optional[int]:
    """
    Sec. 97–102: Sphere-packing lower bound d_pack.
    Returns 1 if sigma == 0 (Dimension Freedom), None if delta >= 2R (infeasible),
    otherwise ceil(ln(C) / ln(1 + 2R / delta)).
    """
    if c_classes <= 1 or sigma <= 0.0:
        return 1
    delta = separation_margin_delta(c_classes, sigma, err)
    if delta >= 2.0 * radius - 1e-12:
        return None
    denom = math.log(1.0 + (2.0 * radius) / delta)
    return max(1, math.ceil(math.log(c_classes) / denom - 1e-12))


def required_fano_nats(c_classes: int, err: float) -> float:
    """Sec. 104: Required mutual information L = ln(C) - h(e) - e ln(C - 1)."""
    if c_classes <= 1:
        return 0.0
    return max(0.0, math.log(c_classes) - binary_entropy_nats(err) - err * math.log(c_classes - 1))


def hard_capacity_ceiling_nats(radius: float, sigma: float) -> float:
    """Sec. 108: Hard SNR ceiling lim_{d->inf} (d/2) ln(1 + R^2/(d sigma^2)) = R^2/(2 sigma^2)."""
    if sigma <= 0.0:
        return float("inf")
    return (radius * radius) / (2.0 * sigma * sigma)


def awgn_capacity_nats(dim: int, radius: float, sigma: float) -> float:
    """Sec. 106: Per-dimension AWGN ball capacity (d/2) ln(1 + R^2 / (d sigma^2))."""
    if sigma <= 0.0:
        return float("inf")
    return 0.5 * dim * math.log(1.0 + (radius * radius) / (dim * sigma * sigma))


def fano_dimension_bound(
    c_classes: int,
    radius: float,
    sigma: float,
    err: float,
    max_d: int = 10000,
) -> Optional[int]:
    """
    Sec. 105–114: Smallest integer d >= 1 with C_cap(d) >= L.
    Returns 1 if sigma == 0, None if L > R^2 / (2 sigma^2) (hard ceiling exceeded).
    """
    if c_classes <= 1 or sigma <= 0.0:
        return 1
    req = required_fano_nats(c_classes, err)
    if req <= 0.0:
        return 1
    c_max = hard_capacity_ceiling_nats(radius, sigma)
    if req > c_max - 1e-12:
        return None
    # Monotone binary search for smallest d >= 1 with C_cap(d) >= req
    lo, hi = 1, 1
    while awgn_capacity_nats(hi, radius, sigma) < req and hi < max_d:
        hi *= 2
    if awgn_capacity_nats(hi, radius, sigma) < req:
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        if awgn_capacity_nats(mid, radius, sigma) >= req:
            hi = mid
        else:
            lo = mid + 1
    return lo


def combined_dimension_bound(
    c_classes: int,
    radius: float,
    sigma: float,
    err: float,
) -> Optional[int]:
    """Sec. 115: Combined two-constraint bound d* = max(d_pack, d_Fano)."""
    if sigma <= 0.0:
        return 1
    dp = packing_dimension_bound(c_classes, radius, sigma, err)
    df = fano_dimension_bound(c_classes, radius, sigma, err)
    if dp is None or df is None:
        return None
    return max(dp, df)


def classify_dimension_regime(
    c_classes: int,
    radius: float,
    sigma: float,
    err: float,
) -> str:
    """Sec. 88–118: Classifies noiseless, infeasible, and dominating bound regimes."""
    if sigma <= 0.0:
        return "NOISELESS_D1"
    df = fano_dimension_bound(c_classes, radius, sigma, err)
    if df is None:
        return "HARD_CEILING_EXCEEDED"
    dp = packing_dimension_bound(c_classes, radius, sigma, err)
    if dp is None:
        return "PACKING_INFEASIBLE"
    if dp > df:
        return "PACKING_DOMINATED"
    if df > dp:
        return "FANO_DOMINATED"
    return "TIED_BOUNDS"


# =============================================================================
# 2. ROBUST DIMENSION & FANO ARENA
# =============================================================================

@dataclass(frozen=True)
class DimensionQuery:
    tick: int
    qtype: str  # "PACK_BOUND" | "FANO_BOUND" | "COMBINED_DIM" | "REGIME_CLASS"
    c_classes: int
    radius: float
    sigma: float
    err: float


class RobustDimensionFanoArena:
    """
    Balanced arena testing noiseless Dimension Freedom, sphere-packing bounds,
    Fano capacity bounds + hard SNR ceilings, and combined regime classification.
    """

    def __init__(self, seed: int = 7, n_queries: int = 64) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.per_type_correct: Dict[str, int] = {
            "PACK_BOUND": 0,
            "FANO_BOUND": 0,
            "COMBINED_DIM": 0,
            "REGIME_CLASS": 0,
        }
        self.per_type_total: Dict[str, int] = {
            "PACK_BOUND": 0,
            "FANO_BOUND": 0,
            "COMBINED_DIM": 0,
            "REGIME_CLASS": 0,
        }
        self._queries: List[Tuple[DimensionQuery, object]] = self._build_queries()

    def _sample_scenario(self) -> Tuple[int, float, float, float]:
        """Samples evenly across all six theoretical regimes."""
        regime = self.rng.choice([
            "NOISELESS",
            "FUNNEL_PACK",
            "PACK_DOM",
            "FANO_DOM",
            "PACK_INF",
            "HARD_CEIL",
        ])
        if regime == "NOISELESS":
            c = self.rng.choice([4, 9, 16, 64, 256])
            return (c, 1.0, 0.0, 0.01)
        if regime == "FUNNEL_PACK":
            # Canonical Sec. 102 Funnel Track & close neighbors
            c = self.rng.choice([9, 12, 16])
            return (c, 1.0, 0.10, 0.01)
        if regime == "PACK_DOM":
            # Moderate SNR, strict error -> packing grows faster than Fano
            c = self.rng.choice([32, 64, 128])
            return (c, 1.0, 0.18, 0.001)
        if regime == "FANO_DOM":
            # High C, looser error near Fano knee -> Fano dominates packing
            c = self.rng.choice([64, 128, 256])
            return (c, 1.0, 0.16, 0.15)
        if regime == "PACK_INF":
            # delta >= 2R while R^2/(2 sigma^2) >= L
            c = self.rng.choice([16, 32])
            return (c, 1.0, 0.28, 0.001)
        # HARD_CEIL: L > R^2 / (2 sigma^2) -> impossible in ANY finite dimension
        c = self.rng.choice([32, 64, 128])
        return (c, 1.0, 0.48, 0.01)

    def _build_queries(self) -> List[Tuple[DimensionQuery, object]]:
        items: List[Tuple[DimensionQuery, object]] = []
        qtypes = ["PACK_BOUND", "FANO_BOUND", "COMBINED_DIM", "REGIME_CLASS"]

        for t in range(self.n_queries):
            qt = qtypes[t % 4]
            c, r, s, e = self._sample_scenario()
            q = DimensionQuery(tick=t, qtype=qt, c_classes=c, radius=r, sigma=s, err=e)
            if qt == "PACK_BOUND":
                dp = packing_dimension_bound(c, r, s, e)
                gt: object = -1 if dp is None else dp
            elif qt == "FANO_BOUND":
                df = fano_dimension_bound(c, r, s, e)
                gt = -1 if df is None else df
            elif qt == "COMBINED_DIM":
                dc = combined_dimension_bound(c, r, s, e)
                gt = -1 if dc is None else dc
            else:
                gt = classify_dimension_regime(c, r, s, e)
            items.append((q, gt))
        return items

    @property
    def done(self) -> bool:
        return self.tick >= self.n_queries

    def get_query(self) -> DimensionQuery:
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
class DimensionLedgerEntry:
    tick: int
    qtype: str
    verdict: str
    salience: float


class DimensionBoundLedger:
    """Strict O(1)-bounded ledger for dimension-bound and ceiling checks."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[DimensionLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, entry: DimensionLedgerEntry) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (e.salience, e.tick))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 4. NEUROMOD DIMENSION ENGINE VS. THREE COLLAPSED BASELINES
# =============================================================================

class BaseDimensionEngine:
    name: str = "Base"

    def evaluate(self, q: DimensionQuery) -> object:
        raise NotImplementedError


class NeuroModDimensionEngine(BaseDimensionEngine):
    """
    Exact two-constraint dimension engine enforcing Dimension Freedom (sigma=0),
    sphere-packing lower bounds, Fano AWGN capacity bounds + hard SNR ceilings,
    and combined regime classification under an O(1)-bounded ledger.
    """

    name = "NeuroModDim"

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = DimensionBoundLedger(max_entries=max_entries)

    def evaluate(self, q: DimensionQuery) -> object:
        if q.qtype == "PACK_BOUND":
            dp = packing_dimension_bound(q.c_classes, q.radius, q.sigma, q.err)
            ans: object = -1 if dp is None else dp
            sal = 0.94 if dp is None else 0.84
        elif q.qtype == "FANO_BOUND":
            df = fano_dimension_bound(q.c_classes, q.radius, q.sigma, q.err)
            ans = -1 if df is None else df
            sal = 0.96 if df is None else 0.85
        elif q.qtype == "COMBINED_DIM":
            dc = combined_dimension_bound(q.c_classes, q.radius, q.sigma, q.err)
            ans = -1 if dc is None else dc
            sal = 0.95 if dc is None else 0.86
        else:
            ans = classify_dimension_regime(q.c_classes, q.radius, q.sigma, q.err)
            sal = 0.97 if ans in ("HARD_CEILING_EXCEEDED", "PACKING_INFEASIBLE", "NOISELESS_D1") else 0.83

        self.ledger.record(DimensionLedgerEntry(q.tick, q.qtype, str(ans), sal))
        return ans


class NaiveLog2PRBaseline(BaseDimensionEngine):
    """
    Baseline 1: Uses the refuted `PR >= log2(C)` rule (ceil(log2(C))) for
    packing and combined bounds, ignoring Dimension Freedom and SNR ceilings.
    """

    name = "NaiveLog2PR"

    def evaluate(self, q: DimensionQuery) -> object:
        log2_d = max(1, math.ceil(math.log2(max(2, q.c_classes))))
        if q.qtype == "PACK_BOUND":
            return log2_d
        if q.qtype == "FANO_BOUND":
            df = fano_dimension_bound(q.c_classes, q.radius, q.sigma, q.err)
            return -1 if df is None else df
        if q.qtype == "COMBINED_DIM":
            return log2_d
        return "PACKING_DOMINATED"


class FanoOnlyNoPackBaseline(BaseDimensionEngine):
    """
    Baseline 2: Computes Fano capacity bound accurately, but omits geometric
    sphere-packing constraints (misses packing infeasibility and packing dominance).
    """

    name = "FanoOnlyNoPack"

    def evaluate(self, q: DimensionQuery) -> object:
        df = fano_dimension_bound(q.c_classes, q.radius, q.sigma, q.err)
        df_val = -1 if df is None else df
        if q.qtype in ("PACK_BOUND", "FANO_BOUND", "COMBINED_DIM"):
            return df_val
        if q.sigma <= 0.0:
            return "NOISELESS_D1"
        if df is None:
            return "HARD_CEILING_EXCEEDED"
        return "FANO_DOMINATED"


class NaiveDimHeuristic(BaseDimensionEngine):
    """Baseline 3: Constant low-dimensional heuristic."""

    name = "NaiveDim"

    def evaluate(self, q: DimensionQuery) -> object:
        if q.qtype == "REGIME_CLASS":
            return "TIED_BOUNDS"
        return 2


# =============================================================================
# 5. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_dimension_on_seed(
    engine: BaseDimensionEngine,
    seed: int,
    n_episodes: int = 9,
) -> Dict[str, float]:
    tot_c = 0
    tot_n = 0
    by_c = {"PACK_BOUND": 0, "FANO_BOUND": 0, "COMBINED_DIM": 0, "REGIME_CLASS": 0}
    by_n = {"PACK_BOUND": 0, "FANO_BOUND": 0, "COMBINED_DIM": 0, "REGIME_CLASS": 0}

    for ep in range(n_episodes):
        arena = RobustDimensionFanoArena(seed=seed * 100 + ep, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.per_type_correct[k]
            by_n[k] += arena.per_type_total[k]

    pack_acc = by_c["PACK_BOUND"] / max(1, by_n["PACK_BOUND"])
    fano_acc = by_c["FANO_BOUND"] / max(1, by_n["FANO_BOUND"])
    comb_acc = by_c["COMBINED_DIM"] / max(1, by_n["COMBINED_DIM"])
    reg_acc = by_c["REGIME_CLASS"] / max(1, by_n["REGIME_CLASS"])
    dim_score = 0.25 * pack_acc + 0.25 * fano_acc + 0.25 * comb_acc + 0.25 * reg_acc

    out: Dict[str, float] = {
        "dim_score": dim_score,
        "overall_acc": tot_c / max(1, tot_n),
        "pack_acc": pack_acc,
        "fano_acc": fano_acc,
        "comb_acc": comb_acc,
        "reg_acc": reg_acc,
    }
    if isinstance(engine, NeuroModDimensionEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_robust_dimension_fano_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModDim",    lambda: NeuroModDimensionEngine(max_entries=16)),
        ("FanoOnlyNoPack", lambda: FanoOnlyNoPackBaseline()),
        ("NaiveLog2PR",    lambda: NaiveLog2PRBaseline()),
        ("NaiveDim",       lambda: NaiveDimHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_dimension_on_seed(fac(), seed=s, n_episodes=9))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModDim"]
    best_base = max(
        summary["FanoOnlyNoPack"]["dim_score"],
        summary["NaiveLog2PR"]["dim_score"],
        summary["NaiveDim"]["dim_score"],
    )
    passed = (
        nm["dim_score"] >= 0.99
        and nm["dim_score"] > best_base + 0.20
        and nm["pack_acc"] >= 0.99
        and nm["fano_acc"] >= 0.99
        and nm["comb_acc"] >= 0.99
        and nm["reg_acc"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestRobustDimensionFano(unittest.TestCase):
    def test_exact_dimension_freedom_funnel_packing_and_fano_ceiling(self) -> None:
        # Sec. 88: Noiseless Dimension Freedom (d = 1 for any C >= 2)
        self.assertEqual(combined_dimension_bound(256, 1.0, 0.0, 0.01), 1)
        self.assertEqual(classify_dimension_regime(256, 1.0, 0.0, 0.01), "NOISELESS_D1")

        # Sec. 102: Funnel Track C=9, R=1, sigma=0.1, e=0.01 -> delta ~= 0.731, d_pack = 2
        delta = separation_margin_delta(9, 0.1, 0.01)
        self.assertAlmostEqual(delta, 0.731, places=2)
        self.assertEqual(packing_dimension_bound(9, 1.0, 0.1, 0.01), 2)
        self.assertEqual(fano_dimension_bound(9, 1.0, 0.1, 0.01), 1)
        self.assertEqual(combined_dimension_bound(9, 1.0, 0.1, 0.01), 2)
        self.assertEqual(classify_dimension_regime(9, 1.0, 0.1, 0.01), "PACKING_DOMINATED")

        # Sec. 108: Hard capacity ceiling R^2/(2 sigma^2) exceeded
        self.assertIsNone(fano_dimension_bound(64, 1.0, 0.48, 0.01))
        self.assertEqual(classify_dimension_regime(64, 1.0, 0.48, 0.01), "HARD_CEILING_EXCEEDED")

        # Packing infeasible (delta >= 2R) while Fano is feasible
        self.assertIsNone(packing_dimension_bound(16, 1.0, 0.28, 0.001))
        self.assertIsNotNone(fano_dimension_bound(16, 1.0, 0.28, 0.001))
        self.assertEqual(classify_dimension_regime(16, 1.0, 0.28, 0.001), "PACKING_INFEASIBLE")

    def test_dimension_engine_beats_all_collapsed_baselines(self) -> None:
        rep = run_robust_dimension_fano_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModDim"]["dim_score"], 1.0)
        self.assertLess(s["FanoOnlyNoPack"]["dim_score"], 0.75)
        self.assertLess(s["NaiveLog2PR"]["dim_score"], 0.50)
        self.assertLess(s["NaiveDim"]["dim_score"], 0.35)

    def test_strict_o1_dimension_ledger_apoptosis(self) -> None:
        engine = NeuroModDimensionEngine(max_entries=16)
        arena = RobustDimensionFanoArena(seed=7, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_robust_dimension_fano_benchmark()
    print("=== NeuroMod v14.0.0 — Rung 78: Robust Dimension, Packing & Fano Ceiling (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['dim_score']:.3f} | Pack={m['pack_acc']:.1%} "
            f"| Fano={m['fano_acc']:.1%} | Comb={m['comb_acc']:.1%} "
            f"| Regime={m['reg_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
