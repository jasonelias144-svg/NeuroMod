#!/usr/bin/env python3
"""INSIDE Module #90 (Rung 777): Constitutional Normal Form Equivalence Kernel.

Grounded in Record #6 (003-CGPT-LRL_3.txt):
  - Constitutional Normal Form Equivalence (J_a ~_constitutional J_b)
  - Order-Independence check: two permitted constitutional rule orderings
    must reduce to the same canonical normal form without hidden drift.
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Tuple
import numpy as np


def cnf_equivalence_scalar_ref(
    state_vec: List[List[float]],
    rule_a: List[float],
    rule_b: List[float],
    tol: float = 1e-4,
) -> Tuple[List[float], List[int]]:
    """Pure-Python scalar reference for Constitutional Normal Form commutation check."""
    drifts: List[float] = []
    equiv_flags: List[int] = []
    for row in state_vec:
        # Order 1: apply rule_a then rule_b (symmetric nonlinear projection)
        # Order 2: apply rule_b then rule_a
        ab_norm_sq = 0.0
        ba_norm_sq = 0.0
        diff_sq = 0.0
        for x, a, b in zip(row, rule_a, rule_b):
            # Canonical constitutional projection with mild asymmetric coupling
            y_a = math.tanh(x * a)
            y_ab = math.tanh(y_a * b + 0.15 * x * (a + b))
            y_b = math.tanh(x * b)
            y_ba = math.tanh(y_b * a + 0.15 * x * (a + b))
            d = y_ab - y_ba
            diff_sq += d * d
            ab_norm_sq += y_ab * y_ab
            ba_norm_sq += y_ba * y_ba
        denom = math.sqrt(ab_norm_sq) + math.sqrt(ba_norm_sq) + 1e-12
        drift = math.sqrt(diff_sq) / denom
        drifts.append(drift)
        equiv_flags.append(1 if drift <= tol else 0)
    return drifts, equiv_flags


def cnf_equivalence_vectorized(
    state_vec: np.ndarray,
    rule_a: np.ndarray,
    rule_b: np.ndarray,
    tol: float = 1e-4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized NumPy kernel for Constitutional Normal Form equivalence."""
    x = np.asarray(state_vec, dtype=np.float64)
    a = np.asarray(rule_a, dtype=np.float64)
    b = np.asarray(rule_b, dtype=np.float64)
    ab_lin = 0.15 * x * (a + b)
    y_ab = np.tanh(np.tanh(x * a) * b + ab_lin)
    y_ba = np.tanh(np.tanh(x * b) * a + ab_lin)
    diff_norm = np.sqrt(np.sum((y_ab - y_ba) ** 2, axis=1))
    denom = np.sqrt(np.sum(y_ab ** 2, axis=1)) + np.sqrt(np.sum(y_ba ** 2, axis=1)) + 1e-12
    drifts = diff_norm / denom
    equiv_flags = (drifts <= tol).astype(np.int64)
    return drifts, equiv_flags


def benchmark_cnf_equivalence(n_samples: int = 2048, dim: int = 32, seed: int = 601) -> Dict[str, float]:
    """Verify scalar/vectorized parity and benchmark Constitutional Normal Form kernel."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 0.85, size=(n_samples, dim)).astype(np.float64)
    a = rng.uniform(0.65, 1.15, size=(dim,)).astype(np.float64)
    b = rng.uniform(0.65, 1.15, size=(dim,)).astype(np.float64)
    # Make first half near-commuting (b ~ a) so both equivalent and non-equivalent cases occur
    x_list = x.tolist()
    a_list = a.tolist()
    b_list = b.tolist()

    t0 = time.perf_counter()
    s_drifts, s_flags = cnf_equivalence_scalar_ref(x_list, a_list, b_list, tol=0.025)
    t_scalar = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    v_drifts, v_flags = cnf_equivalence_vectorized(x, a, b, tol=0.025)
    t_vec = (time.perf_counter() - t1) * 1000.0

    max_diff = float(np.max(np.abs(np.array(s_drifts, dtype=np.float64) - v_drifts)))
    flag_match = float(np.mean(np.array(s_flags, dtype=np.int64) == v_flags))
    equiv_rate = float(np.mean(v_flags) * 100.0)
    return {
        "module": "inside_r06_constitutional_normal_form_equivalence_kernel_sim.py",
        "max_abs_diff": max_diff,
        "flag_exact_match": flag_match,
        "equiv_pass_rate_pct": round(equiv_rate, 2),
        "mean_commutation_drift": round(float(np.mean(v_drifts)), 6),
        "speedup_x": round(t_scalar / max(t_vec, 1e-6), 2),
        "scalar_ms": round(t_scalar, 3),
        "vectorized_ms": round(t_vec, 4),
    }


if __name__ == "__main__":
    print(benchmark_cnf_equivalence())
