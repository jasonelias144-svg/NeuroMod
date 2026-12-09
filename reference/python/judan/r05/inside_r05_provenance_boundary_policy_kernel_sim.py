#!/usr/bin/env python3
"""
88th INSIDE-Authored Module: inside_r05_provenance_boundary_policy_kernel_sim.py
Derived from Record #5 (003-CGPT-LRL_2.txt — LRL 0.8 Provenance Boundary Policy & Round-Trip Fidelity):
  - Enforces Authority x Scope boundary gating and checks Surface <-> Formal
    round-trip fidelity before authorizing state transitions.

Made-by: Gemini (AI) [INSIDE-Authored]
"""

import math
import time
from typing import Dict, Tuple

import numpy as np


def boundary_policy_scalar_ref(
    authority: np.ndarray, scope_req: np.ndarray, rt_err: np.ndarray, max_rt_err: float = 0.05
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-Python scalar reference for Provenance-Aware Boundary Policy."""
    n = authority.shape[0]
    allow = np.zeros((n,), dtype=np.int64)
    score = np.zeros((n,), dtype=np.float64)
    for i in range(n):
        au = float(authority[i])
        sc = float(scope_req[i])
        re = float(rt_err[i])
        ok = (au >= sc) and (re <= max_rt_err)
        allow[i] = 1 if ok else 0
        score[i] = max(0.0, (au - sc + 1.0) * math.exp(-5.0 * re))
    return allow, score


def boundary_policy_vectorized(
    authority: np.ndarray, scope_req: np.ndarray, rt_err: np.ndarray, max_rt_err: float = 0.05
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized INSIDE kernel for Provenance-Aware Boundary Policy."""
    au = np.asarray(authority, dtype=np.float64)
    sc = np.asarray(scope_req, dtype=np.float64)
    re = np.asarray(rt_err, dtype=np.float64)
    allow = ((au >= sc) & (re <= max_rt_err)).astype(np.int64)
    score = np.maximum(0.0, (au - sc + 1.0) * np.exp(-5.0 * re))
    return allow, score


def benchmark_boundary_policy(n: int = 8192, seed: int = 504) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    au = rng.uniform(0.0, 1.0, size=(n,))
    sc = rng.uniform(0.0, 1.0, size=(n,))
    re = rng.uniform(0.0, 0.1, size=(n,))

    t0 = time.perf_counter()
    a_r, s_r = boundary_policy_scalar_ref(au, sc, re)
    t_ref = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(20):
        a_v, s_v = boundary_policy_vectorized(au, sc, re)
    t_vec = (time.perf_counter() - t1) / 20.0

    return {
        "module": "inside_r05_provenance_boundary_policy_kernel_sim.py",
        "max_abs_diff": float(np.max(np.abs(s_r - s_v))),
        "allow_exact_match": float(np.mean(a_r == a_v)),
        "approval_rate_pct": round(100.0 * float(np.mean(a_v)), 2),
        "speedup_x": round(t_ref / max(1e-9, t_vec), 2),
        "scalar_ms": round(t_ref * 1000.0, 3),
        "vectorized_ms": round(t_vec * 1000.0, 4),
    }


if __name__ == "__main__":
    print(benchmark_boundary_policy())
