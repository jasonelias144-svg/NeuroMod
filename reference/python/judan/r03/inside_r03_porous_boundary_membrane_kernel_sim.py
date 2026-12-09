#!/usr/bin/env python3
"""
80th INSIDE-Authored Module: inside_r03_porous_boundary_membrane_kernel_sim.py
Derived from Record #3 (003-CGPT-LRL_0.txt — Chapter 13 Porous Living Boundary):
  - "A living person is porous: total impermeability prevents transformation,
     while total permeability dissolves identity."
  - Implements a strictly bounded adaptive permeability gate p in [p_min, p_max]
    regulating external signal admission into internal Kernel state based on
    surprise/novelty magnitude.

Made-by: Gemini (AI) [INSIDE-Authored]
"""

import math
import time
from typing import Dict, Tuple

import numpy as np


def porous_membrane_scalar_ref(
    internal: np.ndarray,
    external: np.ndarray,
    p_min: float = 0.08,
    p_max: float = 0.72,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-Python scalar reference for bounded Porous Living Membrane gate."""
    n, d = internal.shape
    out = np.zeros((n, d), dtype=np.float64)
    perm = np.zeros((n,), dtype=np.float64)
    for i in range(n):
        diff2 = 0.0
        for j in range(d):
            df = float(external[i, j]) - float(internal[i, j])
            diff2 += df * df
        novelty = math.sqrt(diff2 / d)
        # Sigmoid-mapped permeability bounded strictly in [p_min, p_max]
        sig = 1.0 / (1.0 + math.exp(-(novelty - 1.0)))
        p = p_min + (p_max - p_min) * sig
        perm[i] = p
        for j in range(d):
            out[i, j] = (1.0 - p) * float(internal[i, j]) + p * float(external[i, j])
    return out, perm


def porous_membrane_vectorized(
    internal: np.ndarray,
    external: np.ndarray,
    p_min: float = 0.08,
    p_max: float = 0.72,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized INSIDE kernel for bounded Porous Living Membrane gate."""
    xi = np.asarray(internal, dtype=np.float64)
    xe = np.asarray(external, dtype=np.float64)
    novelty = np.sqrt(np.mean((xe - xi) ** 2, axis=-1))
    sig = 1.0 / (1.0 + np.exp(-(novelty - 1.0)))
    perm = p_min + (p_max - p_min) * sig
    out = (1.0 - perm[:, None]) * xi + perm[:, None] * xe
    return out, perm


def benchmark_porous_membrane(n: int = 2048, d: int = 64, seed: int = 304) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    xi = rng.standard_normal((n, d))
    xe = rng.standard_normal((n, d))

    t0 = time.perf_counter()
    o_r, p_r = porous_membrane_scalar_ref(xi, xe)
    t_ref = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(10):
        o_v, p_v = porous_membrane_vectorized(xi, xe)
    t_vec = (time.perf_counter() - t1) / 10.0

    return {
        "module": "inside_r03_porous_boundary_membrane_kernel_sim.py",
        "max_abs_diff": max(float(np.max(np.abs(o_r - o_v))), float(np.max(np.abs(p_r - p_v)))),
        "perm_min": round(float(np.min(p_v)), 4),
        "perm_max": round(float(np.max(p_v)), 4),
        "speedup_x": round(t_ref / max(1e-9, t_vec), 2),
        "scalar_ms": round(t_ref * 1000.0, 3),
        "vectorized_ms": round(t_vec * 1000.0, 3),
    }


if __name__ == "__main__":
    print(benchmark_porous_membrane())
