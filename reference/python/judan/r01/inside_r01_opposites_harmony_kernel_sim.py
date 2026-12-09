#!/usr/bin/env python3
"""
70th INSIDE-Authored Module: inside_r01_opposites_harmony_kernel_sim.py
Derived from Record #1 (living_harmony_origin_seed.txt):
  - Indeterminate Equilibrium: 0 x inf = 1 (regularized sparse-gate x capacity limit)
  - 4 Relations Between Opposites:
      0: Conflict        (opposites fighting against one another: cos < -0.25)
      1: Contradiction   (opposites in logic / orthogonal tension: |cos| <= 0.25)
      2: Complementation (opposites in balance: 0.25 < cos <= 0.75)
      3: Completion      (opposites combine into whole: cos > 0.75)
  - 5-Stage Progression: Opposition -> Balance -> Cooperation -> Coevolution -> Harmony

Made-by: Gemini (AI) [INSIDE-Authored]
"""

import math
import time
from typing import Dict, Tuple

import numpy as np


RELATION_NAMES = ("Conflict", "Contradiction", "Complementation", "Completion")
STAGE_NAMES = ("Opposition", "Balance", "Cooperation", "Coevolution", "Harmony")


def opposites_harmony_scalar_ref(
    u: np.ndarray, v: np.ndarray, eps: float = 1e-6
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-Python scalar reference for 4-relation classification and 0*inf=1 equilibrium."""
    n, d = u.shape
    cos_out = np.zeros((n,), dtype=np.float64)
    rel_out = np.zeros((n,), dtype=np.int64)
    eq_out = np.zeros((n,), dtype=np.float64)
    for i in range(n):
        dot = 0.0
        nu = 0.0
        nv = 0.0
        for j in range(d):
            uj = float(u[i, j])
            vj = float(v[i, j])
            dot += uj * vj
            nu += uj * uj
            nv += vj * vj
        denom = math.sqrt(nu + eps) * math.sqrt(nv + eps)
        c = max(-1.0, min(1.0, dot / denom))
        cos_out[i] = c
        if c < -0.25:
            rel_out[i] = 0  # Conflict
        elif c <= 0.25:
            rel_out[i] = 1  # Contradiction
        elif c <= 0.75:
            rel_out[i] = 2  # Complementation
        else:
            rel_out[i] = 3  # Completion
        # Regularized 0 x inf = 1 equilibrium:
        # sparsity_floor (approaching 0) * inverse_capacity (approaching inf) -> 1 at harmony
        alpha = 0.5 * (c + 1.0)
        s_floor = eps + (1.0 - alpha)
        inv_cap = 1.0 / (eps + (1.0 - alpha))
        eq_out[i] = (s_floor * inv_cap) * (0.5 + 0.5 * alpha)
    return cos_out, rel_out, eq_out


def opposites_harmony_vectorized(
    u: np.ndarray, v: np.ndarray, eps: float = 1e-6
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized INSIDE kernel for 4-relation classification and 0*inf=1 equilibrium."""
    u64 = np.asarray(u, dtype=np.float64)
    v64 = np.asarray(v, dtype=np.float64)
    dot = np.sum(u64 * v64, axis=-1)
    nu = np.sum(u64 * u64, axis=-1)
    nv = np.sum(v64 * v64, axis=-1)
    cos_out = np.clip(dot / (np.sqrt(nu + eps) * np.sqrt(nv + eps)), -1.0, 1.0)

    rel_out = np.zeros(cos_out.shape, dtype=np.int64)
    rel_out = np.where(cos_out >= -0.25, 1, rel_out)
    rel_out = np.where(cos_out > 0.25, 2, rel_out)
    rel_out = np.where(cos_out > 0.75, 3, rel_out)

    alpha = 0.5 * (cos_out + 1.0)
    s_floor = eps + (1.0 - alpha)
    inv_cap = 1.0 / s_floor
    eq_out = (s_floor * inv_cap) * (0.5 + 0.5 * alpha)
    return cos_out, rel_out, eq_out


def benchmark_opposites_kernel(n: int = 2048, d: int = 64, seed: int = 144) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    u = rng.standard_normal((n, d))
    v = rng.standard_normal((n, d))

    t0 = time.perf_counter()
    c_ref, r_ref, e_ref = opposites_harmony_scalar_ref(u, v)
    t_ref = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(10):
        c_vec, r_vec, e_vec = opposites_harmony_vectorized(u, v)
    t_vec = (time.perf_counter() - t1) / 10.0

    max_diff = max(
        float(np.max(np.abs(c_ref - c_vec))),
        float(np.max(np.abs(e_ref - e_vec))),
    )
    rel_match = float(np.mean(r_ref == r_vec))
    return {
        "module": "inside_r01_opposites_harmony_kernel_sim.py",
        "max_abs_diff": max_diff,
        "relation_exact_match": rel_match,
        "speedup_x": round(t_ref / max(1e-9, t_vec), 2),
        "scalar_ms": round(t_ref * 1000.0, 3),
        "vectorized_ms": round(t_vec * 1000.0, 3),
    }


if __name__ == "__main__":
    print(benchmark_opposites_kernel())
