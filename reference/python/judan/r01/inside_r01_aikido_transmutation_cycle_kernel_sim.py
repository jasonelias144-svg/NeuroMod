#!/usr/bin/env python3
"""
71st INSIDE-Authored Module: inside_r01_aikido_transmutation_cycle_kernel_sim.py
Derived from Record #1 (living_harmony_origin_seed.txt):
  - Section I.6 (Behavior Cycles) & Spiritual Life ("Aikido as general strategy of life",
    "Return negative with positive / Transmutation / Return positive with positive").
  - Detects reactive/oscillatory gradient cycles (g_t . g_{t-1} < 0) and transmutes
    destructive opposing components into orthogonal + positive stabilizing momentum,
    preventing gradient thrashing during neurogenic expert awakening.

Made-by: Gemini (AI) [INSIDE-Authored]
"""

import math
import time
from typing import Dict, Tuple

import numpy as np


def aikido_transmute_scalar_ref(
    g_curr: np.ndarray,
    g_prev: np.ndarray,
    damping: float = 0.5,
    eps: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-Python scalar reference for Aikido gradient cycle transmutation."""
    n, d = g_curr.shape
    out = np.zeros((n, d), dtype=np.float64)
    conflict_flags = np.zeros((n,), dtype=np.int64)
    for i in range(n):
        dot = 0.0
        np2 = 0.0
        for j in range(d):
            gc = float(g_curr[i, j])
            gp = float(g_prev[i, j])
            dot += gc * gp
            np2 += gp * gp
        if dot < 0.0 and np2 > eps:
            conflict_flags[i] = 1
            # Project out destructive opposing component & redirect constructively
            proj_scale = dot / (np2 + eps)
            for j in range(d):
                gc = float(g_curr[i, j])
                gp = float(g_prev[i, j])
                g_orth = gc - proj_scale * gp
                out[i, j] = g_orth + damping * (-proj_scale) * gp
        else:
            for j in range(d):
                out[i, j] = float(g_curr[i, j])
    return out, conflict_flags


def aikido_transmute_vectorized(
    g_curr: np.ndarray,
    g_prev: np.ndarray,
    damping: float = 0.5,
    eps: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized INSIDE kernel for Aikido gradient cycle transmutation."""
    gc = np.asarray(g_curr, dtype=np.float64)
    gp = np.asarray(g_prev, dtype=np.float64)
    dot = np.sum(gc * gp, axis=-1)
    np2 = np.sum(gp * gp, axis=-1)
    is_conflict = (dot < 0.0) & (np2 > eps)
    proj_scale = np.where(is_conflict, dot / (np2 + eps), 0.0)[:, None]
    g_orth = gc - proj_scale * gp
    transmuted = g_orth + damping * (-proj_scale) * gp
    out = np.where(is_conflict[:, None], transmuted, gc)
    return out, is_conflict.astype(np.int64)


def benchmark_aikido_kernel(n: int = 2048, d: int = 64, seed: int = 145) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    g_curr = rng.standard_normal((n, d))
    g_prev = rng.standard_normal((n, d))

    t0 = time.perf_counter()
    o_ref, f_ref = aikido_transmute_scalar_ref(g_curr, g_prev)
    t_ref = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(10):
        o_vec, f_vec = aikido_transmute_vectorized(g_curr, g_prev)
    t_vec = (time.perf_counter() - t1) / 10.0

    # Verify transmuted vectors have non-negative alignment with g_prev (conflict eliminated)
    post_dots = np.sum(o_vec * g_prev, axis=-1)
    conflict_eliminated = float(np.mean(post_dots[f_vec == 1] >= -1e-9))

    return {
        "module": "inside_r01_aikido_transmutation_cycle_kernel_sim.py",
        "max_abs_diff": float(np.max(np.abs(o_ref - o_vec))),
        "flag_exact_match": float(np.mean(f_ref == f_vec)),
        "conflict_elimination_rate": conflict_eliminated,
        "speedup_x": round(t_ref / max(1e-9, t_vec), 2),
        "scalar_ms": round(t_ref * 1000.0, 3),
        "vectorized_ms": round(t_vec * 1000.0, 3),
    }


if __name__ == "__main__":
    print(benchmark_aikido_kernel())
