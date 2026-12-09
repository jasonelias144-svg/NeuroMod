#!/usr/bin/env python3
"""
85th INSIDE-Authored Module: inside_r05_reality_over_model_corrigibility_kernel_sim.py
Derived from Record #5 (003-CGPT-LRL_2.txt — Constitution: REALITY > MODEL & PathToCorrection):
  - Measures divergence between model prediction and observed reality.
  - When divergence exceeds tolerance, computes a bounded PathToCorrection update
    and damps model overconfidence so REALITY > MODEL is enforced quantitatively.

Made-by: Gemini (AI) [INSIDE-Authored]
"""

import math
import time
from typing import Dict, Tuple

import numpy as np


def corrigibility_scalar_ref(
    model_pred: np.ndarray, reality_obs: np.ndarray, tol: float = 0.25, step: float = 0.6
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-Python scalar reference for REALITY > MODEL PathToCorrection."""
    n, d = model_pred.shape
    corrected = np.zeros((n, d), dtype=np.float64)
    div = np.zeros((n,), dtype=np.float64)
    triggered = np.zeros((n,), dtype=np.int64)
    for i in range(n):
        s2 = 0.0
        for j in range(d):
            err = float(reality_obs[i, j]) - float(model_pred[i, j])
            s2 += err * err
        rms = math.sqrt(s2 / d)
        div[i] = rms
        if rms > tol:
            triggered[i] = 1
            alpha = step * (rms / (rms + tol))
        else:
            alpha = 0.1 * step
        for j in range(d):
            mp = float(model_pred[i, j])
            ro = float(reality_obs[i, j])
            corrected[i, j] = mp + alpha * (ro - mp)
    return corrected, div, triggered


def corrigibility_vectorized(
    model_pred: np.ndarray, reality_obs: np.ndarray, tol: float = 0.25, step: float = 0.6
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized INSIDE kernel for REALITY > MODEL PathToCorrection."""
    mp = np.asarray(model_pred, dtype=np.float64)
    ro = np.asarray(reality_obs, dtype=np.float64)
    err = ro - mp
    div = np.sqrt(np.mean(err * err, axis=-1))
    trig = div > tol
    alpha = np.where(trig, step * (div / (div + tol)), 0.1 * step)[:, None]
    corrected = mp + alpha * err
    return corrected, div, trig.astype(np.int64)


def benchmark_corrigibility(n: int = 2048, d: int = 64, seed: int = 501) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    mp = rng.standard_normal((n, d))
    ro = mp + rng.standard_normal((n, d)) * 0.4

    t0 = time.perf_counter()
    c_r, d_r, f_r = corrigibility_scalar_ref(mp, ro)
    t_ref = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(10):
        c_v, d_v, f_v = corrigibility_vectorized(mp, ro)
    t_vec = (time.perf_counter() - t1) / 10.0

    post_div = float(np.mean(np.sqrt(np.mean((ro - c_v) ** 2, axis=-1))))
    return {
        "module": "inside_r05_reality_over_model_corrigibility_kernel_sim.py",
        "max_abs_diff": max(float(np.max(np.abs(c_r - c_v))), float(np.max(np.abs(d_r - d_v)))),
        "flag_exact_match": float(np.mean(f_r == f_v)),
        "divergence_reduction_pct": round(100.0 * (1.0 - post_div / max(1e-8, float(np.mean(d_v)))), 2),
        "speedup_x": round(t_ref / max(1e-9, t_vec), 2),
        "scalar_ms": round(t_ref * 1000.0, 3),
        "vectorized_ms": round(t_vec * 1000.0, 3),
    }


if __name__ == "__main__":
    print(benchmark_corrigibility())
