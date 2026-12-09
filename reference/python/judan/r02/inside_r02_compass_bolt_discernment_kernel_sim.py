#!/usr/bin/env python3
"""
75th INSIDE-Authored Module: inside_r02_compass_bolt_discernment_kernel_sim.py
Derived from Record #2 (002-CGPT-Living_Codex.txt):
  - [COMPASS] DISCERN: "Truth before assumption."
  - [BOLT]    ACT:     "Agency before helplessness."
  - Vectorized epistemic discernment gate: computes normalized predictive entropy
    from model logits, scales action confidence (BOLT) by truth calibration (COMPASS),
    and flags high-entropy assumption regimes for epistemic pause.

Made-by: Gemini (AI) [INSIDE-Authored]
"""

import math
import time
from typing import Dict, Tuple

import numpy as np


def compass_bolt_scalar_ref(
    logits: np.ndarray, entropy_threshold: float = 0.75
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-Python scalar reference for [COMPASS] Discernment vs [BOLT] Agency."""
    n, v = logits.shape
    log_v = math.log(max(2, v))
    compass = np.zeros((n,), dtype=np.float64)
    bolt = np.zeros((n,), dtype=np.float64)
    pause_flag = np.zeros((n,), dtype=np.int64)

    for i in range(n):
        mx = float(logits[i, 0])
        for j in range(1, v):
            if float(logits[i, j]) > mx:
                mx = float(logits[i, j])
        ex_sum = 0.0
        ex = [0.0] * v
        for j in range(v):
            e = math.exp(float(logits[i, j]) - mx)
            ex[j] = e
            ex_sum += e
        ent = 0.0
        max_p = 0.0
        for j in range(v):
            p = ex[j] / ex_sum
            if p > max_p:
                max_p = p
            if p > 1e-12:
                ent -= p * math.log(p)
        norm_ent = ent / log_v
        c_score = max(0.0, min(1.0, 1.0 - norm_ent))
        compass[i] = c_score
        if norm_ent > entropy_threshold:
            pause_flag[i] = 1
            bolt[i] = 0.15 * max_p
        else:
            bolt[i] = c_score * max_p
    return compass, bolt, pause_flag


def compass_bolt_vectorized(
    logits: np.ndarray, entropy_threshold: float = 0.75
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized INSIDE kernel for [COMPASS] Discernment vs [BOLT] Agency."""
    lg = np.asarray(logits, dtype=np.float64)
    v = lg.shape[-1]
    shifted = lg - np.max(lg, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    probs = ex / np.sum(ex, axis=-1, keepdims=True)
    max_p = np.max(probs, axis=-1)
    safe_p = np.where(probs > 1e-12, probs, 1.0)
    ent = -np.sum(np.where(probs > 1e-12, probs * np.log(safe_p), 0.0), axis=-1)
    norm_ent = ent / math.log(max(2, v))
    compass = np.clip(1.0 - norm_ent, 0.0, 1.0)
    pause_mask = norm_ent > entropy_threshold
    bolt = np.where(pause_mask, 0.15 * max_p, compass * max_p)
    return compass, bolt, pause_mask.astype(np.int64)


def benchmark_compass_bolt(n: int = 512, v: int = 512, seed: int = 203) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    logits = rng.standard_normal((n, v)) * 2.5

    t0 = time.perf_counter()
    c_r, b_r, p_r = compass_bolt_scalar_ref(logits)
    t_ref = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(10):
        c_v, b_v, p_v = compass_bolt_vectorized(logits)
    t_vec = (time.perf_counter() - t1) / 10.0

    return {
        "module": "inside_r02_compass_bolt_discernment_kernel_sim.py",
        "max_abs_diff": max(float(np.max(np.abs(c_r - c_v))), float(np.max(np.abs(b_r - b_v)))),
        "flag_exact_match": float(np.mean(p_r == p_v)),
        "mean_compass_clarity": round(float(np.mean(c_v)), 4),
        "speedup_x": round(t_ref / max(1e-9, t_vec), 2),
        "scalar_ms": round(t_ref * 1000.0, 3),
        "vectorized_ms": round(t_vec * 1000.0, 3),
    }


if __name__ == "__main__":
    print(benchmark_compass_bolt())
