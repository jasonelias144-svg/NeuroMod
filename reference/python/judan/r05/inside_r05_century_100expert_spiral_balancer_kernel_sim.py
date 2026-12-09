#!/usr/bin/env python3
"""
89th INSIDE-Authored Module: inside_r05_century_100expert_spiral_balancer_kernel_sim.py
Derived from Record #5 (003-CGPT-LRL_2.txt — LRL 0.9 Spiral & 100-Expert Century Milestone):
  - Vectorized 100-Expert Spiral Load & Entropy Balancer for 12L x 100E Sparse MoE:
    computes golden-spiral damped load-balance corrections across active experts
    while keeping dormant slots strictly untouched.

Made-by: Gemini (AI) [INSIDE-Authored]
"""

import math
import time
from typing import Dict, Tuple

import numpy as np


def century_spiral_scalar_ref(
    usage: np.ndarray, active_mask: np.ndarray, gain: float = 0.04
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-Python scalar reference for 100-Expert Spiral Load Balancer."""
    l_count, n_e = usage.shape
    delta = np.zeros((l_count, n_e), dtype=np.float64)
    ent_ratio = np.zeros((l_count,), dtype=np.float64)
    for li in range(l_count):
        n_act = 0
        for e in range(n_e):
            if active_mask[li, e] > 0.5:
                n_act += 1
        target = 1.0 / max(1, n_act)
        ent = 0.0
        for e in range(n_e):
            p = float(usage[li, e])
            if p > 1e-12:
                ent -= p * math.log(p)
            if active_mask[li, e] > 0.5:
                # Smooth spiral damping prevents overshooting
                delta[li, e] = gain * math.tanh(2.0 * (target - p))
        ent_ratio[li] = ent / math.log(max(2, n_act))
    return delta, ent_ratio


def century_spiral_vectorized(
    usage: np.ndarray, active_mask: np.ndarray, gain: float = 0.04
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized INSIDE kernel for 100-Expert Spiral Load Balancer."""
    us = np.asarray(usage, dtype=np.float64)
    mask = np.asarray(active_mask, dtype=np.float64) > 0.5
    n_act = np.maximum(1, np.sum(mask, axis=-1))
    target = (1.0 / n_act)[:, None]
    delta = np.where(mask, gain * np.tanh(2.0 * (target - us)), 0.0)
    safe_p = np.where(us > 1e-12, us, 1.0)
    ent = -np.sum(np.where(us > 1e-12, us * np.log(safe_p), 0.0), axis=-1)
    ent_ratio = ent / np.log(np.maximum(2, n_act))
    return delta, ent_ratio


def benchmark_century_spiral(layers: int = 12, n_experts: int = 100, seed: int = 505) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    mask = np.zeros((layers, n_experts), dtype=np.float64)
    mask[:, :13] = 1.0
    raw = np.where(mask > 0.5, rng.uniform(0.01, 0.3, size=(layers, n_experts)), 0.0)
    usage = raw / np.sum(raw, axis=-1, keepdims=True)

    t0 = time.perf_counter()
    for _ in range(100):
        d_r, e_r = century_spiral_scalar_ref(usage, mask)
    t_ref = (time.perf_counter() - t0) / 100.0

    t1 = time.perf_counter()
    for _ in range(100):
        d_v, e_v = century_spiral_vectorized(usage, mask)
    t_vec = (time.perf_counter() - t1) / 100.0

    return {
        "module": "inside_r05_century_100expert_spiral_balancer_kernel_sim.py",
        "max_abs_diff": max(float(np.max(np.abs(d_r - d_v))), float(np.max(np.abs(e_r - e_v)))),
        "mean_active_entropy_ratio": round(float(np.mean(e_v)), 4),
        "speedup_x": round(t_ref / max(1e-9, t_vec), 2),
        "scalar_ms": round(t_ref * 1000.0, 4),
        "vectorized_ms": round(t_vec * 1000.0, 4),
    }


if __name__ == "__main__":
    print(benchmark_century_spiral())
