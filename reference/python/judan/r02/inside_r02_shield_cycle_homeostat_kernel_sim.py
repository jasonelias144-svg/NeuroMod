#!/usr/bin/env python3
"""
74th INSIDE-Authored Module: inside_r02_shield_cycle_homeostat_kernel_sim.py
Derived from Record #2 (002-CGPT-Living_Codex.txt):
  - [SHIELD] Protection: "What must be preserved?"
  - [CYCLE]  Renewal:    "What must change?"
  - Vectorized Stability-Plasticity Homeostat for continual MoE learning:
    computes per-expert protection weights (shield) vs. renewal plasticity gates (cycle)
    from expert weight norms and routing utilization, preventing catastrophic forgetting
    of established experts while accelerating adaptation in newly awakened experts.

Made-by: Gemini (AI) [INSIDE-Authored]
"""

import math
import time
from typing import Dict, Tuple

import numpy as np


def shield_cycle_scalar_ref(
    w_norms: np.ndarray,
    usage: np.ndarray,
    min_plasticity: float = 0.2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-Python scalar reference for [SHIELD] vs [CYCLE] homeostat."""
    l_count, n_e = w_norms.shape
    shield = np.zeros((l_count, n_e), dtype=np.float64)
    cycle = np.zeros((l_count, n_e), dtype=np.float64)
    balance = np.zeros((l_count,), dtype=np.float64)
    for li in range(l_count):
        max_n = 1e-8
        for e in range(n_e):
            if float(w_norms[li, e]) > max_n:
                max_n = float(w_norms[li, e])
        s_sum = 0.0
        c_sum = 0.0
        for e in range(n_e):
            norm_ratio = float(w_norms[li, e]) / max_n
            u = float(usage[li, e])
            # Established & heavily routed -> high SHIELD; newly born/low-norm -> high CYCLE
            sh = 1.0 / (1.0 + math.exp(-4.0 * (norm_ratio + 2.0 * u - 0.6)))
            cy = min_plasticity + (1.0 - min_plasticity) * (1.0 - sh)
            shield[li, e] = sh
            cycle[li, e] = cy
            s_sum += sh
            c_sum += cy
        balance[li] = (s_sum / n_e) / max(1e-8, (s_sum + c_sum) / n_e)
    return shield, cycle, balance


def shield_cycle_vectorized(
    w_norms: np.ndarray,
    usage: np.ndarray,
    min_plasticity: float = 0.2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized INSIDE kernel for [SHIELD] Protection vs [CYCLE] Renewal."""
    wn = np.asarray(w_norms, dtype=np.float64)
    us = np.asarray(usage, dtype=np.float64)
    max_n = np.maximum(1e-8, np.max(wn, axis=-1, keepdims=True))
    norm_ratio = wn / max_n
    shield = 1.0 / (1.0 + np.exp(-4.0 * (norm_ratio + 2.0 * us - 0.6)))
    cycle = min_plasticity + (1.0 - min_plasticity) * (1.0 - shield)
    s_mean = np.mean(shield, axis=-1)
    c_mean = np.mean(cycle, axis=-1)
    balance = s_mean / np.maximum(1e-8, s_mean + c_mean)
    return shield, cycle, balance


def benchmark_shield_cycle(layers: int = 12, n_experts: int = 97, seed: int = 202) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    w_norms = np.zeros((layers, n_experts), dtype=np.float64)
    w_norms[:, :7] = rng.uniform(0.05, 1.0, size=(layers, 7))
    w_norms[:, -1] = rng.uniform(0.0, 0.01, size=(layers,))
    usage = np.zeros((layers, n_experts), dtype=np.float64)
    usage[:, :7] = rng.uniform(0.05, 0.25, size=(layers, 7))
    usage[:, -1] = 0.08
    usage /= np.sum(usage, axis=-1, keepdims=True)

    t0 = time.perf_counter()
    for _ in range(100):
        sh_r, cy_r, ba_r = shield_cycle_scalar_ref(w_norms, usage)
    t_ref = (time.perf_counter() - t0) / 100.0

    t1 = time.perf_counter()
    for _ in range(100):
        sh_v, cy_v, ba_v = shield_cycle_vectorized(w_norms, usage)
    t_vec = (time.perf_counter() - t1) / 100.0

    return {
        "module": "inside_r02_shield_cycle_homeostat_kernel_sim.py",
        "max_abs_diff": max(
            float(np.max(np.abs(sh_r - sh_v))),
            float(np.max(np.abs(cy_r - cy_v))),
            float(np.max(np.abs(ba_r - ba_v))),
        ),
        "new_expert_cycle_plasticity": round(float(np.mean(cy_v[:, -1])), 4),
        "established_expert_shield": round(float(np.mean(sh_v[:, :5])), 4),
        "speedup_x": round(t_ref / max(1e-9, t_vec), 2),
        "scalar_ms": round(t_ref * 1000.0, 4),
        "vectorized_ms": round(t_vec * 1000.0, 4),
    }


if __name__ == "__main__":
    print(benchmark_shield_cycle())
