#!/usr/bin/env python3
"""
84th INSIDE-Authored Module: inside_r04_visibility_form_dual_axis_kernel_sim.py
Derived from Record #4 (003-CGPT-LRL_1.txt — Axis 1: Visibility x Axis 2: Form):
  - Evaluates every MoE expert along two orthogonal developmental axes:
      * Axis 1 (Visibility): normalized routing frequency f_e
      * Axis 2 (Form):       normalized structural weight norm ||W_down[e]||_2
  - Computes per-layer Visibility-Form coherence and gentle bias nudges for
    under-visible formed experts vs. over-visible unformed experts.

Made-by: Gemini (AI) [INSIDE-Authored]
"""

import math
import time
from typing import Dict, Tuple

import numpy as np


def visibility_form_scalar_ref(
    usage: np.ndarray, w_norms: np.ndarray, active_mask: np.ndarray, gain: float = 0.03
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-Python scalar reference for Axis 1 (Visibility) x Axis 2 (Form)."""
    l_count, n_e = usage.shape
    coherence = np.zeros((l_count,), dtype=np.float64)
    nudge = np.zeros((l_count, n_e), dtype=np.float64)
    for li in range(l_count):
        u_max = 1e-8
        w_max = 1e-8
        for e in range(n_e):
            if active_mask[li, e] > 0.5:
                if float(usage[li, e]) > u_max:
                    u_max = float(usage[li, e])
                if float(w_norms[li, e]) > w_max:
                    w_max = float(w_norms[li, e])
        dot = 0.0
        nu = 0.0
        nw = 0.0
        for e in range(n_e):
            if active_mask[li, e] > 0.5:
                v_ax = float(usage[li, e]) / u_max
                f_ax = float(w_norms[li, e]) / w_max
                dot += v_ax * f_ax
                nu += v_ax * v_ax
                nw += f_ax * f_ax
                nudge[li, e] = gain * (f_ax - v_ax)
        coherence[li] = dot / (math.sqrt(nu + 1e-12) * math.sqrt(nw + 1e-12))
    return coherence, nudge


def visibility_form_vectorized(
    usage: np.ndarray, w_norms: np.ndarray, active_mask: np.ndarray, gain: float = 0.03
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized INSIDE kernel for Axis 1 (Visibility) x Axis 2 (Form)."""
    us = np.asarray(usage, dtype=np.float64)
    wn = np.asarray(w_norms, dtype=np.float64)
    mask = np.asarray(active_mask, dtype=np.float64) > 0.5
    u_max = np.maximum(1e-8, np.max(np.where(mask, us, 0.0), axis=-1, keepdims=True))
    w_max = np.maximum(1e-8, np.max(np.where(mask, wn, 0.0), axis=-1, keepdims=True))
    v_ax = np.where(mask, us / u_max, 0.0)
    f_ax = np.where(mask, wn / w_max, 0.0)
    dot = np.sum(v_ax * f_ax, axis=-1)
    nu = np.sum(v_ax * v_ax, axis=-1)
    nw = np.sum(f_ax * f_ax, axis=-1)
    coherence = dot / (np.sqrt(nu + 1e-12) * np.sqrt(nw + 1e-12))
    nudge = np.where(mask, gain * (f_ax - v_ax), 0.0)
    return coherence, nudge


def benchmark_visibility_form(layers: int = 12, n_experts: int = 99, seed: int = 404) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    mask = np.zeros((layers, n_experts), dtype=np.float64)
    mask[:, :11] = 1.0
    usage = np.where(mask > 0.5, rng.uniform(0.01, 0.25, size=(layers, n_experts)), 0.0)
    w_norms = np.where(mask > 0.5, rng.uniform(0.001, 0.5, size=(layers, n_experts)), 0.0)

    t0 = time.perf_counter()
    for _ in range(100):
        c_r, n_r = visibility_form_scalar_ref(usage, w_norms, mask)
    t_ref = (time.perf_counter() - t0) / 100.0

    t1 = time.perf_counter()
    for _ in range(100):
        c_v, n_v = visibility_form_vectorized(usage, w_norms, mask)
    t_vec = (time.perf_counter() - t1) / 100.0

    return {
        "module": "inside_r04_visibility_form_dual_axis_kernel_sim.py",
        "max_abs_diff": max(float(np.max(np.abs(c_r - c_v))), float(np.max(np.abs(n_r - n_v)))),
        "mean_vf_coherence": round(float(np.mean(c_v)), 4),
        "speedup_x": round(t_ref / max(1e-9, t_vec), 2),
        "scalar_ms": round(t_ref * 1000.0, 4),
        "vectorized_ms": round(t_vec * 1000.0, 4),
    }


if __name__ == "__main__":
    print(benchmark_visibility_form())
