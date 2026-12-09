#!/usr/bin/env python3
"""
76th INSIDE-Authored Module: inside_r02_stewardship_repair_feedback_kernel_sim.py
Derived from Record #2 (002-CGPT-Living_Codex.txt):
  - [CYCLE] LEARN:    "Feedback into wisdom."
  - Repair & Stewardship (157 & 167 occurrences in The Living Codex)
  - [INFINITY] RELEASE: "Control that was never yours."
  - Vectorized error-to-wisdom repair and soft spectral release operator:
    triggers bounded repair steps when drift exceeds threshold and applies
    gentle release decay to rigid, oversized weight residuals.

Made-by: Gemini (AI) [INSIDE-Authored]
"""

import math
import time
from typing import Dict, Tuple

import numpy as np


def stewardship_repair_scalar_ref(
    weights: np.ndarray,
    error_grad: np.ndarray,
    repair_lr: float = 0.05,
    release_decay: float = 0.01,
    drift_thresh: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-Python scalar reference for Repair & [INFINITY] Release operator."""
    n, d = weights.shape
    out = np.zeros((n, d), dtype=np.float64)
    repaired = np.zeros((n,), dtype=np.int64)
    for i in range(n):
        gnorm2 = 0.0
        for j in range(d):
            g = float(error_grad[i, j])
            gnorm2 += g * g
        gnorm = math.sqrt(gnorm2)
        if gnorm > drift_thresh:
            repaired[i] = 1
            scale = repair_lr / (1.0 + gnorm)
        else:
            scale = 0.5 * repair_lr
        for j in range(d):
            w = float(weights[i, j])
            g = float(error_grad[i, j])
            # [INFINITY] RELEASE: soft decay of rigid excess + bounded Repair step
            out[i, j] = (1.0 - release_decay) * w - scale * g
    return out, repaired


def stewardship_repair_vectorized(
    weights: np.ndarray,
    error_grad: np.ndarray,
    repair_lr: float = 0.05,
    release_decay: float = 0.01,
    drift_thresh: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized INSIDE kernel for Stewardship Repair & Release."""
    w = np.asarray(weights, dtype=np.float64)
    g = np.asarray(error_grad, dtype=np.float64)
    gnorm = np.sqrt(np.sum(g * g, axis=-1))
    rep_mask = gnorm > drift_thresh
    scale = np.where(rep_mask, repair_lr / (1.0 + gnorm), 0.5 * repair_lr)[:, None]
    out = (1.0 - release_decay) * w - scale * g
    return out, rep_mask.astype(np.int64)


def benchmark_stewardship_repair(n: int = 2048, d: int = 64, seed: int = 204) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((n, d))
    g = rng.standard_normal((n, d)) * 0.15

    t0 = time.perf_counter()
    o_r, f_r = stewardship_repair_scalar_ref(w, g)
    t_ref = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(10):
        o_v, f_v = stewardship_repair_vectorized(w, g)
    t_vec = (time.perf_counter() - t1) / 10.0

    return {
        "module": "inside_r02_stewardship_repair_feedback_kernel_sim.py",
        "max_abs_diff": float(np.max(np.abs(o_r - o_v))),
        "flag_exact_match": float(np.mean(f_r == f_v)),
        "repair_trigger_rate": round(float(np.mean(f_v)), 4),
        "speedup_x": round(t_ref / max(1e-9, t_vec), 2),
        "scalar_ms": round(t_ref * 1000.0, 3),
        "vectorized_ms": round(t_vec * 1000.0, 3),
    }


if __name__ == "__main__":
    print(benchmark_stewardship_repair())
