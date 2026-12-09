#!/usr/bin/env python3
"""
83rd INSIDE-Authored Module: inside_r04_gamma_phi_release_operator_kernel_sim.py
Derived from Record #4 (003-CGPT-LRL_1.txt — Gamma / Phi / Delta / Release Dynamics):
  - Combines golden-ratio harmonic scaling (Phi = (1 + sqrt(5))/2),
    curvature damping (Gamma), relational change (Delta), and controlled Release
    into a contraction-stable state update operator.

Made-by: Gemini (AI) [INSIDE-Authored]
"""

import math
import time
from typing import Dict, Tuple

import numpy as np


PHI = 0.5 * (1.0 + math.sqrt(5.0))
INV_PHI = 1.0 / PHI


def gamma_phi_release_scalar_ref(
    state: np.ndarray, delta: np.ndarray, gamma: float = 0.25, release: float = 0.08
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-Python scalar reference for Gamma/Phi/Delta/Release operator."""
    n, d = state.shape
    out = np.zeros((n, d), dtype=np.float64)
    energy = np.zeros((n,), dtype=np.float64)
    for i in range(n):
        e2 = 0.0
        for j in range(d):
            s = float(state[i, j])
            dl = float(delta[i, j])
            # Golden-ratio damped update with smooth Release
            val = (1.0 - release) * s + (INV_PHI * dl) / (1.0 + gamma * abs(dl))
            out[i, j] = val
            e2 += val * val
        energy[i] = math.sqrt(e2 / d)
    return out, energy


def gamma_phi_release_vectorized(
    state: np.ndarray, delta: np.ndarray, gamma: float = 0.25, release: float = 0.08
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized INSIDE kernel for Gamma/Phi/Delta/Release operator."""
    s = np.asarray(state, dtype=np.float64)
    dl = np.asarray(delta, dtype=np.float64)
    out = (1.0 - release) * s + (INV_PHI * dl) / (1.0 + gamma * np.abs(dl))
    energy = np.sqrt(np.mean(out * out, axis=-1))
    return out, energy


def benchmark_gamma_phi_release(n: int = 2048, d: int = 64, seed: int = 403) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    state = rng.standard_normal((n, d))
    delta = rng.standard_normal((n, d))

    t0 = time.perf_counter()
    o_r, e_r = gamma_phi_release_scalar_ref(state, delta)
    t_ref = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(10):
        o_v, e_v = gamma_phi_release_vectorized(state, delta)
    t_vec = (time.perf_counter() - t1) / 10.0

    return {
        "module": "inside_r04_gamma_phi_release_operator_kernel_sim.py",
        "max_abs_diff": max(float(np.max(np.abs(o_r - o_v))), float(np.max(np.abs(e_r - e_v)))),
        "mean_post_energy": round(float(np.mean(e_v)), 4),
        "speedup_x": round(t_ref / max(1e-9, t_vec), 2),
        "scalar_ms": round(t_ref * 1000.0, 3),
        "vectorized_ms": round(t_vec * 1000.0, 3),
    }


if __name__ == "__main__":
    print(benchmark_gamma_phi_release())
