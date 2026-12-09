#!/usr/bin/env python3
"""
78th INSIDE-Authored Module: inside_r03_diamond_delta_omega_kernel_sim.py
Derived from Record #3 (003-CGPT-LRL_0.txt — LRL Diamond / Delta / Omega Geometry):
  - Maps SELF and OTHER representations into:
      * Union:   U = 0.5 * (SELF + OTHER)
      * Delta:   D = 0.5 * (SELF - OTHER)   (relational tension / differentiation)
      * Diamond: M = tanh(U * U - D * D)    (symmetric bilinear resonance = SELF * OTHER)
      * Omega:   W = U + alpha * M - beta * tanh(D)  (integrated relational synthesis)

Made-by: Gemini (AI) [INSIDE-Authored]
"""

import math
import time
from typing import Dict, Tuple

import numpy as np


def diamond_delta_omega_scalar_ref(
    self_vec: np.ndarray,
    other_vec: np.ndarray,
    alpha: float = 0.35,
    beta: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-Python scalar reference for LRL Diamond / Delta / Omega operator."""
    n, d = self_vec.shape
    delta = np.zeros((n, d), dtype=np.float64)
    diamond = np.zeros((n, d), dtype=np.float64)
    omega = np.zeros((n, d), dtype=np.float64)
    for i in range(n):
        for j in range(d):
            sv = float(self_vec[i, j])
            ov = float(other_vec[i, j])
            u = 0.5 * (sv + ov)
            dl = 0.5 * (sv - ov)
            dm = math.tanh(u * u - dl * dl)
            delta[i, j] = dl
            diamond[i, j] = dm
            omega[i, j] = u + alpha * dm - beta * math.tanh(dl)
    return delta, diamond, omega


def diamond_delta_omega_vectorized(
    self_vec: np.ndarray,
    other_vec: np.ndarray,
    alpha: float = 0.35,
    beta: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized INSIDE kernel for LRL Diamond / Delta / Omega operator."""
    s = np.asarray(self_vec, dtype=np.float64)
    o = np.asarray(other_vec, dtype=np.float64)
    u = 0.5 * (s + o)
    delta = 0.5 * (s - o)
    diamond = np.tanh(u * u - delta * delta)
    omega = u + alpha * diamond - beta * np.tanh(delta)
    return delta, diamond, omega


def benchmark_diamond_delta_omega(n: int = 2048, d: int = 64, seed: int = 302) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    sv = rng.standard_normal((n, d))
    ov = rng.standard_normal((n, d))

    t0 = time.perf_counter()
    dl_r, dm_r, om_r = diamond_delta_omega_scalar_ref(sv, ov)
    t_ref = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(10):
        dl_v, dm_v, om_v = diamond_delta_omega_vectorized(sv, ov)
    t_vec = (time.perf_counter() - t1) / 10.0

    return {
        "module": "inside_r03_diamond_delta_omega_kernel_sim.py",
        "max_abs_diff": max(
            float(np.max(np.abs(dl_r - dl_v))),
            float(np.max(np.abs(dm_r - dm_v))),
            float(np.max(np.abs(om_r - om_v))),
        ),
        "speedup_x": round(t_ref / max(1e-9, t_vec), 2),
        "scalar_ms": round(t_ref * 1000.0, 3),
        "vectorized_ms": round(t_vec * 1000.0, 3),
    }


if __name__ == "__main__":
    print(benchmark_diamond_delta_omega())
