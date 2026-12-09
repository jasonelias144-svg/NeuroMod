#!/usr/bin/env python3
"""
82nd INSIDE-Authored Module: inside_r04_reflexive_compression_lineage_kernel_sim.py
Derived from Record #4 (003-CGPT-LRL_1.txt — LRL 0.3 Reflexive Compression):
  - Projects state into a compact reflexive bottleneck and reconstructs it via
    orthogonal-transpose decoding, computing exact compression fidelity and
    lineage-preservation score.

Made-by: Gemini (AI) [INSIDE-Authored]
"""

import math
import time
from typing import Dict, Tuple

import numpy as np


def reflexive_compress_scalar_ref(
    x: np.ndarray, proj: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-Python scalar reference for LRL 0.3 Reflexive Compression."""
    n, d = x.shape
    k = proj.shape[1]
    z = np.zeros((n, k), dtype=np.float64)
    x_hat = np.zeros((n, d), dtype=np.float64)
    fidelity = np.zeros((n,), dtype=np.float64)
    for i in range(n):
        for c in range(k):
            s = 0.0
            for j in range(d):
                s += float(x[i, j]) * float(proj[j, c])
            z[i, c] = s
        dot = 0.0
        nx = 0.0
        nh = 0.0
        for j in range(d):
            r = 0.0
            for c in range(k):
                r += z[i, c] * float(proj[j, c])
            x_hat[i, j] = r
            xj = float(x[i, j])
            dot += xj * r
            nx += xj * xj
            nh += r * r
        fidelity[i] = dot / (math.sqrt(nx + 1e-12) * math.sqrt(nh + 1e-12))
    return z, x_hat, fidelity


def reflexive_compress_vectorized(
    x: np.ndarray, proj: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized INSIDE kernel for LRL 0.3 Reflexive Compression."""
    x64 = np.asarray(x, dtype=np.float64)
    p64 = np.asarray(proj, dtype=np.float64)
    z = x64 @ p64
    x_hat = z @ p64.T
    dot = np.sum(x64 * x_hat, axis=-1)
    nx = np.sum(x64 * x64, axis=-1)
    nh = np.sum(x_hat * x_hat, axis=-1)
    fidelity = dot / (np.sqrt(nx + 1e-12) * np.sqrt(nh + 1e-12))
    return z, x_hat, fidelity


def benchmark_reflexive_compression(
    n: int = 512, d: int = 64, k: int = 16, seed: int = 402
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, d))
    q, _ = np.linalg.qr(rng.standard_normal((d, k)))

    t0 = time.perf_counter()
    z_r, h_r, f_r = reflexive_compress_scalar_ref(x, q)
    t_ref = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(20):
        z_v, h_v, f_v = reflexive_compress_vectorized(x, q)
    t_vec = (time.perf_counter() - t1) / 20.0

    return {
        "module": "inside_r04_reflexive_compression_lineage_kernel_sim.py",
        "max_abs_diff": max(
            float(np.max(np.abs(z_r - z_v))),
            float(np.max(np.abs(h_r - h_v))),
            float(np.max(np.abs(f_r - f_v))),
        ),
        "compression_ratio_x": round(d / float(k), 2),
        "mean_lineage_fidelity": round(float(np.mean(f_v)), 4),
        "speedup_x": round(t_ref / max(1e-9, t_vec), 2),
        "scalar_ms": round(t_ref * 1000.0, 3),
        "vectorized_ms": round(t_vec * 1000.0, 4),
    }


if __name__ == "__main__":
    print(benchmark_reflexive_compression())
