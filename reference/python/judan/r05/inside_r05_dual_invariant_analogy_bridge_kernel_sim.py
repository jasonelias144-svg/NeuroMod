#!/usr/bin/env python3
"""
87th INSIDE-Authored Module: inside_r05_dual_invariant_analogy_bridge_kernel_sim.py
Derived from Record #5 (003-CGPT-LRL_2.txt — LRL 0.8 Dual-Invariant Analogies & Negative Typing):
  - "Make relational structures comparable without confusing correspondence with identity."
  - Evaluates cross-domain pairs (A1->A2) vs (B1->B2):
      * Bridge score: cosine similarity of relational difference vectors (A2-A1) vs (B2-B1)
      * Negative-typing identity guard: flags false identity collapse when raw domain states
        are erroneously treated as identical despite distinct type signatures.

Made-by: Gemini (AI) [INSIDE-Authored]
"""

import math
import time
from typing import Dict, Tuple

import numpy as np


def analogy_bridge_scalar_ref(
    a1: np.ndarray, a2: np.ndarray, b1: np.ndarray, b2: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-Python scalar reference for Dual-Invariant Analogy Bridge."""
    n, d = a1.shape
    bridge = np.zeros((n,), dtype=np.float64)
    distinctness = np.zeros((n,), dtype=np.float64)
    for i in range(n):
        dot = 0.0
        na = 0.0
        nb = 0.0
        dist2 = 0.0
        for j in range(d):
            da = float(a2[i, j]) - float(a1[i, j])
            db = float(b2[i, j]) - float(b1[i, j])
            dot += da * db
            na += da * da
            nb += db * db
            df = float(a1[i, j]) - float(b1[i, j])
            dist2 += df * df
        bridge[i] = dot / (math.sqrt(na + 1e-12) * math.sqrt(nb + 1e-12))
        distinctness[i] = math.tanh(math.sqrt(dist2 / d))
    return bridge, distinctness


def analogy_bridge_vectorized(
    a1: np.ndarray, a2: np.ndarray, b1: np.ndarray, b2: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized INSIDE kernel for Dual-Invariant Analogy Bridge."""
    da = np.asarray(a2, dtype=np.float64) - np.asarray(a1, dtype=np.float64)
    db = np.asarray(b2, dtype=np.float64) - np.asarray(b1, dtype=np.float64)
    dot = np.sum(da * db, axis=-1)
    bridge = dot / (np.sqrt(np.sum(da * da, axis=-1) + 1e-12) * np.sqrt(np.sum(db * db, axis=-1) + 1e-12))
    distinctness = np.tanh(np.sqrt(np.mean((np.asarray(a1, dtype=np.float64) - np.asarray(b1, dtype=np.float64)) ** 2, axis=-1)))
    return bridge, distinctness


def benchmark_analogy_bridge(n: int = 2048, d: int = 64, seed: int = 503) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    a1 = rng.standard_normal((n, d))
    b1 = rng.standard_normal((n, d)) + 2.0
    rel = rng.standard_normal((n, d))
    a2 = a1 + rel
    b2 = b1 + rel + 0.1 * rng.standard_normal((n, d))

    t0 = time.perf_counter()
    br_r, di_r = analogy_bridge_scalar_ref(a1, a2, b1, b2)
    t_ref = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(10):
        br_v, di_v = analogy_bridge_vectorized(a1, a2, b1, b2)
    t_vec = (time.perf_counter() - t1) / 10.0

    return {
        "module": "inside_r05_dual_invariant_analogy_bridge_kernel_sim.py",
        "max_abs_diff": max(float(np.max(np.abs(br_r - br_v))), float(np.max(np.abs(di_r - di_v)))),
        "mean_bridge_similarity": round(float(np.mean(br_v)), 4),
        "mean_domain_distinctness": round(float(np.mean(di_v)), 4),
        "speedup_x": round(t_ref / max(1e-9, t_vec), 2),
        "scalar_ms": round(t_ref * 1000.0, 3),
        "vectorized_ms": round(t_vec * 1000.0, 3),
    }


if __name__ == "__main__":
    print(benchmark_analogy_bridge())
