#!/usr/bin/env python3
"""
77th INSIDE-Authored Module: inside_r03_lrl_seed_chain_kernel_sim.py
Derived from Record #3 (003-CGPT-LRL_0.txt — Living Kernel v0.1 Genesis Specification):
  - 13-Stage Genesis Seed Chain:
      0:Potential -> 1:Awareness -> 2:Inquiry -> 3:Care -> 4:Discernment ->
      5:Agency -> 6:Cycle -> 7:Repair -> 8:Growth -> 9:Acceptance ->
      10:Peace -> 11:Release -> 12:Return
  - Implements a vectorized cyclic Markov-phase transition and harmonic return
    operator over the 13-stage simplex, verified against pure-Python scalar reference.

Made-by: Gemini (AI) [INSIDE-Authored]
"""

import math
import time
from typing import Dict, Tuple

import numpy as np


SEED_STAGES = (
    "Potential", "Awareness", "Inquiry", "Care", "Discernment",
    "Agency", "Cycle", "Repair", "Growth", "Acceptance",
    "Peace", "Release", "Return",
)


def seed_chain_step_scalar_ref(
    dist: np.ndarray, advance_rate: float = 0.35, return_pull: float = 0.08
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-Python scalar reference for 13-stage cyclic Genesis Seed transition."""
    n, k = dist.shape
    out = np.zeros((n, k), dtype=np.float64)
    closure_err = np.zeros((n,), dtype=np.float64)
    stay = 1.0 - advance_rate - return_pull
    for i in range(n):
        s_tot = 0.0
        for j in range(k):
            prev_j = (j - 1) % k
            val = stay * float(dist[i, j]) + advance_rate * float(dist[i, prev_j])
            if j == 0:
                val += return_pull * float(dist[i, k - 1])
            else:
                val += return_pull * float(dist[i, j])
            out[i, j] = val
            s_tot += val
        for j in range(k):
            out[i, j] /= max(1e-12, s_tot)
        # Measure cyclic conservation (sum = 1.0)
        closure_err[i] = abs(sum(out[i, j] for j in range(k)) - 1.0)
    return out, closure_err


def seed_chain_step_vectorized(
    dist: np.ndarray, advance_rate: float = 0.35, return_pull: float = 0.08
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized INSIDE kernel for 13-stage cyclic Genesis Seed transition."""
    d = np.asarray(dist, dtype=np.float64)
    stay = 1.0 - advance_rate - return_pull
    rolled = np.roll(d, shift=1, axis=-1)
    ret = d.copy()
    ret[:, 0] = d[:, -1]
    out = stay * d + advance_rate * rolled + return_pull * ret
    out /= np.maximum(1e-12, np.sum(out, axis=-1, keepdims=True))
    closure_err = np.abs(np.sum(out, axis=-1) - 1.0)
    return out, closure_err


def benchmark_seed_chain(n: int = 2048, seed: int = 301) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    raw = rng.uniform(0.01, 1.0, size=(n, 13))
    dist = raw / np.sum(raw, axis=-1, keepdims=True)

    t0 = time.perf_counter()
    o_r, e_r = seed_chain_step_scalar_ref(dist)
    t_ref = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(10):
        o_v, e_v = seed_chain_step_vectorized(dist)
    t_vec = (time.perf_counter() - t1) / 10.0

    return {
        "module": "inside_r03_lrl_seed_chain_kernel_sim.py",
        "max_abs_diff": float(np.max(np.abs(o_r - o_v))),
        "max_simplex_closure_err": float(np.max(e_v)),
        "speedup_x": round(t_ref / max(1e-9, t_vec), 2),
        "scalar_ms": round(t_ref * 1000.0, 3),
        "vectorized_ms": round(t_vec * 1000.0, 3),
    }


if __name__ == "__main__":
    print(benchmark_seed_chain())
