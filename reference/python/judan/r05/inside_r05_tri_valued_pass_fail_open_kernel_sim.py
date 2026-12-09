#!/usr/bin/env python3
"""
86th INSIDE-Authored Module: inside_r05_tri_valued_pass_fail_open_kernel_sim.py
Derived from Record #5 (003-CGPT-LRL_2.txt — Three-Valued Epistemic Logic: FAIL / OPEN / PASS):
  - Refuses premature binary classification when epistemic uncertainty is high:
      0 = FAIL (low evidence, low uncertainty)
      1 = OPEN (high uncertainty OR borderline evidence — explicitly held open)
      2 = PASS (high evidence, low uncertainty)

Made-by: Gemini (AI) [INSIDE-Authored]
"""

import time
from typing import Dict, Tuple

import numpy as np


def tri_logic_scalar_ref(
    evidence: np.ndarray, uncertainty: np.ndarray, u_max: float = 0.35
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-Python scalar reference for FAIL / OPEN / PASS epistemic classifier."""
    n = evidence.shape[0]
    states = np.zeros((n,), dtype=np.int64)
    margin = np.zeros((n,), dtype=np.float64)
    for i in range(n):
        ev = float(evidence[i])
        un = float(uncertainty[i])
        if un > u_max or (0.35 <= ev <= 0.65):
            states[i] = 1  # OPEN
            margin[i] = 0.0
        elif ev > 0.65:
            states[i] = 2  # PASS
            margin[i] = (ev - 0.65) * (1.0 - un)
        else:
            states[i] = 0  # FAIL
            margin[i] = (0.35 - ev) * (1.0 - un)
    return states, margin


def tri_logic_vectorized(
    evidence: np.ndarray, uncertainty: np.ndarray, u_max: float = 0.35
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized INSIDE kernel for FAIL / OPEN / PASS epistemic classifier."""
    ev = np.asarray(evidence, dtype=np.float64)
    un = np.asarray(uncertainty, dtype=np.float64)
    is_open = (un > u_max) | ((ev >= 0.35) & (ev <= 0.65))
    is_pass = (~is_open) & (ev > 0.65)
    states = np.where(is_open, 1, np.where(is_pass, 2, 0)).astype(np.int64)
    margin = np.where(
        is_open, 0.0, np.where(is_pass, (ev - 0.65) * (1.0 - un), (0.35 - ev) * (1.0 - un))
    )
    return states, margin


def benchmark_tri_logic(n: int = 8192, seed: int = 502) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    ev = rng.uniform(0.0, 1.0, size=(n,))
    un = rng.uniform(0.0, 0.6, size=(n,))

    t0 = time.perf_counter()
    s_r, m_r = tri_logic_scalar_ref(ev, un)
    t_ref = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(20):
        s_v, m_v = tri_logic_vectorized(ev, un)
    t_vec = (time.perf_counter() - t1) / 20.0

    return {
        "module": "inside_r05_tri_valued_pass_fail_open_kernel_sim.py",
        "max_abs_diff": float(np.max(np.abs(m_r - m_v))),
        "state_exact_match": float(np.mean(s_r == s_v)),
        "open_rate_pct": round(100.0 * float(np.mean(s_v == 1)), 2),
        "speedup_x": round(t_ref / max(1e-9, t_vec), 2),
        "scalar_ms": round(t_ref * 1000.0, 3),
        "vectorized_ms": round(t_vec * 1000.0, 4),
    }


if __name__ == "__main__":
    print(benchmark_tri_logic())
