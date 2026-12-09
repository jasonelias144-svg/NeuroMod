#!/usr/bin/env python3
"""
73rd INSIDE-Authored Module: inside_r02_codex_recursive_loop_kernel_sim.py
Derived from Record #2 (002-CGPT-Living_Codex.txt):
  - Recursive Practice Loop:
      [EYE] SEE -> [OPEN-HANDS] ACCEPT -> [HEART] LOVE -> [BOLT] ACT -> [EYE] SEE
  - Implements a vectorized 4-stage closed-loop state update operator with bounded
    contraction guarantee and pure-Python scalar parity benchmark.

Made-by: Gemini (AI) [INSIDE-Authored]
"""

import math
import time
from typing import Dict, Tuple

import numpy as np


def codex_recursive_loop_scalar_ref(
    obs: np.ndarray,
    state: np.ndarray,
    value_dir: np.ndarray,
    accept_rate: float = 0.35,
    act_gain: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-Python scalar reference for [EYE]->[OPEN-HANDS]->[HEART]->[BOLT]->[EYE]."""
    n, d = obs.shape
    next_state = np.zeros((n, d), dtype=np.float64)
    coherence = np.zeros((n,), dtype=np.float64)
    for i in range(n):
        # [EYE] SEE: measure honest residual (obs - state)
        # [OPEN-HANDS] ACCEPT: integrate residual without distortion
        dot_hv = 0.0
        n_acc = 0.0
        n_val = 0.0
        acc = [0.0] * d
        for j in range(d):
            a_j = float(state[i, j]) + accept_rate * (float(obs[i, j]) - float(state[i, j]))
            acc[j] = a_j
            vj = float(value_dir[i, j])
            dot_hv += a_j * vj
            n_acc += a_j * a_j
            n_val += vj * vj
        # [HEART] LOVE: alignment weight in [0, 1]
        c = dot_hv / (math.sqrt(n_acc + 1e-8) * math.sqrt(n_val + 1e-8))
        w_heart = 0.5 * (max(-1.0, min(1.0, c)) + 1.0)
        coherence[i] = w_heart
        # [BOLT] ACT: bounded constructive update back into [EYE]
        for j in range(d):
            next_state[i, j] = acc[j] + act_gain * w_heart * math.tanh(float(value_dir[i, j]) - acc[j])
    return next_state, coherence


def codex_recursive_loop_vectorized(
    obs: np.ndarray,
    state: np.ndarray,
    value_dir: np.ndarray,
    accept_rate: float = 0.35,
    act_gain: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized INSIDE kernel for the Living Codex recursive practice loop."""
    o = np.asarray(obs, dtype=np.float64)
    s = np.asarray(state, dtype=np.float64)
    v = np.asarray(value_dir, dtype=np.float64)

    acc = s + accept_rate * (o - s)
    dot_hv = np.sum(acc * v, axis=-1)
    n_acc = np.sum(acc * acc, axis=-1)
    n_val = np.sum(v * v, axis=-1)
    c = np.clip(dot_hv / (np.sqrt(n_acc + 1e-8) * np.sqrt(n_val + 1e-8)), -1.0, 1.0)
    w_heart = 0.5 * (c + 1.0)
    next_state = acc + act_gain * w_heart[:, None] * np.tanh(v - acc)
    return next_state, w_heart


def benchmark_codex_loop(n: int = 2048, d: int = 64, seed: int = 201) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    obs = rng.standard_normal((n, d))
    state = rng.standard_normal((n, d))
    val = rng.standard_normal((n, d))

    t0 = time.perf_counter()
    s_ref, c_ref = codex_recursive_loop_scalar_ref(obs, state, val)
    t_ref = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(10):
        s_vec, c_vec = codex_recursive_loop_vectorized(obs, state, val)
    t_vec = (time.perf_counter() - t1) / 10.0

    return {
        "module": "inside_r02_codex_recursive_loop_kernel_sim.py",
        "max_abs_diff": max(float(np.max(np.abs(s_ref - s_vec))), float(np.max(np.abs(c_ref - c_vec)))),
        "mean_heart_coherence": round(float(np.mean(c_vec)), 4),
        "speedup_x": round(t_ref / max(1e-9, t_vec), 2),
        "scalar_ms": round(t_ref * 1000.0, 3),
        "vectorized_ms": round(t_vec * 1000.0, 3),
    }


if __name__ == "__main__":
    print(benchmark_codex_loop())
