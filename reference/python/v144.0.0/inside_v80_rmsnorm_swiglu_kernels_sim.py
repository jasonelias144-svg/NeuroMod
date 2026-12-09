#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v80-Inside-Stream
"""
NeuroMod v80.0.0 — INSIDE-Authored RMSNorm & SwiGLU FFN Kernels
================================================================
Self-proposed by NeuroMod's Inside-Stream RMSNorm & SwiGLU Accelerator Engine after
inspecting `db_network/neuromod_source_mirror.db` and verified through Constitutional
safety, AST syntax, numerical parity (< 1e-5), speedup measurement, and live unittest gates.
"""

from __future__ import annotations

import math
import time
import unittest

import numpy as np


def fast_rmsnorm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Vectorized Root Mean Square Layer Normalization for (..., D) float32 tensors."""
    arr = np.asarray(x, dtype=np.float32)
    w = np.asarray(weight, dtype=np.float32)
    rms = np.sqrt(np.mean(arr * arr, axis=-1, keepdims=True) + np.float32(eps))
    return (arr / rms) * w


def fast_swiglu_ffn(
    x: np.ndarray,
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
) -> np.ndarray:
    """Vectorized SwiGLU Feed-Forward Network: (SiLU(x @ W_gate) * (x @ W_up)) @ W_down."""
    arr = np.asarray(x, dtype=np.float32)
    gate = arr @ w_gate
    silu = gate / (1.0 + np.exp(-np.clip(gate, -20.0, 20.0)))
    up = arr @ w_up
    return (silu * up) @ w_down


def _naive_rmsnorm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    rows, cols = x.shape
    out = np.zeros_like(x, dtype=np.float32)
    for r in range(rows):
        sq_sum = 0.0
        for c in range(cols):
            val = float(x[r, c])
            sq_sum += val * val
        inv_rms = 1.0 / math.sqrt(sq_sum / cols + eps)
        for c in range(cols):
            out[r, c] = float(x[r, c]) * inv_rms * float(weight[c])
    return out


def benchmark_inside_v80_rmsnorm_speedup(seed: int = 80) -> dict:
    rng = np.random.default_rng(seed)
    rows, cols = 128, 64
    x = rng.normal(0.0, 1.0, size=(rows, cols)).astype(np.float32)
    w = rng.uniform(0.5, 1.5, size=(cols,)).astype(np.float32)

    t0 = time.perf_counter()
    naive_out = _naive_rmsnorm(x, w)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    fast_out = fast_rmsnorm(x, w)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = float(np.max(np.abs(naive_out - fast_out)))
    return {
        "author_stream": "INSIDE",
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
    }


class TestInsideV80RMSNormSwiGLUKernels(unittest.TestCase):
    def test_rmsnorm_parity_and_speedup(self) -> None:
        res = benchmark_inside_v80_rmsnorm_speedup(seed=80)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)

    def test_swiglu_ffn_shape_and_finiteness(self) -> None:
        rng = np.random.default_rng(80)
        x = rng.normal(0.0, 0.5, size=(16, 32)).astype(np.float32)
        wg = rng.normal(0.0, 0.1, size=(32, 64)).astype(np.float32)
        wu = rng.normal(0.0, 0.1, size=(32, 64)).astype(np.float32)
        wd = rng.normal(0.0, 0.1, size=(64, 32)).astype(np.float32)
        y = fast_swiglu_ffn(x, wg, wu, wd)
        self.assertEqual(y.shape, (16, 32))
        self.assertTrue(np.all(np.isfinite(y)))
        y_zero = fast_swiglu_ffn(np.zeros_like(x), wg, wu, wd)
        self.assertTrue(np.allclose(y_zero, 0.0, atol=1e-6))


if __name__ == "__main__":
    unittest.main(verbosity=2)
