#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v121-Inside-Stream
"""
NeuroMod v121.0.0 — INSIDE-Authored 11-Squared (121) Sparse Grid Kernel (46th INSIDE)
======================================================================================
Self-proposed by NeuroMod's Inside-Stream 11-Squared Grid Engine (46th INSIDE)
and verified through Constitutional safety, AST syntax, numerical parity (< 1e-5), speedup
measurement (> 2.0x), and live unittest gates.

Implements vectorized 11x11 (=121) Sparse Grid Contraction & Marginal Symmetry Coherence over (B, M, M, D):
  - Computes stable 2D softmax weights `w` over the M*M=121 grid cells.
  - Computes gated contraction `out = sum(w[:, :, :, None] * grid_states, axis=(1, 2)) * g[:, None]`.
  - Computes row/column marginal symmetry coherence:
    `row_m = sum(w, axis=2)`, `col_m = sum(w, axis=1)`,
    `coherence = (1.0 - 0.5 * sum(|row_m - col_m|, axis=1)) * g`.
  - Returns `(out, coherence, mean_coherence)`.
"""

from __future__ import annotations

import math
import time
import unittest
from typing import Any, Dict

import numpy as np


def fast_eleven_squared_18x_sparse_grid_kernel(
    grid_states: np.ndarray,
    grid_logits: np.ndarray,
    cert_gates: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Vectorized 11x11 (=121) Sparse Grid Contraction & Marginal Symmetry Coherence Kernel."""
    x = np.asarray(grid_states, dtype=np.float32)
    lg = np.asarray(grid_logits, dtype=np.float32)
    g = np.clip(np.asarray(cert_gates, dtype=np.float32), 0.0, 1.0)
    if x.ndim != 4 or x.shape[1] != x.shape[2]:
        raise ValueError(f"Expected 4D square grid (B, M, M, D), got {x.shape}")
    if lg.shape != x.shape[:3]:
        raise ValueError(f"Expected grid_logits shape {x.shape[:3]}, got {lg.shape}")

    bsz, m = x.shape[0], x.shape[1]
    flat_lg = lg.reshape(bsz, m * m)
    shifted = flat_lg - np.max(flat_lg, axis=1, keepdims=True)
    ex = np.exp(shifted)
    w = (ex / np.sum(ex, axis=1, keepdims=True)).reshape(bsz, m, m)

    out = (np.sum(w[:, :, :, None] * x, axis=(1, 2)) * g[:, None]).astype(np.float32)
    row_m = np.sum(w, axis=2)
    col_m = np.sum(w, axis=1)
    coherence = ((np.float32(1.0) - np.float32(0.5) * np.sum(np.abs(row_m - col_m), axis=1)) * g).astype(np.float32)
    mean_coh = float(np.mean(coherence))
    return out, coherence, mean_coh


def _naive_eleven_squared_18x_sparse_grid_kernel(
    grid_states: np.ndarray,
    grid_logits: np.ndarray,
    cert_gates: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    bsz, m, _, dim = grid_states.shape
    out = np.zeros((bsz, dim), dtype=np.float32)
    coherence = np.zeros(bsz, dtype=np.float32)

    for b in range(bsz):
        gb = min(1.0, max(0.0, float(cert_gates[b])))
        mx = max(float(grid_logits[b, r, c]) for r in range(m) for c in range(m))
        ex = [[math.exp(float(grid_logits[b, r, c]) - mx) for c in range(m)] for r in range(m)]
        s_ex = sum(ex[r][c] for r in range(m) for c in range(m))
        w = [[ex[r][c] / s_ex for c in range(m)] for r in range(m)]

        for j in range(dim):
            acc = 0.0
            for r in range(m):
                for c in range(m):
                    acc += w[r][c] * float(grid_states[b, r, c, j])
            out[b, j] = acc * gb

        row_m = [sum(w[r][c] for c in range(m)) for r in range(m)]
        col_m = [sum(w[r][c] for r in range(m)) for c in range(m)]
        l1 = sum(abs(row_m[i] - col_m[i]) for i in range(m))
        coherence[b] = (1.0 - 0.5 * l1) * gb

    mean_coh = float(sum(float(coherence[b]) for b in range(bsz)) / float(bsz))
    return out, coherence, mean_coh


def benchmark_inside_v121_eleven_squared_grid_speedup(seed: int = 121) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    bsz, m, dim = 16, 11, 16
    states = rng.normal(0.0, 0.5, size=(bsz, m, m, dim)).astype(np.float32)
    logits = rng.normal(0.0, 0.25, size=(bsz, m, m)).astype(np.float32)
    g = rng.uniform(0.92, 1.0, size=(bsz,)).astype(np.float32)

    t0 = time.perf_counter()
    on, cn, mn = _naive_eleven_squared_18x_sparse_grid_kernel(states, logits, g)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    of, cf, mf = fast_eleven_squared_18x_sparse_grid_kernel(states, logits, g)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = max(
        float(np.max(np.abs(on - of))),
        float(np.max(np.abs(cn - cf))),
        abs(mn - mf),
    )
    return {
        "author_stream": "INSIDE",
        "shape": [bsz, m, m, dim],
        "cells": m * m,
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
        "mean_coherence": round(mf, 6),
    }


class TestInsideV121ElevenSquaredGridKernel(unittest.TestCase):
    def test_eleven_squared_grid_parity_and_speedup(self) -> None:
        res = benchmark_inside_v121_eleven_squared_grid_speedup(seed=121)
        self.assertEqual(res["cells"], 121)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)
        self.assertGreater(res["mean_coherence"], 0.80)

    def test_zero_gate_halts_grid(self) -> None:
        states = np.ones((2, 11, 11, 8), dtype=np.float32)
        logits = np.zeros((2, 11, 11), dtype=np.float32)
        g = np.array([0.96, 0.0], dtype=np.float32)
        out, coh, mean_c = fast_eleven_squared_18x_sparse_grid_kernel(states, logits, g)
        self.assertGreater(float(coh[0]), 0.90)
        self.assertEqual(float(coh[1]), 0.0)
        self.assertEqual(float(np.max(np.abs(out[1]))), 0.0)
        self.assertGreater(mean_c, 0.45)


if __name__ == "__main__":
    unittest.main(verbosity=2)
