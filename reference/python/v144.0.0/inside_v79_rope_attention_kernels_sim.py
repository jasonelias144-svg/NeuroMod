#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v79-Inside-Stream
"""
NeuroMod v79.0.0 — INSIDE-Authored RoPE & Causal Attention Kernels
===================================================================
Self-proposed by NeuroMod's Inside-Stream RoPE Accelerator Engine after inspecting
`db_network/neuromod_source_mirror.db` and verified through Constitutional safety,
AST syntax, numerical parity (< 1e-5), speedup measurement, and live unittest gates.
"""

from __future__ import annotations

import time
import unittest
from typing import Tuple

import numpy as np


def fast_apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Vectorized Rotary Positional Embedding (RoPE) for (seq_len, head_dim) float32 tensors."""
    arr = np.asarray(x, dtype=np.float32)
    x_even = arr[..., 0::2]
    x_odd = arr[..., 1::2]
    out = np.empty_like(arr)
    out[..., 0::2] = x_even * cos - x_odd * sin
    out[..., 1::2] = x_even * sin + x_odd * cos
    return out


def fast_causal_scaled_dot_attention(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Vectorized causal masked scaled dot-product attention for (T, D) float32 tensors."""
    t_len, d_k = q.shape
    scores = (q @ k.T) / np.sqrt(float(d_k))
    mask = np.triu(np.ones((t_len, t_len), dtype=bool), k=1)
    scores = np.where(mask, -1e9, scores)
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    return probs @ v


def _naive_apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    t_len, d = x.shape
    out = np.zeros_like(x, dtype=np.float32)
    for t in range(t_len):
        for j in range(0, d, 2):
            c = float(cos[t, j // 2])
            s = float(sin[t, j // 2])
            xe = float(x[t, j])
            xo = float(x[t, j + 1])
            out[t, j] = xe * c - xo * s
            out[t, j + 1] = xe * s + xo * c
    return out


def benchmark_inside_v79_rope_speedup(seed: int = 79) -> dict:
    rng = np.random.default_rng(seed)
    t_len, d = 128, 64
    x = rng.normal(0.0, 1.0, size=(t_len, d)).astype(np.float32)
    pos = np.arange(t_len, dtype=np.float32)[:, None]
    inv_freq = 1.0 / (10000.0 ** (np.arange(0, d, 2, dtype=np.float32)[None, :] / d))
    angles = pos * inv_freq
    cos, sin = np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)

    t0 = time.perf_counter()
    naive_out = _naive_apply_rope(x, cos, sin)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    fast_out = fast_apply_rope(x, cos, sin)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = float(np.max(np.abs(naive_out - fast_out)))
    return {
        "author_stream": "INSIDE",
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
    }


class TestInsideV79RoPEAttentionKernels(unittest.TestCase):
    def test_rope_parity_and_speedup(self) -> None:
        res = benchmark_inside_v79_rope_speedup(seed=79)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)

    def test_causal_attention_causality(self) -> None:
        rng = np.random.default_rng(79)
        q = rng.normal(0.0, 1.0, size=(8, 16)).astype(np.float32)
        k = rng.normal(0.0, 1.0, size=(8, 16)).astype(np.float32)
        v = rng.normal(0.0, 1.0, size=(8, 16)).astype(np.float32)
        out1 = fast_causal_scaled_dot_attention(q, k, v)
        v_mod = v.copy()
        v_mod[7] += 100.0
        out2 = fast_causal_scaled_dot_attention(q, k, v_mod)
        self.assertTrue(np.allclose(out1[:7], out2[:7], atol=1e-5))


if __name__ == "__main__":
    unittest.main(verbosity=2)
