#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v92-Inside-Stream
"""
NeuroMod v92.0.0 — INSIDE-Authored StreamingLLM Sliding-Window & Attention-Sink Kernels (17th INSIDE Module)
=============================================================================================================
Self-proposed by NeuroMod's Inside-Stream StreamingLLM Engine after inspecting
`db_network/neuromod_source_mirror.db` and verified through Constitutional safety, AST
syntax, numerical parity (< 1e-5), speedup measurement, and live unittest gates.
"""

from __future__ import annotations

import math
import time
import unittest

import numpy as np


def fast_build_sink_window_mask(seq_len: int, n_sink: int = 4, window_size: int = 16) -> np.ndarray:
    """Build boolean causal mask (T, T) keeping first `n_sink` tokens plus local `window_size`."""
    idx = np.arange(seq_len, dtype=np.int32)
    q_pos = idx[:, None]
    k_pos = idx[None, :]
    causal = k_pos <= q_pos
    in_sink = k_pos < int(n_sink)
    in_window = (q_pos - k_pos) < int(window_size)
    return causal & (in_sink | in_window)


def fast_sliding_window_sink_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    n_sink: int = 4,
    window_size: int = 16,
) -> np.ndarray:
    """Vectorized StreamingLLM attention with permanent attention sinks + local sliding window."""
    qf = np.asarray(q, dtype=np.float32)
    kf = np.asarray(k, dtype=np.float32)
    vf = np.asarray(v, dtype=np.float32)
    T, D = qf.shape
    scale = 1.0 / math.sqrt(float(D))
    scores = (qf @ kf.T) * scale
    mask = fast_build_sink_window_mask(T, n_sink=n_sink, window_size=window_size)
    scores = np.where(mask, scores, -1e9)
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    exp_s = np.exp(scores)
    weights = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
    return (weights @ vf).astype(np.float32)


def _naive_sliding_window_sink_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    n_sink: int = 4,
    window_size: int = 16,
) -> np.ndarray:
    T, D = q.shape
    scale = 1.0 / math.sqrt(float(D))
    out = np.zeros((T, D), dtype=np.float32)
    for i in range(T):
        allowed = [j for j in range(i + 1) if (j < n_sink) or ((i - j) < window_size)]
        raw = []
        for j in allowed:
            dot = 0.0
            for d in range(D):
                dot += float(q[i, d]) * float(k[j, d])
            raw.append(dot * scale)
        m = max(raw)
        exps = [math.exp(x - m) for x in raw]
        denom = sum(exps)
        for d in range(D):
            acc = 0.0
            for idx_a, j in enumerate(allowed):
                acc += (exps[idx_a] / denom) * float(v[j, d])
            out[i, d] = acc
    return out


def benchmark_inside_v92_sink_window_speedup(seed: int = 92) -> dict:
    rng = np.random.default_rng(seed)
    T, D = 96, 32
    q = rng.normal(0.0, 0.3, size=(T, D)).astype(np.float32)
    k = rng.normal(0.0, 0.3, size=(T, D)).astype(np.float32)
    v = rng.normal(0.0, 0.3, size=(T, D)).astype(np.float32)

    t0 = time.perf_counter()
    naive_out = _naive_sliding_window_sink_attention(q, k, v, n_sink=4, window_size=16)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    fast_out = fast_sliding_window_sink_attention(q, k, v, n_sink=4, window_size=16)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = float(np.max(np.abs(naive_out - fast_out)))
    return {
        "author_stream": "INSIDE",
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
    }


class TestInsideV92SlidingWindowSinkKernels(unittest.TestCase):
    def test_sink_window_parity_and_speedup(self) -> None:
        res = benchmark_inside_v92_sink_window_speedup(seed=92)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)

    def test_sink_mask_structure(self) -> None:
        m = fast_build_sink_window_mask(32, n_sink=4, window_size=8)
        self.assertTrue(bool(m[31, 0]))   # sink token retained
        self.assertFalse(bool(m[31, 10])) # evicted mid-sequence token
        self.assertTrue(bool(m[31, 24]))  # inside sliding window


if __name__ == "__main__":
    unittest.main(verbosity=2)
