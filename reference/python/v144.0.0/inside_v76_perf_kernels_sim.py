#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v76-Inside-Stream
"""
NeuroMod v76.0.0 — INSIDE-Authored Performance Kernels (`inside_v76_perf_kernels_sim.py`)
==========================================================================================
Self-proposed by NeuroMod's Inside-Stream Coding Engine after inspecting
`db_network/neuromod_source_mirror.db` and verified through Constitutional safety,
AST syntax, numerical parity (< 1e-5), speedup measurement, and live unittest gates.
"""

from __future__ import annotations

import time
import unittest
from typing import List, Tuple

import numpy as np


def fast_topk_softmax_routing(logits: np.ndarray, top_k: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized top-k sparse MoE routing using np.argpartition (O(E) vs O(E log E))."""
    x = np.asarray(logits, dtype=np.float32)
    e = x.shape[-1]
    k = min(max(1, top_k), e)
    idx = np.argpartition(x, -k, axis=-1)[..., -k:]
    vals = np.take_along_axis(x, idx, axis=-1)
    order = np.argsort(-vals, axis=-1)
    top_idx = np.take_along_axis(idx, order, axis=-1)
    top_vals = np.take_along_axis(vals, order, axis=-1)
    shifted = top_vals - np.max(top_vals, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    weights = exps / np.sum(exps, axis=-1, keepdims=True)
    return top_idx, weights


def fast_batch_cosine_similarity(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Vectorized row-wise cosine similarity for ORT FP32/Int8 parity verification."""
    a_arr = np.asarray(a, dtype=np.float32)
    b_arr = np.asarray(b, dtype=np.float32)
    dot = np.sum(a_arr * b_arr, axis=-1)
    denom = np.maximum(np.linalg.norm(a_arr, axis=-1) * np.linalg.norm(b_arr, axis=-1), eps)
    return dot / denom


def fast_salience_topk_prune(keys: List[str], saliences: np.ndarray, max_entries: int = 16) -> List[str]:
    """O(N) top-k salience pruning for bounded apoptosis ledgers."""
    n = len(keys)
    if n <= max_entries:
        return list(keys)
    scores = np.asarray(saliences, dtype=np.float32)
    keep_idx = np.argpartition(scores, -max_entries)[-max_entries:]
    keep_idx = keep_idx[np.argsort(-scores[keep_idx])]
    return [keys[int(i)] for i in keep_idx]


def _naive_topk_softmax_routing(logits: np.ndarray, top_k: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    rows, cols = logits.shape
    out_idx = np.zeros((rows, top_k), dtype=np.int64)
    out_w = np.zeros((rows, top_k), dtype=np.float32)
    for r in range(rows):
        pairs = sorted(((float(logits[r, c]), c) for c in range(cols)), reverse=True)[:top_k]
        m = max(v for v, _ in pairs)
        exps = [float(np.exp(v - m)) for v, _ in pairs]
        s = sum(exps)
        for j, ((_, c), e) in enumerate(zip(pairs, exps)):
            out_idx[r, j] = c
            out_w[r, j] = e / s
    return out_idx, out_w


def benchmark_inside_speedup(seed: int = 76) -> dict:
    rng = np.random.default_rng(seed)
    logits = rng.normal(0.0, 1.0, size=(256, 27)).astype(np.float32)
    t0 = time.perf_counter()
    for _ in range(5):
        n_idx, n_w = _naive_topk_softmax_routing(logits, top_k=2)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    for _ in range(5):
        f_idx, f_w = fast_topk_softmax_routing(logits, top_k=2)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = float(np.max(np.abs(n_w - f_w)))
    idx_match = bool(np.array_equal(n_idx, f_idx))
    return {
        "author_stream": "INSIDE",
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
        "index_exact_match": idx_match,
    }


class TestInsideV76PerfKernels(unittest.TestCase):
    def test_routing_parity_and_speedup(self) -> None:
        res = benchmark_inside_speedup(seed=76)
        self.assertTrue(res["index_exact_match"])
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 1.5)

    def test_batch_cosine_and_prune(self) -> None:
        a = np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float32)
        b = np.array([[1.0, 0.0], [0.0, 5.0]], dtype=np.float32)
        cos = fast_batch_cosine_similarity(a, b)
        self.assertTrue(np.allclose(cos, np.array([1.0, 1.0], dtype=np.float32), atol=1e-5))
        kept = fast_salience_topk_prune([f"k{i}" for i in range(24)], np.arange(24, dtype=np.float32), max_entries=16)
        self.assertEqual(len(kept), 16)
        self.assertEqual(kept[0], "k23")


if __name__ == "__main__":
    unittest.main(verbosity=2)
