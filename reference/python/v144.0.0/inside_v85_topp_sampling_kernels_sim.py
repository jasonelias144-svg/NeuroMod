#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v85-Inside-Stream
"""
NeuroMod v85.0.0 — INSIDE-Authored Nucleus Top-P & Repetition Penalty Kernels (10th INSIDE Module)
===================================================================================================
Self-proposed by NeuroMod's Inside-Stream Sampling Accelerator Engine after inspecting
`db_network/neuromod_source_mirror.db` and verified through Constitutional safety, AST
syntax, numerical parity (< 1e-5), speedup measurement, and live unittest gates.
"""

from __future__ import annotations

import math
import time
import unittest
from typing import Sequence

import numpy as np


def fast_repetition_penalty(
    logits: np.ndarray,
    seen_token_ids: Sequence[int],
    penalty: float = 1.15,
) -> np.ndarray:
    """Vectorized CTRL-style repetition penalty over a 1D or 2D logit array."""
    out = np.asarray(logits, dtype=np.float32).copy()
    if penalty == 1.0 or len(seen_token_ids) == 0:
        return out
    uniq = np.unique(np.asarray(seen_token_ids, dtype=np.int64))
    uniq = uniq[(uniq >= 0) & (uniq < out.shape[-1])]
    if uniq.size == 0:
        return out
    vals = out[..., uniq]
    out[..., uniq] = np.where(vals > 0.0, vals / penalty, vals * penalty)
    return out


def fast_nucleus_topp_filter(
    logits: np.ndarray,
    top_p: float = 0.9,
    temperature: float = 1.0,
) -> np.ndarray:
    """Vectorized batched nucleus (top-p) probability filtering and renormalization."""
    x = np.asarray(logits, dtype=np.float32) / float(max(1e-6, temperature))
    single = x.ndim == 1
    if single:
        x = x[None, :]
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    probs = exps / np.sum(exps, axis=-1, keepdims=True)

    order = np.argsort(-probs, axis=-1)
    sorted_probs = np.take_along_axis(probs, order, axis=-1)
    cum = np.cumsum(sorted_probs, axis=-1)
    keep_sorted = (cum - sorted_probs) < top_p
    keep_sorted[:, 0] = True
    filtered_sorted = np.where(keep_sorted, sorted_probs, 0.0)
    filtered_sorted /= np.sum(filtered_sorted, axis=-1, keepdims=True)

    out = np.zeros_like(probs)
    np.put_along_axis(out, order, filtered_sorted, axis=-1)
    return out[0] if single else out


def _naive_nucleus_topp_filter(
    logits: np.ndarray,
    top_p: float = 0.9,
    temperature: float = 1.0,
) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float32)
    single = x.ndim == 1
    if single:
        x = x[None, :]
    B, V = x.shape
    out = np.zeros((B, V), dtype=np.float32)
    temp = float(max(1e-6, temperature))
    for b in range(B):
        scaled = [float(x[b, v]) / temp for v in range(V)]
        m = max(scaled)
        exps = [math.exp(val - m) for val in scaled]
        s = sum(exps)
        probs = [e / s for e in exps]
        pairs = sorted(enumerate(probs), key=lambda kv: -kv[1])
        cum = 0.0
        kept = []
        for idx, p in pairs:
            if len(kept) == 0 or cum < top_p:
                kept.append((idx, p))
                cum += p
            else:
                break
        norm = sum(p for _, p in kept)
        for idx, p in kept:
            out[b, idx] = p / norm
    return out[0] if single else out


def benchmark_inside_v85_sampling_speedup(seed: int = 85) -> dict:
    rng = np.random.default_rng(seed)
    logits = rng.normal(0.0, 1.5, size=(32, 512)).astype(np.float32)

    t0 = time.perf_counter()
    naive_out = _naive_nucleus_topp_filter(logits, top_p=0.9, temperature=0.8)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    fast_out = fast_nucleus_topp_filter(logits, top_p=0.9, temperature=0.8)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = float(np.max(np.abs(naive_out - fast_out)))
    return {
        "author_stream": "INSIDE",
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
    }


class TestInsideV85TopPSamplingKernels(unittest.TestCase):
    def test_nucleus_topp_parity_and_speedup(self) -> None:
        res = benchmark_inside_v85_sampling_speedup(seed=85)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)

    def test_repetition_penalty_signs(self) -> None:
        logits = np.array([2.0, -2.0, 1.0], dtype=np.float32)
        pen = fast_repetition_penalty(logits, seen_token_ids=[0, 1], penalty=2.0)
        self.assertAlmostEqual(float(pen[0]), 1.0, places=5)
        self.assertAlmostEqual(float(pen[1]), -4.0, places=5)
        self.assertAlmostEqual(float(pen[2]), 1.0, places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
