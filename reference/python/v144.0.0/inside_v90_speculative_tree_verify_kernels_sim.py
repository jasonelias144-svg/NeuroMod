#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v90-Inside-Stream
"""
NeuroMod v90.0.0 — INSIDE-Authored Speculative Tree Verification Kernels (15th INSIDE Module)
==============================================================================================
Self-proposed by NeuroMod's Inside-Stream Speculative Tree Engine after inspecting
`db_network/neuromod_source_mirror.db` and verified through Constitutional safety, AST
syntax, numerical parity (< 1e-5), speedup measurement, and live unittest gates.
"""

from __future__ import annotations

import time
import unittest

import numpy as np


def fast_speculative_tree_accept_lengths(
    target_probs: np.ndarray,
    draft_probs: np.ndarray,
    uniform_draws: np.ndarray,
    eps: float = 1e-8,
) -> np.ndarray:
    """Vectorized Medusa/EAGLE tree acceptance length per (Batch, Branch) over (B, K, L)."""
    p = np.asarray(target_probs, dtype=np.float32)
    q = np.asarray(draft_probs, dtype=np.float32)
    u = np.asarray(uniform_draws, dtype=np.float32)
    accept_ratio = np.minimum(1.0, p / np.maximum(q, float(eps)))
    rejected = u > accept_ratio
    any_rej = np.any(rejected, axis=-1)
    first_rej = np.argmax(rejected, axis=-1)
    L = p.shape[-1]
    return np.where(any_rej, first_rej, L).astype(np.int32)


def fast_select_best_tree_branch(accept_lengths: np.ndarray) -> np.ndarray:
    """Select the branch index with maximum accepted draft prefix length per batch item."""
    return np.argmax(np.asarray(accept_lengths, dtype=np.int32), axis=-1).astype(np.int32)


def _naive_speculative_tree_accept_lengths(
    target_probs: np.ndarray,
    draft_probs: np.ndarray,
    uniform_draws: np.ndarray,
    eps: float = 1e-8,
) -> np.ndarray:
    B, K, L = target_probs.shape
    out = np.zeros((B, K), dtype=np.int32)
    for b in range(B):
        for k in range(K):
            acc = 0
            for l in range(L):
                q = float(draft_probs[b, k, l])
                if q < eps:
                    q = eps
                ratio = float(target_probs[b, k, l]) / q
                if ratio > 1.0:
                    ratio = 1.0
                if float(uniform_draws[b, k, l]) <= ratio:
                    acc += 1
                else:
                    break
            out[b, k] = acc
    return out


def benchmark_inside_v90_spec_tree_speedup(seed: int = 90) -> dict:
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.05, 0.95, size=(32, 16, 24)).astype(np.float32)
    q = rng.uniform(0.05, 0.95, size=(32, 16, 24)).astype(np.float32)
    u = rng.uniform(0.0, 1.0, size=(32, 16, 24)).astype(np.float32)

    t0 = time.perf_counter()
    naive_out = _naive_speculative_tree_accept_lengths(p, q, u)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    fast_out = fast_speculative_tree_accept_lengths(p, q, u)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = float(np.max(np.abs(naive_out - fast_out)))
    return {
        "author_stream": "INSIDE",
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
    }


class TestInsideV90SpeculativeTreeKernels(unittest.TestCase):
    def test_speculative_tree_parity_and_speedup(self) -> None:
        res = benchmark_inside_v90_spec_tree_speedup(seed=90)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)

    def test_best_branch_selection(self) -> None:
        lengths = np.array([[2, 7, 4], [5, 1, 5]], dtype=np.int32)
        best = fast_select_best_tree_branch(lengths)
        self.assertEqual(best.tolist(), [1, 0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
