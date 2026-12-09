#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v99-Inside-Stream
"""
NeuroMod v99.0.0 — INSIDE-Authored 2:4 Semi-Structured Sparsity Pruning Kernels (24th INSIDE Module)
====================================================================================================
Self-proposed by NeuroMod's Inside-Stream 2:4 Sparsity Engine after inspecting
`db_network/neuromod_source_mirror.db` and verified through Constitutional safety, AST
syntax, numerical parity (< 1e-5), speedup measurement, and live unittest gates.
"""

from __future__ import annotations

import time
import unittest

import numpy as np


def fast_sparse_2_4_prune_and_matmul(
    x: np.ndarray,
    w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized 2:4 semi-structured magnitude pruning (keep top-2 per 4-element block) + GEMM."""
    xf = np.asarray(x, dtype=np.float32)  # (B, K)
    wf = np.asarray(w, dtype=np.float32)  # (K, N), K divisible by 4
    k_dim, n_dim = wf.shape
    n_blocks = k_dim // 4

    wb = wf.reshape(n_blocks, 4, n_dim)
    order = np.argsort(-np.abs(wb), axis=1, kind="stable")
    mask_b = np.zeros_like(wb, dtype=np.float32)
    b_idx = np.arange(n_blocks)[:, None, None]
    n_idx = np.arange(n_dim)[None, None, :]
    mask_b[b_idx, order[:, :2, :], n_idx] = 1.0

    w_pruned = (wb * mask_b).reshape(k_dim, n_dim).astype(np.float32)
    mask = mask_b.reshape(k_dim, n_dim).astype(np.uint8)
    out = (xf @ w_pruned).astype(np.float32)
    return w_pruned, mask, out


def _naive_sparse_2_4_prune_and_matmul(
    x: np.ndarray,
    w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bsz, k_dim = x.shape
    _, n_dim = w.shape
    n_blocks = k_dim // 4
    w_pruned = np.zeros((k_dim, n_dim), dtype=np.float32)
    mask = np.zeros((k_dim, n_dim), dtype=np.uint8)

    for blk in range(n_blocks):
        base = blk * 4
        for j in range(n_dim):
            pairs = [(abs(float(w[base + r, j])), r) for r in range(4)]
            pairs.sort(key=lambda t: (-t[0], t[1]))
            for _, r in pairs[:2]:
                w_pruned[base + r, j] = float(w[base + r, j])
                mask[base + r, j] = 1

    out = np.zeros((bsz, n_dim), dtype=np.float32)
    for b in range(bsz):
        for j in range(n_dim):
            acc = 0.0
            for k in range(k_dim):
                if mask[k, j]:
                    acc += float(x[b, k]) * float(w_pruned[k, j])
            out[b, j] = acc
    return w_pruned, mask, out


def benchmark_inside_v99_sparse_2_4_speedup(seed: int = 99) -> dict:
    rng = np.random.default_rng(seed)
    bsz, k_dim, n_dim = 16, 64, 64
    x = rng.normal(0.0, 0.5, size=(bsz, k_dim)).astype(np.float32)
    w = rng.normal(0.0, 0.3, size=(k_dim, n_dim)).astype(np.float32)

    t0 = time.perf_counter()
    wn, mn, on = _naive_sparse_2_4_prune_and_matmul(x, w)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    wf, mf, of = fast_sparse_2_4_prune_and_matmul(x, w)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = max(
        float(np.max(np.abs(wn - wf))),
        float(np.max(np.abs(mn.astype(np.float32) - mf.astype(np.float32)))),
        float(np.max(np.abs(on - of))),
    )
    return {
        "author_stream": "INSIDE",
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
    }


class TestInsideV99Sparse24PruningKernels(unittest.TestCase):
    def test_sparse_2_4_parity_and_speedup(self) -> None:
        res = benchmark_inside_v99_sparse_2_4_speedup(seed=99)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)

    def test_exact_50pct_block_sparsity_invariant(self) -> None:
        rng = np.random.default_rng(42)
        x = rng.normal(0.0, 1.0, size=(8, 32)).astype(np.float32)
        w = rng.normal(0.0, 0.5, size=(32, 48)).astype(np.float32)
        _, mask, _ = fast_sparse_2_4_prune_and_matmul(x, w)
        blocks = mask.reshape(8, 4, 48)
        self.assertTrue(np.all(np.sum(blocks, axis=1) == 2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
