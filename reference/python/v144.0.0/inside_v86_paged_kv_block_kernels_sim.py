#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v86-Inside-Stream
"""
NeuroMod v86.0.0 — INSIDE-Authored PagedAttention KV-Block Gather Kernels (11th INSIDE Module)
===============================================================================================
Self-proposed by NeuroMod's Inside-Stream Paged-KV Accelerator Engine after inspecting
`db_network/neuromod_source_mirror.db` and verified through Constitutional safety, AST
syntax, numerical parity (< 1e-5), speedup measurement, and live unittest gates.
"""

from __future__ import annotations

import math
import time
import unittest

import numpy as np


def fast_paged_kv_gather(
    kv_pool: np.ndarray,
    block_table: np.ndarray,
) -> np.ndarray:
    """Vectorized gather of paged KV blocks: pool (N_blocks, B_sz, D) + table (Batch, K) -> (Batch, K*B_sz, D)."""
    pool = np.asarray(kv_pool, dtype=np.float32)
    table = np.asarray(block_table, dtype=np.int64)
    gathered = pool[table]  # (Batch, K, B_sz, D)
    batch, n_blocks, block_sz, dim = gathered.shape
    return gathered.reshape(batch, n_blocks * block_sz, dim)


def fast_paged_block_attention_scores(
    queries: np.ndarray,
    k_pool: np.ndarray,
    block_table: np.ndarray,
) -> np.ndarray:
    """Vectorized scaled dot-product attention scores over paged KV cache blocks."""
    q = np.asarray(queries, dtype=np.float32)  # (Batch, D)
    keys = fast_paged_kv_gather(k_pool, block_table)  # (Batch, Seq, D)
    scale = 1.0 / math.sqrt(float(max(1, q.shape[-1])))
    return np.einsum("bd,bsd->bs", q, keys) * scale


def _naive_paged_kv_gather(
    kv_pool: np.ndarray,
    block_table: np.ndarray,
) -> np.ndarray:
    batch, n_blocks = block_table.shape
    block_sz, dim = kv_pool.shape[1], kv_pool.shape[2]
    out = np.zeros((batch, n_blocks * block_sz, dim), dtype=np.float32)
    for b in range(batch):
        for k in range(n_blocks):
            phys = int(block_table[b, k])
            base = k * block_sz
            for s in range(block_sz):
                for d in range(dim):
                    out[b, base + s, d] = float(kv_pool[phys, s, d])
    return out


def benchmark_inside_v86_paged_kv_speedup(seed: int = 86) -> dict:
    rng = np.random.default_rng(seed)
    kv_pool = rng.normal(0.0, 1.0, size=(64, 16, 32)).astype(np.float32)
    block_table = rng.integers(0, 64, size=(16, 8), dtype=np.int64)

    t0 = time.perf_counter()
    naive_out = _naive_paged_kv_gather(kv_pool, block_table)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    fast_out = fast_paged_kv_gather(kv_pool, block_table)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = float(np.max(np.abs(naive_out - fast_out)))
    return {
        "author_stream": "INSIDE",
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
    }


class TestInsideV86PagedKVBlockKernels(unittest.TestCase):
    def test_paged_kv_gather_parity_and_speedup(self) -> None:
        res = benchmark_inside_v86_paged_kv_speedup(seed=86)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)

    def test_paged_attention_scores_shape(self) -> None:
        rng = np.random.default_rng(86)
        q = rng.normal(0.0, 1.0, size=(4, 16)).astype(np.float32)
        k_pool = rng.normal(0.0, 1.0, size=(12, 8, 16)).astype(np.float32)
        table = rng.integers(0, 12, size=(4, 3), dtype=np.int64)
        scores = fast_paged_block_attention_scores(q, k_pool, table)
        self.assertEqual(scores.shape, (4, 24))


if __name__ == "__main__":
    unittest.main(verbosity=2)
