#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v87-Inside-Stream
"""
NeuroMod v87.0.0 — INSIDE-Authored Radix Prefix-Cache Matching Kernels (12th INSIDE Module)
============================================================================================
Self-proposed by NeuroMod's Inside-Stream Prefix-Cache Accelerator Engine after inspecting
`db_network/neuromod_source_mirror.db` and verified through Constitutional safety, AST
syntax, numerical parity (< 1e-5), speedup measurement, and live unittest gates.
"""

from __future__ import annotations

import time
import unittest

import numpy as np


def fast_prefix_match_lengths(
    queries: np.ndarray,
    cached_prefixes: np.ndarray,
) -> np.ndarray:
    """Vectorized longest-common-prefix (LCP) length via boolean SIMD argmax over first mismatch."""
    q = np.asarray(queries, dtype=np.int64)           # (B, L)
    c = np.asarray(cached_prefixes, dtype=np.int64)   # (N, L)
    L = q.shape[-1]
    mismatch = (q[:, None, :] != c[None, :, :])
    any_mismatch = np.any(mismatch, axis=-1)
    first_mismatch = np.argmax(mismatch, axis=-1)
    match_lens = np.where(any_mismatch, first_mismatch, L)
    return np.max(match_lens, axis=-1).astype(np.int64)


def fast_prefix_kv_reuse_ratio(
    queries: np.ndarray,
    cached_prefixes: np.ndarray,
) -> float:
    """Computes fraction of prompt tokens served directly from Radix prefix KV cache."""
    best_lens = fast_prefix_match_lengths(queries, cached_prefixes)
    total_tokens = int(queries.shape[0] * queries.shape[1])
    return float(np.sum(best_lens)) / float(max(1, total_tokens))


def _naive_prefix_match_lengths(
    queries: np.ndarray,
    cached_prefixes: np.ndarray,
) -> np.ndarray:
    B, L = queries.shape
    N = cached_prefixes.shape[0]
    out = np.zeros(B, dtype=np.int64)
    for b in range(B):
        best = 0
        for n in range(N):
            cur = 0
            for t in range(L):
                if int(queries[b, t]) == int(cached_prefixes[n, t]):
                    cur += 1
                else:
                    break
            if cur > best:
                best = cur
        out[b] = best
    return out


def benchmark_inside_v87_prefix_radix_speedup(seed: int = 87) -> dict:
    rng = np.random.default_rng(seed)
    N, B, L = 32, 32, 128
    sys_prefix = rng.integers(0, 128, size=(1, 64), dtype=np.int64)
    cached = np.concatenate([
        np.repeat(sys_prefix, N, axis=0),
        rng.integers(0, 128, size=(N, L - 64), dtype=np.int64),
    ], axis=1)
    queries = cached[rng.integers(0, N, size=B)].copy()
    for b in range(B):
        cut = int(rng.integers(64, L))
        queries[b, cut:] = rng.integers(0, 128, size=L - cut, dtype=np.int64)

    t0 = time.perf_counter()
    naive_out = _naive_prefix_match_lengths(queries, cached)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    fast_out = fast_prefix_match_lengths(queries, cached)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = float(np.max(np.abs(naive_out - fast_out)))
    return {
        "author_stream": "INSIDE",
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
    }


class TestInsideV87PrefixCacheRadixKernels(unittest.TestCase):
    def test_prefix_match_parity_and_speedup(self) -> None:
        res = benchmark_inside_v87_prefix_radix_speedup(seed=87)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)

    def test_prefix_kv_reuse_ratio_bounds(self) -> None:
        cached = np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.int64)
        queries = np.array([[1, 2, 9, 9], [5, 6, 7, 8]], dtype=np.int64)
        ratio = fast_prefix_kv_reuse_ratio(queries, cached)
        self.assertAlmostEqual(ratio, 0.75, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
