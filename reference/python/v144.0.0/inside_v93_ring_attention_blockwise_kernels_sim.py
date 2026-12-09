#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v93-Inside-Stream
"""
NeuroMod v93.0.0 — INSIDE-Authored Ring-Attention Blockwise LSE Kernels (18th INSIDE Module)
==============================================================================================
Self-proposed by NeuroMod's Inside-Stream Ring-Attention Engine after inspecting
`db_network/neuromod_source_mirror.db` and verified through Constitutional safety, AST
syntax, numerical parity (< 1e-5), speedup measurement, and live unittest gates.
"""

from __future__ import annotations

import math
import time
import unittest

import numpy as np


def fast_merge_ring_lse(
    out_acc: np.ndarray,
    lse_acc: np.ndarray,
    block_out: np.ndarray,
    block_lse: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Numerically stable Ring-Attention online log-sum-exp merge of two shard outputs."""
    m = np.maximum(lse_acc, block_lse)
    w_old = np.exp(lse_acc - m)
    w_new = np.exp(block_lse - m)
    denom = w_old + w_new
    merged_out = (out_acc * w_old[:, None] + block_out * w_new[:, None]) / denom[:, None]
    merged_lse = m + np.log(denom)
    return merged_out.astype(np.float32), merged_lse.astype(np.float32)


def fast_ring_attention_blockwise(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    n_ring_shards: int = 4,
) -> np.ndarray:
    """Vectorized Ring-Attention over KV shards using exact online LSE accumulation."""
    qf = np.asarray(q, dtype=np.float32)
    kf = np.asarray(k, dtype=np.float32)
    vf = np.asarray(v, dtype=np.float32)
    T_q, D = qf.shape
    T_k = kf.shape[0]
    scale = 1.0 / math.sqrt(float(D))
    shard_size = max(1, (T_k + n_ring_shards - 1) // n_ring_shards)

    out_acc = np.zeros((T_q, D), dtype=np.float32)
    lse_acc = np.full((T_q,), -1e30, dtype=np.float32)

    for start in range(0, T_k, shard_size):
        k_blk = kf[start : start + shard_size]
        v_blk = vf[start : start + shard_size]
        scores = (qf @ k_blk.T) * scale
        blk_max = np.max(scores, axis=-1)
        exp_s = np.exp(scores - blk_max[:, None])
        blk_sum = np.sum(exp_s, axis=-1)
        blk_lse = blk_max + np.log(blk_sum)
        blk_out = (exp_s / blk_sum[:, None]) @ v_blk
        out_acc, lse_acc = fast_merge_ring_lse(out_acc, lse_acc, blk_out, blk_lse)
    return out_acc


def _naive_full_attention(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    T_q, D = q.shape
    T_k = k.shape[0]
    scale = 1.0 / math.sqrt(float(D))
    out = np.zeros((T_q, D), dtype=np.float32)
    for i in range(T_q):
        raw = []
        for j in range(T_k):
            dot = 0.0
            for d in range(D):
                dot += float(q[i, d]) * float(k[j, d])
            raw.append(dot * scale)
        m = max(raw)
        exps = [math.exp(x - m) for x in raw]
        denom = sum(exps)
        for d in range(D):
            acc = 0.0
            for j in range(T_k):
                acc += (exps[j] / denom) * float(v[j, d])
            out[i, d] = acc
    return out


def benchmark_inside_v93_ring_attn_speedup(seed: int = 93) -> dict:
    rng = np.random.default_rng(seed)
    T_q, T_k, D = 64, 96, 32
    q = rng.normal(0.0, 0.3, size=(T_q, D)).astype(np.float32)
    k = rng.normal(0.0, 0.3, size=(T_k, D)).astype(np.float32)
    v = rng.normal(0.0, 0.3, size=(T_k, D)).astype(np.float32)

    t0 = time.perf_counter()
    naive_out = _naive_full_attention(q, k, v)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    fast_out = fast_ring_attention_blockwise(q, k, v, n_ring_shards=4)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = float(np.max(np.abs(naive_out - fast_out)))
    return {
        "author_stream": "INSIDE",
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
    }


class TestInsideV93RingAttentionKernels(unittest.TestCase):
    def test_ring_attention_parity_and_speedup(self) -> None:
        res = benchmark_inside_v93_ring_attn_speedup(seed=93)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)

    def test_ring_shard_invariance(self) -> None:
        rng = np.random.default_rng(7)
        q = rng.normal(0.0, 0.2, size=(16, 16)).astype(np.float32)
        k = rng.normal(0.0, 0.2, size=(32, 16)).astype(np.float32)
        v = rng.normal(0.0, 0.2, size=(32, 16)).astype(np.float32)
        o2 = fast_ring_attention_blockwise(q, k, v, n_ring_shards=2)
        o8 = fast_ring_attention_blockwise(q, k, v, n_ring_shards=8)
        self.assertLess(float(np.max(np.abs(o2 - o8))), 1e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
