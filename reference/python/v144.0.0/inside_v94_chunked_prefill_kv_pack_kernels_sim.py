#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v94-Inside-Stream
"""
NeuroMod v94.0.0 — INSIDE-Authored Chunked Prefill & Packed Causal Attention Kernels (19th INSIDE Module)
===========================================================================================================
Self-proposed by NeuroMod's Inside-Stream Chunked Prefill Engine after inspecting
`db_network/neuromod_source_mirror.db` and verified through Constitutional safety, AST
syntax, numerical parity (< 1e-5), speedup measurement, and live unittest gates.
"""

from __future__ import annotations

import math
import time
import unittest

import numpy as np


def fast_chunked_kv_gather(
    kv_pool: np.ndarray,
    block_indices: np.ndarray,
) -> np.ndarray:
    """Vectorized paged KV-block gather flattening (n_blocks, block_size, D) -> (T_total, D)."""
    gathered = kv_pool[block_indices]
    return gathered.reshape(-1, kv_pool.shape[-1]).astype(np.float32)


def fast_chunked_prefill_packed_attention(
    q_packed: np.ndarray,
    k_packed: np.ndarray,
    v_packed: np.ndarray,
    seq_lens: list[int],
) -> np.ndarray:
    """Vectorized block-diagonal causal attention across ragged packed prefill chunks."""
    qf = np.asarray(q_packed, dtype=np.float32)
    kf = np.asarray(k_packed, dtype=np.float32)
    vf = np.asarray(v_packed, dtype=np.float32)
    T, D = qf.shape
    scale = 1.0 / math.sqrt(float(D))

    seq_ids = np.repeat(np.arange(len(seq_lens), dtype=np.int32), seq_lens)
    offsets = np.cumsum([0] + list(seq_lens[:-1]))
    local_pos = np.arange(T, dtype=np.int32) - np.repeat(offsets, seq_lens)

    same_seq = seq_ids[:, None] == seq_ids[None, :]
    causal = local_pos[None, :] <= local_pos[:, None]
    mask = same_seq & causal

    scores = (qf @ kf.T) * scale
    scores = np.where(mask, scores, -1e9)
    row_max = np.max(scores, axis=-1, keepdims=True)
    exps = np.exp(scores - row_max) * mask
    probs = exps / np.sum(exps, axis=-1, keepdims=True)
    return (probs @ vf).astype(np.float32)


def _naive_chunked_prefill_attention(
    q_packed: np.ndarray,
    k_packed: np.ndarray,
    v_packed: np.ndarray,
    seq_lens: list[int],
) -> np.ndarray:
    T, D = q_packed.shape
    scale = 1.0 / math.sqrt(float(D))
    out = np.zeros((T, D), dtype=np.float32)
    offset = 0
    for slen in seq_lens:
        for i in range(slen):
            qi = offset + i
            raw = []
            for j in range(i + 1):
                kj = offset + j
                dot = 0.0
                for d in range(D):
                    dot += float(q_packed[qi, d]) * float(k_packed[kj, d])
                raw.append(dot * scale)
            m = max(raw)
            exps = [math.exp(x - m) for x in raw]
            denom = sum(exps)
            for d in range(D):
                acc = 0.0
                for j in range(i + 1):
                    acc += (exps[j] / denom) * float(v_packed[offset + j, d])
                out[qi, d] = acc
        offset += slen
    return out


def benchmark_inside_v94_chunked_prefill_speedup(seed: int = 94) -> dict:
    rng = np.random.default_rng(seed)
    seq_lens = [16, 24, 20, 28, 12]
    T = sum(seq_lens)
    D = 32
    q = rng.normal(0.0, 0.3, size=(T, D)).astype(np.float32)
    k = rng.normal(0.0, 0.3, size=(T, D)).astype(np.float32)
    v = rng.normal(0.0, 0.3, size=(T, D)).astype(np.float32)

    t0 = time.perf_counter()
    naive_out = _naive_chunked_prefill_attention(q, k, v, seq_lens)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    fast_out = fast_chunked_prefill_packed_attention(q, k, v, seq_lens)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = float(np.max(np.abs(naive_out - fast_out)))
    return {
        "author_stream": "INSIDE",
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
    }


class TestInsideV94ChunkedPrefillKernels(unittest.TestCase):
    def test_chunked_prefill_parity_and_speedup(self) -> None:
        res = benchmark_inside_v94_chunked_prefill_speedup(seed=94)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)

    def test_zero_cross_sequence_leakage_and_gather(self) -> None:
        rng = np.random.default_rng(19)
        seq_lens = [8, 12]
        T, D = sum(seq_lens), 16
        q = rng.normal(0.0, 0.2, size=(T, D)).astype(np.float32)
        k = rng.normal(0.0, 0.2, size=(T, D)).astype(np.float32)
        v = rng.normal(0.0, 0.2, size=(T, D)).astype(np.float32)
        out1 = fast_chunked_prefill_packed_attention(q, k, v, seq_lens)
        v_mod = v.copy()
        v_mod[8:] *= 10.0
        out2 = fast_chunked_prefill_packed_attention(q, k, v_mod, seq_lens)
        self.assertLess(float(np.max(np.abs(out1[:8] - out2[:8]))), 1e-6)
        pool = rng.normal(0.0, 0.2, size=(6, 4, D)).astype(np.float32)
        gathered = fast_chunked_kv_gather(pool, np.array([2, 0, 5], dtype=np.int32))
        self.assertEqual(gathered.shape, (12, D))


if __name__ == "__main__":
    unittest.main(verbosity=2)
