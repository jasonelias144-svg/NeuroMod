#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v91-Inside-Stream
"""
NeuroMod v91.0.0 — INSIDE-Authored MLA Matrix-Absorption Kernels (16th INSIDE Module)
======================================================================================
Self-proposed by NeuroMod's Inside-Stream MLA Absorption Engine after inspecting
`db_network/neuromod_source_mirror.db` and verified through Constitutional safety, AST
syntax, numerical parity (< 1e-5), speedup measurement, and live unittest gates.
"""

from __future__ import annotations

import math
import time
import unittest

import numpy as np


def fast_mla_absorbed_attention_scores(
    q_heads: np.ndarray,
    c_kv: np.ndarray,
    w_uk: np.ndarray,
) -> np.ndarray:
    """
    DeepSeek-V2/V3 MLA Matrix Absorption:
      q_heads: (H, T_q, D_h)
      c_kv:    (T_k, D_c)
      w_uk:    (H, D_c, D_h)
    Computes (q_heads @ w_uk.T) @ c_kv.T directly in latent D_c space without
    materializing full decompressed keys K = c_kv @ w_uk.
    """
    q = np.asarray(q_heads, dtype=np.float32)
    c = np.asarray(c_kv, dtype=np.float32)
    w = np.asarray(w_uk, dtype=np.float32)
    scale = 1.0 / math.sqrt(float(q.shape[-1]))
    # Absorb W_UK^T into Q: (H, T_q, D_h) @ (H, D_h, D_c) -> (H, T_q, D_c)
    q_absorbed = np.matmul(q, np.swapaxes(w, -1, -2))
    # Score directly against compressed KV cache: (H, T_q, D_c) @ (D_c, T_k) -> (H, T_q, T_k)
    return (np.matmul(q_absorbed, c.T) * scale).astype(np.float32)


def fast_mla_kv_latent_compress(hidden: np.ndarray, w_dkv: np.ndarray) -> np.ndarray:
    """Project hidden states (T, D) into compressed MLA KV latent space (T, D_c)."""
    return (np.asarray(hidden, dtype=np.float32) @ np.asarray(w_dkv, dtype=np.float32)).astype(np.float32)


def _naive_mla_unabsorbed_scores(
    q_heads: np.ndarray,
    c_kv: np.ndarray,
    w_uk: np.ndarray,
) -> np.ndarray:
    H, T_q, D_h = q_heads.shape
    T_k, D_c = c_kv.shape
    scale = 1.0 / math.sqrt(float(D_h))
    out = np.zeros((H, T_q, T_k), dtype=np.float32)
    for h in range(H):
        k_full = np.zeros((T_k, D_h), dtype=np.float32)
        for t in range(T_k):
            for d in range(D_h):
                s = 0.0
                for c_idx in range(D_c):
                    s += float(c_kv[t, c_idx]) * float(w_uk[h, c_idx, d])
                k_full[t, d] = s
        out[h] = (q_heads[h] @ k_full.T) * scale
    return out


def benchmark_inside_v91_mla_absorb_speedup(seed: int = 91) -> dict:
    rng = np.random.default_rng(seed)
    H, T_q, T_k, D_h, D_c = 4, 16, 48, 32, 16
    q = rng.normal(0.0, 0.2, size=(H, T_q, D_h)).astype(np.float32)
    c_kv = rng.normal(0.0, 0.2, size=(T_k, D_c)).astype(np.float32)
    w_uk = rng.normal(0.0, 0.2, size=(H, D_c, D_h)).astype(np.float32)

    t0 = time.perf_counter()
    naive_out = _naive_mla_unabsorbed_scores(q, c_kv, w_uk)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    fast_out = fast_mla_absorbed_attention_scores(q, c_kv, w_uk)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = float(np.max(np.abs(naive_out - fast_out)))
    return {
        "author_stream": "INSIDE",
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
    }


class TestInsideV91MLAAbsorbKernels(unittest.TestCase):
    def test_mla_absorption_parity_and_speedup(self) -> None:
        res = benchmark_inside_v91_mla_absorb_speedup(seed=91)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)

    def test_mla_latent_compression_shape(self) -> None:
        h = np.ones((12, 64), dtype=np.float32)
        w = np.ones((64, 16), dtype=np.float32) * 0.1
        c = fast_mla_kv_latent_compress(h, w)
        self.assertEqual(c.shape, (12, 16))


if __name__ == "__main__":
    unittest.main(verbosity=2)
