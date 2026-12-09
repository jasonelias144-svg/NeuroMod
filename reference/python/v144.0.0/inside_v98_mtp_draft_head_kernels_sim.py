#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v98-Inside-Stream
"""
NeuroMod v98.0.0 — INSIDE-Authored Multi-Token Prediction (MTP) Draft-Head Kernels (23rd INSIDE Module)
=======================================================================================================
Self-proposed by NeuroMod's Inside-Stream MTP Draft-Head Engine after inspecting
`db_network/neuromod_source_mirror.db` and verified through Constitutional safety, AST
syntax, numerical parity (< 1e-5), speedup measurement, and live unittest gates.
"""

from __future__ import annotations

import math
import time
import unittest

import numpy as np


def fast_mtp_parallel_head_verify(
    h: np.ndarray,
    w_heads: np.ndarray,
    draft_ids: np.ndarray,
    draft_probs: np.ndarray,
    temperature: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized parallel k-head MTP projection + softmax + speculative acceptance probabilities."""
    hf = np.asarray(h, dtype=np.float32)               # (B, D)
    wf = np.asarray(w_heads, dtype=np.float32)         # (K, D, V)
    d_ids = np.asarray(draft_ids, dtype=np.int64)      # (B, K)
    d_p = np.maximum(np.asarray(draft_probs, dtype=np.float32), 1e-7)  # (B, K)
    inv_t = np.float32(1.0 / max(temperature, 1e-6))

    # Parallel logits across all K MTP heads: (B, K, V)
    logits = np.einsum("bd,kdv->bkv", hf, wf, optimize=True).astype(np.float32) * inv_t
    l_max = np.max(logits, axis=-1, keepdims=True)
    shifted = logits - l_max
    exp_l = np.exp(shifted).astype(np.float32)
    probs = (exp_l / np.sum(exp_l, axis=-1, keepdims=True)).astype(np.float32)

    b_idx = np.arange(hf.shape[0])[:, None]
    k_idx = np.arange(wf.shape[0])[None, :]
    target_p = probs[b_idx, k_idx, d_ids]
    accept_p = np.minimum(1.0, target_p / d_p).astype(np.float32)

    # Expected accepted draft tokens per batch item via cumulative survival product
    cum_accept = np.cumprod(accept_p, axis=-1, dtype=np.float32)
    expected_len = np.sum(cum_accept, axis=-1).astype(np.float32)
    return probs, accept_p, expected_len


def _naive_mtp_parallel_head_verify(
    h: np.ndarray,
    w_heads: np.ndarray,
    draft_ids: np.ndarray,
    draft_probs: np.ndarray,
    temperature: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bsz, d_dim = h.shape
    n_heads, _, vocab = w_heads.shape
    inv_t = 1.0 / max(temperature, 1e-6)
    probs = np.zeros((bsz, n_heads, vocab), dtype=np.float32)
    accept_p = np.zeros((bsz, n_heads), dtype=np.float32)
    expected_len = np.zeros((bsz,), dtype=np.float32)

    for b in range(bsz):
        surv = 1.0
        exp_acc = 0.0
        for k in range(n_heads):
            row = [0.0] * vocab
            mx = -1e30
            for v in range(vocab):
                acc = 0.0
                for d in range(d_dim):
                    acc += float(h[b, d]) * float(w_heads[k, d, v])
                val = acc * inv_t
                row[v] = val
                if val > mx:
                    mx = val
            exps = [math.exp(val - mx) for val in row]
            s = sum(exps)
            for v in range(vocab):
                probs[b, k, v] = exps[v] / s
            did = int(draft_ids[b, k])
            dp = max(float(draft_probs[b, k]), 1e-7)
            ap = min(1.0, float(probs[b, k, did]) / dp)
            accept_p[b, k] = ap
            surv *= ap
            exp_acc += surv
        expected_len[b] = exp_acc
    return probs, accept_p, expected_len


def benchmark_inside_v98_mtp_draft_speedup(seed: int = 98) -> dict:
    rng = np.random.default_rng(seed)
    bsz, n_heads, d_dim, vocab = 16, 4, 32, 64
    h = rng.normal(0.0, 0.5, size=(bsz, d_dim)).astype(np.float32)
    w_heads = rng.normal(0.0, 0.2, size=(n_heads, d_dim, vocab)).astype(np.float32)
    draft_ids = rng.integers(0, vocab, size=(bsz, n_heads), dtype=np.int64)
    draft_probs = rng.uniform(0.02, 0.25, size=(bsz, n_heads)).astype(np.float32)

    t0 = time.perf_counter()
    pn, an, en = _naive_mtp_parallel_head_verify(h, w_heads, draft_ids, draft_probs, temperature=0.9)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    pf, af, ef = fast_mtp_parallel_head_verify(h, w_heads, draft_ids, draft_probs, temperature=0.9)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = max(
        float(np.max(np.abs(pn - pf))),
        float(np.max(np.abs(an - af))),
        float(np.max(np.abs(en - ef))),
    )
    return {
        "author_stream": "INSIDE",
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
    }


class TestInsideV98MTPDraftHeadKernels(unittest.TestCase):
    def test_mtp_parity_and_speedup(self) -> None:
        res = benchmark_inside_v98_mtp_draft_speedup(seed=98)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)

    def test_mtp_exact_draft_accepts_all_heads(self) -> None:
        rng = np.random.default_rng(42)
        h = rng.normal(0.0, 0.5, size=(8, 16)).astype(np.float32)
        w = rng.normal(0.0, 0.2, size=(4, 16, 32)).astype(np.float32)
        # Compute exact argmax & probs first
        dummy_ids = np.zeros((8, 4), dtype=np.int64)
        dummy_p = np.ones((8, 4), dtype=np.float32)
        probs, _, _ = fast_mtp_parallel_head_verify(h, w, dummy_ids, dummy_p)
        best_ids = np.argmax(probs, axis=-1)
        b_idx = np.arange(8)[:, None]
        k_idx = np.arange(4)[None, :]
        best_p = probs[b_idx, k_idx, best_ids]
        _, acc, exp_len = fast_mtp_parallel_head_verify(h, w, best_ids, best_p)
        self.assertTrue(np.allclose(acc, 1.0, atol=1e-5))
        self.assertTrue(np.allclose(exp_len, 4.0, atol=1e-5))


if __name__ == "__main__":
    unittest.main(verbosity=2)
