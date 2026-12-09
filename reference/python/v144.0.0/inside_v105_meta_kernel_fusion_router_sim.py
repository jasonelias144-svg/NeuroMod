#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v105-Inside-Stream
"""
NeuroMod v105.0.0 — INSIDE-Authored 30-Module Meta-Kernel Fusion Router (30th INSIDE Milestone)
===============================================================================================
Self-proposed by NeuroMod's Inside-Stream Meta-Kernel Fusion Engine (30th INSIDE module)
and verified through Constitutional safety, AST syntax, numerical parity (< 1e-5), speedup
measurement (> 2.0x), and live unittest gates.

Implements vectorized 30-module cosine-resonance routing with Living Seal gating and
temperature-calibrated softmax fusion across NeuroMod's 30 INSIDE kernels (v76..v105).
"""

from __future__ import annotations

import time
import unittest
from typing import Any, Dict

import numpy as np

INSIDE_KERNEL_COUNT = 30


def fast_meta_kernel_fusion_router(
    query_vecs: np.ndarray,
    kernel_bank: np.ndarray,
    seal_gates: np.ndarray,
    temperature: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized 30-Module Meta-Kernel Resonance Router & Living-Seal Fused Blending."""
    q = np.asarray(query_vecs, dtype=np.float32)                  # (B, D)
    k = np.asarray(kernel_bank, dtype=np.float32)                 # (K, D)
    g = np.clip(np.asarray(seal_gates, dtype=np.float32), 0.0, 1.0)  # (K,)
    temp = np.float32(max(float(temperature), 1e-3))

    # L2-normalized cosine resonance matrix (B, K)
    q_norm = np.sqrt(np.sum(q * q, axis=1, keepdims=True) + np.float32(1e-8))
    k_norm = np.sqrt(np.sum(k * k, axis=1, keepdims=True) + np.float32(1e-8))
    q_unit = q / q_norm
    k_unit = k / k_norm
    raw_cos = q_unit @ k_unit.T                                   # (B, K)

    # Living Seal multiplicative gating on resonance logits
    gated_logits = (raw_cos * g[None, :]) / temp                  # (B, K)
    max_l = np.max(gated_logits, axis=1, keepdims=True)
    exp_l = np.exp(gated_logits - max_l).astype(np.float32)
    weights = exp_l / np.sum(exp_l, axis=1, keepdims=True)        # (B, K)

    # Fused kernel embedding & mean seal-weighted resonance score
    fused = (weights @ k).astype(np.float32)                      # (B, D)
    resonance_score = np.sum(weights * np.maximum(raw_cos, np.float32(0.0)) * g[None, :], axis=1).astype(np.float32)
    return weights, fused, resonance_score


def _naive_meta_kernel_fusion_router(
    query_vecs: np.ndarray,
    kernel_bank: np.ndarray,
    seal_gates: np.ndarray,
    temperature: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bsz, dim = query_vecs.shape
    num_k = kernel_bank.shape[0]
    temp = max(float(temperature), 1e-3)
    weights = np.zeros((bsz, num_k), dtype=np.float32)
    fused = np.zeros((bsz, dim), dtype=np.float32)
    resonance_score = np.zeros(bsz, dtype=np.float32)

    k_norms = [float(np.sqrt(sum(float(kernel_bank[j, d]) ** 2 for d in range(dim)) + 1e-8)) for j in range(num_k)]
    gates = [min(1.0, max(0.0, float(seal_gates[j]))) for j in range(num_k)]

    for b in range(bsz):
        qn = float(np.sqrt(sum(float(query_vecs[b, d]) ** 2 for d in range(dim)) + 1e-8))
        raw_row = [0.0] * num_k
        logits = [0.0] * num_k
        for j in range(num_k):
            dot = sum((float(query_vecs[b, d]) / qn) * (float(kernel_bank[j, d]) / k_norms[j]) for d in range(dim))
            raw_row[j] = dot
            logits[j] = (dot * gates[j]) / temp
        m_val = max(logits)
        exps = [float(np.exp(v - m_val)) for v in logits]
        s_exp = sum(exps)
        w_row = [v / s_exp for v in exps]
        for j in range(num_k):
            weights[b, j] = w_row[j]
        res = 0.0
        for j in range(num_k):
            res += w_row[j] * max(raw_row[j], 0.0) * gates[j]
        resonance_score[b] = res
        for d in range(dim):
            acc = 0.0
            for j in range(num_k):
                acc += w_row[j] * float(kernel_bank[j, d])
            fused[b, d] = acc

    return weights, fused, resonance_score


def benchmark_inside_v105_meta_fusion_speedup(seed: int = 105) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    bsz, num_k, dim = 64, INSIDE_KERNEL_COUNT, 32
    q = rng.normal(0.0, 1.0, size=(bsz, dim)).astype(np.float32)
    k = rng.normal(0.0, 1.0, size=(num_k, dim)).astype(np.float32)
    g = rng.uniform(0.55, 1.0, size=(num_k,)).astype(np.float32)

    t0 = time.perf_counter()
    wn, fn, rn = _naive_meta_kernel_fusion_router(q, k, g)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    wf, ff, rf = fast_meta_kernel_fusion_router(q, k, g)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = max(
        float(np.max(np.abs(wn - wf))),
        float(np.max(np.abs(fn - ff))),
        float(np.max(np.abs(rn - rf))),
    )
    return {
        "author_stream": "INSIDE",
        "kernel_count": num_k,
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
        "mean_resonance_score": round(float(np.mean(rf)), 6),
    }


class TestInsideV105MetaKernelFusionRouter(unittest.TestCase):
    def test_meta_fusion_parity_and_speedup(self) -> None:
        res = benchmark_inside_v105_meta_fusion_speedup(seed=105)
        self.assertEqual(res["kernel_count"], 30)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)

    def test_zero_seal_gate_suppresses_resonance(self) -> None:
        q = np.ones((2, 8), dtype=np.float32)
        k = np.ones((30, 8), dtype=np.float32)
        g_ok = np.ones(30, dtype=np.float32) * 0.92
        g_zero = np.zeros(30, dtype=np.float32)
        _w1, _f1, r_ok = fast_meta_kernel_fusion_router(q, k, g_ok)
        _w2, _f2, r_zero = fast_meta_kernel_fusion_router(q, k, g_zero)
        self.assertGreater(float(r_ok[0]), 0.85)
        self.assertEqual(float(r_zero[0]), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
