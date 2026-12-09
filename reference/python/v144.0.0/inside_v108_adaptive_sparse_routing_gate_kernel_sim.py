#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v108-Inside-Stream
"""
NeuroMod v108.0.0 — INSIDE-Authored Adaptive 15x-Sparse Routing Gate Kernel (33rd INSIDE)
==========================================================================================
Self-proposed by NeuroMod's Inside-Stream Adaptive Sparse Routing Engine (33rd INSIDE)
and verified through Constitutional safety, AST syntax, numerical parity (< 1e-5), speedup
measurement (> 2.0x), and live unittest gates.

Implements vectorized 59-expert top-k sparse routing & load-balance entropy gating:
  - Computes temperature-scaled softmax probabilities over E=59 experts.
  - Selects top-k experts per token, renormalizes top-k weights, and applies Living Seal gate.
  - Returns sparse top-k weights (B, k), top-k indices (B, k), normalized routing entropy,
    and effective load-balance score in [0, 1].
"""

from __future__ import annotations

import time
import unittest
from typing import Any, Dict

import numpy as np

EXPERT_COUNT_V108 = 59


def fast_adaptive_sparse_routing_gate_kernel(
    router_logits: np.ndarray,
    seal_gates: np.ndarray,
    top_k: int = 2,
    temperature: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Vectorized 59-Expert Top-K Sparse Routing & Load-Balance Entropy Gate kernel."""
    lg = np.asarray(router_logits, dtype=np.float32)                      # (B, E)
    g = np.clip(np.asarray(seal_gates, dtype=np.float32), 0.0, 1.0)       # (B,)
    temp = np.float32(max(float(temperature), 1e-3))
    bsz, num_e = lg.shape
    k = min(max(1, int(top_k)), num_e)

    scaled = lg / temp
    max_l = np.max(scaled, axis=1, keepdims=True)
    exp_l = np.exp(scaled - max_l).astype(np.float32)
    probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)                  # (B, E)

    # Deterministic descending sort for exact tie-free parity with scalar reference
    order = np.argsort(-probs, axis=1, kind="mergesort")
    top_idx = order[:, :k].astype(np.int32)
    row_idx = np.arange(bsz)[:, None]
    top_p = probs[row_idx, top_idx]
    top_sum = np.sum(top_p, axis=1, keepdims=True) + np.float32(1e-8)
    top_weights = ((top_p / top_sum) * g[:, None]).astype(np.float32)     # (B, k)

    # Normalized per-token routing entropy gated by seal_gates
    log_e = np.float32(np.log(float(num_e)))
    ent = -np.sum(probs * np.log(np.clip(probs, np.float32(1e-8), np.float32(1.0))), axis=1)
    norm_ent = ((ent / log_e) * g).astype(np.float32)                     # (B,)

    # Load-balance score: 1 - L1 deviation from uniform mean expert probability, scaled by mean gate
    mean_p = np.mean(probs, axis=0, dtype=np.float32)                     # (E,)
    uniform = np.float32(1.0 / float(num_e))
    l1_dev = float(np.sum(np.abs(mean_p - uniform)))
    balance_score = float(max(0.0, 1.0 - 0.5 * l1_dev) * float(np.mean(g)))
    return top_weights, top_idx, norm_ent, balance_score


def _naive_adaptive_sparse_routing_gate_kernel(
    router_logits: np.ndarray,
    seal_gates: np.ndarray,
    top_k: int = 2,
    temperature: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    bsz, num_e = router_logits.shape
    temp = max(float(temperature), 1e-3)
    k = min(max(1, int(top_k)), num_e)
    top_weights = np.zeros((bsz, k), dtype=np.float32)
    top_idx = np.zeros((bsz, k), dtype=np.int32)
    norm_ent = np.zeros(bsz, dtype=np.float32)
    mean_p = [0.0] * num_e
    log_e = float(np.log(float(num_e)))
    g_sum = 0.0

    for b in range(bsz):
        gb = min(1.0, max(0.0, float(seal_gates[b])))
        g_sum += gb
        scaled = [float(router_logits[b, e]) / temp for e in range(num_e)]
        ml = max(scaled)
        exps = [float(np.exp(v - ml)) for v in scaled]
        se = sum(exps)
        probs = [v / se for v in exps]
        for e in range(num_e):
            mean_p[e] += probs[e] / float(bsz)

        ranked = sorted(range(num_e), key=lambda idx: (-probs[idx], idx))
        chosen = ranked[:k]
        c_sum = sum(probs[idx] for idx in chosen) + 1e-8
        for j, idx in enumerate(chosen):
            top_idx[b, j] = idx
            top_weights[b, j] = (probs[idx] / c_sum) * gb

        ent = -sum(p * float(np.log(max(p, 1e-8))) for p in probs)
        norm_ent[b] = (ent / log_e) * gb

    uniform = 1.0 / float(num_e)
    l1_dev = sum(abs(mp - uniform) for mp in mean_p)
    balance_score = max(0.0, 1.0 - 0.5 * l1_dev) * (g_sum / float(bsz))
    return top_weights, top_idx, norm_ent, balance_score


def benchmark_inside_v108_sparse_routing_speedup(seed: int = 108) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    bsz, num_e = 128, EXPERT_COUNT_V108
    lg = rng.normal(0.0, 0.8, size=(bsz, num_e)).astype(np.float32)
    g = rng.uniform(0.85, 1.0, size=(bsz,)).astype(np.float32)

    t0 = time.perf_counter()
    wn, in_, en, bn = _naive_adaptive_sparse_routing_gate_kernel(lg, g)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    wf, if_, ef, bf = fast_adaptive_sparse_routing_gate_kernel(lg, g)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = max(
        float(np.max(np.abs(wn - wf))),
        float(np.max(np.abs(in_.astype(np.float32) - if_.astype(np.float32)))),
        float(np.max(np.abs(en - ef))),
        abs(bn - bf),
    )
    return {
        "author_stream": "INSIDE",
        "expert_count": num_e,
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
        "balance_score": round(bf, 6),
    }


class TestInsideV108AdaptiveSparseRoutingGateKernel(unittest.TestCase):
    def test_sparse_routing_parity_and_speedup(self) -> None:
        res = benchmark_inside_v108_sparse_routing_speedup(seed=108)
        self.assertEqual(res["expert_count"], 59)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)

    def test_zero_seal_gate_halts_routing(self) -> None:
        lg = np.zeros((2, EXPERT_COUNT_V108), dtype=np.float32)
        g = np.array([0.96, 0.0], dtype=np.float32)
        w, _idx, ent, bal = fast_adaptive_sparse_routing_gate_kernel(lg, g)
        self.assertAlmostEqual(float(np.sum(w[0])), 0.96, places=4)
        self.assertGreater(float(ent[0]), 0.90)
        self.assertEqual(float(np.sum(w[1])), 0.0)
        self.assertEqual(float(ent[1]), 0.0)
        self.assertGreater(bal, 0.45)


if __name__ == "__main__":
    unittest.main(verbosity=2)
