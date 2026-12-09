#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v124-Inside-Stream
"""
NeuroMod v124.0.0 — INSIDE-Authored 300M+ Landmark 75-Expert Balance Kernel (49th INSIDE)
==========================================================================================
Self-proposed by NeuroMod's Inside-Stream 300M+ Landmark Engine (49th INSIDE)
and verified through Constitutional safety, AST syntax, numerical parity (< 1e-5), speedup
measurement (> 2.0x), and live unittest gates.

Implements vectorized 75-Expert Softmax Contraction & Inverse-Herfindahl Balance over (B, E, D):
  - Computes stable softmax weights `w` across E=75 routed experts.
  - Computes gated dispatch contraction `out = sum(w[:, :, None] * expert_states, axis=1) * g[:, None]`.
  - Computes normalized effective-expert (Inverse-Herfindahl) balance:
    `balance = ((1.0 / sum(w * w, axis=1)) / E) * g`.
  - Returns `(out, balance, mean_balance)`.
"""

from __future__ import annotations

import math
import time
import unittest
from typing import Any, Dict

import numpy as np


def fast_landmark_300m_75expert_balance_kernel(
    expert_states: np.ndarray,
    router_logits: np.ndarray,
    cert_gates: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Vectorized 75-Expert Softmax Contraction & Inverse-Herfindahl Balance Kernel."""
    x = np.asarray(expert_states, dtype=np.float32)
    lg = np.asarray(router_logits, dtype=np.float32)
    g = np.clip(np.asarray(cert_gates, dtype=np.float32), 0.0, 1.0)
    if x.ndim != 3:
        raise ValueError(f"Expected 3D expert_states (B, E, D), got {x.shape}")
    if lg.shape != x.shape[:2]:
        raise ValueError(f"Expected router_logits shape {x.shape[:2]}, got {lg.shape}")

    n_experts = x.shape[1]
    shifted = lg - np.max(lg, axis=1, keepdims=True)
    ex = np.exp(shifted)
    w = ex / np.sum(ex, axis=1, keepdims=True)

    out = (np.sum(w[:, :, None] * x, axis=1) * g[:, None]).astype(np.float32)
    hhi = np.maximum(np.sum(w * w, axis=1), np.float32(1e-12))
    bal = ((np.float32(1.0) / (hhi * np.float32(float(n_experts)))) * g).astype(np.float32)
    mean_bal = float(np.mean(bal))
    return out, bal, mean_bal


def _naive_landmark_300m_75expert_balance_kernel(
    expert_states: np.ndarray,
    router_logits: np.ndarray,
    cert_gates: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    bsz, n_experts, dim = expert_states.shape
    out = np.zeros((bsz, dim), dtype=np.float32)
    bal = np.zeros(bsz, dtype=np.float32)

    for b in range(bsz):
        gb = min(1.0, max(0.0, float(cert_gates[b])))
        mx = max(float(router_logits[b, e]) for e in range(n_experts))
        ex = [math.exp(float(router_logits[b, e]) - mx) for e in range(n_experts)]
        s_ex = sum(ex)
        w = [v / s_ex for v in ex]

        for j in range(dim):
            acc = 0.0
            for e in range(n_experts):
                acc += w[e] * float(expert_states[b, e, j])
            out[b, j] = acc * gb

        hhi = max(sum(we * we for we in w), 1e-12)
        bal[b] = (1.0 / (hhi * float(n_experts))) * gb

    mean_bal = float(sum(float(bal[b]) for b in range(bsz)) / float(bsz))
    return out, bal, mean_bal


def benchmark_inside_v124_landmark75_balance_speedup(seed: int = 124) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    bsz, n_experts, dim = 24, 75, 16
    states = rng.normal(0.0, 0.5, size=(bsz, n_experts, dim)).astype(np.float32)
    logits = rng.normal(0.0, 0.25, size=(bsz, n_experts)).astype(np.float32)
    g = rng.uniform(0.92, 1.0, size=(bsz,)).astype(np.float32)

    fast_landmark_300m_75expert_balance_kernel(states[:2], logits[:2], g[:2])

    t0 = time.perf_counter()
    on, bn, mn = _naive_landmark_300m_75expert_balance_kernel(states, logits, g)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    of, bf, mf = fast_landmark_300m_75expert_balance_kernel(states, logits, g)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = max(
        float(np.max(np.abs(on - of))),
        float(np.max(np.abs(bn - bf))),
        abs(mn - mf),
    )
    return {
        "author_stream": "INSIDE",
        "shape": [bsz, n_experts, dim],
        "experts": n_experts,
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
        "mean_balance": round(mf, 6),
    }


class TestInsideV124Landmark75BalanceKernel(unittest.TestCase):
    def test_landmark75_balance_parity_and_speedup(self) -> None:
        res = benchmark_inside_v124_landmark75_balance_speedup(seed=124)
        self.assertEqual(res["experts"], 75)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)
        self.assertGreater(res["mean_balance"], 0.80)

    def test_zero_gate_halts_balance(self) -> None:
        states = np.ones((2, 75, 8), dtype=np.float32)
        logits = np.zeros((2, 75), dtype=np.float32)
        g = np.array([0.96, 0.0], dtype=np.float32)
        out, bal, mean_b = fast_landmark_300m_75expert_balance_kernel(states, logits, g)
        self.assertGreater(float(bal[0]), 0.90)
        self.assertEqual(float(bal[1]), 0.0)
        self.assertEqual(float(np.max(np.abs(out[1]))), 0.0)
        self.assertGreater(mean_b, 0.45)


if __name__ == "__main__":
    unittest.main(verbosity=2)
