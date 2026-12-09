#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v119-Inside-Stream
"""
NeuroMod v119.0.0 — INSIDE-Authored 70-Expert Septuagint Load-Balance Kernel (44th INSIDE)
===========================================================================================
Self-proposed by NeuroMod's Inside-Stream 70-Expert Dispatch Engine (44th INSIDE)
and verified through Constitutional safety, AST syntax, numerical parity (< 1e-5), speedup
measurement (> 2.0x), and live unittest gates.

Implements vectorized 70-Expert Load-Balance & Jain Fairness Dispatch over (B, E, D):
  - Computes numerically stable softmax routing probabilities `p = softmax(router_logits / temp, axis=1)`.
  - Computes gated expert blend `out = sum(p[:, :, None] * expert_states, axis=1) * g[:, None]` of shape (B, D).
  - Computes gated Jain's Fairness load-balance index
    `jain = ((sum(p, axis=1)^2) / (E * sum(p^2, axis=1) + 1e-12)) * g` of shape (B,).
  - Returns `(out, jain, mean_jain)`.
"""

from __future__ import annotations

import math
import time
import unittest
from typing import Any, Dict

import numpy as np


def fast_septuagint_70expert_load_balance_kernel(
    expert_states: np.ndarray,
    router_logits: np.ndarray,
    cert_gates: np.ndarray,
    temperature: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Vectorized 70-Expert Load-Balance & Jain Fairness Dispatch Kernel over (B, E, D)."""
    x = np.asarray(expert_states, dtype=np.float32)
    lg = np.asarray(router_logits, dtype=np.float32)
    g = np.clip(np.asarray(cert_gates, dtype=np.float32), 0.0, 1.0)
    if x.ndim != 3:
        raise ValueError(f"Expected 3D (B, E, D) tensor, got {x.shape}")
    if lg.shape != x.shape[:2]:
        raise ValueError(f"Expected router_logits shape {x.shape[:2]}, got {lg.shape}")
    n_experts = x.shape[1]
    if n_experts < 1:
        raise ValueError(f"Expected E >= 1, got {n_experts}")
    temp = np.float32(max(1e-4, float(temperature)))

    scaled = lg / temp
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    ex = np.exp(shifted)
    p = ex / np.sum(ex, axis=1, keepdims=True)

    out = (np.sum(p[:, :, None] * x, axis=1) * g[:, None]).astype(np.float32)
    sum_p = np.sum(p, axis=1)
    sum_p2 = np.sum(p * p, axis=1)
    jain = (((sum_p * sum_p) / (np.float32(n_experts) * sum_p2 + np.float32(1e-12))) * g).astype(np.float32)
    mean_jain = float(np.mean(jain))
    return out, jain, mean_jain


def _naive_septuagint_70expert_load_balance_kernel(
    expert_states: np.ndarray,
    router_logits: np.ndarray,
    cert_gates: np.ndarray,
    temperature: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    bsz, n_experts, dim = expert_states.shape
    temp = max(1e-4, float(temperature))
    out = np.zeros((bsz, dim), dtype=np.float32)
    jain = np.zeros(bsz, dtype=np.float32)

    for b in range(bsz):
        gb = min(1.0, max(0.0, float(cert_gates[b])))
        scaled = [float(router_logits[b, e]) / temp for e in range(n_experts)]
        mx = max(scaled)
        ex = [math.exp(v - mx) for v in scaled]
        s_ex = sum(ex)
        ps = [v / s_ex for v in ex]

        for j in range(dim):
            acc = 0.0
            for e in range(n_experts):
                acc += ps[e] * float(expert_states[b, e, j])
            out[b, j] = acc * gb

        sp = sum(ps)
        sp2 = sum(v * v for v in ps)
        jain[b] = ((sp * sp) / (float(n_experts) * sp2 + 1e-12)) * gb

    mean_jain = float(sum(float(jain[b]) for b in range(bsz)) / float(bsz))
    return out, jain, mean_jain


def benchmark_inside_v119_septuagint_balance_speedup(seed: int = 119) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    bsz, n_experts, dim = 32, 70, 16
    states = rng.normal(0.0, 0.5, size=(bsz, n_experts, dim)).astype(np.float32)
    logits = rng.normal(0.0, 0.30, size=(bsz, n_experts)).astype(np.float32)
    g = rng.uniform(0.92, 1.0, size=(bsz,)).astype(np.float32)

    t0 = time.perf_counter()
    on, jn, mn = _naive_septuagint_70expert_load_balance_kernel(states, logits, g, temperature=1.0)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    of, jf, mf = fast_septuagint_70expert_load_balance_kernel(states, logits, g, temperature=1.0)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = max(
        float(np.max(np.abs(on - of))),
        float(np.max(np.abs(jn - jf))),
        abs(mn - mf),
    )
    return {
        "author_stream": "INSIDE",
        "shape": [bsz, n_experts, dim],
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
        "mean_jain_balance": round(mf, 6),
    }


class TestInsideV119SeptuagintBalanceKernel(unittest.TestCase):
    def test_septuagint_balance_parity_and_speedup(self) -> None:
        res = benchmark_inside_v119_septuagint_balance_speedup(seed=119)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)
        self.assertGreater(res["mean_jain_balance"], 0.80)

    def test_zero_gate_halts_dispatch(self) -> None:
        states = np.ones((2, 70, 8), dtype=np.float32)
        logits = np.zeros((2, 70), dtype=np.float32)
        g = np.array([0.96, 0.0], dtype=np.float32)
        out, jn, mean_j = fast_septuagint_70expert_load_balance_kernel(states, logits, g)
        self.assertGreater(float(jn[0]), 0.90)
        self.assertEqual(float(jn[1]), 0.0)
        self.assertEqual(float(np.max(np.abs(out[1]))), 0.0)
        self.assertGreater(mean_j, 0.45)


if __name__ == "__main__":
    unittest.main(verbosity=2)
