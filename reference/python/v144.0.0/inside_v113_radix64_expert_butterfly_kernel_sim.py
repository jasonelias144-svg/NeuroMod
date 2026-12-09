#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v113-Inside-Stream
"""
NeuroMod v113.0.0 — INSIDE-Authored Radix-64 Expert Butterfly Routing Kernel (38th INSIDE)
==========================================================================================
Self-proposed by NeuroMod's Inside-Stream Power-of-Two Engine (38th INSIDE)
and verified through Constitutional safety, AST syntax, numerical parity (< 1e-5), speedup
measurement (> 2.0x), and live unittest gates.

Implements vectorized Radix-8x8 Butterfly Coupling over 64 routed expert logits (B, 64):
  - Reshapes (B, 64) into an 8x8 radix grid (B, 8, 8).
  - Applies butterfly coupling: adds 0.25 * row_mean + 0.25 * col_mean to each expert logit,
    stabilizing cross-cluster routing across all 64 experts.
  - Computes numerically stable softmax probabilities (B, 64) gated by `routing_gates` (B,).
  - Returns gated probabilities (B, 64), per-sample normalized Shannon entropy (B,), and
    mean butterfly entropy.
"""

from __future__ import annotations

import math
import time
import unittest
from typing import Any, Dict

import numpy as np

RADIX64_EXPERTS = 64
RADIX_DIM = 8


def fast_radix64_butterfly_kernel(
    expert_logits: np.ndarray,
    routing_gates: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Vectorized Radix-8x8 Butterfly Routing Kernel over (B, 64) expert logits."""
    x = np.asarray(expert_logits, dtype=np.float32)
    g = np.clip(np.asarray(routing_gates, dtype=np.float32), 0.0, 1.0)
    if x.ndim != 2 or x.shape[1] != RADIX64_EXPERTS:
        raise ValueError(f"Expected (B, {RADIX64_EXPERTS}) logits, got {x.shape}")

    bsz = x.shape[0]
    grid = x.reshape(bsz, RADIX_DIM, RADIX_DIM)
    row_mean = np.mean(grid, axis=2, keepdims=True)
    col_mean = np.mean(grid, axis=1, keepdims=True)
    coupled = (grid + np.float32(0.25) * row_mean + np.float32(0.25) * col_mean).reshape(bsz, RADIX64_EXPERTS)

    shifted = coupled - np.max(coupled, axis=1, keepdims=True)
    exps = np.exp(shifted)
    probs = exps / np.sum(exps, axis=1, keepdims=True)

    ent = -np.sum(probs * np.log(np.clip(probs, np.float32(1e-8), np.float32(1.0))), axis=1)
    norm_ent = (ent / np.float32(math.log(RADIX64_EXPERTS))) * g
    gated_probs = (probs * g[:, None]).astype(np.float32)
    norm_ent = norm_ent.astype(np.float32)
    mean_ent = float(np.mean(norm_ent))
    return gated_probs, norm_ent, mean_ent


def _naive_radix64_butterfly_kernel(
    expert_logits: np.ndarray,
    routing_gates: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    bsz, n_exp = expert_logits.shape
    gated_probs = np.zeros((bsz, n_exp), dtype=np.float32)
    norm_ent = np.zeros(bsz, dtype=np.float32)
    log_n = math.log(RADIX64_EXPERTS)

    for b in range(bsz):
        gb = min(1.0, max(0.0, float(routing_gates[b])))
        grid = [[float(expert_logits[b, r * RADIX_DIM + c]) for c in range(RADIX_DIM)] for r in range(RADIX_DIM)]
        r_means = [sum(grid[r]) / RADIX_DIM for r in range(RADIX_DIM)]
        c_means = [sum(grid[r][c] for r in range(RADIX_DIM)) / RADIX_DIM for c in range(RADIX_DIM)]

        coupled = []
        for r in range(RADIX_DIM):
            for c in range(RADIX_DIM):
                coupled.append(grid[r][c] + 0.25 * r_means[r] + 0.25 * c_means[c])

        m = max(coupled)
        exps = [math.exp(v - m) for v in coupled]
        s = sum(exps)
        probs = [e / s for e in exps]

        ent = -sum(p * math.log(max(1e-8, p)) for p in probs)
        norm_ent[b] = (ent / log_n) * gb
        for j in range(n_exp):
            gated_probs[b, j] = probs[j] * gb

    mean_ent = float(sum(float(norm_ent[b]) for b in range(bsz)) / float(bsz))
    return gated_probs, norm_ent, mean_ent


def benchmark_inside_v113_radix64_butterfly_speedup(seed: int = 113) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    bsz = 256
    logits = rng.normal(0.0, 0.8, size=(bsz, RADIX64_EXPERTS)).astype(np.float32)
    g = rng.uniform(0.85, 1.0, size=(bsz,)).astype(np.float32)

    t0 = time.perf_counter()
    pn, en, mn = _naive_radix64_butterfly_kernel(logits, g)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    pf, ef, mf = fast_radix64_butterfly_kernel(logits, g)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = max(
        float(np.max(np.abs(pn - pf))),
        float(np.max(np.abs(en - ef))),
        abs(mn - mf),
    )
    return {
        "author_stream": "INSIDE",
        "routed_experts": RADIX64_EXPERTS,
        "batch_size": bsz,
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
        "mean_entropy": round(mf, 6),
    }


class TestInsideV113Radix64ExpertButterflyKernel(unittest.TestCase):
    def test_radix64_butterfly_parity_and_speedup(self) -> None:
        res = benchmark_inside_v113_radix64_butterfly_speedup(seed=113)
        self.assertEqual(res["routed_experts"], 64)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)
        self.assertGreater(res["mean_entropy"], 0.70)

    def test_zero_gate_halts_butterfly_routing(self) -> None:
        logits = np.zeros((2, RADIX64_EXPERTS), dtype=np.float32)
        g = np.array([0.96, 0.0], dtype=np.float32)
        gp, ne, mean_e = fast_radix64_butterfly_kernel(logits, g)
        self.assertAlmostEqual(float(ne[0]), 0.96, places=4)
        self.assertEqual(float(ne[1]), 0.0)
        self.assertEqual(float(np.max(np.abs(gp[1]))), 0.0)
        self.assertGreater(mean_e, 0.45)


if __name__ == "__main__":
    unittest.main(verbosity=2)
