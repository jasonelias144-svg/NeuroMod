#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v112-Inside-Stream
"""
NeuroMod v112.0.0 — INSIDE-Authored Dialectic Balance & Middle-Path Synthesis Kernel (37th INSIDE)
==================================================================================================
Self-proposed by NeuroMod's Inside-Stream Living Harmony Engine (37th INSIDE)
and verified through Constitutional safety, AST syntax, numerical parity (< 1e-5), speedup
measurement (> 2.0x), and live unittest gates.

Implements vectorized Dialectic Balance (Thesis + / Antithesis - -> Middle-Path Synthesis):
  - Normalizes paired opposite-polarity vectors `pos_states` (B, D) and `neg_states` (B, D).
  - Computes polarity complementarity `0.5 * (1.0 - cos_sim(u_pos, u_neg))` in [0, 1] and
    magnitude equilibrium `min(||p||, ||n||) / (max(||p||, ||n||) + 1e-8)` in [0, 1].
  - Combines complementarity and equilibrium with `balance_gates` (B,) into `balance_score` (B,).
  - Produces the gated Middle-Path synthesis vector `0.5 * (pos_states + neg_states) * balance_score[:, None]`.
"""

from __future__ import annotations

import time
import unittest
from typing import Any, Dict

import numpy as np


def fast_dialectic_balance_kernel(
    pos_states: np.ndarray,
    neg_states: np.ndarray,
    balance_gates: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Vectorized Dialectic Balance & Middle-Path Synthesis Kernel over (B, D) opposite pairs."""
    p = np.asarray(pos_states, dtype=np.float32)
    n = np.asarray(neg_states, dtype=np.float32)
    g = np.clip(np.asarray(balance_gates, dtype=np.float32), 0.0, 1.0)
    if p.shape != n.shape or p.ndim != 2:
        raise ValueError(f"Expected matching 2D (B, D) arrays, got {p.shape} and {n.shape}")

    p_norm = np.sqrt(np.sum(p * p, axis=1) + np.float32(1e-8))
    n_norm = np.sqrt(np.sum(n * n, axis=1) + np.float32(1e-8))

    cos_sim = np.sum(p * n, axis=1) / (p_norm * n_norm)
    complementarity = np.float32(0.5) * (np.float32(1.0) - np.clip(cos_sim, np.float32(-1.0), np.float32(1.0)))
    equilibrium = np.minimum(p_norm, n_norm) / (np.maximum(p_norm, n_norm) + np.float32(1e-8))

    balance_score = (np.float32(0.5) * (complementarity + equilibrium) * g).astype(np.float32)
    synthesis_state = (np.float32(0.5) * (p + n) * balance_score[:, None]).astype(np.float32)
    mean_balance = float(np.mean(balance_score))
    return synthesis_state, balance_score, mean_balance


def _naive_dialectic_balance_kernel(
    pos_states: np.ndarray,
    neg_states: np.ndarray,
    balance_gates: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    bsz, dim = pos_states.shape
    synthesis_state = np.zeros((bsz, dim), dtype=np.float32)
    balance_score = np.zeros(bsz, dtype=np.float32)

    for b in range(bsz):
        gb = min(1.0, max(0.0, float(balance_gates[b])))
        pv = [float(pos_states[b, j]) for j in range(dim)]
        nv = [float(neg_states[b, j]) for j in range(dim)]
        pn = (sum(x * x for x in pv) + 1e-8) ** 0.5
        nn = (sum(x * x for x in nv) + 1e-8) ** 0.5
        dot = sum(pv[j] * nv[j] for j in range(dim))
        cos_sim = max(-1.0, min(1.0, dot / (pn * nn)))
        comp = 0.5 * (1.0 - cos_sim)
        eq = min(pn, nn) / (max(pn, nn) + 1e-8)
        bs = 0.5 * (comp + eq) * gb
        balance_score[b] = bs
        for j in range(dim):
            synthesis_state[b, j] = 0.5 * (pv[j] + nv[j]) * bs

    mean_balance = float(sum(float(balance_score[b]) for b in range(bsz)) / float(bsz))
    return synthesis_state, balance_score, mean_balance


def benchmark_inside_v112_dialectic_balance_speedup(seed: int = 112) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    bsz, dim = 256, 64
    p = rng.normal(0.0, 1.0, size=(bsz, dim)).astype(np.float32)
    n = (-p + rng.normal(0.0, 0.25, size=(bsz, dim))).astype(np.float32)
    g = rng.uniform(0.85, 1.0, size=(bsz,)).astype(np.float32)

    t0 = time.perf_counter()
    sn, bn, mn = _naive_dialectic_balance_kernel(p, n, g)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    sf, bf, mf = fast_dialectic_balance_kernel(p, n, g)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = max(
        float(np.max(np.abs(sn - sf))),
        float(np.max(np.abs(bn - bf))),
        abs(mn - mf),
    )
    return {
        "author_stream": "INSIDE",
        "batch_size": bsz,
        "dim": dim,
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
        "mean_balance": round(mf, 6),
    }


class TestInsideV112DialecticBalanceKernel(unittest.TestCase):
    def test_dialectic_balance_parity_and_speedup(self) -> None:
        res = benchmark_inside_v112_dialectic_balance_speedup(seed=112)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)
        self.assertGreater(res["mean_balance"], 0.75)

    def test_zero_gate_halts_dialectic_synthesis(self) -> None:
        p = np.ones((2, 8), dtype=np.float32)
        n = -np.ones((2, 8), dtype=np.float32)
        g = np.array([0.96, 0.0], dtype=np.float32)
        syn, bs, mean_b = fast_dialectic_balance_kernel(p, n, g)
        self.assertAlmostEqual(float(bs[0]), 0.96, places=4)
        self.assertEqual(float(bs[1]), 0.0)
        self.assertEqual(float(np.max(np.abs(syn[1]))), 0.0)
        self.assertGreater(mean_b, 0.45)


if __name__ == "__main__":
    unittest.main(verbosity=2)
