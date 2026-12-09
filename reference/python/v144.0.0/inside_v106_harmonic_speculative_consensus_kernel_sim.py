#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v106-Inside-Stream
"""
NeuroMod v106.0.0 — INSIDE-Authored Harmonic Speculative Consensus Kernel (31st INSIDE)
=======================================================================================
Self-proposed by NeuroMod's Inside-Stream Harmonic Speculative Consensus Engine (31st INSIDE)
and verified through Constitutional safety, AST syntax, numerical parity (< 1e-5), speedup
measurement (> 2.0x), and live unittest gates.

Implements vectorized multi-drafter harmonic consensus scoring:
  - Given target probabilities p_t (B, T) and M parallel drafter probabilities q_d (B, M, T),
    computes the harmonic mean drafter probability H(q) = M / sum_m (1 / max(q_m, eps)).
  - Computes Living-Seal-gated acceptance probability alpha = min(1, (p_t / H(q)) * seal_gate).
  - Evaluates prefix-consistent acceptance masks and consensus score per sequence.
"""

from __future__ import annotations

import time
import unittest
from typing import Any, Dict

import numpy as np


def fast_harmonic_speculative_consensus_kernel(
    target_probs: np.ndarray,
    drafter_probs: np.ndarray,
    seal_gates: np.ndarray,
    accept_threshold: float = 0.55,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Multi-Drafter Harmonic Speculative Consensus & Prefix Acceptance kernel."""
    p = np.clip(np.asarray(target_probs, dtype=np.float32), 1e-6, 1.0)     # (B, T)
    q = np.clip(np.asarray(drafter_probs, dtype=np.float32), 1e-6, 1.0)    # (B, M, T)
    g = np.clip(np.asarray(seal_gates, dtype=np.float32), 0.0, 1.0)        # (B,)

    num_drafters = np.float32(q.shape[1])
    inv_sum = np.sum(np.float32(1.0) / q, axis=1, dtype=np.float32)        # (B, T)
    harmonic_q = (num_drafters / inv_sum).astype(np.float32)               # (B, T)

    raw_ratio = (p / harmonic_q) * g[:, None]                              # (B, T)
    accept_probs = np.minimum(np.float32(1.0), raw_ratio).astype(np.float32)

    token_ok = (accept_probs >= np.float32(accept_threshold)).astype(np.uint8)
    # Prefix-consistent speculative acceptance (once a token rejects, trailing drafts reject)
    prefix_mask = np.cumprod(token_ok, axis=1, dtype=np.uint8)             # (B, T)
    consensus_score = np.mean(accept_probs * prefix_mask.astype(np.float32), axis=1, dtype=np.float32)
    return accept_probs, prefix_mask, consensus_score


def _naive_harmonic_speculative_consensus_kernel(
    target_probs: np.ndarray,
    drafter_probs: np.ndarray,
    seal_gates: np.ndarray,
    accept_threshold: float = 0.55,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bsz, num_m, seq_len = drafter_probs.shape
    accept_probs = np.zeros((bsz, seq_len), dtype=np.float32)
    prefix_mask = np.zeros((bsz, seq_len), dtype=np.uint8)
    consensus_score = np.zeros(bsz, dtype=np.float32)

    for b in range(bsz):
        gb = min(1.0, max(0.0, float(seal_gates[b])))
        alive = 1
        acc_sum = 0.0
        for t in range(seq_len):
            pt = min(1.0, max(1e-6, float(target_probs[b, t])))
            inv_s = 0.0
            for m in range(num_m):
                qm = min(1.0, max(1e-6, float(drafter_probs[b, m, t])))
                inv_s += 1.0 / qm
            hq = float(num_m) / inv_s
            ap = min(1.0, (pt / hq) * gb)
            accept_probs[b, t] = ap
            if alive == 1 and ap >= accept_threshold:
                prefix_mask[b, t] = 1
                acc_sum += ap
            else:
                alive = 0
                prefix_mask[b, t] = 0
        consensus_score[b] = acc_sum / float(seq_len)

    return accept_probs, prefix_mask, consensus_score


def benchmark_inside_v106_harmonic_consensus_speedup(seed: int = 106) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    bsz, num_m, seq_len = 128, 4, 32
    p = rng.uniform(0.35, 0.98, size=(bsz, seq_len)).astype(np.float32)
    q = rng.uniform(0.30, 0.95, size=(bsz, num_m, seq_len)).astype(np.float32)
    g = rng.uniform(0.80, 1.0, size=(bsz,)).astype(np.float32)

    t0 = time.perf_counter()
    an, mn, cn = _naive_harmonic_speculative_consensus_kernel(p, q, g)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    af, mf, cf = fast_harmonic_speculative_consensus_kernel(p, q, g)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = max(
        float(np.max(np.abs(an - af))),
        float(np.max(np.abs(mn.astype(np.float32) - mf.astype(np.float32)))),
        float(np.max(np.abs(cn - cf))),
    )
    return {
        "author_stream": "INSIDE",
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
        "mean_consensus_score": round(float(np.mean(cf)), 6),
    }


class TestInsideV106HarmonicSpeculativeConsensusKernel(unittest.TestCase):
    def test_harmonic_consensus_parity_and_speedup(self) -> None:
        res = benchmark_inside_v106_harmonic_consensus_speedup(seed=106)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)

    def test_zero_seal_gate_blocks_speculative_accept(self) -> None:
        p = np.ones((2, 6), dtype=np.float32) * 0.85
        q = np.ones((2, 3, 6), dtype=np.float32) * 0.80
        g = np.array([0.95, 0.0], dtype=np.float32)
        ap, pm, cs = fast_harmonic_speculative_consensus_kernel(p, q, g)
        self.assertGreater(float(cs[0]), 0.80)
        self.assertEqual(int(np.sum(pm[0])), 6)
        self.assertEqual(float(cs[1]), 0.0)
        self.assertEqual(int(np.sum(pm[1])), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
