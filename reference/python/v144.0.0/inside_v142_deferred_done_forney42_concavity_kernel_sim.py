#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
"""
NeuroMod v142.0.0 — 67th INSIDE-Authored Module: Deferred-DONE, Forney-42 & Concavity Kernel
==============================================================================================
Authored & verified by Rung 724 (`inside_v142_deferred_done_forney42_concavity_engine_sim.py`).
Vectorizes over `(B, 93, D)`:
  - Claim-6 open-interval concavity curvature `fpp = -8 * active * |cos(2t - sphi)| <= 0`
  - Hybrid-2 `Q^2 * T` gain vs Round 7 baseline (`2.094e12 / (Q^2 * T)`)
  - 93-expert (~23.26x sparsity) entropy load-balance telemetry.
"""

from __future__ import annotations

import math
import time
import unittest
from typing import Tuple

import numpy as np


def ref_deferred_done_forney42_concavity_kernel(
    sin_prod: np.ndarray,
    two_t_minus_sphi: np.ndarray,
    q_peak: np.ndarray,
    t_total: np.ndarray,
    logits: np.ndarray,
    cert_gate: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    B, E, D = sin_prod.shape
    fpp = np.zeros_like(sin_prod, dtype=np.float32)
    q2t_gain = np.zeros((B,), dtype=np.float32)
    bal = np.zeros((B,), dtype=np.float32)

    for b_idx in range(B):
        q_val = float(np.max(q_peak[b_idx]))
        t_val = float(np.max(t_total[b_idx]))
        q2t_gain[b_idx] = np.float32(2.094e12 / max(1.0, (q_val * q_val) * t_val))

        for e in range(E):
            for d in range(D):
                if float(sin_prod[b_idx, e, d]) < 0.0:
                    fpp[b_idx, e, d] = np.float32(-8.0 * abs(math.cos(float(two_t_minus_sphi[b_idx, e, d]))))
                else:
                    fpp[b_idx, e, d] = np.float32(0.0)

        row = logits[b_idx] - np.max(logits[b_idx])
        ex = np.exp(row)
        probs = ex / (np.sum(ex) + 1e-12)
        ent = -np.sum(probs * np.log(probs + 1e-12))
        bal[b_idx] = np.float32((ent / math.log(float(E))) * cert_gate[b_idx])

    return fpp, q2t_gain, bal, float(np.mean(bal))


def fast_deferred_done_forney42_concavity_kernel(
    sin_prod: np.ndarray,
    two_t_minus_sphi: np.ndarray,
    q_peak: np.ndarray,
    t_total: np.ndarray,
    logits: np.ndarray,
    cert_gate: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    E = sin_prod.shape[1]
    active = sin_prod < 0.0
    fpp = np.where(active, -8.0 * np.abs(np.cos(two_t_minus_sphi.astype(np.float64))), 0.0).astype(np.float32)

    q_val = np.max(q_peak.astype(np.float64), axis=1)
    t_val = np.max(t_total.astype(np.float64), axis=1)
    q2t_gain = (2.094e12 / np.maximum(1.0, (q_val * q_val) * t_val)).astype(np.float32)

    shifted = logits - np.max(logits, axis=1, keepdims=True)
    ex = np.exp(shifted)
    probs = ex / (np.sum(ex, axis=1, keepdims=True) + 1e-12)
    ent = -np.sum(probs * np.log(probs + 1e-12), axis=1)
    bal = ((ent / math.log(float(E))) * cert_gate).astype(np.float32)
    return fpp, q2t_gain, bal, float(np.mean(bal))


def benchmark_deferred_done_forney42_concavity_kernel() -> dict:
    rng = np.random.default_rng(142)
    B, E, D = 12, 93, 16
    sin_prod = rng.uniform(-1.0, 1.0, size=(B, E, D)).astype(np.float32)
    two_t_minus_sphi = rng.uniform(-math.pi, math.pi, size=(B, E, D)).astype(np.float32)
    q_peak = np.full((B, E), 1156.0, dtype=np.float32)
    t_total = np.full((B, E), 1_096_623.0, dtype=np.float32)
    logits = (0.05 * rng.standard_normal((B, E))).astype(np.float32)
    cert_gate = np.full((B,), 0.97, dtype=np.float32)

    t0 = time.perf_counter()
    fpp_r, g_r, bal_r, mb_r = ref_deferred_done_forney42_concavity_kernel(
        sin_prod, two_t_minus_sphi, q_peak, t_total, logits, cert_gate
    )
    t_ref = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(10):
        fpp_f, g_f, bal_f, mb_f = fast_deferred_done_forney42_concavity_kernel(
            sin_prod, two_t_minus_sphi, q_peak, t_total, logits, cert_gate
        )
    t_fast = (time.perf_counter() - t1) / 10.0

    max_diff = float(
        max(
            np.max(np.abs(fpp_r - fpp_f)),
            np.max(np.abs(g_r - g_f)),
            np.max(np.abs(bal_r - bal_f)),
            abs(mb_r - mb_f),
        )
    )
    return {
        "experts": E,
        "max_abs_diff": max_diff,
        "max_fpp": float(np.max(fpp_f)),
        "min_q2t_gain": round(float(np.min(g_f)), 4),
        "mean_balance": round(mb_f, 6),
        "speedup_ratio": round(t_ref / max(t_fast, 1e-9), 3),
    }


class TestInsideV142DeferredDoneForney42ConcavityKernel(unittest.TestCase):
    def test_kernel_parity_and_speedup(self) -> None:
        res = benchmark_deferred_done_forney42_concavity_kernel()
        self.assertEqual(res["experts"], 93)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertLessEqual(res["max_fpp"], 0.0)
        self.assertGreater(res["min_q2t_gain"], 1.40)
        self.assertGreater(res["speedup_ratio"], 2.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
