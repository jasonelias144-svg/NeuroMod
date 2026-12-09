#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
"""
NeuroMod v141.0.0 — 66th INSIDE-Authored Module: Critic-Verified CRT-42, Gauge & Polar L1^2 Kernel
==================================================================================================
Authored & verified by Rung 719 (`inside_v141_critic_crt42_gauge_polar_engine_sim.py`).
Vectorizes over `(B, 92, D)`:
  - Polar pairwise max-cosine gauge ratio `max(|cos(dphi)|, |cos(2t - sphi)|) - |cos(dphi)|`
  - Stack-2 3-retain survival probability `exp(-n_shots * p_3ret)`
  - 92-expert (~23.02x sparsity) entropy load-balance telemetry.
"""

from __future__ import annotations

import math
import time
import unittest
from typing import Tuple

import numpy as np


def ref_critic_crt42_gauge_polar_kernel(
    dphi: np.ndarray,
    two_t_minus_sphi: np.ndarray,
    p_3ret: np.ndarray,
    logits: np.ndarray,
    cert_gate: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    B, E, D = dphi.shape
    sat_gap = np.zeros_like(dphi, dtype=np.float32)
    surv = np.zeros((B,), dtype=np.float32)
    bal = np.zeros((B,), dtype=np.float32)

    for b_idx in range(B):
        max_p = 0.0
        for e in range(E):
            pv = float(p_3ret[b_idx, e])
            if pv > max_p:
                max_p = pv
            for d in range(D):
                c_ij = abs(math.cos(float(dphi[b_idx, e, d])))
                c_t = abs(math.cos(float(two_t_minus_sphi[b_idx, e, d])))
                sat_gap[b_idx, e, d] = np.float32(max(c_ij, c_t) - c_ij)

        surv[b_idx] = np.float32(math.exp(-10000.0 * max_p))

        row = logits[b_idx] - np.max(logits[b_idx])
        ex = np.exp(row)
        probs = ex / (np.sum(ex) + 1e-12)
        ent = -np.sum(probs * np.log(probs + 1e-12))
        bal[b_idx] = np.float32((ent / math.log(float(E))) * cert_gate[b_idx])

    return sat_gap, surv, bal, float(np.mean(bal))


def fast_critic_crt42_gauge_polar_kernel(
    dphi: np.ndarray,
    two_t_minus_sphi: np.ndarray,
    p_3ret: np.ndarray,
    logits: np.ndarray,
    cert_gate: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    E = dphi.shape[1]
    c_ij = np.abs(np.cos(dphi.astype(np.float64)))
    c_t = np.abs(np.cos(two_t_minus_sphi.astype(np.float64)))
    sat_gap = (np.maximum(c_ij, c_t) - c_ij).astype(np.float32)

    max_p = np.max(p_3ret.astype(np.float64), axis=1)
    surv = np.exp(-10000.0 * max_p).astype(np.float32)

    shifted = logits - np.max(logits, axis=1, keepdims=True)
    ex = np.exp(shifted)
    probs = ex / (np.sum(ex, axis=1, keepdims=True) + 1e-12)
    ent = -np.sum(probs * np.log(probs + 1e-12), axis=1)
    bal = ((ent / math.log(float(E))) * cert_gate).astype(np.float32)
    return sat_gap, surv, bal, float(np.mean(bal))


def benchmark_critic_crt42_gauge_polar_kernel() -> dict:
    rng = np.random.default_rng(141)
    B, E, D = 12, 92, 16
    dphi = rng.uniform(0.0, math.pi / 2.0, size=(B, E, D)).astype(np.float32)
    two_t_minus_sphi = rng.uniform(-math.pi, math.pi, size=(B, E, D)).astype(np.float32)
    p_3ret = rng.uniform(1e-7, 1e-6, size=(B, E)).astype(np.float32)
    logits = (0.05 * rng.standard_normal((B, E))).astype(np.float32)
    cert_gate = np.full((B,), 0.97, dtype=np.float32)

    t0 = time.perf_counter()
    g_ref, s_ref, b_ref, mb_ref = ref_critic_crt42_gauge_polar_kernel(
        dphi, two_t_minus_sphi, p_3ret, logits, cert_gate
    )
    t_ref = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(10):
        g_fast, s_fast, b_fast, mb_fast = fast_critic_crt42_gauge_polar_kernel(
            dphi, two_t_minus_sphi, p_3ret, logits, cert_gate
        )
    t_fast = (time.perf_counter() - t1) / 10.0

    max_diff = float(max(
        np.max(np.abs(g_ref - g_fast)),
        np.max(np.abs(s_ref - s_fast)),
        np.max(np.abs(b_ref - b_fast)),
        abs(mb_ref - mb_fast),
    ))
    return {
        "experts": E,
        "speedup_ratio": round(t_ref / max(t_fast, 1e-9), 3),
        "max_abs_diff": max_diff,
        "mean_balance": round(mb_fast, 6),
        "min_survival_10k": round(float(np.min(s_fast)), 6),
    }


class TestInsideV141CriticCrt42GaugePolarKernel(unittest.TestCase):
    def test_inside_v141_kernel_parity_and_speedup(self) -> None:
        res = benchmark_critic_crt42_gauge_polar_kernel()
        self.assertEqual(res["experts"], 92)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 5.0)
        self.assertGreater(res["mean_balance"], 0.90)
        self.assertGreater(res["min_survival_10k"], 0.98)


if __name__ == "__main__":
    unittest.main(verbosity=2)
