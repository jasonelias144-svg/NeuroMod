#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
"""
NeuroMod v139.0.0 — 64th (2^6 Power-of-Two!) INSIDE-Authored Module: Exact-Residual & Dual-Norm Kernel
=======================================================================================================
Authored & verified by Rung 709 (`inside_v139_exact_residual_dual_norm_engine_sim.py`).
Vectorizes over `(B, 90, D)`:
  - Balanced quadratic-center 2-bit borrow reconstruction `H = h - 1{j > r}` (Packet 038)
  - Midpoint-plus-center separation margin `(512 - (498 + center_err)) / 512`
  - 90-expert (`~22.54x` sparsity — 90-Expert Milestone!) entropy load-balance telemetry.
"""

from __future__ import annotations

import math
import time
import unittest
from typing import Tuple

import numpy as np


def ref_exact_residual_dual_norm_kernel(
    v_center: np.ndarray,
    j_ctrl: np.ndarray,
    center_err: np.ndarray,
    logits: np.ndarray,
    cert_gate: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    B, E, D = v_center.shape
    h_out = np.zeros_like(v_center, dtype=np.float32)
    margin = np.zeros((B,), dtype=np.float32)
    bal = np.zeros((B,), dtype=np.float32)

    for b_idx in range(B):
        max_err = 0.0
        for e in range(E):
            ev = float(center_err[b_idx, e])
            if ev > max_err:
                max_err = ev
            for d in range(D):
                v = float(v_center[b_idx, e, d])
                j = int(j_ctrl[b_idx, e, d]) & 3
                D_val = int(math.floor((v + 384.0) / 256.0))
                h = D_val >> 2
                r = D_val & 3
                g = 1 if j > r else 0
                h_out[b_idx, e, d] = np.float32(h - g)

        margin[b_idx] = np.float32((512.0 - (498.0 + max_err)) / 512.0)

        row = logits[b_idx] - np.max(logits[b_idx])
        ex = np.exp(row)
        probs = ex / (np.sum(ex) + 1e-12)
        ent = -np.sum(probs * np.log(probs + 1e-12))
        bal[b_idx] = np.float32((ent / math.log(float(E))) * cert_gate[b_idx])

    return h_out, margin, bal, float(np.mean(bal))


def fast_exact_residual_dual_norm_kernel(
    v_center: np.ndarray,
    j_ctrl: np.ndarray,
    center_err: np.ndarray,
    logits: np.ndarray,
    cert_gate: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    E = v_center.shape[1]
    D_val = np.floor((v_center.astype(np.float64) + 384.0) / 256.0).astype(np.int64)
    h = D_val >> 2
    r = D_val & 3
    j = j_ctrl.astype(np.int64) & 3
    h_out = (h - (j > r).astype(np.int64)).astype(np.float32)

    max_err = np.max(center_err.astype(np.float64), axis=1)
    margin = ((512.0 - (498.0 + max_err)) / 512.0).astype(np.float32)

    shifted = logits - np.max(logits, axis=1, keepdims=True)
    ex = np.exp(shifted)
    probs = ex / (np.sum(ex, axis=1, keepdims=True) + 1e-12)
    ent = -np.sum(probs * np.log(probs + 1e-12), axis=1)
    bal = ((ent / math.log(float(E))) * cert_gate).astype(np.float32)
    return h_out, margin, bal, float(np.mean(bal))


def benchmark_exact_residual_dual_norm_kernel() -> dict:
    rng = np.random.default_rng(139)
    B, E, D = 12, 90, 16
    v_center = (2_000_000.0 + 1_100_000.0 * rng.random((B, E, D))).astype(np.float32)
    j_ctrl = rng.integers(0, 4, size=(B, E, D), dtype=np.int32)
    center_err = (8.57 * rng.random((B, E))).astype(np.float32)
    logits = (0.05 * rng.standard_normal((B, E))).astype(np.float32)
    cert_gate = np.full((B,), 0.97, dtype=np.float32)

    t0 = time.perf_counter()
    r_h, r_m, r_b, _ = ref_exact_residual_dual_norm_kernel(v_center, j_ctrl, center_err, logits, cert_gate)
    t_ref = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(25):
        f_h, f_m, f_b, mean_b = fast_exact_residual_dual_norm_kernel(v_center, j_ctrl, center_err, logits, cert_gate)
    t_fast = (time.perf_counter() - t1) / 25.0

    max_diff = float(max(
        np.max(np.abs(r_h - f_h)),
        np.max(np.abs(r_m - f_m)),
        np.max(np.abs(r_b - f_b)),
    ))
    return {
        "speedup_ratio": round(t_ref / max(t_fast, 1e-9), 3),
        "max_abs_diff": max_diff,
        "mean_balance": round(mean_b, 6),
        "experts": E,
    }


class TestInsideV139ExactResidualDualNormKernel(unittest.TestCase):
    def test_parity_and_speedup(self) -> None:
        res = benchmark_exact_residual_dual_norm_kernel()
        self.assertEqual(res["experts"], 90)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 10.0)
        self.assertGreater(res["mean_balance"], 0.90)


if __name__ == "__main__":
    unittest.main(verbosity=2)
