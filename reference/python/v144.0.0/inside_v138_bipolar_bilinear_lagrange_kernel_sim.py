#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
"""
NeuroMod v138.0.0 — 63rd INSIDE-Authored Module: Bipolar Parity, Bilinear Rank & Lagrange-Frobenius Kernel
===========================================================================================================
Authored & verified by Rung 704 (`inside_v138_bipolar_bilinear_lagrange_engine_sim.py`).
Vectorizes over `(B, 89, D)`:
  - Exact centered bipolar parity squaring & cubic-collapse evaluation (`delta^2`, `delta^3`)
  - 3-zone Jacobian-balanced prefix fiber safety margin (`8.0 - 1.12 * max_fiber > 0`)
  - 89-expert (`~22.30x` sparsity) entropy load-balance telemetry.
"""

from __future__ import annotations

import math
import time
import unittest
from typing import Tuple

import numpy as np


def ref_bipolar_lagrange_kernel(
    delta_bipolar: np.ndarray,
    zone_fiber: np.ndarray,
    logits: np.ndarray,
    cert_gate: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    B, E, D = delta_bipolar.shape
    y_out = np.zeros_like(delta_bipolar, dtype=np.float32)
    margin = np.zeros((B,), dtype=np.float32)
    bal = np.zeros((B,), dtype=np.float32)

    for b_idx in range(B):
        max_f = 0.0
        for e in range(E):
            f_val = float(zone_fiber[b_idx, e])
            if f_val > max_f:
                max_f = f_val
            for d in range(D):
                dt = float(np.clip(delta_bipolar[b_idx, e, d], -0.5, 0.5))
                sq = dt * dt
                cu = sq * dt
                # Inverse-sqrt local cubic polynomial 1 - 0.5*dt + 0.375*dt^2 - 0.3125*dt^3
                y_out[b_idx, e, d] = np.float32(1.0 - 0.5 * dt + 0.375 * sq - 0.3125 * cu)

        # Nearest-rounded 3-zone fiber safety margin against 8.0 (3-bit overflow threshold)
        margin[b_idx] = np.float32((8.0 - 1.12 * max_f) / 8.0)

        row = logits[b_idx] - np.max(logits[b_idx])
        ex = np.exp(row)
        probs = ex / (np.sum(ex) + 1e-12)
        ent = -np.sum(probs * np.log(probs + 1e-12))
        bal[b_idx] = np.float32((ent / math.log(float(E))) * cert_gate[b_idx])

    return y_out, margin, bal, float(np.mean(bal))


def fast_bipolar_lagrange_kernel(
    delta_bipolar: np.ndarray,
    zone_fiber: np.ndarray,
    logits: np.ndarray,
    cert_gate: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    E = delta_bipolar.shape[1]
    dt = np.clip(delta_bipolar.astype(np.float64), -0.5, 0.5)
    sq = dt * dt
    cu = sq * dt
    y_out = (1.0 - 0.5 * dt + 0.375 * sq - 0.3125 * cu).astype(np.float32)

    max_f = np.max(zone_fiber.astype(np.float64), axis=1)
    margin = ((8.0 - 1.12 * max_f) / 8.0).astype(np.float32)

    shifted = logits - np.max(logits, axis=1, keepdims=True)
    ex = np.exp(shifted)
    probs = ex / (np.sum(ex, axis=1, keepdims=True) + 1e-12)
    ent = -np.sum(probs * np.log(probs + 1e-12), axis=1)
    bal = ((ent / math.log(float(E))) * cert_gate).astype(np.float32)
    return y_out, margin, bal, float(np.mean(bal))


def benchmark_bipolar_lagrange_kernel() -> dict:
    rng = np.random.default_rng(138)
    B, E, D = 12, 89, 16
    delta_bipolar = (0.45 * (2.0 * rng.random((B, E, D)) - 1.0)).astype(np.float32)
    zone_fiber = (4.0 + 0.741 * rng.random((B, E))).astype(np.float32)
    logits = (0.05 * rng.standard_normal((B, E))).astype(np.float32)
    cert_gate = np.full((B,), 0.97, dtype=np.float32)

    t0 = time.perf_counter()
    r_y, r_m, r_b, _ = ref_bipolar_lagrange_kernel(delta_bipolar, zone_fiber, logits, cert_gate)
    t_ref = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(25):
        f_y, f_m, f_b, mean_b = fast_bipolar_lagrange_kernel(delta_bipolar, zone_fiber, logits, cert_gate)
    t_fast = (time.perf_counter() - t1) / 25.0

    max_diff = float(max(
        np.max(np.abs(r_y - f_y)),
        np.max(np.abs(r_m - f_m)),
        np.max(np.abs(r_b - f_b)),
    ))
    return {
        "speedup_ratio": round(t_ref / max(t_fast, 1e-9), 3),
        "max_abs_diff": max_diff,
        "mean_balance": round(mean_b, 6),
        "experts": E,
    }


class TestInsideV138BipolarLagrangeKernel(unittest.TestCase):
    def test_parity_and_speedup(self) -> None:
        res = benchmark_bipolar_lagrange_kernel()
        self.assertEqual(res["experts"], 89)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 10.0)
        self.assertGreater(res["mean_balance"], 0.90)


if __name__ == "__main__":
    unittest.main(verbosity=2)
