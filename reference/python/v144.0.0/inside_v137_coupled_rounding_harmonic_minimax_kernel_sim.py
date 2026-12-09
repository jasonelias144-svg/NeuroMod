#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
"""
NeuroMod v137.0.0 — 62nd INSIDE-Authored Module: Coupled-Rounding & Harmonic Relative-Minimax Kernel
====================================================================================================
Authored & verified by Rung 699 (`inside_v137_coupled_rounding_harmonic_minimax_engine_sim.py`).
Vectorizes over `(B, 88, D)`:
  - Harmonic-mean relative-minimax inverse-square-root local cell evaluator `L_*(z) = A_*(1 - p*z)`
  - Relative phase-error margin `tau - rho_*` where `rho_* = (E(H) - E(w)) / (E(H) + E(w))`
  - 88-expert (`~22.06x` sparsity) entropy load-balance telemetry.
"""

from __future__ import annotations

import math
import time
import unittest
from typing import Tuple

import numpy as np


def ref_harmonic_minimax_kernel(
    s_center: np.ndarray,
    z_fine: np.ndarray,
    half_width: np.ndarray,
    logits: np.ndarray,
    cert_gate: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    B, E, D = s_center.shape
    y_out = np.zeros_like(s_center, dtype=np.float32)
    margin = np.zeros((B,), dtype=np.float32)
    bal = np.zeros((B,), dtype=np.float32)

    w = 2.0 ** (-22)
    tau = 2.0 ** (-24)

    for b_idx in range(B):
        H_val = float(np.clip(half_width[b_idx], 2.0 * w, 0.05))
        s_min = 10.0
        for e in range(E):
            for d in range(D):
                sv = float(np.clip(s_center[b_idx, e, d], 1.0 + H_val, 4.0))
                if sv < s_min:
                    s_min = sv
                zv = float(np.clip(z_fine[b_idx, e, d], -H_val, H_val))
                Ew = 0.5 * ((sv + w) ** (-0.5) + (sv - w) ** (-0.5))
                EH = 0.5 * ((sv + H_val) ** (-0.5) + (sv - H_val) ** (-0.5))
                A_star = 2.0 * Ew * EH / (Ew + EH)
                alpha = w / (sv + math.sqrt(sv * sv - w * w))
                beta = H_val / (sv + math.sqrt(sv * sv - H_val * H_val))
                p_val = (beta - alpha) / (H_val - w)
                y_out[b_idx, e, d] = np.float32(A_star * (1.0 - p_val * zv))

        Ew_m = 0.5 * ((s_min + w) ** (-0.5) + (s_min - w) ** (-0.5))
        EH_m = 0.5 * ((s_min + H_val) ** (-0.5) + (s_min - H_val) ** (-0.5))
        rho_m = (EH_m - Ew_m) / (EH_m + Ew_m)
        margin[b_idx] = np.float32((tau - rho_m) / tau)

        row = logits[b_idx] - np.max(logits[b_idx])
        ex = np.exp(row)
        probs = ex / (np.sum(ex) + 1e-12)
        ent = -np.sum(probs * np.log(probs + 1e-12))
        bal[b_idx] = np.float32((ent / math.log(float(E))) * cert_gate[b_idx])

    return y_out, margin, bal, float(np.mean(bal))


def fast_harmonic_minimax_kernel(
    s_center: np.ndarray,
    z_fine: np.ndarray,
    half_width: np.ndarray,
    logits: np.ndarray,
    cert_gate: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    E = s_center.shape[1]
    w = 2.0 ** (-22)
    tau = 2.0 ** (-24)

    H_val = np.clip(half_width.astype(np.float64), 2.0 * w, 0.05)
    H3 = H_val[:, None, None]
    sv = np.clip(s_center.astype(np.float64), 1.0 + H3, 4.0)
    zv = np.clip(z_fine.astype(np.float64), -H3, H3)

    Ew = 0.5 * (np.power(sv + w, -0.5) + np.power(sv - w, -0.5))
    EH = 0.5 * (np.power(sv + H3, -0.5) + np.power(sv - H3, -0.5))
    A_star = 2.0 * Ew * EH / (Ew + EH)
    alpha = w / (sv + np.sqrt(sv * sv - w * w))
    beta = H3 / (sv + np.sqrt(sv * sv - H3 * H3))
    p_val = (beta - alpha) / (H3 - w)
    y_out = (A_star * (1.0 - p_val * zv)).astype(np.float32)

    s_min = np.min(sv, axis=(1, 2))
    Ew_m = 0.5 * (np.power(s_min + w, -0.5) + np.power(s_min - w, -0.5))
    EH_m = 0.5 * (np.power(s_min + H_val, -0.5) + np.power(s_min - H_val, -0.5))
    rho_m = (EH_m - Ew_m) / (EH_m + Ew_m)
    margin = ((tau - rho_m) / tau).astype(np.float32)

    shifted = logits - np.max(logits, axis=1, keepdims=True)
    ex = np.exp(shifted)
    probs = ex / (np.sum(ex, axis=1, keepdims=True) + 1e-12)
    ent = -np.sum(probs * np.log(probs + 1e-12), axis=1)
    bal = ((ent / math.log(float(E))) * cert_gate).astype(np.float32)
    return y_out, margin, bal, float(np.mean(bal))


def benchmark_harmonic_minimax_kernel() -> dict:
    rng = np.random.default_rng(137)
    B, E, D = 12, 88, 16
    w = 2.0 ** (-22)
    H11 = 2047.0 * w
    s_center = (1.05 + 0.9 * rng.random((B, E, D))).astype(np.float32)
    z_fine = (H11 * (2.0 * rng.random((B, E, D)) - 1.0)).astype(np.float32)
    half_width = np.full((B,), H11, dtype=np.float32)
    logits = (0.05 * rng.standard_normal((B, E))).astype(np.float32)
    cert_gate = np.full((B,), 0.97, dtype=np.float32)

    t0 = time.perf_counter()
    r_y, r_m, r_b, _ = ref_harmonic_minimax_kernel(
        s_center, z_fine, half_width, logits, cert_gate
    )
    t_ref = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(25):
        f_y, f_m, f_b, mean_b = fast_harmonic_minimax_kernel(
            s_center, z_fine, half_width, logits, cert_gate
        )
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


class TestInsideV137HarmonicMinimaxKernel(unittest.TestCase):
    def test_parity_and_speedup(self) -> None:
        res = benchmark_harmonic_minimax_kernel()
        self.assertEqual(res["experts"], 88)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 10.0)
        self.assertGreater(res["mean_balance"], 0.90)


if __name__ == "__main__":
    unittest.main(verbosity=2)
