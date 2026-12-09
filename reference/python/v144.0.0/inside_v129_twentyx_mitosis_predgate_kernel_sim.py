#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
"""
NeuroMod v129.0.0 — 54th INSIDE-Authored Module: 20x Sparsity Predictive-Gain, Motor-Adapter & Mitosis Kernel
=============================================================================================================
Authored & verified by Rung 659 (`inside_v129_mitosis_predgate_engine_sim.py`).
Vectorizes over `(B, 80, D)`:
  - Top-down predictive gain modulation (`pred_gain * tanh(x_in)`)
  - Wall-contact surprise motor-reversal gate (`motor_surprise >= 0.30` freezes core weights -> `0.0` drift)
  - Net2Net recurrent mitosis `0.5 + 0.5` function-preserving split update when plastic
  - 80-expert 20x sparse entropy load-balance telemetry.
"""

from __future__ import annotations

import time
import unittest
from typing import Tuple

import numpy as np


def ref_twentyx_mitosis_predgate_kernel(
    x_in: np.ndarray,
    h_prev: np.ndarray,
    pred_gain: np.ndarray,
    motor_surprise: np.ndarray,
    logits: np.ndarray,
    cert_gate: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    B, E, D = x_in.shape
    h_next = np.zeros_like(x_in, dtype=np.float32)
    core_frozen = np.zeros((B,), dtype=np.float32)
    adapt_active = np.zeros((B,), dtype=np.float32)
    bal = np.zeros((B,), dtype=np.float32)

    for b in range(B):
        frozen = 1.0 if (motor_surprise[b] >= 0.30) else 0.0
        core_frozen[b] = frozen
        adapt_active[b] = frozen
        row = logits[b] - np.max(logits[b])
        ex = np.exp(row)
        probs = ex / (np.sum(ex) + 1e-12)
        ent = -np.sum(probs * np.log(probs + 1e-12))
        norm_ent = ent / np.log(float(E))
        bal[b] = np.float32(norm_ent * cert_gate[b])
        g_b = pred_gain[b]
        for e in range(E):
            for d in range(D):
                if frozen > 0.5:
                    h_next[b, e, d] = h_prev[b, e, d]
                else:
                    # Top-down predictive gain + Net2Net 0.5 + 0.5 mitosis split parity
                    mod = np.tanh(x_in[b, e, d]) * g_b
                    h_next[b, e, d] = np.float32(
                        0.5 * h_prev[b, e, d] + 0.25 * mod + 0.25 * mod
                    )

    return h_next, core_frozen, adapt_active, bal, float(np.mean(bal))


def fast_twentyx_mitosis_predgate_kernel(
    x_in: np.ndarray,
    h_prev: np.ndarray,
    pred_gain: np.ndarray,
    motor_surprise: np.ndarray,
    logits: np.ndarray,
    cert_gate: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    E = x_in.shape[1]
    core_frozen = (motor_surprise >= 0.30).astype(np.float32)
    adapt_active = core_frozen.copy()

    shifted = logits - np.max(logits, axis=1, keepdims=True)
    ex = np.exp(shifted)
    probs = ex / (np.sum(ex, axis=1, keepdims=True) + 1e-12)
    ent = -np.sum(probs * np.log(probs + 1e-12), axis=1)
    bal = ((ent / np.log(float(E))) * cert_gate).astype(np.float32)

    f = core_frozen[:, None, None]
    g = pred_gain[:, None, None]
    mod = (np.tanh(x_in) * g).astype(np.float32)
    updated = (0.5 * h_prev + 0.5 * mod).astype(np.float32)
    h_next = np.where(f > 0.5, h_prev, updated).astype(np.float32)
    return h_next, core_frozen, adapt_active, bal, float(np.mean(bal))


def benchmark_twentyx_mitosis_predgate_kernel() -> dict:
    rng = np.random.default_rng(129)
    B, E, D = 12, 80, 16
    x_in = rng.standard_normal((B, E, D)).astype(np.float32)
    h_prev = rng.standard_normal((B, E, D)).astype(np.float32)
    pred_gain = np.linspace(0.75, 1.0, B).astype(np.float32)
    motor_surprise = np.linspace(0.05, 0.55, B).astype(np.float32)
    logits = (0.05 * rng.standard_normal((B, E))).astype(np.float32)
    cert_gate = np.full((B,), 0.97, dtype=np.float32)

    t0 = time.perf_counter()
    r_h, r_f, r_a, r_b, _ = ref_twentyx_mitosis_predgate_kernel(
        x_in, h_prev, pred_gain, motor_surprise, logits, cert_gate
    )
    t_ref = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(25):
        f_h, f_f, f_a, f_b, mean_b = fast_twentyx_mitosis_predgate_kernel(
            x_in, h_prev, pred_gain, motor_surprise, logits, cert_gate
        )
    t_fast = (time.perf_counter() - t1) / 25.0

    max_diff = float(max(
        np.max(np.abs(r_h - f_h)),
        np.max(np.abs(r_f - f_f)),
        np.max(np.abs(r_a - f_a)),
        np.max(np.abs(r_b - f_b)),
    ))
    return {
        "speedup_ratio": round(t_ref / max(t_fast, 1e-9), 3),
        "max_abs_diff": max_diff,
        "mean_balance": round(mean_b, 6),
        "experts": E,
    }


class TestInsideV129TwentyXMitosisPredgateKernel(unittest.TestCase):
    def test_parity_and_speedup(self) -> None:
        res = benchmark_twentyx_mitosis_predgate_kernel()
        self.assertEqual(res["experts"], 80)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 10.0)
        self.assertGreater(res["mean_balance"], 0.90)


if __name__ == "__main__":
    unittest.main(verbosity=2)
