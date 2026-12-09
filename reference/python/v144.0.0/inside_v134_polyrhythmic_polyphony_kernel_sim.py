#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
"""
NeuroMod v134.0.0 — 59th INSIDE-Authored Module: Polyrhythmic Spatial Polyphony Kernel
======================================================================================
Authored & verified by Rung 684 (`inside_v134_polyrhythmic_polyphony_engine_sim.py`).
Vectorizes over `(B, 85, D)`:
  - Bach-Canon Spatial Polyphony contrary-motion mutual-aid step `(x_sched, x_score, eps_c)`
  - Stigmergic memory-scaled recovery factor `gamma(I) = gamma_0 * I`
  - 85-expert (`~21.34x` sparsity) entropy load-balance telemetry.
"""

from __future__ import annotations

import time
import unittest
from typing import Tuple

import numpy as np


def ref_polyrhythmic_polyphony_kernel(
    x_sched: np.ndarray,
    x_score: np.ndarray,
    memory_I: np.ndarray,
    eps_c: np.ndarray,
    logits: np.ndarray,
    cert_gate: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    B, E, D = x_sched.shape
    y_out = np.zeros_like(x_sched, dtype=np.float32)
    margin = np.zeros((B,), dtype=np.float32)
    bal = np.zeros((B,), dtype=np.float32)

    alpha = 0.04
    gamma0 = 0.20
    beta = 0.10

    for b in range(B):
        I_val = float(np.clip(memory_I[b], 0.05, 1.0))
        ec = float(np.clip(eps_c[b], 0.0, 1.0))
        g_eff = gamma0 * I_val
        # Spatial polyphony stability margin: det(M_+) = -alpha*g + ec*(g - alpha - beta)
        det_plus = -alpha * g_eff + ec * (g_eff - alpha - beta)
        margin[b] = np.float32(det_plus)

        row = logits[b] - np.max(logits[b])
        ex = np.exp(row)
        probs = ex / (np.sum(ex) + 1e-12)
        ent = -np.sum(probs * np.log(probs + 1e-12))
        norm_ent = ent / np.log(float(E))
        bal[b] = np.float32(norm_ent * cert_gate[b])

        damp = 1.0 - g_eff
        for e in range(E):
            for d in range(D):
                xs = float(x_sched[b, e, d])
                xc = float(x_score[b, e, d])
                coupled = damp * xs + ec * (xc - xs)
                y_out[b, e, d] = np.float32(np.tanh(coupled))

    return y_out, margin, bal, float(np.mean(bal))


def fast_polyrhythmic_polyphony_kernel(
    x_sched: np.ndarray,
    x_score: np.ndarray,
    memory_I: np.ndarray,
    eps_c: np.ndarray,
    logits: np.ndarray,
    cert_gate: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    E = x_sched.shape[1]
    I_val = np.clip(memory_I.astype(np.float64), 0.05, 1.0)
    ec = np.clip(eps_c.astype(np.float64), 0.0, 1.0)
    g_eff = 0.20 * I_val
    margin = (-0.04 * g_eff + ec * (g_eff - 0.14)).astype(np.float32)

    shifted = logits - np.max(logits, axis=1, keepdims=True)
    ex = np.exp(shifted)
    probs = ex / (np.sum(ex, axis=1, keepdims=True) + 1e-12)
    ent = -np.sum(probs * np.log(probs + 1e-12), axis=1)
    bal = ((ent / np.log(float(E))) * cert_gate).astype(np.float32)

    damp3 = (1.0 - g_eff).astype(np.float32)[:, None, None]
    ec3 = ec.astype(np.float32)[:, None, None]
    coupled = damp3 * x_sched + ec3 * (x_score - x_sched)
    y_out = np.tanh(coupled).astype(np.float32)
    return y_out, margin, bal, float(np.mean(bal))


def benchmark_polyrhythmic_polyphony_kernel() -> dict:
    rng = np.random.default_rng(134)
    B, E, D = 12, 85, 16
    x_sched = rng.standard_normal((B, E, D)).astype(np.float32)
    x_score = rng.standard_normal((B, E, D)).astype(np.float32)
    memory_I = np.linspace(0.70, 1.00, B).astype(np.float32)
    eps_c = np.full((B,), 0.30, dtype=np.float32)
    logits = (0.05 * rng.standard_normal((B, E))).astype(np.float32)
    cert_gate = np.full((B,), 0.97, dtype=np.float32)

    t0 = time.perf_counter()
    r_y, r_m, r_b, _ = ref_polyrhythmic_polyphony_kernel(
        x_sched, x_score, memory_I, eps_c, logits, cert_gate
    )
    t_ref = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(25):
        f_y, f_m, f_b, mean_b = fast_polyrhythmic_polyphony_kernel(
            x_sched, x_score, memory_I, eps_c, logits, cert_gate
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


class TestInsideV134PolyrhythmicPolyphonyKernel(unittest.TestCase):
    def test_parity_and_speedup(self) -> None:
        res = benchmark_polyrhythmic_polyphony_kernel()
        self.assertEqual(res["experts"], 85)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 10.0)
        self.assertGreater(res["mean_balance"], 0.90)


if __name__ == "__main__":
    unittest.main(verbosity=2)
