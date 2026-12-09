#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
"""
NeuroMod v132.0.0 — 57th INSIDE-Authored Module: Full-Circle Rosetta & Real-Time Listening Kernel
=================================================================================================
Authored & verified by Rung 674 (`inside_v132_rosetta_listening_engine_sim.py`).
Vectorizes over `(B, 83, D)`:
  - Stage 13 age-aware dual-timescale memory gate `g_t = sigmoid(w0 + w1 * age/(1+age))`
    blending fast episodic `b_fast` and slow causal EMA prototype `q_slow`
  - Batch 5 signed learning-progress EMA curiosity suppressor (Noisy-TV guard)
  - 83-expert (`~20.87x` sparsity) entropy load-balance telemetry.
"""

from __future__ import annotations

import time
import unittest
from typing import Tuple

import numpy as np


def ref_full_circle_rosetta_kernel(
    b_fast: np.ndarray,
    q_slow: np.ndarray,
    age: np.ndarray,
    signed_lp: np.ndarray,
    trunk_margin: np.ndarray,
    logits: np.ndarray,
    cert_gate: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    B, E, D = b_fast.shape
    y_out = np.zeros_like(b_fast, dtype=np.float32)
    mem_gate = np.zeros((B,), dtype=np.float32)
    lp_gain = np.zeros((B,), dtype=np.float32)
    bal = np.zeros((B,), dtype=np.float32)

    w0 = -0.6
    w1 = 2.4

    for b in range(B):
        af = float(age[b]) / (1.0 + float(age[b]))
        g_t = 1.0 / (1.0 + np.exp(-np.clip(w0 + w1 * af, -20.0, 20.0)))
        mem_gate[b] = np.float32(g_t)

        # Signed learning-progress gate: positive progress boosts exploration, static (~0) stays neutral
        lp_val = float(signed_lp[b])
        lp_g = 1.0 / (1.0 + np.exp(-np.clip(4.0 * lp_val, -20.0, 20.0)))
        lp_gain[b] = np.float32(lp_g)

        # Trunk-relative compositional residual scale
        tm = float(trunk_margin[b])
        res_scale = np.float32(0.5 + 0.5 * lp_g + 0.25 * max(0.0, tm))

        row = logits[b] - np.max(logits[b])
        ex = np.exp(row)
        probs = ex / (np.sum(ex) + 1e-12)
        ent = -np.sum(probs * np.log(probs + 1e-12))
        norm_ent = ent / np.log(float(E))
        bal[b] = np.float32(norm_ent * cert_gate[b])

        for e in range(E):
            for d in range(D):
                blended = (1.0 - g_t) * float(b_fast[b, e, d]) + g_t * float(q_slow[b, e, d])
                y_out[b, e, d] = np.float32(np.tanh(blended) * float(res_scale))

    return y_out, mem_gate, lp_gain, bal, float(np.mean(bal))


def fast_full_circle_rosetta_kernel(
    b_fast: np.ndarray,
    q_slow: np.ndarray,
    age: np.ndarray,
    signed_lp: np.ndarray,
    trunk_margin: np.ndarray,
    logits: np.ndarray,
    cert_gate: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    E = b_fast.shape[1]
    age64 = age.astype(np.float64)
    af = age64 / (1.0 + age64)
    g_t = (1.0 / (1.0 + np.exp(-np.clip(-0.6 + 2.4 * af, -20.0, 20.0)))).astype(np.float32)

    lp_g = (1.0 / (1.0 + np.exp(-np.clip(4.0 * signed_lp.astype(np.float64), -20.0, 20.0)))).astype(np.float32)
    res_scale = (np.float32(0.5) + np.float32(0.5) * lp_g + np.float32(0.25) * np.maximum(np.float32(0.0), trunk_margin.astype(np.float32)))

    shifted = logits - np.max(logits, axis=1, keepdims=True)
    ex = np.exp(shifted)
    probs = ex / (np.sum(ex, axis=1, keepdims=True) + 1e-12)
    ent = -np.sum(probs * np.log(probs + 1e-12), axis=1)
    bal = ((ent / np.log(float(E))) * cert_gate).astype(np.float32)

    g3 = g_t[:, None, None]
    blended = (np.float32(1.0) - g3) * b_fast + g3 * q_slow
    y_out = (np.tanh(blended) * res_scale[:, None, None]).astype(np.float32)
    return y_out, g_t, lp_g, bal, float(np.mean(bal))


def benchmark_full_circle_rosetta_kernel() -> dict:
    rng = np.random.default_rng(132)
    B, E, D = 12, 83, 16
    b_fast = rng.standard_normal((B, E, D)).astype(np.float32)
    q_slow = rng.standard_normal((B, E, D)).astype(np.float32)
    age = np.linspace(0.0, 200.0, B).astype(np.float32)
    signed_lp = np.linspace(-0.2, 0.6, B).astype(np.float32)
    trunk_margin = np.linspace(-0.05, 0.35, B).astype(np.float32)
    logits = (0.05 * rng.standard_normal((B, E))).astype(np.float32)
    cert_gate = np.full((B,), 0.97, dtype=np.float32)

    t0 = time.perf_counter()
    r_y, r_g, r_l, r_b, _ = ref_full_circle_rosetta_kernel(
        b_fast, q_slow, age, signed_lp, trunk_margin, logits, cert_gate
    )
    t_ref = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(25):
        f_y, f_g, f_l, f_b, mean_b = fast_full_circle_rosetta_kernel(
            b_fast, q_slow, age, signed_lp, trunk_margin, logits, cert_gate
        )
    t_fast = (time.perf_counter() - t1) / 25.0

    max_diff = float(max(
        np.max(np.abs(r_y - f_y)),
        np.max(np.abs(r_g - f_g)),
        np.max(np.abs(r_l - f_l)),
        np.max(np.abs(r_b - f_b)),
    ))
    return {
        "speedup_ratio": round(t_ref / max(t_fast, 1e-9), 3),
        "max_abs_diff": max_diff,
        "mean_balance": round(mean_b, 6),
        "experts": E,
    }


class TestInsideV132FullCircleRosettaKernel(unittest.TestCase):
    def test_parity_and_speedup(self) -> None:
        res = benchmark_full_circle_rosetta_kernel()
        self.assertEqual(res["experts"], 83)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 10.0)
        self.assertGreater(res["mean_balance"], 0.90)


if __name__ == "__main__":
    unittest.main(verbosity=2)
