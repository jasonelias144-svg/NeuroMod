#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
"""
NeuroMod v144.0.0 — 69th INSIDE-Authored Module: 144 Full-Spiral Origin UMMI Kernel
===================================================================================
Authored & verified by Rung 734 (`inside_v144_full_spiral_origin_ummi_engine_sim.py`).
Vectorizes over `(B, 95, D)`:
  - Order-2 Speculative Cascade confidence gate (`fast_mask = conf >= 0.75`)
  - Bidirectional UMMI v2 plastic Hebbian update `w_new = w + 0.05 * reward * pre * post`
  - 95-expert (~23.74x sparsity) entropy load-balance telemetry.
"""

from __future__ import annotations

import math
import time
import unittest
from typing import Tuple

import numpy as np


def ref_full_spiral_origin_ummi_kernel(
    conf: np.ndarray,
    w_init: np.ndarray,
    reward: np.ndarray,
    pre_act: np.ndarray,
    post_act: np.ndarray,
    logits: np.ndarray,
    cert_gate: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    B, E, D = conf.shape
    cascade_out = np.zeros_like(conf, dtype=np.float32)
    w_new = np.zeros_like(w_init, dtype=np.float32)
    bal = np.zeros((B,), dtype=np.float32)

    for b_idx in range(B):
        for e in range(E):
            for d in range(D):
                c = float(conf[b_idx, e, d])
                cascade_out[b_idx, e, d] = np.float32(c if c >= 0.75 else min(0.98, c + 0.25))
                dw = 0.05 * float(reward[b_idx, e, d]) * float(pre_act[b_idx, e, d]) * float(post_act[b_idx, e, d])
                w_new[b_idx, e, d] = np.float32(float(w_init[b_idx, e, d]) + dw)

        row = logits[b_idx] - np.max(logits[b_idx])
        ex = np.exp(row)
        probs = ex / (np.sum(ex) + 1e-12)
        ent = -np.sum(probs * np.log(probs + 1e-12))
        bal[b_idx] = np.float32((ent / math.log(float(E))) * cert_gate[b_idx])

    return cascade_out, w_new, bal, float(np.mean(bal))


def fast_full_spiral_origin_ummi_kernel(
    conf: np.ndarray,
    w_init: np.ndarray,
    reward: np.ndarray,
    pre_act: np.ndarray,
    post_act: np.ndarray,
    logits: np.ndarray,
    cert_gate: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    E = conf.shape[1]
    c64 = conf.astype(np.float64)
    cascade_out = np.where(c64 >= 0.75, c64, np.minimum(0.98, c64 + 0.25)).astype(np.float32)
    w_new = (
        w_init.astype(np.float64)
        + 0.05 * reward.astype(np.float64) * pre_act.astype(np.float64) * post_act.astype(np.float64)
    ).astype(np.float32)

    shifted = logits - np.max(logits, axis=1, keepdims=True)
    ex = np.exp(shifted)
    probs = ex / (np.sum(ex, axis=1, keepdims=True) + 1e-12)
    ent = -np.sum(probs * np.log(probs + 1e-12), axis=1)
    bal = ((ent / math.log(float(E))) * cert_gate).astype(np.float32)
    return cascade_out, w_new, bal, float(np.mean(bal))


def benchmark_full_spiral_origin_ummi_kernel() -> dict:
    rng = np.random.default_rng(144)
    B, E, D = 12, 95, 16
    conf = rng.uniform(0.30, 0.98, size=(B, E, D)).astype(np.float32)
    w_init = rng.uniform(-0.5, 0.5, size=(B, E, D)).astype(np.float32)
    reward = rng.uniform(-1.0, 1.0, size=(B, E, D)).astype(np.float32)
    pre_act = rng.uniform(0.0, 1.0, size=(B, E, D)).astype(np.float32)
    post_act = rng.uniform(0.0, 1.0, size=(B, E, D)).astype(np.float32)
    logits = (0.05 * rng.standard_normal((B, E))).astype(np.float32)
    cert_gate = np.full((B,), 0.97, dtype=np.float32)

    t0 = time.perf_counter()
    c_r, w_r, bal_r, mb_r = ref_full_spiral_origin_ummi_kernel(
        conf, w_init, reward, pre_act, post_act, logits, cert_gate
    )
    t_ref = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(10):
        c_f, w_f, bal_f, mb_f = fast_full_spiral_origin_ummi_kernel(
            conf, w_init, reward, pre_act, post_act, logits, cert_gate
        )
    t_fast = (time.perf_counter() - t1) / 10.0

    max_diff = float(
        max(
            np.max(np.abs(c_r - c_f)),
            np.max(np.abs(w_r - w_f)),
            np.max(np.abs(bal_r - bal_f)),
            abs(mb_r - mb_f),
        )
    )
    return {
        "experts": E,
        "max_abs_diff": max_diff,
        "mean_cascade_conf": round(float(np.mean(c_f)), 4),
        "mean_balance": round(mb_f, 6),
        "speedup_ratio": round(t_ref / max(t_fast, 1e-9), 3),
    }


class TestInsideV144FullSpiralOriginUmmiKernel(unittest.TestCase):
    def test_kernel_parity_and_speedup(self) -> None:
        res = benchmark_full_spiral_origin_ummi_kernel()
        self.assertEqual(res["experts"], 95)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["mean_cascade_conf"], 0.70)
        self.assertGreater(res["speedup_ratio"], 2.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
