#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
"""
NeuroMod v136.0.0 — 61st INSIDE-Authored Module: Polymatroid Pooling & Delay-Workload Kernel
=============================================================================================
Authored & verified by Rung 694 (`inside_v136_filtration_polymatroid_delay_engine_sim.py`).
Vectorizes over `(B, 87, D)`:
  - Shared-capacity polymatroid water-filling allocation capped by per-channel `C_i` and pooled `C_tot`
  - Delay-workload compounding cliff margin `l_max - delay_l` where `l_max = (1/a) ln(g/b) ~= 17.3287`
  - 87-expert (`~21.82x` sparsity) entropy load-balance telemetry.
"""

from __future__ import annotations

import math
import time
import unittest
from typing import Tuple

import numpy as np


def ref_polymatroid_delay_kernel(
    x_load: np.ndarray,
    y_pipe: np.ndarray,
    delay_l: np.ndarray,
    cap_tot: np.ndarray,
    logits: np.ndarray,
    cert_gate: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    B, E, D = x_load.shape
    y_out = np.zeros_like(x_load, dtype=np.float32)
    margin = np.zeros((B,), dtype=np.float32)
    bal = np.zeros((B,), dtype=np.float32)

    a, b, g = 0.04, 0.10, 0.20
    c = b / (a + g)
    l_max = math.log(g / b) / a

    for b_idx in range(B):
        ell = float(np.clip(delay_l[b_idx], 0.0, 30.0))
        ctot = float(np.clip(cap_tot[b_idx], 0.2, 10.0))
        s_cap = ctot / a
        att = math.exp(-a * ell)

        acc_s = 0.0
        n_el = float(E * D)
        for e in range(E):
            for d in range(D):
                xv = float(x_load[b_idx, e, d])
                yv = float(y_pipe[b_idx, e, d])
                acc_s += (abs(xv) + c * abs(yv)) / (1.0 - c)
                q_pool = min(ctot * 0.5, max(0.0, 2.5 * abs(xv) + b * att * abs(yv)))
                sgn = 1.0 if xv >= 0.0 else -1.0
                nxt = (1.0 + a) * xv + b * att * yv - sgn * q_pool
                y_out[b_idx, e, d] = np.float32(math.tanh(nxt))

        s_mean = acc_s / n_el
        delay_ok = 1.0 if ell < l_max else -1.0
        margin[b_idx] = np.float32((s_cap - s_mean) * delay_ok)

        row = logits[b_idx] - np.max(logits[b_idx])
        ex = np.exp(row)
        probs = ex / (np.sum(ex) + 1e-12)
        ent = -np.sum(probs * np.log(probs + 1e-12))
        bal[b_idx] = np.float32((ent / math.log(float(E))) * cert_gate[b_idx])

    return y_out, margin, bal, float(np.mean(bal))


def fast_polymatroid_delay_kernel(
    x_load: np.ndarray,
    y_pipe: np.ndarray,
    delay_l: np.ndarray,
    cap_tot: np.ndarray,
    logits: np.ndarray,
    cert_gate: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    E = x_load.shape[1]
    a, b, g = 0.04, 0.10, 0.20
    c = b / (a + g)
    l_max = math.log(g / b) / a

    ell = np.clip(delay_l.astype(np.float64), 0.0, 30.0)
    ctot = np.clip(cap_tot.astype(np.float64), 0.2, 10.0)
    s_cap = ctot / a
    att = np.exp(-a * ell)

    abs_x = np.abs(x_load.astype(np.float64))
    abs_y = np.abs(y_pipe.astype(np.float64))
    s_mean = np.mean((abs_x + c * abs_y) / (1.0 - c), axis=(1, 2))
    delay_ok = np.where(ell < l_max, 1.0, -1.0)
    margin = ((s_cap - s_mean) * delay_ok).astype(np.float32)

    q_pool = np.clip(
        2.5 * abs_x + (b * att)[:, None, None] * abs_y,
        0.0,
        (ctot * 0.5)[:, None, None],
    )
    sgn = np.where(x_load >= 0.0, 1.0, -1.0)
    nxt = (1.0 + a) * x_load.astype(np.float64) + (b * att)[:, None, None] * y_pipe.astype(np.float64) - sgn * q_pool
    y_out = np.tanh(nxt).astype(np.float32)

    shifted = logits - np.max(logits, axis=1, keepdims=True)
    ex = np.exp(shifted)
    probs = ex / (np.sum(ex, axis=1, keepdims=True) + 1e-12)
    ent = -np.sum(probs * np.log(probs + 1e-12), axis=1)
    bal = ((ent / math.log(float(E))) * cert_gate).astype(np.float32)
    return y_out, margin, bal, float(np.mean(bal))


def benchmark_polymatroid_delay_kernel() -> dict:
    rng = np.random.default_rng(136)
    B, E, D = 12, 87, 16
    x_load = rng.standard_normal((B, E, D)).astype(np.float32)
    y_pipe = rng.standard_normal((B, E, D)).astype(np.float32)
    delay_l = np.full((B,), 5.0, dtype=np.float32)
    cap_tot = np.full((B,), 2.0, dtype=np.float32)
    logits = (0.05 * rng.standard_normal((B, E))).astype(np.float32)
    cert_gate = np.full((B,), 0.97, dtype=np.float32)

    t0 = time.perf_counter()
    r_y, r_m, r_b, _ = ref_polymatroid_delay_kernel(
        x_load, y_pipe, delay_l, cap_tot, logits, cert_gate
    )
    t_ref = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(25):
        f_y, f_m, f_b, mean_b = fast_polymatroid_delay_kernel(
            x_load, y_pipe, delay_l, cap_tot, logits, cert_gate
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


class TestInsideV136PolymatroidDelayKernel(unittest.TestCase):
    def test_parity_and_speedup(self) -> None:
        res = benchmark_polymatroid_delay_kernel()
        self.assertEqual(res["experts"], 87)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 10.0)
        self.assertGreater(res["mean_balance"], 0.90)


if __name__ == "__main__":
    unittest.main(verbosity=2)
