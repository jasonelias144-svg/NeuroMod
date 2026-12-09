#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
"""
NeuroMod v135.0.0 — 60th INSIDE-Authored Module: Role-Aware Directed Routing & Cleanup Kernel
=============================================================================================
Authored & verified by Rung 689 (`inside_v135_role_routing_cleanup_engine_sim.py`).
Vectorizes over `(B, 86, D)`:
  - Finite-capacity directed routing `q = clip(K * x_src + b * y_srv, 0, C)`
  - Weighted workload reserve margin `margin = W_crit - (mean(|x_src|) + h * mean(|y_srv|))`
  - 86-expert (`~21.58x` sparsity) entropy load-balance telemetry.
"""

from __future__ import annotations

import time
import unittest
from typing import Tuple

import numpy as np


def ref_role_routing_cleanup_kernel(
    x_src: np.ndarray,
    y_srv: np.ndarray,
    gain_K: np.ndarray,
    cap_C: np.ndarray,
    logits: np.ndarray,
    cert_gate: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    B, E, D = x_src.shape
    y_out = np.zeros_like(x_src, dtype=np.float32)
    margin = np.zeros((B,), dtype=np.float32)
    bal = np.zeros((B,), dtype=np.float32)

    a, b, g = 0.04, 0.10, 0.20
    h = b / (a + g)

    for b_idx in range(B):
        K_val = float(np.clip(gain_K[b_idx], 0.1, 20.0))
        C_val = float(np.clip(cap_C[b_idx], 0.1, 10.0))
        W_crit = (C_val / a) * (1.0 - h)

        acc_x = 0.0
        acc_y = 0.0
        n_el = float(E * D)
        for e in range(E):
            for d in range(D):
                xs = float(x_src[b_idx, e, d])
                ys = float(y_srv[b_idx, e, d])
                acc_x += abs(xs)
                acc_y += abs(ys)
                q = min(C_val, max(0.0, K_val * abs(xs) + b * abs(ys)))
                sgn = 1.0 if xs >= 0.0 else -1.0
                nxt = (1.0 + a) * xs + b * ys - sgn * q
                y_out[b_idx, e, d] = np.float32(np.tanh(nxt))

        W_val = (acc_x / n_el) + h * (acc_y / n_el)
        margin[b_idx] = np.float32(W_crit - W_val)

        row = logits[b_idx] - np.max(logits[b_idx])
        ex = np.exp(row)
        probs = ex / (np.sum(ex) + 1e-12)
        ent = -np.sum(probs * np.log(probs + 1e-12))
        bal[b_idx] = np.float32((ent / np.log(float(E))) * cert_gate[b_idx])

    return y_out, margin, bal, float(np.mean(bal))


def fast_role_routing_cleanup_kernel(
    x_src: np.ndarray,
    y_srv: np.ndarray,
    gain_K: np.ndarray,
    cap_C: np.ndarray,
    logits: np.ndarray,
    cert_gate: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    E = x_src.shape[1]
    a, b, g = 0.04, 0.10, 0.20
    h = b / (a + g)

    K_val = np.clip(gain_K.astype(np.float64), 0.1, 20.0)
    C_val = np.clip(cap_C.astype(np.float64), 0.1, 10.0)
    W_crit = (C_val / a) * (1.0 - h)

    abs_x = np.abs(x_src.astype(np.float64))
    abs_y = np.abs(y_srv.astype(np.float64))
    W_val = np.mean(abs_x, axis=(1, 2)) + h * np.mean(abs_y, axis=(1, 2))
    margin = (W_crit - W_val).astype(np.float32)

    q = np.clip(K_val[:, None, None] * abs_x + b * abs_y, 0.0, C_val[:, None, None])
    sgn = np.where(x_src >= 0.0, 1.0, -1.0)
    nxt = (1.0 + a) * x_src.astype(np.float64) + b * y_srv.astype(np.float64) - sgn * q
    y_out = np.tanh(nxt).astype(np.float32)

    shifted = logits - np.max(logits, axis=1, keepdims=True)
    ex = np.exp(shifted)
    probs = ex / (np.sum(ex, axis=1, keepdims=True) + 1e-12)
    ent = -np.sum(probs * np.log(probs + 1e-12), axis=1)
    bal = ((ent / np.log(float(E))) * cert_gate).astype(np.float32)
    return y_out, margin, bal, float(np.mean(bal))


def benchmark_role_routing_cleanup_kernel() -> dict:
    rng = np.random.default_rng(135)
    B, E, D = 12, 86, 16
    x_src = rng.standard_normal((B, E, D)).astype(np.float32)
    y_srv = rng.standard_normal((B, E, D)).astype(np.float32)
    gain_K = np.full((B,), 2.5, dtype=np.float32)
    cap_C = np.full((B,), 1.0, dtype=np.float32)
    logits = (0.05 * rng.standard_normal((B, E))).astype(np.float32)
    cert_gate = np.full((B,), 0.97, dtype=np.float32)

    t0 = time.perf_counter()
    r_y, r_m, r_b, _ = ref_role_routing_cleanup_kernel(
        x_src, y_srv, gain_K, cap_C, logits, cert_gate
    )
    t_ref = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(25):
        f_y, f_m, f_b, mean_b = fast_role_routing_cleanup_kernel(
            x_src, y_srv, gain_K, cap_C, logits, cert_gate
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


class TestInsideV135RoleRoutingCleanupKernel(unittest.TestCase):
    def test_parity_and_speedup(self) -> None:
        res = benchmark_role_routing_cleanup_kernel()
        self.assertEqual(res["experts"], 86)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 10.0)
        self.assertGreater(res["mean_balance"], 0.90)


if __name__ == "__main__":
    unittest.main(verbosity=2)
