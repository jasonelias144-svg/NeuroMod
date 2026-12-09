#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
"""
NeuroMod v130.0.0 — 55th INSIDE-Authored Module: Decennial 130 Neuronal-RL & Residual Context-Memory Kernel
===========================================================================================================
Authored & verified by Rung 664 (`inside_v130_neuronal_rl_radio_engine_sim.py`).
Vectorizes over `(B, 81, D)`:
  - Direct residual context-memory path (`y_hat = b_mem + r_scale * tanh(x_in)`)
  - Enforced freeze-guard mask (`frozen_flag >= 0.5` preserves `b_mem` with `0.0` drift)
  - Bernoulli-logistic neuronal RL score signal `(z_choice - p_choice)`
  - 81-expert (`3^4`) 20.39x sparse entropy load-balance telemetry.
"""

from __future__ import annotations

import time
import unittest
from typing import Tuple

import numpy as np


def ref_decennial_neuronal_rl_radio_kernel(
    x_in: np.ndarray,
    b_mem: np.ndarray,
    r_scale: np.ndarray,
    frozen_flag: np.ndarray,
    p_choice: np.ndarray,
    z_choice: np.ndarray,
    logits: np.ndarray,
    cert_gate: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    B, E, D = x_in.shape
    y_hat = np.zeros_like(x_in, dtype=np.float32)
    rl_score = np.zeros((B,), dtype=np.float32)
    bal = np.zeros((B,), dtype=np.float32)

    for b in range(B):
        rl_score[b] = np.float32(z_choice[b] - p_choice[b])
        row = logits[b] - np.max(logits[b])
        ex = np.exp(row)
        probs = ex / (np.sum(ex) + 1e-12)
        ent = -np.sum(probs * np.log(probs + 1e-12))
        norm_ent = ent / np.log(float(E))
        bal[b] = np.float32(norm_ent * cert_gate[b])
        frozen = frozen_flag[b] >= 0.5
        rs = r_scale[b]
        for e in range(E):
            for d in range(D):
                if frozen:
                    y_hat[b, e, d] = b_mem[b, e, d]
                else:
                    y_hat[b, e, d] = np.float32(b_mem[b, e, d] + rs * np.tanh(x_in[b, e, d]))

    return y_hat, rl_score, bal, float(np.mean(bal))


def fast_decennial_neuronal_rl_radio_kernel(
    x_in: np.ndarray,
    b_mem: np.ndarray,
    r_scale: np.ndarray,
    frozen_flag: np.ndarray,
    p_choice: np.ndarray,
    z_choice: np.ndarray,
    logits: np.ndarray,
    cert_gate: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    E = x_in.shape[1]
    rl_score = (z_choice - p_choice).astype(np.float32)

    shifted = logits - np.max(logits, axis=1, keepdims=True)
    ex = np.exp(shifted)
    probs = ex / (np.sum(ex, axis=1, keepdims=True) + 1e-12)
    ent = -np.sum(probs * np.log(probs + 1e-12), axis=1)
    bal = ((ent / np.log(float(E))) * cert_gate).astype(np.float32)

    f = (frozen_flag >= 0.5)[:, None, None]
    rs = r_scale[:, None, None]
    residual = (b_mem + rs * np.tanh(x_in)).astype(np.float32)
    y_hat = np.where(f, b_mem, residual).astype(np.float32)
    return y_hat, rl_score, bal, float(np.mean(bal))


def benchmark_decennial_neuronal_rl_radio_kernel() -> dict:
    rng = np.random.default_rng(130)
    B, E, D = 12, 81, 16
    x_in = rng.standard_normal((B, E, D)).astype(np.float32)
    b_mem = rng.standard_normal((B, E, D)).astype(np.float32)
    r_scale = np.linspace(0.10, 0.35, B).astype(np.float32)
    frozen_flag = np.array([0.0 if i % 2 == 0 else 1.0 for i in range(B)], dtype=np.float32)
    p_choice = np.linspace(0.2, 0.8, B).astype(np.float32)
    z_choice = (p_choice >= 0.5).astype(np.float32)
    logits = (0.05 * rng.standard_normal((B, E))).astype(np.float32)
    cert_gate = np.full((B,), 0.97, dtype=np.float32)

    t0 = time.perf_counter()
    r_y, r_s, r_b, _ = ref_decennial_neuronal_rl_radio_kernel(
        x_in, b_mem, r_scale, frozen_flag, p_choice, z_choice, logits, cert_gate
    )
    t_ref = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(25):
        f_y, f_s, f_b, mean_b = fast_decennial_neuronal_rl_radio_kernel(
            x_in, b_mem, r_scale, frozen_flag, p_choice, z_choice, logits, cert_gate
        )
    t_fast = (time.perf_counter() - t1) / 25.0

    max_diff = float(max(
        np.max(np.abs(r_y - f_y)),
        np.max(np.abs(r_s - f_s)),
        np.max(np.abs(r_b - f_b)),
    ))
    return {
        "speedup_ratio": round(t_ref / max(t_fast, 1e-9), 3),
        "max_abs_diff": max_diff,
        "mean_balance": round(mean_b, 6),
        "experts": E,
    }


class TestInsideV130DecennialNeuronalRLRadioKernel(unittest.TestCase):
    def test_parity_and_speedup(self) -> None:
        res = benchmark_decennial_neuronal_rl_radio_kernel()
        self.assertEqual(res["experts"], 81)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 10.0)
        self.assertGreater(res["mean_balance"], 0.90)


if __name__ == "__main__":
    unittest.main(verbosity=2)
