#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
"""
NeuroMod v140.0.0 — 65th INSIDE-Authored Module: Lagrange–Frobenius Block-Schur & Cyclic-Ring Kernel
====================================================================================================
Authored & verified by Rung 714 (`inside_v140_lagrange_frobenius_block_schur_engine_sim.py`).
Vectorizes over `(B, 91, D)`:
  - Zero-R_N Cyclic-Ring Block-Schur Q^2*T speedup telemetry vs. 2.032e13 baseline (Theorems 22–24)
  - Bounded k=2 early-stop drift margin `(2 - delta_cum) / 2`
  - 91-expert (~22.78x sparsity — Decennial 140th Release!) entropy load-balance telemetry.
"""

from __future__ import annotations

import math
import time
import unittest
from typing import Tuple

import numpy as np


def ref_block_schur_cyclic_ring_kernel(
    q_qubits: np.ndarray,
    t_toffolis: np.ndarray,
    delta_cum: np.ndarray,
    logits: np.ndarray,
    cert_gate: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    B, E, D = q_qubits.shape
    gain = np.zeros_like(q_qubits, dtype=np.float32)
    drift_ok = np.zeros((B,), dtype=np.float32)
    bal = np.zeros((B,), dtype=np.float32)

    for b_idx in range(B):
        max_d = 0.0
        for e in range(E):
            dv = float(delta_cum[b_idx, e])
            if dv > max_d:
                max_d = dv
            for d in range(D):
                qv = float(q_qubits[b_idx, e, d])
                tv = float(t_toffolis[b_idx, e, d])
                gain[b_idx, e, d] = np.float32(2.032e13 / (qv * qv * tv + 1e-6))

        drift_ok[b_idx] = np.float32((2.0 - max_d) / 2.0)

        row = logits[b_idx] - np.max(logits[b_idx])
        ex = np.exp(row)
        probs = ex / (np.sum(ex) + 1e-12)
        ent = -np.sum(probs * np.log(probs + 1e-12))
        bal[b_idx] = np.float32((ent / math.log(float(E))) * cert_gate[b_idx])

    return gain, drift_ok, bal, float(np.mean(bal))


def fast_block_schur_cyclic_ring_kernel(
    q_qubits: np.ndarray,
    t_toffolis: np.ndarray,
    delta_cum: np.ndarray,
    logits: np.ndarray,
    cert_gate: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    E = q_qubits.shape[1]
    q64 = q_qubits.astype(np.float64)
    t64 = t_toffolis.astype(np.float64)
    gain = (2.032e13 / (q64 * q64 * t64 + 1e-6)).astype(np.float32)

    max_d = np.max(delta_cum.astype(np.float64), axis=1)
    drift_ok = ((2.0 - max_d) / 2.0).astype(np.float32)

    shifted = logits - np.max(logits, axis=1, keepdims=True)
    ex = np.exp(shifted)
    probs = ex / (np.sum(ex, axis=1, keepdims=True) + 1e-12)
    ent = -np.sum(probs * np.log(probs + 1e-12), axis=1)
    bal = ((ent / math.log(float(E))) * cert_gate).astype(np.float32)
    return gain, drift_ok, bal, float(np.mean(bal))


def benchmark_block_schur_cyclic_ring_kernel() -> dict:
    rng = np.random.default_rng(140)
    B, E, D = 12, 91, 16
    q_qubits = (1146.0 + 45.0 * rng.random((B, E, D))).astype(np.float32)
    t_toffolis = (1_010_000.0 + 30_000.0 * rng.random((B, E, D))).astype(np.float32)
    delta_cum = rng.integers(0, 3, size=(B, E)).astype(np.float32)
    logits = (0.05 * rng.standard_normal((B, E))).astype(np.float32)
    cert_gate = np.full((B,), 0.97, dtype=np.float32)

    t0 = time.perf_counter()
    r_g, r_d, r_b, _ = ref_block_schur_cyclic_ring_kernel(q_qubits, t_toffolis, delta_cum, logits, cert_gate)
    t_ref = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(25):
        f_g, f_d, f_b, mean_b = fast_block_schur_cyclic_ring_kernel(q_qubits, t_toffolis, delta_cum, logits, cert_gate)
    t_fast = (time.perf_counter() - t1) / 25.0

    max_diff = float(max(
        np.max(np.abs(r_g - f_g)),
        np.max(np.abs(r_d - f_d)),
        np.max(np.abs(r_b - f_b)),
    ))
    return {
        "speedup_ratio": round(t_ref / max(t_fast, 1e-9), 3),
        "max_abs_diff": max_diff,
        "mean_balance": round(mean_b, 6),
        "experts": E,
    }


class TestInsideV140BlockSchurCyclicRingKernel(unittest.TestCase):
    def test_parity_and_speedup(self) -> None:
        res = benchmark_block_schur_cyclic_ring_kernel()
        self.assertEqual(res["experts"], 91)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 10.0)
        self.assertGreater(res["mean_balance"], 0.90)


if __name__ == "__main__":
    unittest.main(verbosity=2)
