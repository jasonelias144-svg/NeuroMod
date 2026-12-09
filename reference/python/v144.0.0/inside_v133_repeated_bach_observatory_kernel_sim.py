#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
"""
NeuroMod v133.0.0 — 58th INSIDE-Authored Module: Repeated Bach Observatory & Mirror-Fugue Kernel
================================================================================================
Authored & verified by Rung 679 (`inside_v133_bach_observatory_engine_sim.py`).
Vectorizes over `(B, 84, D)`:
  - Gentle nonzero ongoing plasticity `eta(age) = eta_min + (1 - eta_min) * exp(-age / tau)`
    (replacing hard freezing so older structures keep harmonizing across repeated listenings)
  - Mirror-fugue rectus/inversus relational pairing `(x_rectus, x_inversus)`
  - 84-expert (`~21.11x` sparsity) entropy load-balance telemetry.
"""

from __future__ import annotations

import time
import unittest
from typing import Tuple

import numpy as np


def ref_repeated_bach_observatory_kernel(
    x_rectus: np.ndarray,
    x_inversus: np.ndarray,
    age: np.ndarray,
    mirror_coupling: np.ndarray,
    logits: np.ndarray,
    cert_gate: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    B, E, D = x_rectus.shape
    y_out = np.zeros_like(x_rectus, dtype=np.float32)
    eta_out = np.zeros((B,), dtype=np.float32)
    bal = np.zeros((B,), dtype=np.float32)

    eta_min = 0.08
    tau_p = 40.0

    for b in range(B):
        eta = eta_min + (1.0 - eta_min) * np.exp(-float(age[b]) / tau_p)
        eta_out[b] = np.float32(eta)
        mc = float(np.clip(mirror_coupling[b], 0.0, 1.0))

        row = logits[b] - np.max(logits[b])
        ex = np.exp(row)
        probs = ex / (np.sum(ex) + 1e-12)
        ent = -np.sum(probs * np.log(probs + 1e-12))
        norm_ent = ent / np.log(float(E))
        bal[b] = np.float32(norm_ent * cert_gate[b])

        for e in range(E):
            for d in range(D):
                paired = (1.0 - mc) * float(x_rectus[b, e, d]) + mc * float(x_inversus[b, e, d])
                y_out[b, e, d] = np.float32(np.tanh(paired) * eta)

    return y_out, eta_out, bal, float(np.mean(bal))


def fast_repeated_bach_observatory_kernel(
    x_rectus: np.ndarray,
    x_inversus: np.ndarray,
    age: np.ndarray,
    mirror_coupling: np.ndarray,
    logits: np.ndarray,
    cert_gate: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    E = x_rectus.shape[1]
    eta = (0.08 + 0.92 * np.exp(-age.astype(np.float64) / 40.0)).astype(np.float32)
    mc = np.clip(mirror_coupling.astype(np.float32), np.float32(0.0), np.float32(1.0))

    shifted = logits - np.max(logits, axis=1, keepdims=True)
    ex = np.exp(shifted)
    probs = ex / (np.sum(ex, axis=1, keepdims=True) + 1e-12)
    ent = -np.sum(probs * np.log(probs + 1e-12), axis=1)
    bal = ((ent / np.log(float(E))) * cert_gate).astype(np.float32)

    mc3 = mc[:, None, None]
    paired = (np.float32(1.0) - mc3) * x_rectus + mc3 * x_inversus
    y_out = (np.tanh(paired) * eta[:, None, None]).astype(np.float32)
    return y_out, eta, bal, float(np.mean(bal))


def benchmark_repeated_bach_observatory_kernel() -> dict:
    rng = np.random.default_rng(133)
    B, E, D = 12, 84, 16
    x_rectus = rng.standard_normal((B, E, D)).astype(np.float32)
    x_inversus = -x_rectus + (0.15 * rng.standard_normal((B, E, D))).astype(np.float32)
    age = np.linspace(0.0, 240.0, B).astype(np.float32)
    mirror_coupling = np.linspace(0.0, 0.5, B).astype(np.float32)
    logits = (0.05 * rng.standard_normal((B, E))).astype(np.float32)
    cert_gate = np.full((B,), 0.97, dtype=np.float32)

    t0 = time.perf_counter()
    r_y, r_e, r_b, _ = ref_repeated_bach_observatory_kernel(
        x_rectus, x_inversus, age, mirror_coupling, logits, cert_gate
    )
    t_ref = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(25):
        f_y, f_e, f_b, mean_b = fast_repeated_bach_observatory_kernel(
            x_rectus, x_inversus, age, mirror_coupling, logits, cert_gate
        )
    t_fast = (time.perf_counter() - t1) / 25.0

    max_diff = float(max(
        np.max(np.abs(r_y - f_y)),
        np.max(np.abs(r_e - f_e)),
        np.max(np.abs(r_b - f_b)),
    ))
    return {
        "speedup_ratio": round(t_ref / max(t_fast, 1e-9), 3),
        "max_abs_diff": max_diff,
        "mean_balance": round(mean_b, 6),
        "experts": E,
    }


class TestInsideV133RepeatedBachObservatoryKernel(unittest.TestCase):
    def test_parity_and_speedup(self) -> None:
        res = benchmark_repeated_bach_observatory_kernel()
        self.assertEqual(res["experts"], 84)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 10.0)
        self.assertGreater(res["mean_balance"], 0.90)


if __name__ == "__main__":
    unittest.main(verbosity=2)
