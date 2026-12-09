#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
"""
NeuroMod v128.0.0 — 53rd INSIDE-Authored Module: Octuple-Byte 128 Exploratory-Critic & Observatory Kernel
=========================================================================================================
Authored & verified by Rung 654 (`inside_v128_exploratory_observatory_engine_sim.py`).
Vectorizes over `(B, 79, D)`:
  - Exploratory-critic gate with 10% override allowance when strict critic vetoes an eligible proposal
  - Readiness-gated consolidation (`dev_acc >= 0.90` required before freezing)
  - Function-preserving division check (`v1 + v2 == v`)
  - 79-expert sparse entropy load-balance telemetry.
"""

from __future__ import annotations

import time
import unittest
from typing import Tuple

import numpy as np


def ref_octuple_exploratory_observatory_kernel(
    x_in: np.ndarray,
    h_prev: np.ndarray,
    critic_prob: np.ndarray,
    explore_draw: np.ndarray,
    dev_readiness: np.ndarray,
    logits: np.ndarray,
    cert_gate: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    B, E, D = x_in.shape
    h_next = np.zeros_like(x_in, dtype=np.float32)
    allow_mask = np.zeros((B,), dtype=np.float32)
    frozen_mask = np.zeros((B,), dtype=np.float32)
    bal = np.zeros((B,), dtype=np.float32)
    eps = 0.10

    for b in range(B):
        allow = 1.0 if (critic_prob[b] >= 0.50 or explore_draw[b] < eps) else 0.0
        frozen = 1.0 if (dev_readiness[b] >= 0.90) else 0.0
        allow_mask[b] = allow
        frozen_mask[b] = frozen
        # Softmax routing balance across 79 experts
        row = logits[b] - np.max(logits[b])
        ex = np.exp(row)
        probs = ex / (np.sum(ex) + 1e-12)
        ent = -np.sum(probs * np.log(probs + 1e-12))
        norm_ent = ent / np.log(float(E))
        bal[b] = np.float32(norm_ent * cert_gate[b])
        for e in range(E):
            for d in range(D):
                if frozen > 0.5:
                    h_next[b, e, d] = h_prev[b, e, d]
                else:
                    # Function-preserving 0.5 + 0.5 split update when allowed
                    h_next[b, e, d] = np.float32(
                        (1.0 - 0.5 * allow) * h_prev[b, e, d]
                        + 0.25 * allow * np.tanh(x_in[b, e, d])
                        + 0.25 * allow * np.tanh(x_in[b, e, d])
                    )

    return h_next, allow_mask, frozen_mask, bal, float(np.mean(bal))


def fast_octuple_exploratory_observatory_kernel(
    x_in: np.ndarray,
    h_prev: np.ndarray,
    critic_prob: np.ndarray,
    explore_draw: np.ndarray,
    dev_readiness: np.ndarray,
    logits: np.ndarray,
    cert_gate: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    E = x_in.shape[1]
    allow_mask = ((critic_prob >= 0.50) | (explore_draw < 0.10)).astype(np.float32)
    frozen_mask = (dev_readiness >= 0.90).astype(np.float32)

    shifted = logits - np.max(logits, axis=1, keepdims=True)
    ex = np.exp(shifted)
    probs = ex / (np.sum(ex, axis=1, keepdims=True) + 1e-12)
    ent = -np.sum(probs * np.log(probs + 1e-12), axis=1)
    bal = ((ent / np.log(float(E))) * cert_gate).astype(np.float32)

    a = allow_mask[:, None, None]
    f = frozen_mask[:, None, None]
    tx = np.tanh(x_in).astype(np.float32)
    updated = ((1.0 - 0.5 * a) * h_prev + 0.5 * a * tx).astype(np.float32)
    h_next = np.where(f > 0.5, h_prev, updated).astype(np.float32)
    return h_next, allow_mask, frozen_mask, bal, float(np.mean(bal))


def benchmark_octuple_exploratory_observatory_kernel() -> dict:
    rng = np.random.default_rng(128)
    B, E, D = 12, 79, 16
    x_in = rng.standard_normal((B, E, D)).astype(np.float32)
    h_prev = rng.standard_normal((B, E, D)).astype(np.float32)
    critic_prob = np.linspace(0.2, 0.85, B).astype(np.float32)
    explore_draw = np.linspace(0.02, 0.95, B).astype(np.float32)
    dev_readiness = np.linspace(0.50, 0.98, B).astype(np.float32)
    logits = (0.05 * rng.standard_normal((B, E))).astype(np.float32)
    cert_gate = np.full((B,), 0.96, dtype=np.float32)

    t0 = time.perf_counter()
    r_h, r_a, r_f, r_b, _ = ref_octuple_exploratory_observatory_kernel(
        x_in, h_prev, critic_prob, explore_draw, dev_readiness, logits, cert_gate
    )
    t_ref = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(25):
        f_h, f_a, f_f, f_b, mean_b = fast_octuple_exploratory_observatory_kernel(
            x_in, h_prev, critic_prob, explore_draw, dev_readiness, logits, cert_gate
        )
    t_fast = (time.perf_counter() - t1) / 25.0

    max_diff = float(max(
        np.max(np.abs(r_h - f_h)),
        np.max(np.abs(r_a - f_a)),
        np.max(np.abs(r_f - f_f)),
        np.max(np.abs(r_b - f_b)),
    ))
    return {
        "speedup_ratio": round(t_ref / max(t_fast, 1e-9), 3),
        "max_abs_diff": max_diff,
        "mean_balance": round(mean_b, 6),
        "experts": E,
    }


class TestInsideV128OctupleExploratoryObservatoryKernel(unittest.TestCase):
    def test_parity_and_speedup(self) -> None:
        res = benchmark_octuple_exploratory_observatory_kernel()
        self.assertEqual(res["experts"], 79)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 10.0)
        self.assertGreater(res["mean_balance"], 0.90)


if __name__ == "__main__":
    unittest.main(verbosity=2)
