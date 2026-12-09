#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
"""
NeuroMod v131.0.0 — 56th INSIDE-Authored Module: Prime 131 Developmental Growth Grammar Kernel
==============================================================================================
Authored & verified by Rung 669 (`inside_v131_growth_grammar_engine_sim.py`).
Vectorizes over `(B, 82, D)`:
  - Newborn plasticity multiplier `mu(a) = 1 + (c - 1) * exp(-a / T)`
  - Gradient novelty signal `g_nov = |w_0| * |adv| * sqrt(p * (1 - p))`
  - Collective election softmax allocator `pi_alloc ~ g_mask * exp(beta * v_score)`
  - 82-expert (`~20.63x` sparsity) entropy load-balance telemetry.
"""

from __future__ import annotations

import time
import unittest
from typing import Tuple

import numpy as np


def ref_prime131_growth_grammar_kernel(
    x_in: np.ndarray,
    age: np.ndarray,
    w0: np.ndarray,
    adv: np.ndarray,
    p_headroom: np.ndarray,
    v_score: np.ndarray,
    g_mask: np.ndarray,
    logits: np.ndarray,
    cert_gate: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    B, E, D = x_in.shape
    y_out = np.zeros_like(x_in, dtype=np.float32)
    g_nov = np.zeros((B,), dtype=np.float32)
    alloc_w = np.zeros((B, E), dtype=np.float32)
    bal = np.zeros((B,), dtype=np.float32)

    c_mult = 6.0
    tau_decay = 50.0
    beta = 2.0

    for b in range(B):
        mu = 1.0 + (c_mult - 1.0) * np.exp(-float(age[b]) / tau_decay)
        ph = float(np.clip(p_headroom[b], 0.0, 1.0))
        g_nov[b] = np.float32(abs(float(w0[b])) * abs(float(adv[b])) * np.sqrt(max(0.0, ph * (1.0 - ph))))

        # Softmax allocator over active proposals
        max_v = -1e9
        any_active = False
        for e in range(E):
            if g_mask[b, e] >= 0.5:
                any_active = True
                val = beta * float(v_score[b, e])
                if val > max_v:
                    max_v = val
        if any_active:
            ex_sum = 0.0
            for e in range(E):
                if g_mask[b, e] >= 0.5:
                    ex_val = np.exp(beta * float(v_score[b, e]) - max_v)
                    alloc_w[b, e] = np.float32(ex_val)
                    ex_sum += ex_val
            for e in range(E):
                alloc_w[b, e] = np.float32(alloc_w[b, e] / (ex_sum + 1e-12))

        row = logits[b] - np.max(logits[b])
        ex = np.exp(row)
        probs = ex / (np.sum(ex) + 1e-12)
        ent = -np.sum(probs * np.log(probs + 1e-12))
        norm_ent = ent / np.log(float(E))
        bal[b] = np.float32(norm_ent * cert_gate[b])

        for e in range(E):
            scale = np.float32(mu * (0.1 + float(alloc_w[b, e])))
            for d in range(D):
                y_out[b, e, d] = np.float32(np.tanh(x_in[b, e, d]) * scale)

    return y_out, g_nov, alloc_w, bal, float(np.mean(bal))


def fast_prime131_growth_grammar_kernel(
    x_in: np.ndarray,
    age: np.ndarray,
    w0: np.ndarray,
    adv: np.ndarray,
    p_headroom: np.ndarray,
    v_score: np.ndarray,
    g_mask: np.ndarray,
    logits: np.ndarray,
    cert_gate: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    E = x_in.shape[1]
    mu = (1.0 + 5.0 * np.exp(-age.astype(np.float64) / 50.0)).astype(np.float32)
    ph = np.clip(p_headroom.astype(np.float64), 0.0, 1.0)
    g_nov = (np.abs(w0) * np.abs(adv) * np.sqrt(np.maximum(0.0, ph * (1.0 - ph)))).astype(np.float32)

    active = g_mask >= 0.5
    scaled = np.where(active, 2.0 * v_score.astype(np.float64), -1e9)
    max_v = np.max(scaled, axis=1, keepdims=True)
    ex_a = np.where(active, np.exp(scaled - max_v), 0.0)
    ex_sum = np.sum(ex_a, axis=1, keepdims=True)
    has_active = np.any(active, axis=1, keepdims=True)
    alloc_w = np.where(has_active, ex_a / (ex_sum + 1e-12), 0.0).astype(np.float32)

    shifted = logits - np.max(logits, axis=1, keepdims=True)
    ex = np.exp(shifted)
    probs = ex / (np.sum(ex, axis=1, keepdims=True) + 1e-12)
    ent = -np.sum(probs * np.log(probs + 1e-12), axis=1)
    bal = ((ent / np.log(float(E))) * cert_gate).astype(np.float32)

    scale = (mu[:, None] * (np.float32(0.1) + alloc_w))[:, :, None]
    y_out = (np.tanh(x_in) * scale).astype(np.float32)
    return y_out, g_nov, alloc_w, bal, float(np.mean(bal))


def benchmark_prime131_growth_grammar_kernel() -> dict:
    rng = np.random.default_rng(131)
    B, E, D = 12, 82, 16
    x_in = rng.standard_normal((B, E, D)).astype(np.float32)
    age = np.linspace(0.0, 200.0, B).astype(np.float32)
    w0 = np.linspace(0.0, 0.12, B).astype(np.float32)
    adv = np.linspace(0.2, 1.0, B).astype(np.float32)
    p_headroom = np.linspace(0.0, 0.9, B).astype(np.float32)
    v_score = (0.4 * rng.standard_normal((B, E))).astype(np.float32)
    g_mask = (rng.random((B, E)) > 0.4).astype(np.float32)
    g_mask[:, 0] = 1.0
    logits = (0.05 * rng.standard_normal((B, E))).astype(np.float32)
    cert_gate = np.full((B,), 0.97, dtype=np.float32)

    t0 = time.perf_counter()
    r_y, r_g, r_a, r_b, _ = ref_prime131_growth_grammar_kernel(
        x_in, age, w0, adv, p_headroom, v_score, g_mask, logits, cert_gate
    )
    t_ref = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(25):
        f_y, f_g, f_a, f_b, mean_b = fast_prime131_growth_grammar_kernel(
            x_in, age, w0, adv, p_headroom, v_score, g_mask, logits, cert_gate
        )
    t_fast = (time.perf_counter() - t1) / 25.0

    max_diff = float(max(
        np.max(np.abs(r_y - f_y)),
        np.max(np.abs(r_g - f_g)),
        np.max(np.abs(r_a - f_a)),
        np.max(np.abs(r_b - f_b)),
    ))
    return {
        "speedup_ratio": round(t_ref / max(t_fast, 1e-9), 3),
        "max_abs_diff": max_diff,
        "mean_balance": round(mean_b, 6),
        "experts": E,
    }


class TestInsideV131Prime131GrowthGrammarKernel(unittest.TestCase):
    def test_parity_and_speedup(self) -> None:
        res = benchmark_prime131_growth_grammar_kernel()
        self.assertEqual(res["experts"], 82)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 10.0)
        self.assertGreater(res["mean_balance"], 0.90)


if __name__ == "__main__":
    unittest.main(verbosity=2)
