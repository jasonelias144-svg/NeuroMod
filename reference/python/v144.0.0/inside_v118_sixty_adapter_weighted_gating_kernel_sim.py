#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v118-Inside-Stream
"""
NeuroMod v118.0.0 — INSIDE-Authored 60-Adapter Weighted Gating Kernel (43rd INSIDE)
===================================================================================
Self-proposed by NeuroMod's Inside-Stream 60-Adapter Ensemble Engine (43rd INSIDE)
and verified through Constitutional safety, AST syntax, numerical parity (< 1e-5), speedup
measurement (> 2.0x), and live unittest gates.

Implements vectorized 60-Adapter Weighted Softmax Gating & Entropy Calibration over (B, A, D):
  - Computes numerically stable softmax weights `w = softmax(gate_logits / temperature, axis=1)`.
  - Computes trust-gated blended adapter representation
    `blend = sum(w[:, :, None] * adapter_outputs, axis=1) * g[:, None]` of shape (B, D).
  - Computes normalized effective adapter diversity
    `eff_ratio = (exp(-sum(w * log(w + 1e-12), axis=1)) / A) * g` of shape (B,).
  - Returns `(blend, eff_ratio, mean_eff_ratio)`.
"""

from __future__ import annotations

import math
import time
import unittest
from typing import Any, Dict

import numpy as np


def fast_sixty_adapter_weighted_gating_kernel(
    adapter_outputs: np.ndarray,
    gate_logits: np.ndarray,
    trust_gates: np.ndarray,
    temperature: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Vectorized 60-Adapter Weighted Softmax Gating & Entropy Calibration Kernel over (B, A, D)."""
    x = np.asarray(adapter_outputs, dtype=np.float32)
    lg = np.asarray(gate_logits, dtype=np.float32)
    g = np.clip(np.asarray(trust_gates, dtype=np.float32), 0.0, 1.0)
    if x.ndim != 3:
        raise ValueError(f"Expected 3D (B, A, D) tensor, got {x.shape}")
    if lg.shape != x.shape[:2]:
        raise ValueError(f"Expected gate_logits shape {x.shape[:2]}, got {lg.shape}")
    n_adapters = x.shape[1]
    if n_adapters < 1:
        raise ValueError(f"Expected A >= 1, got {n_adapters}")
    temp = np.float32(max(1e-4, float(temperature)))

    scaled = lg / temp
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    ex = np.exp(shifted)
    w = ex / np.sum(ex, axis=1, keepdims=True)

    blend = (np.sum(w[:, :, None] * x, axis=1) * g[:, None]).astype(np.float32)
    ent = -np.sum(w * np.log(w + np.float32(1e-12)), axis=1)
    eff_ratio = ((np.exp(ent) / np.float32(n_adapters)) * g).astype(np.float32)
    mean_eff = float(np.mean(eff_ratio))
    return blend, eff_ratio, mean_eff


def _naive_sixty_adapter_weighted_gating_kernel(
    adapter_outputs: np.ndarray,
    gate_logits: np.ndarray,
    trust_gates: np.ndarray,
    temperature: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    bsz, n_adapters, dim = adapter_outputs.shape
    temp = max(1e-4, float(temperature))
    blend = np.zeros((bsz, dim), dtype=np.float32)
    eff_ratio = np.zeros(bsz, dtype=np.float32)

    for b in range(bsz):
        gb = min(1.0, max(0.0, float(trust_gates[b])))
        scaled = [float(gate_logits[b, a]) / temp for a in range(n_adapters)]
        mx = max(scaled)
        ex = [math.exp(v - mx) for v in scaled]
        s_ex = sum(ex)
        ws = [v / s_ex for v in ex]

        for j in range(dim):
            acc = 0.0
            for a in range(n_adapters):
                acc += ws[a] * float(adapter_outputs[b, a, j])
            blend[b, j] = acc * gb

        ent = 0.0
        for a in range(n_adapters):
            ent -= ws[a] * math.log(ws[a] + 1e-12)
        eff_ratio[b] = (math.exp(ent) / float(n_adapters)) * gb

    mean_eff = float(sum(float(eff_ratio[b]) for b in range(bsz)) / float(bsz))
    return blend, eff_ratio, mean_eff


def benchmark_inside_v118_sixty_adapter_gating_speedup(seed: int = 118) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    bsz, n_adapters, dim = 32, 60, 16
    outs = rng.normal(0.0, 0.5, size=(bsz, n_adapters, dim)).astype(np.float32)
    logits = rng.normal(0.0, 0.35, size=(bsz, n_adapters)).astype(np.float32)
    g = rng.uniform(0.92, 1.0, size=(bsz,)).astype(np.float32)

    t0 = time.perf_counter()
    bn, en, mn = _naive_sixty_adapter_weighted_gating_kernel(outs, logits, g, temperature=1.0)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    bf, ef, mf = fast_sixty_adapter_weighted_gating_kernel(outs, logits, g, temperature=1.0)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = max(
        float(np.max(np.abs(bn - bf))),
        float(np.max(np.abs(en - ef))),
        abs(mn - mf),
    )
    return {
        "author_stream": "INSIDE",
        "shape": [bsz, n_adapters, dim],
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
        "mean_eff_ratio": round(mf, 6),
    }


class TestInsideV118SixtyAdapterGatingKernel(unittest.TestCase):
    def test_sixty_adapter_gating_parity_and_speedup(self) -> None:
        res = benchmark_inside_v118_sixty_adapter_gating_speedup(seed=118)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)
        self.assertGreater(res["mean_eff_ratio"], 0.80)

    def test_zero_gate_halts_ensemble(self) -> None:
        outs = np.ones((2, 60, 8), dtype=np.float32)
        logits = np.zeros((2, 60), dtype=np.float32)
        g = np.array([0.96, 0.0], dtype=np.float32)
        bl, ef, mean_e = fast_sixty_adapter_weighted_gating_kernel(outs, logits, g)
        self.assertGreater(float(ef[0]), 0.90)
        self.assertEqual(float(ef[1]), 0.0)
        self.assertEqual(float(np.max(np.abs(bl[1]))), 0.0)
        self.assertGreater(mean_e, 0.45)


if __name__ == "__main__":
    unittest.main(verbosity=2)
