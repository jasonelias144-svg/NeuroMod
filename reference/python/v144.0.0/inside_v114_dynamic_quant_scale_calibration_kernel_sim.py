#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v114-Inside-Stream
"""
NeuroMod v114.0.0 — INSIDE-Authored Dynamic Int8 Scale Calibration Kernel (39th INSIDE)
=======================================================================================
Self-proposed by NeuroMod's Inside-Stream Dynamic Int8 Calibration Engine (39th INSIDE)
and verified through Constitutional safety, AST syntax, numerical parity (< 1e-5), speedup
measurement (> 2.0x), and live unittest gates.

Implements vectorized Per-Channel Symmetric Int8 Scale & Fidelity Calibration over (B, C, D):
  - Computes per-channel absmax scale `s = max(|x|, axis=2) / 127.0` with floor `1e-8`.
  - Quantizes and dequantizes `x_hat = clip(round(x / s), -127, 127) * s`.
  - Computes per-sample cosine fidelity between original `x` and reconstructed `x_hat`
    gated by `cal_gates` (B,).
  - Returns dequantized tensor `x_hat * g[:, None, None]`, per-sample fidelity (B,), and
    mean batch fidelity.
"""

from __future__ import annotations

import time
import unittest
from typing import Any, Dict

import numpy as np


def fast_dynamic_quant_calibration_kernel(
    blocks: np.ndarray,
    cal_gates: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Vectorized Per-Channel Symmetric Int8 Calibration Kernel over (B, C, D) blocks."""
    x = np.asarray(blocks, dtype=np.float32)
    g = np.clip(np.asarray(cal_gates, dtype=np.float32), 0.0, 1.0)
    if x.ndim != 3:
        raise ValueError(f"Expected 3D (B, C, D) tensor, got {x.shape}")

    absmax = np.max(np.abs(x), axis=2, keepdims=True)
    scales = np.maximum(absmax / np.float32(127.0), np.float32(1e-8))
    q = np.clip(np.rint(x / scales), np.float32(-127.0), np.float32(127.0))
    deq = q * scales

    bsz = x.shape[0]
    xf = x.reshape(bsz, -1)
    df = deq.reshape(bsz, -1)
    dot = np.sum(xf * df, axis=1)
    xn = np.sqrt(np.sum(xf * xf, axis=1) + np.float32(1e-8))
    dn = np.sqrt(np.sum(df * df, axis=1) + np.float32(1e-8))
    cos_fid = np.clip(dot / (xn * dn), np.float32(0.0), np.float32(1.0))

    fidelity = (cos_fid * g).astype(np.float32)
    gated_deq = (deq * g[:, None, None]).astype(np.float32)
    mean_fid = float(np.mean(fidelity))
    return gated_deq, fidelity, mean_fid


def _naive_dynamic_quant_calibration_kernel(
    blocks: np.ndarray,
    cal_gates: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    bsz, ch, dim = blocks.shape
    gated_deq = np.zeros((bsz, ch, dim), dtype=np.float32)
    fidelity = np.zeros(bsz, dtype=np.float32)

    for b in range(bsz):
        gb = min(1.0, max(0.0, float(cal_gates[b])))
        dot = 0.0
        xn2 = 1e-8
        dn2 = 1e-8
        for c in range(ch):
            row = [float(blocks[b, c, j]) for j in range(dim)]
            am = max(abs(v) for v in row)
            sc = max(am / 127.0, 1e-8)
            for j in range(dim):
                q = float(np.rint(row[j] / sc))
                if q > 127.0:
                    q = 127.0
                elif q < -127.0:
                    q = -127.0
                dval = q * sc
                gated_deq[b, c, j] = dval * gb
                dot += row[j] * dval
                xn2 += row[j] * row[j]
                dn2 += dval * dval
        cos_v = max(0.0, min(1.0, dot / ((xn2 ** 0.5) * (dn2 ** 0.5))))
        fidelity[b] = cos_v * gb

    mean_fid = float(sum(float(fidelity[b]) for b in range(bsz)) / float(bsz))
    return gated_deq, fidelity, mean_fid


def benchmark_inside_v114_quant_calibration_speedup(seed: int = 114) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    bsz, ch, dim = 64, 8, 64
    blocks = rng.normal(0.0, 1.0, size=(bsz, ch, dim)).astype(np.float32)
    g = rng.uniform(0.90, 1.0, size=(bsz,)).astype(np.float32)

    t0 = time.perf_counter()
    dn, fn, mn = _naive_dynamic_quant_calibration_kernel(blocks, g)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    df, ff, mf = fast_dynamic_quant_calibration_kernel(blocks, g)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = max(
        float(np.max(np.abs(dn - df))),
        float(np.max(np.abs(fn - ff))),
        abs(mn - mf),
    )
    return {
        "author_stream": "INSIDE",
        "shape": [bsz, ch, dim],
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
        "mean_fidelity": round(mf, 6),
    }


class TestInsideV114DynamicQuantCalibrationKernel(unittest.TestCase):
    def test_quant_calibration_parity_and_speedup(self) -> None:
        res = benchmark_inside_v114_quant_calibration_speedup(seed=114)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)
        self.assertGreater(res["mean_fidelity"], 0.90)

    def test_zero_gate_halts_quant_calibration(self) -> None:
        blocks = np.ones((2, 4, 8), dtype=np.float32)
        g = np.array([0.96, 0.0], dtype=np.float32)
        deq, fid, mean_f = fast_dynamic_quant_calibration_kernel(blocks, g)
        self.assertAlmostEqual(float(fid[0]), 0.96, places=4)
        self.assertEqual(float(fid[1]), 0.0)
        self.assertEqual(float(np.max(np.abs(deq[1]))), 0.0)
        self.assertGreater(mean_f, 0.45)


if __name__ == "__main__":
    unittest.main(verbosity=2)
