#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v77-Inside-Stream
"""
NeuroMod v77.0.0 — INSIDE-Authored KV-Cache & Int8 Quantization Kernels
========================================================================
Self-proposed by NeuroMod's Inside-Stream Accelerator Engine after inspecting
`db_network/neuromod_source_mirror.db` and verified through Constitutional safety,
AST syntax, cosine parity (> 0.999), speedup measurement, and live unittest gates.
"""

from __future__ import annotations

import time
import unittest
from typing import Tuple

import numpy as np


def fast_per_channel_int8_quantize(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized symmetric per-row Int8 quantization for ONNX/NumPy weight tensors."""
    arr = np.asarray(w, dtype=np.float32)
    max_abs = np.max(np.abs(arr), axis=-1, keepdims=True)
    scales = np.maximum(max_abs / 127.0, 1e-8).astype(np.float32)
    q = np.clip(np.rint(arr / scales), -127, 127).astype(np.int8)
    return q, scales.squeeze(-1)


def fast_per_channel_int8_dequantize(q: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Vectorized symmetric per-row Int8 dequantization."""
    return q.astype(np.float32) * np.asarray(scales, dtype=np.float32)[..., None]


def fast_mla_latent_kv_compress(x: np.ndarray, w_dkv: np.ndarray) -> np.ndarray:
    """Vectorized Multi-Head Latent Attention (MLA) KV-cache compression projection."""
    return np.asarray(x, dtype=np.float32) @ np.asarray(w_dkv, dtype=np.float32)


def _naive_per_channel_int8_quantize(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    rows, cols = w.shape
    q = np.zeros((rows, cols), dtype=np.int8)
    scales = np.zeros(rows, dtype=np.float32)
    for r in range(rows):
        m = 0.0
        for c in range(cols):
            v = abs(float(w[r, c]))
            if v > m:
                m = v
        s = max(m / 127.0, 1e-8)
        scales[r] = s
        for c in range(cols):
            val = int(round(float(w[r, c]) / s))
            q[r, c] = max(-127, min(127, val))
    return q, scales


def benchmark_inside_v77_quant_speedup(seed: int = 77) -> dict:
    rng = np.random.default_rng(seed)
    w = rng.normal(0.0, 0.5, size=(128, 192)).astype(np.float32)
    t0 = time.perf_counter()
    nq, ns = _naive_per_channel_int8_quantize(w)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    fq, fs = fast_per_channel_int8_quantize(w)
    t_fast = max(1e-6, time.perf_counter() - t1)

    recon = fast_per_channel_int8_dequantize(fq, fs)
    cos = float(np.dot(w.ravel(), recon.ravel()) / (np.linalg.norm(w.ravel()) * np.linalg.norm(recon.ravel()) + 1e-8))
    return {
        "author_stream": "INSIDE",
        "speedup_ratio": round(t_naive / t_fast, 3),
        "recon_cosine_sim": round(cos, 6),
        "scale_max_diff": float(np.max(np.abs(ns - fs))),
    }


class TestInsideV77KVQuantKernels(unittest.TestCase):
    def test_quant_parity_and_speedup(self) -> None:
        res = benchmark_inside_v77_quant_speedup(seed=77)
        self.assertGreater(res["recon_cosine_sim"], 0.999)
        self.assertLess(res["scale_max_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)

    def test_mla_latent_projection_shape(self) -> None:
        rng = np.random.default_rng(77)
        x = rng.normal(0.0, 1.0, size=(16, 192)).astype(np.float32)
        w_dkv = rng.normal(0.0, 0.1, size=(192, 48)).astype(np.float32)
        lat = fast_mla_latent_kv_compress(x, w_dkv)
        self.assertEqual(lat.shape, (16, 48))


if __name__ == "__main__":
    unittest.main(verbosity=2)
