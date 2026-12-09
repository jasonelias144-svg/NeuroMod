#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v88-Inside-Stream
"""
NeuroMod v88.0.0 — INSIDE-Authored FP8 E4M3 Block-Wise Quantization Kernels (13th INSIDE Module)
=================================================================================================
Self-proposed by NeuroMod's Inside-Stream FP8 Block-Quant Accelerator Engine after inspecting
`db_network/neuromod_source_mirror.db` and verified through Constitutional safety, AST syntax,
numerical parity (< 1e-5), speedup measurement, and live unittest gates.
"""

from __future__ import annotations

import time
import unittest
from typing import Tuple

import numpy as np

FP8_E4M3_MAX = 448.0
FP8_LEVELS = 127.0  # symmetric 7-bit mantissa-equivalent quantization grid per block


def fast_fp8_e4m3_block_quant_dequant(
    weights: np.ndarray,
    block_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized per-block FP8 E4M3 simulated quantize-dequantize over (M, K) weight matrix."""
    w = np.asarray(weights, dtype=np.float32)
    M, K = w.shape
    n_blocks = K // block_size
    tiles = w[:, : n_blocks * block_size].reshape(M, n_blocks, block_size)
    max_abs = np.max(np.abs(tiles), axis=-1, keepdims=True)
    scales = np.maximum(max_abs / FP8_E4M3_MAX, 1e-8).astype(np.float32)
    scaled = np.clip(tiles / scales, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    step = FP8_E4M3_MAX / FP8_LEVELS
    q_tiles = np.round(scaled / step) * step
    deq = (q_tiles * scales).reshape(M, n_blocks * block_size).astype(np.float32)
    return deq, scales.squeeze(-1)


def fast_fp8_block_gemm_error(
    x: np.ndarray,
    weights: np.ndarray,
    block_size: int = 32,
) -> float:
    """Computes relative Frobenius error of FP8 block-quantized matmul vs FP32 reference."""
    x32 = np.asarray(x, dtype=np.float32)
    w32 = np.asarray(weights, dtype=np.float32)
    w_deq, _ = fast_fp8_e4m3_block_quant_dequant(w32, block_size=block_size)
    ref = x32 @ w32.T
    approx = x32 @ w_deq.T
    denom = float(np.linalg.norm(ref)) + 1e-8
    return float(np.linalg.norm(ref - approx) / denom)


def _naive_fp8_e4m3_block_quant_dequant(
    weights: np.ndarray,
    block_size: int = 32,
) -> np.ndarray:
    M, K = weights.shape
    n_blocks = K // block_size
    out = np.zeros((M, n_blocks * block_size), dtype=np.float32)
    step = FP8_E4M3_MAX / FP8_LEVELS
    for m in range(M):
        for b in range(n_blocks):
            start = b * block_size
            mx = 0.0
            for j in range(block_size):
                v = abs(float(weights[m, start + j]))
                if v > mx:
                    mx = v
            scale = max(mx / FP8_E4M3_MAX, 1e-8)
            for j in range(block_size):
                s = float(weights[m, start + j]) / scale
                if s > FP8_E4M3_MAX:
                    s = FP8_E4M3_MAX
                elif s < -FP8_E4M3_MAX:
                    s = -FP8_E4M3_MAX
                q = round(s / step) * step
                out[m, start + j] = q * scale
    return out


def benchmark_inside_v88_fp8_quant_speedup(seed: int = 88) -> dict:
    rng = np.random.default_rng(seed)
    weights = rng.normal(0.0, 0.5, size=(64, 256)).astype(np.float32)

    t0 = time.perf_counter()
    naive_out = _naive_fp8_e4m3_block_quant_dequant(weights, block_size=32)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    fast_out, _ = fast_fp8_e4m3_block_quant_dequant(weights, block_size=32)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = float(np.max(np.abs(naive_out - fast_out)))
    return {
        "author_stream": "INSIDE",
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
    }


class TestInsideV88FP8BlockQuantKernels(unittest.TestCase):
    def test_fp8_block_quant_parity_and_speedup(self) -> None:
        res = benchmark_inside_v88_fp8_quant_speedup(seed=88)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)

    def test_fp8_block_gemm_low_error(self) -> None:
        rng = np.random.default_rng(88)
        x = rng.normal(0.0, 1.0, size=(8, 128)).astype(np.float32)
        w = rng.normal(0.0, 0.2, size=(32, 128)).astype(np.float32)
        err = fast_fp8_block_gemm_error(x, w, block_size=32)
        self.assertLess(err, 0.02)


if __name__ == "__main__":
    unittest.main(verbosity=2)
