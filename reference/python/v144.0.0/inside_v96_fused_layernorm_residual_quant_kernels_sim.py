#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v96-Inside-Stream
"""
NeuroMod v96.0.0 — INSIDE-Authored Fused Residual + RMSNorm + Dynamic Int8 Kernels (21st INSIDE Module)
=========================================================================================================
Self-proposed by NeuroMod's Inside-Stream Fused Norm-Quant Engine after inspecting
`db_network/neuromod_source_mirror.db` and verified through Constitutional safety, AST
syntax, numerical parity (< 1e-5), speedup measurement, and live unittest gates.
"""

from __future__ import annotations

import math
import time
import unittest

import numpy as np


def fast_fused_residual_rmsnorm_int8(
    x: np.ndarray,
    residual: np.ndarray,
    weight: np.ndarray,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized fused residual-add + RMSNorm + per-token symmetric Int8 activation quantization."""
    h = np.asarray(x, dtype=np.float32) + np.asarray(residual, dtype=np.float32)
    w = np.asarray(weight, dtype=np.float32)
    rms = np.sqrt(np.mean(h * h, axis=-1, keepdims=True) + eps)
    y = (h / rms) * w
    max_abs = np.maximum(np.max(np.abs(y), axis=-1, keepdims=True), 1e-8)
    scale = (max_abs / 127.0).astype(np.float32)
    q = np.clip(np.rint(y / scale), -127.0, 127.0).astype(np.int8)
    return h.astype(np.float32), q, scale.squeeze(-1)


def fast_dequant_int8_tokens(q_int8: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Vectorized per-token Int8 dequantization back to float32."""
    return (q_int8.astype(np.float32) * scale[:, None]).astype(np.float32)


def _naive_fused_residual_rmsnorm_int8(
    x: np.ndarray,
    residual: np.ndarray,
    weight: np.ndarray,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    T, D = x.shape
    h_out = np.zeros((T, D), dtype=np.float32)
    q_out = np.zeros((T, D), dtype=np.int8)
    s_out = np.zeros((T,), dtype=np.float32)
    for t in range(T):
        sq_sum = 0.0
        row_h = [0.0] * D
        for d in range(D):
            val = float(x[t, d]) + float(residual[t, d])
            row_h[d] = val
            h_out[t, d] = val
            sq_sum += val * val
        rms = math.sqrt(sq_sum / float(D) + eps)
        row_y = [0.0] * D
        m_abs = 1e-8
        for d in range(D):
            yv = (row_h[d] / rms) * float(weight[d])
            row_y[d] = yv
            av = abs(yv)
            if av > m_abs:
                m_abs = av
        sc = m_abs / 127.0
        s_out[t] = sc
        for d in range(D):
            qv = int(round(row_y[d] / sc))
            if qv < -127:
                qv = -127
            elif qv > 127:
                qv = 127
            q_out[t, d] = qv
    return h_out, q_out, s_out


def benchmark_inside_v96_fused_norm_quant_speedup(seed: int = 96) -> dict:
    rng = np.random.default_rng(seed)
    T, D = 128, 256
    x = rng.normal(0.0, 0.5, size=(T, D)).astype(np.float32)
    res = rng.normal(0.0, 0.5, size=(T, D)).astype(np.float32)
    w = rng.uniform(0.8, 1.2, size=(D,)).astype(np.float32)

    t0 = time.perf_counter()
    h_n, q_n, s_n = _naive_fused_residual_rmsnorm_int8(x, res, w)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    h_f, q_f, s_f = fast_fused_residual_rmsnorm_int8(x, res, w)
    t_fast = max(1e-6, time.perf_counter() - t1)

    h_diff = float(np.max(np.abs(h_n - h_f)))
    s_diff = float(np.max(np.abs(s_n - s_f)))
    max_diff = max(h_diff, s_diff)
    q_max_step_diff = int(np.max(np.abs(q_n.astype(np.int32) - q_f.astype(np.int32))))
    return {
        "author_stream": "INSIDE",
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
        "q_max_step_diff": q_max_step_diff,
    }


class TestInsideV96FusedNormQuantKernels(unittest.TestCase):
    def test_fused_norm_quant_parity_and_speedup(self) -> None:
        res = benchmark_inside_v96_fused_norm_quant_speedup(seed=96)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertLessEqual(res["q_max_step_diff"], 1)
        self.assertGreater(res["speedup_ratio"], 2.0)

    def test_dequant_reconstruction_cosine(self) -> None:
        rng = np.random.default_rng(19)
        x = rng.normal(0.0, 0.4, size=(32, 64)).astype(np.float32)
        r = rng.normal(0.0, 0.4, size=(32, 64)).astype(np.float32)
        w = np.ones((64,), dtype=np.float32)
        h, q, s = fast_fused_residual_rmsnorm_int8(x, r, w)
        deq = fast_dequant_int8_tokens(q, s)
        rms = np.sqrt(np.mean(h * h, axis=-1, keepdims=True) + 1e-6)
        ref = h / rms
        cos = float(np.sum(ref * deq) / (np.linalg.norm(ref) * np.linalg.norm(deq)))
        self.assertGreater(cos, 0.999)


if __name__ == "__main__":
    unittest.main(verbosity=2)
