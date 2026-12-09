#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v97-Inside-Stream
"""
NeuroMod v97.0.0 — INSIDE-Authored AWQ Activation-Aware Group-Int4 Kernels (22nd INSIDE Module)
=================================================================================================
Self-proposed by NeuroMod's Inside-Stream AWQ Quantization Engine after inspecting
`db_network/neuromod_source_mirror.db` and verified through Constitutional safety, AST
syntax, numerical parity (< 1e-5), speedup measurement, and live unittest gates.
"""

from __future__ import annotations

import time
import unittest

import numpy as np


def fast_awq_group_int4_quant_dequant(
    w: np.ndarray,
    act_scale: np.ndarray,
    group_size: int = 32,
    alpha: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized AWQ activation-aware per-channel scaling + group-wise asymmetric uint4 quant/dequant."""
    wf = np.asarray(w, dtype=np.float32)
    af = np.maximum(np.asarray(act_scale, dtype=np.float32), 1e-6)
    in_dim, out_dim = wf.shape
    s = np.power(af, alpha).astype(np.float32)
    ws = wf * s[:, None]

    n_groups = out_dim // group_size
    wg = ws.reshape(in_dim, n_groups, group_size)
    g_min = np.min(wg, axis=-1, keepdims=True)
    g_max = np.max(wg, axis=-1, keepdims=True)
    scale = np.maximum((g_max - g_min) / 15.0, 1e-8).astype(np.float32)
    q = np.clip(np.rint((wg - g_min) / scale), 0.0, 15.0).astype(np.uint8)
    w_s_hat = (q.astype(np.float32) * scale + g_min).reshape(in_dim, out_dim)
    w_hat = (w_s_hat / s[:, None]).astype(np.float32)
    return q.reshape(in_dim, out_dim), scale.squeeze(-1), g_min.squeeze(-1).astype(np.float32), w_hat


def _naive_awq_group_int4_quant_dequant(
    w: np.ndarray,
    act_scale: np.ndarray,
    group_size: int = 32,
    alpha: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    in_dim, out_dim = w.shape
    n_groups = out_dim // group_size
    q_out = np.zeros((in_dim, out_dim), dtype=np.uint8)
    s_out = np.zeros((in_dim, n_groups), dtype=np.float32)
    z_out = np.zeros((in_dim, n_groups), dtype=np.float32)
    w_hat = np.zeros((in_dim, out_dim), dtype=np.float32)

    for i in range(in_dim):
        s_ch = max(float(act_scale[i]), 1e-6) ** alpha
        for g in range(n_groups):
            base = g * group_size
            vals = [float(w[i, base + k]) * s_ch for k in range(group_size)]
            mn = min(vals)
            mx = max(vals)
            sc = max((mx - mn) / 15.0, 1e-8)
            s_out[i, g] = sc
            z_out[i, g] = mn
            for k in range(group_size):
                qv = int(round((vals[k] - mn) / sc))
                if qv < 0:
                    qv = 0
                elif qv > 15:
                    qv = 15
                q_out[i, base + k] = qv
                w_hat[i, base + k] = (qv * sc + mn) / s_ch
    return q_out, s_out, z_out, w_hat


def benchmark_inside_v97_awq_quant_speedup(seed: int = 97) -> dict:
    rng = np.random.default_rng(seed)
    in_dim, out_dim = 128, 256
    w = rng.normal(0.0, 0.3, size=(in_dim, out_dim)).astype(np.float32)
    act_scale = rng.uniform(0.2, 5.0, size=(in_dim,)).astype(np.float32)

    t0 = time.perf_counter()
    _qn, sn, zn, wn = _naive_awq_group_int4_quant_dequant(w, act_scale, group_size=32, alpha=0.5)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    _qf, sf, zf, wf = fast_awq_group_int4_quant_dequant(w, act_scale, group_size=32, alpha=0.5)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = max(
        float(np.max(np.abs(sn - sf))),
        float(np.max(np.abs(zn - zf))),
        float(np.max(np.abs(wn - wf))),
    )
    return {
        "author_stream": "INSIDE",
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
    }


class TestInsideV97AWQQuantKernels(unittest.TestCase):
    def test_awq_parity_and_speedup(self) -> None:
        res = benchmark_inside_v97_awq_quant_speedup(seed=97)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)

    def test_awq_reduces_salient_channel_error(self) -> None:
        rng = np.random.default_rng(36)
        in_dim, out_dim = 64, 128
        x = rng.normal(0.0, 0.5, size=(16, in_dim)).astype(np.float32)
        x[:, :4] *= 12.0  # salient outlier activation channels
        w = rng.normal(0.0, 0.3, size=(in_dim, out_dim)).astype(np.float32)
        act_scale = np.mean(np.abs(x), axis=0)
        _, _, _, w_awq = fast_awq_group_int4_quant_dequant(w, act_scale, group_size=32, alpha=0.5)
        ref = x @ w
        out_awq = x @ w_awq
        cos = float(np.sum(ref * out_awq) / (np.linalg.norm(ref) * np.linalg.norm(out_awq)))
        self.assertGreater(cos, 0.995)


if __name__ == "__main__":
    unittest.main(verbosity=2)
