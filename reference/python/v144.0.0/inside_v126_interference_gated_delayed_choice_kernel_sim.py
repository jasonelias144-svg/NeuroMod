#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v126-Inside-Stream
"""
NeuroMod v126.0.0 — 51st INSIDE-Authored Interference-Aware Delayed-Choice & 77-Expert Kernel
=============================================================================================
Self-proposed by NeuroMod's Inside-Stream Interference Progenitor Engine (51st INSIDE)
and verified through Constitutional safety, AST syntax, numerical parity (< 1e-5), speedup
measurement (> 2.0x), and live unittest gates.

Implements vectorized Interference-Aware Gated Delayed-Choice & 77-Expert Routing over (B, 77, D):
  - Computes gated primary state `h_next = (1 - w_g) * f_g * h_prev + w_g * tanh(u_drive)`.
  - Computes developmental-twin interference divergence `interf = mean(|h_next - h_twin|, axis=(1, 2))`.
  - Computes stable 77-expert softmax contraction and Inverse-Herfindahl balance.
"""

from __future__ import annotations

import math
import time
import unittest
from typing import Any, Dict

import numpy as np


def fast_interference_gated_delayed_choice_kernel(
    h_prev: np.ndarray,
    h_twin: np.ndarray,
    u_drive: np.ndarray,
    write_gates: np.ndarray,
    forget_gates: np.ndarray,
    router_logits: np.ndarray,
    cert_gates: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Vectorized Interference-Aware Gated Delayed-Choice & 77-Expert Balance Kernel."""
    hp = np.asarray(h_prev, dtype=np.float32)
    ht = np.asarray(h_twin, dtype=np.float32)
    ud = np.asarray(u_drive, dtype=np.float32)
    wg = np.clip(np.asarray(write_gates, dtype=np.float32), 0.0, 1.0)
    fg = np.clip(np.asarray(forget_gates, dtype=np.float32), 0.0, 1.0)
    lg = np.asarray(router_logits, dtype=np.float32)
    g = np.clip(np.asarray(cert_gates, dtype=np.float32), 0.0, 1.0)

    if hp.ndim != 3 or ht.shape != hp.shape or ud.shape != hp.shape:
        raise ValueError(f"Expected matching 3D (B, E, D) tensors, got {hp.shape}, {ht.shape}, {ud.shape}")
    if lg.shape != hp.shape[:2]:
        raise ValueError(f"Expected router_logits shape {hp.shape[:2]}, got {lg.shape}")

    n_experts = hp.shape[1]
    h_next = ((np.float32(1.0) - wg[:, :, None]) * fg[:, :, None] * hp + wg[:, :, None] * np.tanh(ud)).astype(np.float32)
    interf = np.mean(np.abs(h_next - ht), axis=(1, 2)).astype(np.float32)

    shifted = lg - np.max(lg, axis=1, keepdims=True)
    ex = np.exp(shifted)
    alpha = ex / np.sum(ex, axis=1, keepdims=True)

    out = (np.sum(alpha[:, :, None] * h_next, axis=1) * g[:, None]).astype(np.float32)
    hhi = np.maximum(np.sum(alpha * alpha, axis=1), np.float32(1e-12))
    bal = ((np.float32(1.0) / (hhi * np.float32(float(n_experts)))) * g).astype(np.float32)
    mean_bal = float(np.mean(bal))
    return h_next, interf, out, bal, mean_bal


def _naive_interference_gated_delayed_choice_kernel(
    h_prev: np.ndarray,
    h_twin: np.ndarray,
    u_drive: np.ndarray,
    write_gates: np.ndarray,
    forget_gates: np.ndarray,
    router_logits: np.ndarray,
    cert_gates: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    bsz, n_experts, dim = h_prev.shape
    h_next = np.zeros((bsz, n_experts, dim), dtype=np.float32)
    interf = np.zeros(bsz, dtype=np.float32)
    out = np.zeros((bsz, dim), dtype=np.float32)
    bal = np.zeros(bsz, dtype=np.float32)

    for b in range(bsz):
        gb = min(1.0, max(0.0, float(cert_gates[b])))
        mx = max(float(router_logits[b, e]) for e in range(n_experts))
        ex = [math.exp(float(router_logits[b, e]) - mx) for e in range(n_experts)]
        s_ex = sum(ex)
        alpha = [v / s_ex for v in ex]

        diff_sum = 0.0
        for e in range(n_experts):
            we = min(1.0, max(0.0, float(write_gates[b, e])))
            fe = min(1.0, max(0.0, float(forget_gates[b, e])))
            for j in range(dim):
                val = (1.0 - we) * fe * float(h_prev[b, e, j]) + we * math.tanh(float(u_drive[b, e, j]))
                h_next[b, e, j] = val
                diff_sum += abs(val - float(h_twin[b, e, j]))
        interf[b] = diff_sum / float(n_experts * dim)

        for j in range(dim):
            acc = 0.0
            for e in range(n_experts):
                acc += alpha[e] * float(h_next[b, e, j])
            out[b, j] = acc * gb

        hhi = max(sum(ae * ae for ae in alpha), 1e-12)
        bal[b] = (1.0 / (hhi * float(n_experts))) * gb

    mean_bal = float(sum(float(bal[b]) for b in range(bsz)) / float(bsz))
    return h_next, interf, out, bal, mean_bal


def benchmark_inside_v126_interference_speedup(seed: int = 126) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    bsz, n_experts, dim = 24, 77, 16
    hp = rng.normal(0.0, 0.4, size=(bsz, n_experts, dim)).astype(np.float32)
    ht = rng.normal(0.0, 0.4, size=(bsz, n_experts, dim)).astype(np.float32)
    ud = rng.normal(0.0, 0.6, size=(bsz, n_experts, dim)).astype(np.float32)
    wg = rng.uniform(0.0, 1.0, size=(bsz, n_experts)).astype(np.float32)
    fg = rng.uniform(0.0, 1.0, size=(bsz, n_experts)).astype(np.float32)
    lg = rng.normal(0.0, 0.25, size=(bsz, n_experts)).astype(np.float32)
    g = rng.uniform(0.92, 1.0, size=(bsz,)).astype(np.float32)

    fast_interference_gated_delayed_choice_kernel(hp[:2], ht[:2], ud[:2], wg[:2], fg[:2], lg[:2], g[:2])

    t0 = time.perf_counter()
    hn_n, in_n, on, bn, mn = _naive_interference_gated_delayed_choice_kernel(hp, ht, ud, wg, fg, lg, g)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    hn_f, in_f, of, bf, mf = fast_interference_gated_delayed_choice_kernel(hp, ht, ud, wg, fg, lg, g)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = max(
        float(np.max(np.abs(hn_n - hn_f))),
        float(np.max(np.abs(in_n - in_f))),
        float(np.max(np.abs(on - of))),
        float(np.max(np.abs(bn - bf))),
        abs(mn - mf),
    )
    return {
        "author_stream": "INSIDE",
        "shape": [bsz, n_experts, dim],
        "experts": n_experts,
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
        "mean_balance": round(mf, 6),
        "mean_interference": round(float(np.mean(in_f)), 6),
    }


class TestInsideV126InterferenceKernel(unittest.TestCase):
    def test_interference_77e_parity_and_speedup(self) -> None:
        res = benchmark_inside_v126_interference_speedup(seed=126)
        self.assertEqual(res["experts"], 77)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)
        self.assertGreater(res["mean_balance"], 0.80)

    def test_interference_signal_separates_identical_vs_conflicting_twin(self) -> None:
        hp = np.full((2, 77, 4), 0.5, dtype=np.float32)
        ht = np.stack([np.full((77, 4), 0.5, dtype=np.float32), np.full((77, 4), -0.5, dtype=np.float32)])
        ud = np.zeros((2, 77, 4), dtype=np.float32)
        wg = np.zeros((2, 77), dtype=np.float32)
        fg = np.ones((2, 77), dtype=np.float32)
        lg = np.zeros((2, 77), dtype=np.float32)
        g = np.array([0.96, 0.96], dtype=np.float32)
        _hn, interf, _out, bal, _mb = fast_interference_gated_delayed_choice_kernel(hp, ht, ud, wg, fg, lg, g)
        self.assertAlmostEqual(float(interf[0]), 0.0, places=6)
        self.assertAlmostEqual(float(interf[1]), 1.0, places=5)
        self.assertGreater(float(bal[0]), 0.90)


if __name__ == "__main__":
    unittest.main(verbosity=2)
