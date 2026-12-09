#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v122-Inside-Stream
"""
NeuroMod v122.0.0 — INSIDE-Authored Prime-73 Expert Entropy Balance Kernel (47th INSIDE)
========================================================================================
Self-proposed by NeuroMod's Inside-Stream Prime-73 Routing Engine (47th INSIDE)
and verified through Constitutional safety, AST syntax, numerical parity (< 1e-5), speedup
measurement (> 2.0x), and live unittest gates.

Implements vectorized 73-Expert Softmax Dispatch & Normalized Shannon Entropy Balance over (B, E, D):
  - Computes stable softmax weights `w` across E=73 routed experts.
  - Computes gated dispatch contraction `out = sum(w[:, :, None] * expert_states, axis=1) * g[:, None]`.
  - Computes normalized Shannon entropy balance:
    `entropy_balance = (-sum(w * log(max(w, 1e-12)), axis=1) / log(E)) * g`.
  - Returns `(out, entropy_balance, mean_entropy_balance)`.
"""

from __future__ import annotations

import math
import time
import unittest
from typing import Any, Dict

import numpy as np


def fast_prime73_expert_entropy_balance_kernel(
    expert_states: np.ndarray,
    router_logits: np.ndarray,
    cert_gates: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Vectorized 73-Expert Softmax Dispatch & Normalized Shannon Entropy Balance Kernel."""
    x = np.asarray(expert_states, dtype=np.float32)
    lg = np.asarray(router_logits, dtype=np.float32)
    g = np.clip(np.asarray(cert_gates, dtype=np.float32), 0.0, 1.0)
    if x.ndim != 3:
        raise ValueError(f"Expected 3D expert_states (B, E, D), got {x.shape}")
    if lg.shape != x.shape[:2]:
        raise ValueError(f"Expected router_logits shape {x.shape[:2]}, got {lg.shape}")

    n_experts = x.shape[1]
    shifted = lg - np.max(lg, axis=1, keepdims=True)
    ex = np.exp(shifted)
    w = ex / np.sum(ex, axis=1, keepdims=True)

    out = (np.sum(w[:, :, None] * x, axis=1) * g[:, None]).astype(np.float32)
    w_safe = np.maximum(w, np.float32(1e-12))
    inv_log_e = np.float32(1.0 / math.log(float(max(2, n_experts))))
    ent = (-np.sum(w * np.log(w_safe), axis=1) * inv_log_e * g).astype(np.float32)
    mean_ent = float(np.mean(ent))
    return out, ent, mean_ent


def _naive_prime73_expert_entropy_balance_kernel(
    expert_states: np.ndarray,
    router_logits: np.ndarray,
    cert_gates: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    bsz, n_experts, dim = expert_states.shape
    out = np.zeros((bsz, dim), dtype=np.float32)
    ent = np.zeros(bsz, dtype=np.float32)
    inv_log_e = 1.0 / math.log(float(max(2, n_experts)))

    for b in range(bsz):
        gb = min(1.0, max(0.0, float(cert_gates[b])))
        mx = max(float(router_logits[b, e]) for e in range(n_experts))
        ex = [math.exp(float(router_logits[b, e]) - mx) for e in range(n_experts)]
        s_ex = sum(ex)
        w = [v / s_ex for v in ex]

        for j in range(dim):
            acc = 0.0
            for e in range(n_experts):
                acc += w[e] * float(expert_states[b, e, j])
            out[b, j] = acc * gb

        h = 0.0
        for e in range(n_experts):
            we = w[e]
            h -= we * math.log(max(we, 1e-12))
        ent[b] = h * inv_log_e * gb

    mean_ent = float(sum(float(ent[b]) for b in range(bsz)) / float(bsz))
    return out, ent, mean_ent


def benchmark_inside_v122_prime73_entropy_speedup(seed: int = 122) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    bsz, n_experts, dim = 24, 73, 16
    states = rng.normal(0.0, 0.5, size=(bsz, n_experts, dim)).astype(np.float32)
    logits = rng.normal(0.0, 0.25, size=(bsz, n_experts)).astype(np.float32)
    g = rng.uniform(0.92, 1.0, size=(bsz,)).astype(np.float32)

    fast_prime73_expert_entropy_balance_kernel(states[:2], logits[:2], g[:2])

    t0 = time.perf_counter()
    on, en, mn = _naive_prime73_expert_entropy_balance_kernel(states, logits, g)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    of, ef, mf = fast_prime73_expert_entropy_balance_kernel(states, logits, g)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = max(
        float(np.max(np.abs(on - of))),
        float(np.max(np.abs(en - ef))),
        abs(mn - mf),
    )
    return {
        "author_stream": "INSIDE",
        "shape": [bsz, n_experts, dim],
        "experts": n_experts,
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
        "mean_entropy_balance": round(mf, 6),
    }


class TestInsideV122Prime73EntropyKernel(unittest.TestCase):
    def test_prime73_entropy_parity_and_speedup(self) -> None:
        res = benchmark_inside_v122_prime73_entropy_speedup(seed=122)
        self.assertEqual(res["experts"], 73)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)
        self.assertGreater(res["mean_entropy_balance"], 0.85)

    def test_zero_gate_halts_dispatch(self) -> None:
        states = np.ones((2, 73, 8), dtype=np.float32)
        logits = np.zeros((2, 73), dtype=np.float32)
        g = np.array([0.96, 0.0], dtype=np.float32)
        out, ent, mean_e = fast_prime73_expert_entropy_balance_kernel(states, logits, g)
        self.assertGreater(float(ent[0]), 0.90)
        self.assertEqual(float(ent[1]), 0.0)
        self.assertEqual(float(np.max(np.abs(out[1]))), 0.0)
        self.assertGreater(mean_e, 0.45)


if __name__ == "__main__":
    unittest.main(verbosity=2)
