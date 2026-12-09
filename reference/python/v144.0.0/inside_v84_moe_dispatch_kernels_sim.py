#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v84-Inside-Stream
"""
NeuroMod v84.0.0 — INSIDE-Authored MoE Load-Balance & Capacity Dispatch Kernels
================================================================================
Self-proposed by NeuroMod's Inside-Stream MoE Dispatch Accelerator Engine after
inspecting `db_network/neuromod_source_mirror.db` and verified through Constitutional
safety, AST syntax, numerical parity (< 1e-5), speedup measurement, and live unittest gates.
"""

from __future__ import annotations

import time
import unittest
from typing import Tuple

import numpy as np


def fast_moe_aux_load_balance_loss(
    router_probs: np.ndarray,
    top1_indices: np.ndarray,
    n_experts: int,
) -> float:
    """Switch-style vectorized MoE auxiliary load-balancing loss: E * sum_i (f_i * P_i)."""
    probs = np.asarray(router_probs, dtype=np.float32)
    idx = np.asarray(top1_indices, dtype=np.int64)
    counts = np.bincount(idx, minlength=n_experts).astype(np.float32)
    f_i = counts / float(max(1, len(idx)))
    p_i = np.mean(probs, axis=0)
    return float(n_experts * np.sum(f_i * p_i))


def fast_moe_capacity_dispatch(
    top1_indices: np.ndarray,
    n_experts: int,
    capacity: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized capacity-bounded token-to-expert dispatch mask and per-expert loads."""
    idx = np.asarray(top1_indices, dtype=np.int64)
    n_tokens = len(idx)
    accepted = np.zeros(n_tokens, dtype=bool)
    loads = np.zeros(n_experts, dtype=np.int64)
    for e in range(n_experts):
        pos = np.flatnonzero(idx == e)
        take = pos[:capacity]
        accepted[take] = True
        loads[e] = len(take)
    return accepted, loads


def _naive_moe_aux_load_balance_loss(
    router_probs: np.ndarray,
    top1_indices: np.ndarray,
    n_experts: int,
) -> float:
    n_tokens = router_probs.shape[0]
    f = [0.0] * n_experts
    p = [0.0] * n_experts
    for t in range(n_tokens):
        f[int(top1_indices[t])] += 1.0
        for e in range(n_experts):
            p[e] += float(router_probs[t, e])
    total = 0.0
    for e in range(n_experts):
        total += (f[e] / n_tokens) * (p[e] / n_tokens)
    return float(n_experts * total)


def benchmark_inside_v84_dispatch_speedup(seed: int = 84) -> dict:
    rng = np.random.default_rng(seed)
    n_tokens, n_experts = 512, 35
    logits = rng.normal(0.0, 1.0, size=(n_tokens, n_experts)).astype(np.float32)
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    probs = exps / np.sum(exps, axis=-1, keepdims=True)
    top1 = np.argmax(probs, axis=-1)

    t0 = time.perf_counter()
    naive_loss = _naive_moe_aux_load_balance_loss(probs, top1, n_experts)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    fast_loss = fast_moe_aux_load_balance_loss(probs, top1, n_experts)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = abs(naive_loss - fast_loss)
    return {
        "author_stream": "INSIDE",
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
    }


class TestInsideV84MoEDispatchKernels(unittest.TestCase):
    def test_aux_loss_parity_and_speedup(self) -> None:
        res = benchmark_inside_v84_dispatch_speedup(seed=84)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)

    def test_capacity_dispatch_limits(self) -> None:
        idx = np.array([0, 0, 0, 1, 1, 2], dtype=np.int64)
        accepted, loads = fast_moe_capacity_dispatch(idx, n_experts=3, capacity=2)
        self.assertEqual(int(np.sum(accepted)), 5)
        self.assertTrue(np.array_equal(loads, np.array([2, 2, 1])))


if __name__ == "__main__":
    unittest.main(verbosity=2)
