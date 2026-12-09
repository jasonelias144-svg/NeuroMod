#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v95-Inside-Stream
"""
NeuroMod v95.0.0 — INSIDE-Authored MoE Capacity-Factor Token-Dropping Kernels (20th INSIDE Module)
====================================================================================================
Self-proposed by NeuroMod's Inside-Stream MoE Capacity Engine after inspecting
`db_network/neuromod_source_mirror.db` and verified through Constitutional safety, AST
syntax, numerical parity (< 1e-5), speedup measurement, and live unittest gates.
"""

from __future__ import annotations

import math
import time
import unittest

import numpy as np


def fast_moe_capacity_dispatch_combine(
    x: np.ndarray,
    gate_logits: np.ndarray,
    expert_weights: np.ndarray,
    capacity_factor: float = 1.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized top-1 capacity-bounded MoE dispatch & combine with overflow dropping."""
    xf = np.asarray(x, dtype=np.float32)
    lf = np.asarray(gate_logits, dtype=np.float32)
    wf = np.asarray(expert_weights, dtype=np.float32)
    T, D = xf.shape
    E = wf.shape[0]
    cap = max(1, int(math.ceil((T / float(E)) * capacity_factor)))

    shifted = lf - np.max(lf, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    probs = exps / np.sum(exps, axis=-1, keepdims=True)

    top_e = np.argmax(probs, axis=-1)
    top_w = probs[np.arange(T), top_e]

    one_hot = (top_e[:, None] == np.arange(E)[None, :]).astype(np.int32)
    slot_pos = np.cumsum(one_hot, axis=0) - 1
    token_slot = slot_pos[np.arange(T), top_e]
    keep_mask = token_slot < cap

    out = np.zeros((T, D), dtype=np.float32)
    counts = np.zeros((E,), dtype=np.int32)
    for e in range(E):
        idx = np.flatnonzero((top_e == e) & keep_mask)
        counts[e] = idx.size
        if idx.size > 0:
            out[idx] = (xf[idx] @ wf[e]) * top_w[idx, None]
    return out, counts


def _naive_moe_capacity_dispatch_combine(
    x: np.ndarray,
    gate_logits: np.ndarray,
    expert_weights: np.ndarray,
    capacity_factor: float = 1.25,
) -> tuple[np.ndarray, np.ndarray]:
    T, D = x.shape
    E = expert_weights.shape[0]
    cap = max(1, int(math.ceil((T / float(E)) * capacity_factor)))
    out = np.zeros((T, D), dtype=np.float32)
    counts = np.zeros((E,), dtype=np.int32)

    for t in range(T):
        row = [float(gate_logits[t, e]) for e in range(E)]
        m = max(row)
        exps = [math.exp(v - m) for v in row]
        denom = sum(exps)
        probs = [v / denom for v in exps]
        best_e = 0
        best_p = probs[0]
        for e in range(1, E):
            if probs[e] > best_p:
                best_p = probs[e]
                best_e = e
        if counts[best_e] < cap:
            counts[best_e] += 1
            for d_out in range(D):
                acc = 0.0
                for d_in in range(D):
                    acc += float(x[t, d_in]) * float(expert_weights[best_e, d_in, d_out])
                out[t, d_out] = acc * best_p
    return out, counts


def benchmark_inside_v95_moe_capacity_speedup(seed: int = 95) -> dict:
    rng = np.random.default_rng(seed)
    T, D, E = 128, 32, 8
    x = rng.normal(0.0, 0.3, size=(T, D)).astype(np.float32)
    logits = rng.normal(0.0, 0.8, size=(T, E)).astype(np.float32)
    weights = rng.normal(0.0, 0.2, size=(E, D, D)).astype(np.float32)

    t0 = time.perf_counter()
    naive_out, naive_cnt = _naive_moe_capacity_dispatch_combine(x, logits, weights, capacity_factor=1.25)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    fast_out, fast_cnt = fast_moe_capacity_dispatch_combine(x, logits, weights, capacity_factor=1.25)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = float(np.max(np.abs(naive_out - fast_out)))
    counts_match = bool(np.array_equal(naive_cnt, fast_cnt))
    return {
        "author_stream": "INSIDE",
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
        "counts_match": counts_match,
    }


class TestInsideV95MoECapacityKernels(unittest.TestCase):
    def test_moe_capacity_parity_and_speedup(self) -> None:
        res = benchmark_inside_v95_moe_capacity_speedup(seed=95)
        self.assertTrue(res["counts_match"])
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)

    def test_capacity_bound_strictly_enforced(self) -> None:
        rng = np.random.default_rng(42)
        T, D, E = 40, 16, 4
        x = rng.normal(0.0, 0.2, size=(T, D)).astype(np.float32)
        logits = np.zeros((T, E), dtype=np.float32)
        logits[:, 0] = 5.0  # force all tokens toward expert 0
        weights = rng.normal(0.0, 0.2, size=(E, D, D)).astype(np.float32)
        out, counts = fast_moe_capacity_dispatch_combine(x, logits, weights, capacity_factor=1.0)
        cap = int(math.ceil((T / float(E)) * 1.0))
        self.assertEqual(int(counts[0]), cap)
        self.assertEqual(float(np.max(np.abs(out[cap:]))), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
