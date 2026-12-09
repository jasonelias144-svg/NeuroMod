#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v115-Inside-Stream
"""
NeuroMod v115.0.0 — INSIDE-Authored 40-Module Routing Consensus Kernel (40th INSIDE)
====================================================================================
Self-proposed by NeuroMod's Inside-Stream 40-Module Consensus Engine (40th INSIDE)
and verified through Constitutional safety, AST syntax, numerical parity (< 1e-5), speedup
measurement (> 2.0x), and live unittest gates.

Implements vectorized 40-Module Telemetry Consensus & Softmax-Weighted Routing over (B, M, D):
  - Computes per-module RMS energy `e = sqrt(mean(x^2, axis=2) + 1e-8)` of shape (B, M).
  - Applies numerically stable softmax weights `w = softmax(e, axis=1)` across the M modules.
  - Computes reliability-gated consensus `c = sum(w[:, :, None] * x, axis=1) * g[:, None]` (B, D).
  - Computes normalized Shannon entropy `H = -sum(w * log(max(w, 1e-8)), axis=1) / log(M)`
    and consensus coherence `coh = (1.0 - 0.5 * H) * g` (B,).
  - Returns `(consensus, coherence, mean_coherence)`.
"""

from __future__ import annotations

import math
import time
import unittest
from typing import Any, Dict

import numpy as np


def fast_forty_module_consensus_kernel(
    module_states: np.ndarray,
    reliability_gates: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Vectorized 40-Module Telemetry Consensus & Softmax-Weighted Routing Kernel over (B, M, D)."""
    x = np.asarray(module_states, dtype=np.float32)
    g = np.clip(np.asarray(reliability_gates, dtype=np.float32), 0.0, 1.0)
    if x.ndim != 3:
        raise ValueError(f"Expected 3D (B, M, D) tensor, got {x.shape}")
    n_mod = x.shape[1]
    if n_mod < 2:
        raise ValueError(f"Expected at least 2 modules, got {n_mod}")

    energy = np.sqrt(np.mean(x * x, axis=2) + np.float32(1e-8))
    shifted = energy - np.max(energy, axis=1, keepdims=True)
    exp_e = np.exp(shifted)
    weights = exp_e / np.sum(exp_e, axis=1, keepdims=True)

    consensus = (np.sum(weights[:, :, None] * x, axis=1) * g[:, None]).astype(np.float32)
    log_w = np.log(np.maximum(weights, np.float32(1e-8)))
    entropy = -np.sum(weights * log_w, axis=1) / np.float32(math.log(float(n_mod)))
    coherence = (np.clip(np.float32(1.0) - np.float32(0.5) * entropy, np.float32(0.0), np.float32(1.0)) * g).astype(np.float32)
    mean_coh = float(np.mean(coherence))
    return consensus, coherence, mean_coh


def _naive_forty_module_consensus_kernel(
    module_states: np.ndarray,
    reliability_gates: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    bsz, n_mod, dim = module_states.shape
    consensus = np.zeros((bsz, dim), dtype=np.float32)
    coherence = np.zeros(bsz, dtype=np.float32)
    inv_log_m = 1.0 / math.log(float(n_mod))

    for b in range(bsz):
        gb = min(1.0, max(0.0, float(reliability_gates[b])))
        energies = []
        for m in range(n_mod):
            sq = 0.0
            for j in range(dim):
                v = float(module_states[b, m, j])
                sq += v * v
            energies.append(math.sqrt(sq / float(dim) + 1e-8))
        max_e = max(energies)
        exps = [math.exp(e - max_e) for e in energies]
        sum_e = sum(exps)
        ws = [ev / sum_e for ev in exps]

        ent = 0.0
        for w in ws:
            ent -= w * math.log(max(w, 1e-8))
        ent *= inv_log_m
        coherence[b] = max(0.0, min(1.0, 1.0 - 0.5 * ent)) * gb

        for j in range(dim):
            acc = 0.0
            for m in range(n_mod):
                acc += ws[m] * float(module_states[b, m, j])
            consensus[b, j] = acc * gb

    mean_coh = float(sum(float(coherence[b]) for b in range(bsz)) / float(bsz))
    return consensus, coherence, mean_coh


def benchmark_inside_v115_forty_module_consensus_speedup(seed: int = 115) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    bsz, n_mod, dim = 32, 40, 32
    states = rng.normal(0.0, 1.0, size=(bsz, n_mod, dim)).astype(np.float32)
    g = rng.uniform(0.92, 1.0, size=(bsz,)).astype(np.float32)

    t0 = time.perf_counter()
    cn, hn, mn = _naive_forty_module_consensus_kernel(states, g)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    cf, hf, mf = fast_forty_module_consensus_kernel(states, g)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = max(
        float(np.max(np.abs(cn - cf))),
        float(np.max(np.abs(hn - hf))),
        abs(mn - mf),
    )
    return {
        "author_stream": "INSIDE",
        "shape": [bsz, n_mod, dim],
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
        "mean_coherence": round(mf, 6),
    }


class TestInsideV115FortyModuleConsensusKernel(unittest.TestCase):
    def test_forty_module_consensus_parity_and_speedup(self) -> None:
        res = benchmark_inside_v115_forty_module_consensus_speedup(seed=115)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)
        self.assertGreater(res["mean_coherence"], 0.45)

    def test_zero_gate_halts_consensus(self) -> None:
        states = np.ones((2, 40, 8), dtype=np.float32)
        g = np.array([0.96, 0.0], dtype=np.float32)
        cons, coh, mean_c = fast_forty_module_consensus_kernel(states, g)
        self.assertGreater(float(coh[0]), 0.45)
        self.assertEqual(float(coh[1]), 0.0)
        self.assertEqual(float(np.max(np.abs(cons[1]))), 0.0)
        self.assertGreater(mean_c, 0.20)


if __name__ == "__main__":
    unittest.main(verbosity=2)
