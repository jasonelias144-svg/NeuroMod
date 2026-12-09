#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v107-Inside-Stream
"""
NeuroMod v107.0.0 — INSIDE-Authored Resonant Memory Compaction Kernel (32nd INSIDE)
====================================================================================
Self-proposed by NeuroMod's Inside-Stream Resonant Memory Compaction Engine (32nd INSIDE)
and verified through Constitutional safety, AST syntax, numerical parity (< 1e-5), speedup
measurement (> 2.0x), and live unittest gates.

Implements vectorized salience-gated memory compaction:
  - Compacts N memory vectors M (B, N, D) with salience scores s (B, N) into K anchor
    slots via attention-weighted pooling against anchor prototypes A (K, D), gated by
    Living Seal retention factor g (B,).
  - Returns compacted anchors C (B, K, D), effective retention ratio, and mean cosine
    fidelity between the salience-weighted memory centroid and compacted anchor centroid.
"""

from __future__ import annotations

import time
import unittest
from typing import Any, Dict

import numpy as np


def fast_resonant_memory_compaction_kernel(
    memory_slots: np.ndarray,
    salience: np.ndarray,
    anchor_protos: np.ndarray,
    seal_gates: np.ndarray,
    temperature: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Salience-Weighted Resonant Memory Compaction & Fidelity Distillation kernel."""
    m = np.asarray(memory_slots, dtype=np.float32)                      # (B, N, D)
    s = np.clip(np.asarray(salience, dtype=np.float32), 0.0, 1.0)       # (B, N)
    a = np.asarray(anchor_protos, dtype=np.float32)                     # (K, D)
    g = np.clip(np.asarray(seal_gates, dtype=np.float32), 0.0, 1.0)     # (B,)
    temp = np.float32(max(float(temperature), 1e-3))

    # Normalized similarity between anchors (K, D) and memory slots (B, N, D) -> (B, K, N)
    m_norm = np.sqrt(np.sum(m * m, axis=2, keepdims=True) + np.float32(1e-8))
    a_norm = np.sqrt(np.sum(a * a, axis=1, keepdims=True) + np.float32(1e-8))
    m_unit = m / m_norm
    a_unit = a / a_norm

    sim = np.einsum("kd,bnd->bkn", a_unit, m_unit, optimize=True).astype(np.float32)
    logits = (sim * s[:, None, :]) / temp                               # (B, K, N)
    max_l = np.max(logits, axis=2, keepdims=True)
    exp_l = np.exp(logits - max_l).astype(np.float32)
    attn = exp_l / np.sum(exp_l, axis=2, keepdims=True)                 # (B, K, N)

    # Compacted memory anchors (B, K, D) gated by seal_gates
    compacted = (np.einsum("bkn,bnd->bkd", attn, m, optimize=True) * g[:, None, None]).astype(np.float32)

    # Cosine fidelity between salience-weighted memory centroid and compacted anchor centroid
    s_sum = np.sum(s, axis=1, keepdims=True) + np.float32(1e-8)
    s_w = s / s_sum                                                     # (B, N)
    mem_centroid = np.einsum("bn,bnd->bd", s_w, m, optimize=True).astype(np.float32)
    cmp_centroid = np.mean(compacted, axis=1, dtype=np.float32)         # (B, D)

    mc_n = np.sqrt(np.sum(mem_centroid * mem_centroid, axis=1) + np.float32(1e-8))
    cc_n = np.sqrt(np.sum(cmp_centroid * cmp_centroid, axis=1) + np.float32(1e-8))
    raw_fid = np.sum(mem_centroid * cmp_centroid, axis=1) / (mc_n * cc_n)
    fidelity = np.clip(raw_fid * g, np.float32(0.0), np.float32(1.0)).astype(np.float32)

    retention_ratio = (np.mean(s, axis=1, dtype=np.float32) * g).astype(np.float32)
    return compacted, fidelity, retention_ratio


def _naive_resonant_memory_compaction_kernel(
    memory_slots: np.ndarray,
    salience: np.ndarray,
    anchor_protos: np.ndarray,
    seal_gates: np.ndarray,
    temperature: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bsz, num_n, dim = memory_slots.shape
    num_k = anchor_protos.shape[0]
    temp = max(float(temperature), 1e-3)
    compacted = np.zeros((bsz, num_k, dim), dtype=np.float32)
    fidelity = np.zeros(bsz, dtype=np.float32)
    retention_ratio = np.zeros(bsz, dtype=np.float32)

    a_norms = [float(np.sqrt(sum(float(anchor_protos[k, d]) ** 2 for d in range(dim)) + 1e-8)) for k in range(num_k)]

    for b in range(bsz):
        gb = min(1.0, max(0.0, float(seal_gates[b])))
        s_row = [min(1.0, max(0.0, float(salience[b, n]))) for n in range(num_n)]
        m_norms = [float(np.sqrt(sum(float(memory_slots[b, n, d]) ** 2 for d in range(dim)) + 1e-8)) for n in range(num_n)]

        for k in range(num_k):
            logits = []
            for n in range(num_n):
                dot = sum(
                    (float(anchor_protos[k, d]) / a_norms[k]) * (float(memory_slots[b, n, d]) / m_norms[n])
                    for d in range(dim)
                )
                logits.append((dot * s_row[n]) / temp)
            ml = max(logits)
            exps = [float(np.exp(v - ml)) for v in logits]
            se = sum(exps)
            w_row = [v / se for v in exps]
            for d in range(dim):
                acc = sum(w_row[n] * float(memory_slots[b, n, d]) for n in range(num_n))
                compacted[b, k, d] = acc * gb

        s_tot = sum(s_row) + 1e-8
        mc = [sum((s_row[n] / s_tot) * float(memory_slots[b, n, d]) for n in range(num_n)) for d in range(dim)]
        cc = [sum(float(compacted[b, k, d]) for k in range(num_k)) / float(num_k) for d in range(dim)]
        mcn = float(np.sqrt(sum(v * v for v in mc) + 1e-8))
        ccn = float(np.sqrt(sum(v * v for v in cc) + 1e-8))
        raw_fid = sum(mc[d] * cc[d] for d in range(dim)) / (mcn * ccn)
        fidelity[b] = min(1.0, max(0.0, raw_fid * gb))
        retention_ratio[b] = (sum(s_row) / float(num_n)) * gb

    return compacted, fidelity, retention_ratio


def benchmark_inside_v107_resonant_compaction_speedup(seed: int = 107) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    bsz, num_n, num_k, dim = 32, 24, 6, 16
    m = rng.normal(0.5, 0.4, size=(bsz, num_n, dim)).astype(np.float32)
    s = rng.uniform(0.4, 1.0, size=(bsz, num_n)).astype(np.float32)
    a = rng.normal(0.5, 0.4, size=(num_k, dim)).astype(np.float32)
    g = rng.uniform(0.85, 1.0, size=(bsz,)).astype(np.float32)

    t0 = time.perf_counter()
    cn, fn, rn = _naive_resonant_memory_compaction_kernel(m, s, a, g)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    cf, ff, rf = fast_resonant_memory_compaction_kernel(m, s, a, g)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = max(
        float(np.max(np.abs(cn - cf))),
        float(np.max(np.abs(fn - ff))),
        float(np.max(np.abs(rn - rf))),
    )
    return {
        "author_stream": "INSIDE",
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
        "mean_fidelity": round(float(np.mean(ff)), 6),
    }


class TestInsideV107ResonantMemoryCompactionKernel(unittest.TestCase):
    def test_resonant_compaction_parity_and_speedup(self) -> None:
        res = benchmark_inside_v107_resonant_compaction_speedup(seed=107)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)

    def test_zero_seal_gate_blocks_compaction(self) -> None:
        m = np.ones((2, 8, 8), dtype=np.float32)
        s = np.ones((2, 8), dtype=np.float32) * 0.9
        a = np.ones((4, 8), dtype=np.float32)
        g = np.array([0.95, 0.0], dtype=np.float32)
        _c, fid, ret = fast_resonant_memory_compaction_kernel(m, s, a, g)
        self.assertGreater(float(fid[0]), 0.85)
        self.assertGreater(float(ret[0]), 0.80)
        self.assertEqual(float(fid[1]), 0.0)
        self.assertEqual(float(ret[1]), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
