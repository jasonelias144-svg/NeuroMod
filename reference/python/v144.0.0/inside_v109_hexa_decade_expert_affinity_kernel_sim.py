#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v109-Inside-Stream
"""
NeuroMod v109.0.0 — INSIDE-Authored 60-Expert Hexa-Decade Affinity Kernel (34th INSIDE)
========================================================================================
Self-proposed by NeuroMod's Inside-Stream Hexa-Decade Affinity Engine (34th INSIDE)
and verified through Constitutional safety, AST syntax, numerical parity (< 1e-5), speedup
measurement (> 2.0x), and live unittest gates.

Implements vectorized 60-expert Hexa-Decade (6 clusters x 10 experts) affinity routing:
  - Reshapes E=60 router logits into (B, 6, 10) cluster blocks.
  - Computes cluster-level log-sum-exp affinity probabilities and per-cluster softmax weights.
  - Combines cluster & intra-cluster scores into hierarchical probabilities, selects top-k
    experts per token, renormalizes, and applies Living Seal gate.
  - Returns top_weights (B, k), top_idx (B, k), routing_coherence (B,), and cluster_diversity.
"""

from __future__ import annotations

import time
import unittest
from typing import Any, Dict

import numpy as np

EXPERT_COUNT_V109 = 60
HEXA_CLUSTERS = 6
EXPERTS_PER_CLUSTER = 10


def fast_hexa_decade_expert_affinity_kernel(
    router_logits: np.ndarray,
    seal_gates: np.ndarray,
    top_k: int = 2,
    temperature: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Vectorized 60-Expert Hexa-Decade (6x10) hierarchical affinity routing kernel."""
    lg = np.asarray(router_logits, dtype=np.float32)                      # (B, 60)
    g = np.clip(np.asarray(seal_gates, dtype=np.float32), 0.0, 1.0)       # (B,)
    temp = np.float32(max(float(temperature), 1e-3))
    bsz, num_e = lg.shape
    if num_e != HEXA_CLUSTERS * EXPERTS_PER_CLUSTER:
        raise ValueError(f"Expected {EXPERT_COUNT_V109} experts, got {num_e}")
    k = min(max(1, int(top_k)), num_e)

    scaled = (lg / temp).reshape(bsz, HEXA_CLUSTERS, EXPERTS_PER_CLUSTER) # (B, 6, 10)
    c_max = np.max(scaled, axis=2, keepdims=True)                         # (B, 6, 1)
    c_exp = np.exp(scaled - c_max).astype(np.float32)                     # (B, 6, 10)
    c_sum = np.sum(c_exp, axis=2, keepdims=True)                          # (B, 6, 1)
    intra_p = c_exp / c_sum                                               # (B, 6, 10)

    # Cluster-level log-sum-exp logits -> softmax cluster probabilities
    c_lse = (c_max[:, :, 0] + np.log(c_sum[:, :, 0])).astype(np.float32)  # (B, 6)
    cl_max = np.max(c_lse, axis=1, keepdims=True)
    cl_exp = np.exp(c_lse - cl_max).astype(np.float32)
    cluster_p = cl_exp / np.sum(cl_exp, axis=1, keepdims=True)            # (B, 6)

    # Hierarchical joint probabilities (B, 60)
    joint_p = (cluster_p[:, :, None] * intra_p).reshape(bsz, num_e).astype(np.float32)

    order = np.argsort(-joint_p, axis=1, kind="mergesort")
    top_idx = order[:, :k].astype(np.int32)
    row_idx = np.arange(bsz)[:, None]
    top_p = joint_p[row_idx, top_idx]
    top_sum = np.sum(top_p, axis=1, keepdims=True) + np.float32(1e-8)
    top_weights = ((top_p / top_sum) * g[:, None]).astype(np.float32)

    # Normalized cluster entropy per token gated by seal_gates
    log_c = np.float32(np.log(float(HEXA_CLUSTERS)))
    c_ent = -np.sum(cluster_p * np.log(np.clip(cluster_p, np.float32(1e-8), np.float32(1.0))), axis=1)
    routing_coherence = ((c_ent / log_c) * g).astype(np.float32)          # (B,)

    # Inter-cluster diversity across batch: 1 - 0.5 * L1 deviation from uniform 1/6, scaled by mean gate
    mean_cp = np.mean(cluster_p, axis=0, dtype=np.float32)                # (6,)
    uniform_c = np.float32(1.0 / float(HEXA_CLUSTERS))
    l1_dev = float(np.sum(np.abs(mean_cp - uniform_c)))
    cluster_diversity = float(max(0.0, 1.0 - 0.5 * l1_dev) * float(np.mean(g)))
    return top_weights, top_idx, routing_coherence, cluster_diversity


def _naive_hexa_decade_expert_affinity_kernel(
    router_logits: np.ndarray,
    seal_gates: np.ndarray,
    top_k: int = 2,
    temperature: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    bsz, num_e = router_logits.shape
    temp = max(float(temperature), 1e-3)
    k = min(max(1, int(top_k)), num_e)
    top_weights = np.zeros((bsz, k), dtype=np.float32)
    top_idx = np.zeros((bsz, k), dtype=np.int32)
    routing_coherence = np.zeros(bsz, dtype=np.float32)
    mean_cp = [0.0] * HEXA_CLUSTERS
    log_c = float(np.log(float(HEXA_CLUSTERS)))
    g_sum = 0.0

    for b in range(bsz):
        gb = min(1.0, max(0.0, float(seal_gates[b])))
        g_sum += gb
        c_lse = []
        intra_all = []
        for c in range(HEXA_CLUSTERS):
            base = c * EXPERTS_PER_CLUSTER
            blk = [float(router_logits[b, base + j]) / temp for j in range(EXPERTS_PER_CLUSTER)]
            cm = max(blk)
            ce = [float(np.exp(v - cm)) for v in blk]
            cs = sum(ce)
            c_lse.append(cm + float(np.log(cs)))
            intra_all.append([v / cs for v in ce])

        clm = max(c_lse)
        cle = [float(np.exp(v - clm)) for v in c_lse]
        cls = sum(cle)
        cp = [v / cls for v in cle]
        for c in range(HEXA_CLUSTERS):
            mean_cp[c] += cp[c] / float(bsz)

        joint = []
        for c in range(HEXA_CLUSTERS):
            for j in range(EXPERTS_PER_CLUSTER):
                joint.append(cp[c] * intra_all[c][j])

        ranked = sorted(range(num_e), key=lambda idx: (-joint[idx], idx))
        chosen = ranked[:k]
        c_sum = sum(joint[idx] for idx in chosen) + 1e-8
        for j, idx in enumerate(chosen):
            top_idx[b, j] = idx
            top_weights[b, j] = (joint[idx] / c_sum) * gb

        ent = -sum(p * float(np.log(max(p, 1e-8))) for p in cp)
        routing_coherence[b] = (ent / log_c) * gb

    uniform_c = 1.0 / float(HEXA_CLUSTERS)
    l1_dev = sum(abs(mp - uniform_c) for mp in mean_cp)
    cluster_diversity = max(0.0, 1.0 - 0.5 * l1_dev) * (g_sum / float(bsz))
    return top_weights, top_idx, routing_coherence, cluster_diversity


def benchmark_inside_v109_hexa_decade_speedup(seed: int = 109) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    bsz, num_e = 128, EXPERT_COUNT_V109
    lg = rng.normal(0.0, 0.8, size=(bsz, num_e)).astype(np.float32)
    g = rng.uniform(0.85, 1.0, size=(bsz,)).astype(np.float32)

    t0 = time.perf_counter()
    wn, in_, cn, dn = _naive_hexa_decade_expert_affinity_kernel(lg, g)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    wf, if_, cf, df = fast_hexa_decade_expert_affinity_kernel(lg, g)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = max(
        float(np.max(np.abs(wn - wf))),
        float(np.max(np.abs(in_.astype(np.float32) - if_.astype(np.float32)))),
        float(np.max(np.abs(cn - cf))),
        abs(dn - df),
    )
    return {
        "author_stream": "INSIDE",
        "expert_count": num_e,
        "clusters": HEXA_CLUSTERS,
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
        "cluster_diversity": round(df, 6),
    }


class TestInsideV109HexaDecadeAffinityKernel(unittest.TestCase):
    def test_hexa_decade_parity_and_speedup(self) -> None:
        res = benchmark_inside_v109_hexa_decade_speedup(seed=109)
        self.assertEqual(res["expert_count"], 60)
        self.assertEqual(res["clusters"], 6)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)

    def test_zero_seal_gate_halts_hexa_routing(self) -> None:
        lg = np.zeros((2, EXPERT_COUNT_V109), dtype=np.float32)
        g = np.array([0.96, 0.0], dtype=np.float32)
        w, _idx, coh, div = fast_hexa_decade_expert_affinity_kernel(lg, g)
        self.assertAlmostEqual(float(np.sum(w[0])), 0.96, places=4)
        self.assertGreater(float(coh[0]), 0.90)
        self.assertEqual(float(np.sum(w[1])), 0.0)
        self.assertEqual(float(coh[1]), 0.0)
        self.assertGreater(div, 0.45)


if __name__ == "__main__":
    unittest.main(verbosity=2)
