#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v89-Inside-Stream
"""
NeuroMod v89.0.0 — INSIDE-Authored GRPO Advantage & DPO Loss Kernels (14th INSIDE Module)
==========================================================================================
Self-proposed by NeuroMod's Inside-Stream RL Alignment Accelerator Engine after inspecting
`db_network/neuromod_source_mirror.db` and verified through Constitutional safety, AST
syntax, numerical parity (< 1e-5), speedup measurement, and live unittest gates.
"""

from __future__ import annotations

import math
import time
import unittest

import numpy as np


def fast_grpo_group_advantages(
    rewards: np.ndarray,
    kl_penalties: np.ndarray,
    kl_beta: float = 0.04,
    eps: float = 1e-6,
) -> np.ndarray:
    """Vectorized DeepSeek-R1 GRPO group-relative normalized advantage over (Groups, Rollouts)."""
    r = np.asarray(rewards, dtype=np.float32) - float(kl_beta) * np.asarray(kl_penalties, dtype=np.float32)
    mean = np.mean(r, axis=-1, keepdims=True)
    std = np.sqrt(np.mean((r - mean) ** 2, axis=-1, keepdims=True)) + float(eps)
    return ((r - mean) / std).astype(np.float32)


def fast_dpo_pairwise_loss(
    policy_chosen_logp: np.ndarray,
    policy_rejected_logp: np.ndarray,
    ref_chosen_logp: np.ndarray,
    ref_rejected_logp: np.ndarray,
    beta: float = 0.1,
) -> float:
    """Vectorized DPO pairwise preference loss: -mean(log(sigmoid(beta * margin)))."""
    pi_diff = np.asarray(policy_chosen_logp, dtype=np.float32) - np.asarray(policy_rejected_logp, dtype=np.float32)
    ref_diff = np.asarray(ref_chosen_logp, dtype=np.float32) - np.asarray(ref_rejected_logp, dtype=np.float32)
    logits = float(beta) * (pi_diff - ref_diff)
    # Numerically stable -log(sigmoid(z)) = log(1 + exp(-z)) = logaddexp(0, -z)
    losses = np.logaddexp(0.0, -logits)
    return float(np.mean(losses))


def _naive_grpo_group_advantages(
    rewards: np.ndarray,
    kl_penalties: np.ndarray,
    kl_beta: float = 0.04,
    eps: float = 1e-6,
) -> np.ndarray:
    G, K = rewards.shape
    out = np.zeros((G, K), dtype=np.float32)
    for g in range(G):
        adj = [float(rewards[g, k]) - kl_beta * float(kl_penalties[g, k]) for k in range(K)]
        mean = sum(adj) / K
        var = sum((v - mean) ** 2 for v in adj) / K
        denom = math.sqrt(var) + eps
        for k in range(K):
            out[g, k] = (adj[k] - mean) / denom
    return out


def benchmark_inside_v89_grpo_speedup(seed: int = 89) -> dict:
    rng = np.random.default_rng(seed)
    rewards = rng.normal(1.0, 0.5, size=(128, 32)).astype(np.float32)
    kls = rng.uniform(0.0, 0.2, size=(128, 32)).astype(np.float32)

    t0 = time.perf_counter()
    naive_out = _naive_grpo_group_advantages(rewards, kls, kl_beta=0.04)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    fast_out = fast_grpo_group_advantages(rewards, kls, kl_beta=0.04)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = float(np.max(np.abs(naive_out - fast_out)))
    return {
        "author_stream": "INSIDE",
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
    }


class TestInsideV89DPOGRPOAdvantageKernels(unittest.TestCase):
    def test_grpo_advantage_parity_and_speedup(self) -> None:
        res = benchmark_inside_v89_grpo_speedup(seed=89)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)

    def test_dpo_loss_monotonicity(self) -> None:
        ref_c = np.array([-1.0, -1.0], dtype=np.float32)
        ref_r = np.array([-1.0, -1.0], dtype=np.float32)
        loss_good = fast_dpo_pairwise_loss(np.array([-0.5, -0.5]), np.array([-2.0, -2.0]), ref_c, ref_r, beta=0.5)
        loss_bad = fast_dpo_pairwise_loss(np.array([-2.0, -2.0]), np.array([-0.5, -0.5]), ref_c, ref_r, beta=0.5)
        self.assertLess(loss_good, loss_bad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
