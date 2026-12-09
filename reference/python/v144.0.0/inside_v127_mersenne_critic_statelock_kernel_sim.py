#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
"""
NeuroMod v127.0.0 — 52nd INSIDE-Authored Module: Mersenne 127 Unphased State-Lock & Critic Kernel
=================================================================================================
Vectorized unphased state-lock gate `w = sigmoid(ax*|x| + ah*|h| + bw)` (Phase 2 Q1),
critic veto scoring (Idea D), and 78-expert sparse compositional balance over `(B, 78, D)`.
"""

from __future__ import annotations

import time
import unittest
from typing import Tuple

import numpy as np


def _sigmoid_f32(z: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))).astype(np.float32)


def naive_mersenne_critic_statelock_kernel(
    x_in: np.ndarray,
    h_prev: np.ndarray,
    u_drive: np.ndarray,
    logits: np.ndarray,
    critic_score: np.ndarray,
    cert_gate: np.ndarray,
    ax: float = 2.2,
    ah: float = -7.4,
    bw: float = -0.57,
    bf: float = 4.7,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    B, E, D = h_prev.shape
    h_next = np.zeros_like(h_prev, dtype=np.float32)
    w_lock = np.zeros((B, E), dtype=np.float32)
    out = np.zeros((B, D), dtype=np.float32)
    bal = np.zeros((B,), dtype=np.float32)
    f_val = float(1.0 / (1.0 + np.exp(-bf)))
    for b in range(B):
        row = logits[b] - float(np.max(logits[b]))
        ex = np.exp(row)
        p = ex / float(np.sum(ex) + 1e-8)
        veto_mult = 1.0 if float(critic_score[b]) >= 0.5 else 0.0
        for e in range(E):
            abs_x = float(np.mean(np.abs(x_in[b, e])))
            abs_h = float(np.sqrt(np.mean(h_prev[b, e] * h_prev[b, e]) + 1e-6))
            w = float(1.0 / (1.0 + np.exp(-np.clip(ax * abs_x + ah * abs_h + bw, -30.0, 30.0))))
            w_lock[b, e] = w
            for d in range(D):
                hn = (1.0 - w) * f_val * float(h_prev[b, e, d]) + w * float(np.tanh(u_drive[b, e, d]))
                h_next[b, e, d] = hn
                out[b, d] += float(p[e]) * hn * float(cert_gate[b]) * (0.5 + 0.5 * veto_mult)
        ent = -float(np.sum(p * np.log(p + 1e-12)))
        bal[b] = float(cert_gate[b]) * (ent / float(np.log(E)))
    return h_next, w_lock, out, bal, float(np.mean(bal))


def fast_mersenne_critic_statelock_kernel(
    x_in: np.ndarray,
    h_prev: np.ndarray,
    u_drive: np.ndarray,
    logits: np.ndarray,
    critic_score: np.ndarray,
    cert_gate: np.ndarray,
    ax: float = 2.2,
    ah: float = -7.4,
    bw: float = -0.57,
    bf: float = 4.7,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    E = h_prev.shape[1]
    abs_x = np.mean(np.abs(x_in), axis=-1, dtype=np.float32)
    abs_h = np.sqrt(np.mean(h_prev * h_prev, axis=-1, dtype=np.float32) + np.float32(1e-6)).astype(np.float32)
    w_lock = _sigmoid_f32(np.float32(ax) * abs_x + np.float32(ah) * abs_h + np.float32(bw))
    f_val = np.float32(1.0 / (1.0 + np.exp(-bf)))
    h_next = (
        (np.float32(1.0) - w_lock[:, :, None]) * f_val * h_prev
        + w_lock[:, :, None] * np.tanh(u_drive)
    ).astype(np.float32)
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    p = (ex / (np.sum(ex, axis=-1, keepdims=True) + np.float32(1e-8))).astype(np.float32)
    veto_mult = np.where(critic_score >= 0.5, np.float32(1.0), np.float32(0.0)).astype(np.float32)
    scale = (cert_gate * (np.float32(0.5) + np.float32(0.5) * veto_mult)).astype(np.float32)
    out = (np.einsum("be,bed->bd", p, h_next) * scale[:, None]).astype(np.float32)
    ent = -np.sum(p * np.log(p + np.float32(1e-12)), axis=-1)
    bal = (cert_gate * (ent / np.float32(np.log(E)))).astype(np.float32)
    return h_next, w_lock, out, bal, float(np.mean(bal))


def benchmark_mersenne_critic_statelock_kernel(
    batch: int = 8, experts: int = 78, dim: int = 16, iters: int = 20, seed: int = 127
) -> dict:
    rng = np.random.default_rng(seed)
    x_in = rng.choice([-1.0, 0.0, 1.0], size=(batch, experts, dim)).astype(np.float32)
    h_prev = rng.normal(0.0, 0.5, size=(batch, experts, dim)).astype(np.float32)
    u_drive = rng.normal(0.0, 0.8, size=(batch, experts, dim)).astype(np.float32)
    logits = rng.normal(0.0, 0.25, size=(batch, experts)).astype(np.float32)
    critic_score = rng.uniform(0.0, 1.0, size=(batch,)).astype(np.float32)
    cert_gate = np.full((batch,), 0.96, dtype=np.float32)

    # Warmup
    _ = fast_mersenne_critic_statelock_kernel(x_in, h_prev, u_drive, logits, critic_score, cert_gate)

    ref_hn, ref_wl, ref_out, ref_bal, _ = naive_mersenne_critic_statelock_kernel(
        x_in, h_prev, u_drive, logits, critic_score, cert_gate
    )
    fast_hn, fast_wl, fast_out, fast_bal, _ = fast_mersenne_critic_statelock_kernel(
        x_in, h_prev, u_drive, logits, critic_score, cert_gate
    )
    max_diff = float(max(
        np.max(np.abs(ref_hn - fast_hn)),
        np.max(np.abs(ref_wl - fast_wl)),
        np.max(np.abs(ref_out - fast_out)),
        np.max(np.abs(ref_bal - fast_bal)),
    ))

    t0 = time.perf_counter()
    for _ in range(3):
        naive_mersenne_critic_statelock_kernel(x_in, h_prev, u_drive, logits, critic_score, cert_gate)
    t_naive = (time.perf_counter() - t0) / 3.0

    t1 = time.perf_counter()
    for _ in range(iters):
        fast_mersenne_critic_statelock_kernel(x_in, h_prev, u_drive, logits, critic_score, cert_gate)
    t_fast = (time.perf_counter() - t1) / float(iters)

    return {
        "max_abs_diff": max_diff,
        "speedup_ratio": round(t_naive / max(1e-9, t_fast), 3),
        "experts": experts,
    }


class TestInsideV127MersenneCriticStatelockKernel(unittest.TestCase):
    def test_parity_and_speedup(self) -> None:
        res = benchmark_mersenne_critic_statelock_kernel()
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 10.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
