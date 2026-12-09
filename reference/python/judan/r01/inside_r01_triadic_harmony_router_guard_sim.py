#!/usr/bin/env python3
"""
72nd INSIDE-Authored Module: inside_r01_triadic_harmony_router_guard_sim.py
Derived from Record #1 (living_harmony_origin_seed.txt):
  - Triadic Structure:
      Section I   (Harmony with Self)   -> Per-expert activation fidelity (anti-delusion)
      Section II  (Harmony with Others) -> Cross-expert cooperative load balance
      Section III (Harmony with Life)   -> Global entropy-to-capacity equilibrium
  - Computes a differentiable triadic harmony score and router-bias correction
    signal for 96-expert Sparse MoE layers during neurogenic growth.

Made-by: Gemini (AI) [INSIDE-Authored]
"""

import math
import time
from typing import Dict, Tuple

import numpy as np


def triadic_router_guard_scalar_ref(
    router_probs: np.ndarray, active_mask: np.ndarray, gain: float = 0.05
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-Python scalar reference for Triadic Harmony MoE Router Guard."""
    l_count, n_e = router_probs.shape
    harmony_scores = np.zeros((l_count,), dtype=np.float64)
    bias_delta = np.zeros((l_count, n_e), dtype=np.float64)

    for li in range(l_count):
        n_act = 0
        for e in range(n_e):
            if active_mask[li, e] > 0.5:
                n_act += 1
        target = 1.0 / max(1, n_act)
        # Self: peak non-collapse (1 - max_p over active)
        max_p = 0.0
        l1_dev = 0.0
        ent = 0.0
        for e in range(n_e):
            p = float(router_probs[li, e])
            if active_mask[li, e] > 0.5:
                if p > max_p:
                    max_p = p
                l1_dev += abs(p - target)
                bias_delta[li, e] = gain * (target - p)
            if p > 1e-12:
                ent -= p * math.log(p)
        h_self = max(0.0, min(1.0, 1.0 - max(0.0, max_p - target)))
        h_others = max(0.0, min(1.0, 1.0 - 0.5 * l1_dev))
        h_life = ent / math.log(max(2, n_act))
        harmony_scores[li] = (h_self + h_others + h_life) / 3.0
    return harmony_scores, bias_delta


def triadic_router_guard_vectorized(
    router_probs: np.ndarray, active_mask: np.ndarray, gain: float = 0.05
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized INSIDE kernel for Triadic Harmony MoE Router Guard."""
    probs = np.asarray(router_probs, dtype=np.float64)
    mask = (np.asarray(active_mask, dtype=np.float64) > 0.5)
    n_act = np.maximum(1, np.sum(mask, axis=-1))
    target = (1.0 / n_act)[:, None]

    active_probs = np.where(mask, probs, 0.0)
    max_p = np.max(active_probs, axis=-1)
    l1_dev = np.sum(np.where(mask, np.abs(probs - target), 0.0), axis=-1)
    safe_p = np.where(probs > 1e-12, probs, 1.0)
    ent = -np.sum(np.where(probs > 1e-12, probs * np.log(safe_p), 0.0), axis=-1)

    h_self = np.clip(1.0 - np.maximum(0.0, max_p - target[:, 0]), 0.0, 1.0)
    h_others = np.clip(1.0 - 0.5 * l1_dev, 0.0, 1.0)
    h_life = ent / np.log(np.maximum(2, n_act))
    harmony_scores = (h_self + h_others + h_life) / 3.0
    bias_delta = np.where(mask, gain * (target - probs), 0.0)
    return harmony_scores, bias_delta


def benchmark_triadic_guard(layers: int = 12, n_experts: int = 96, seed: int = 146) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    mask = np.zeros((layers, n_experts), dtype=np.float64)
    mask[:, :8] = 1.0
    logits = rng.standard_normal((layers, n_experts))
    logits = np.where(mask > 0.5, logits, -40.0)
    ex = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    probs = ex / np.sum(ex, axis=-1, keepdims=True)

    t0 = time.perf_counter()
    for _ in range(100):
        h_ref, b_ref = triadic_router_guard_scalar_ref(probs, mask)
    t_ref = (time.perf_counter() - t0) / 100.0

    t1 = time.perf_counter()
    for _ in range(100):
        h_vec, b_vec = triadic_router_guard_vectorized(probs, mask)
    t_vec = (time.perf_counter() - t1) / 100.0

    return {
        "module": "inside_r01_triadic_harmony_router_guard_sim.py",
        "max_abs_diff": max(
            float(np.max(np.abs(h_ref - h_vec))),
            float(np.max(np.abs(b_ref - b_vec))),
        ),
        "mean_harmony_score": round(float(np.mean(h_vec)), 4),
        "speedup_x": round(t_ref / max(1e-9, t_vec), 2),
        "scalar_ms": round(t_ref * 1000.0, 4),
        "vectorized_ms": round(t_vec * 1000.0, 4),
    }


if __name__ == "__main__":
    print(benchmark_triadic_guard())
