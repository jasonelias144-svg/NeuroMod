#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v120-Inside-Stream
"""
NeuroMod v120.0.0 — INSIDE-Authored 50-Suite Harmonic Telemetry Kernel (45th INSIDE)
=====================================================================================
Self-proposed by NeuroMod's Inside-Stream 50-Suite Telemetry Engine (45th INSIDE)
and verified through Constitutional safety, AST syntax, numerical parity (< 1e-5), speedup
measurement (> 2.0x), and live unittest gates.

Implements vectorized 50-Suite Harmonic Telemetry & Inverse-Latency Health over (B, S, D):
  - Computes inverse-latency weights `w = (1 / (lat + 1e-3)) / sum(1 / (lat + 1e-3), axis=1)`.
  - Computes gated telemetry summary `summary = sum(w[:, :, None] * suite_scores, axis=1) * g[:, None]`.
  - Computes gated harmonic mean health across suites:
    `s_mean = clip(mean(suite_scores, axis=2), 0.05, 1.0)`
    `health = (1.0 / mean(1.0 / s_mean, axis=1)) * g`.
  - Returns `(summary, health, mean_health)`.
"""

from __future__ import annotations

import time
import unittest
from typing import Any, Dict

import numpy as np


def fast_fifty_suite_harmonic_telemetry_kernel(
    suite_scores: np.ndarray,
    suite_latencies: np.ndarray,
    cert_gates: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Vectorized 50-Suite Harmonic Telemetry & Inverse-Latency Health Kernel over (B, S, D)."""
    x = np.asarray(suite_scores, dtype=np.float32)
    lat = np.maximum(np.asarray(suite_latencies, dtype=np.float32), np.float32(0.0))
    g = np.clip(np.asarray(cert_gates, dtype=np.float32), 0.0, 1.0)
    if x.ndim != 3:
        raise ValueError(f"Expected 3D (B, S, D) tensor, got {x.shape}")
    if lat.shape != x.shape[:2]:
        raise ValueError(f"Expected suite_latencies shape {x.shape[:2]}, got {lat.shape}")
    n_suites = x.shape[1]
    if n_suites < 1:
        raise ValueError(f"Expected S >= 1, got {n_suites}")

    inv_lat = np.float32(1.0) / (lat + np.float32(1e-3))
    w = inv_lat / np.sum(inv_lat, axis=1, keepdims=True)
    summary = (np.sum(w[:, :, None] * x, axis=1) * g[:, None]).astype(np.float32)

    s_mean = np.clip(np.mean(x, axis=2), np.float32(0.05), np.float32(1.0))
    health = ((np.float32(1.0) / np.mean(np.float32(1.0) / s_mean, axis=1)) * g).astype(np.float32)
    mean_health = float(np.mean(health))
    return summary, health, mean_health


def _naive_fifty_suite_harmonic_telemetry_kernel(
    suite_scores: np.ndarray,
    suite_latencies: np.ndarray,
    cert_gates: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    bsz, n_suites, dim = suite_scores.shape
    summary = np.zeros((bsz, dim), dtype=np.float32)
    health = np.zeros(bsz, dtype=np.float32)

    for b in range(bsz):
        gb = min(1.0, max(0.0, float(cert_gates[b])))
        inv_l = [1.0 / (max(0.0, float(suite_latencies[b, s])) + 1e-3) for s in range(n_suites)]
        s_inv = sum(inv_l)
        ws = [v / s_inv for v in inv_l]

        for j in range(dim):
            acc = 0.0
            for s in range(n_suites):
                acc += ws[s] * float(suite_scores[b, s, j])
            summary[b, j] = acc * gb

        inv_h_acc = 0.0
        for s in range(n_suites):
            sm = sum(float(suite_scores[b, s, j]) for j in range(dim)) / float(dim)
            sm = min(1.0, max(0.05, sm))
            inv_h_acc += 1.0 / sm
        health[b] = (float(n_suites) / inv_h_acc) * gb

    mean_health = float(sum(float(health[b]) for b in range(bsz)) / float(bsz))
    return summary, health, mean_health


def benchmark_inside_v120_fifty_suite_telemetry_speedup(seed: int = 120) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    bsz, n_suites, dim = 32, 50, 16
    scores = rng.uniform(0.85, 1.0, size=(bsz, n_suites, dim)).astype(np.float32)
    lats = rng.uniform(0.08, 0.25, size=(bsz, n_suites)).astype(np.float32)
    g = rng.uniform(0.92, 1.0, size=(bsz,)).astype(np.float32)

    t0 = time.perf_counter()
    sn, hn, mn = _naive_fifty_suite_harmonic_telemetry_kernel(scores, lats, g)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    sf, hf, mf = fast_fifty_suite_harmonic_telemetry_kernel(scores, lats, g)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = max(
        float(np.max(np.abs(sn - sf))),
        float(np.max(np.abs(hn - hf))),
        abs(mn - mf),
    )
    return {
        "author_stream": "INSIDE",
        "shape": [bsz, n_suites, dim],
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
        "mean_harmonic_health": round(mf, 6),
    }


class TestInsideV120FiftySuiteTelemetryKernel(unittest.TestCase):
    def test_fifty_suite_telemetry_parity_and_speedup(self) -> None:
        res = benchmark_inside_v120_fifty_suite_telemetry_speedup(seed=120)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)
        self.assertGreater(res["mean_harmonic_health"], 0.80)

    def test_zero_gate_halts_telemetry(self) -> None:
        scores = np.ones((2, 50, 8), dtype=np.float32)
        lats = np.full((2, 50), 0.12, dtype=np.float32)
        g = np.array([0.96, 0.0], dtype=np.float32)
        sm, hl, mean_h = fast_fifty_suite_harmonic_telemetry_kernel(scores, lats, g)
        self.assertGreater(float(hl[0]), 0.90)
        self.assertEqual(float(hl[1]), 0.0)
        self.assertEqual(float(np.max(np.abs(sm[1]))), 0.0)
        self.assertGreater(mean_h, 0.45)


if __name__ == "__main__":
    unittest.main(verbosity=2)
