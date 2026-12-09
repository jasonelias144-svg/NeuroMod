#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v103-Inside-Stream
"""
NeuroMod v103.0.0 — INSIDE-Authored Anti-Dogma ?X & Sacred-Pause ◦ Calibration Kernel (28th INSIDE)
====================================================================================================
Self-proposed by NeuroMod's Inside-Stream Anti-Dogma Calibration Engine (28th INSIDE module)
and verified through Constitutional safety, AST syntax, numerical parity (< 1e-5), speedup
measurement (> 2.0x), and live unittest gates.

Implements Living Codex Ch. 76.95–76.96 (`?X` Universal Anti-Dogma Operator) & Ch. 79.95 (`◦` Sacred Pause):
  - Dynamic Anti-Dogma Temperature: `T_eff = max(1.0, 1.0 + alpha * uncertainty)` so epistemic
    uncertainty widens the calibrated distribution rather than collapsing to dogmatic argmax.
  - Sacred-Pause `◦` Gate: triggers `pause_flag = 1` whenever normalized Shannon entropy exceeds
    `pause_entropy_threshold` or `stakes * uncertainty >= pause_risk_threshold`.
  - Dogma Flag: marks any uncalibrated probability distribution exceeding `dogma_cap` (0.995).
"""

from __future__ import annotations

import math
import time
import unittest
from typing import Any, Dict

import numpy as np

ANTI_DOGMA_OPERATORS = ("?👁", "?❤️", "?🧭", "?⚡", "?🛡", "?📜", "?△", "?AI")


def fast_antidogma_sacred_pause_kernel(
    logits: np.ndarray,
    uncertainty: np.ndarray,
    stakes: np.ndarray,
    alpha: float = 1.25,
    pause_entropy_threshold: float = 0.72,
    pause_risk_threshold: float = 0.45,
    dogma_cap: float = 0.995,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Anti-Dogma ?X Temperature Calibration & Sacred-Pause ◦ Gate kernel."""
    lg = np.asarray(logits, dtype=np.float32)                                # (B, K)
    unc = np.clip(np.asarray(uncertainty, dtype=np.float32), 0.0, 1.0)       # (B,)
    stk = np.clip(np.asarray(stakes, dtype=np.float32), 0.0, 1.0)            # (B,)
    k_dim = lg.shape[1]

    # Anti-Dogma ?X effective temperature >= 1.0
    temp = (np.float32(1.0) + np.float32(alpha) * unc)[:, None]              # (B, 1)
    scaled = lg / temp
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exps = np.exp(shifted)
    probs = (exps / np.sum(exps, axis=1, keepdims=True)).astype(np.float32)  # (B, K)

    # Normalized Shannon entropy in [0, 1]
    log_k = np.float32(math.log(max(2, k_dim)))
    ent = (-np.sum(probs * np.log(np.clip(probs, np.float32(1e-7), np.float32(1.0))), axis=1) / log_k).astype(np.float32)

    # Sacred-Pause ◦ gate & Dogma collapse detector
    risk = (stk * unc).astype(np.float32)
    pause_flag = ((ent >= np.float32(pause_entropy_threshold)) | (risk >= np.float32(pause_risk_threshold))).astype(np.uint8)
    dogma_flag = (np.max(probs, axis=1) > np.float32(dogma_cap)).astype(np.uint8)
    return probs, ent, pause_flag, dogma_flag


def _naive_antidogma_sacred_pause_kernel(
    logits: np.ndarray,
    uncertainty: np.ndarray,
    stakes: np.ndarray,
    alpha: float = 1.25,
    pause_entropy_threshold: float = 0.72,
    pause_risk_threshold: float = 0.45,
    dogma_cap: float = 0.995,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    bsz, k_dim = logits.shape
    probs = np.zeros((bsz, k_dim), dtype=np.float32)
    ent = np.zeros(bsz, dtype=np.float32)
    pause_flag = np.zeros(bsz, dtype=np.uint8)
    dogma_flag = np.zeros(bsz, dtype=np.uint8)
    log_k = math.log(max(2, k_dim))

    for b in range(bsz):
        u = max(0.0, min(1.0, float(uncertainty[b])))
        s = max(0.0, min(1.0, float(stakes[b])))
        t = 1.0 + alpha * u
        row = [float(logits[b, j]) / t for j in range(k_dim)]
        mx = max(row)
        ex = [math.exp(v - mx) for v in row]
        sm = sum(ex)
        h = 0.0
        pmax = 0.0
        for j in range(k_dim):
            p = ex[j] / sm
            probs[b, j] = p
            if p > pmax:
                pmax = p
            pc = 1e-7 if p < 1e-7 else (1.0 if p > 1.0 else p)
            h -= p * math.log(pc)
        en = h / log_k
        ent[b] = en
        if en >= pause_entropy_threshold or (s * u) >= pause_risk_threshold:
            pause_flag[b] = 1
        if pmax > dogma_cap:
            dogma_flag[b] = 1

    return probs, ent, pause_flag, dogma_flag


def benchmark_inside_v103_antidogma_speedup(seed: int = 103) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    bsz, k_dim = 256, 32
    lg = rng.normal(0.0, 2.0, size=(bsz, k_dim)).astype(np.float32)
    unc = rng.uniform(0.0, 1.0, size=(bsz,)).astype(np.float32)
    stk = rng.uniform(0.0, 1.0, size=(bsz,)).astype(np.float32)

    t0 = time.perf_counter()
    pn, en, fn, dn = _naive_antidogma_sacred_pause_kernel(lg, unc, stk)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    pf, ef, ff, df = fast_antidogma_sacred_pause_kernel(lg, unc, stk)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = max(
        float(np.max(np.abs(pn - pf))),
        float(np.max(np.abs(en - ef))),
        float(np.max(np.abs(fn.astype(np.float32) - ff.astype(np.float32)))),
        float(np.max(np.abs(dn.astype(np.float32) - df.astype(np.float32)))),
    )
    return {
        "author_stream": "INSIDE",
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
        "mean_entropy": round(float(np.mean(ef)), 6),
    }


class TestInsideV103AntiDogmaSacredPauseKernel(unittest.TestCase):
    def test_antidogma_parity_and_speedup(self) -> None:
        res = benchmark_inside_v103_antidogma_speedup(seed=103)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)

    def test_sacred_pause_and_dogma_detection_invariants(self) -> None:
        lg = np.array([
            [3.2, 0.2, -0.3, 0.1],    # calibrated confident, low risk
            [0.4, 0.35, 0.3, 0.25],   # high entropy + high stakes -> sacred pause ◦
            [20.0, 0.0, 0.0, 0.0],    # extreme dogmatic spike -> dogma_flag = 1
        ], dtype=np.float32)
        unc = np.array([0.1, 0.85, 0.0], dtype=np.float32)
        stk = np.array([0.2, 0.80, 0.1], dtype=np.float32)
        probs, _ent, pause, dogma = fast_antidogma_sacred_pause_kernel(lg, unc, stk)
        self.assertEqual(int(pause[0]), 0)
        self.assertEqual(int(dogma[0]), 0)
        self.assertEqual(int(pause[1]), 1)
        self.assertEqual(int(dogma[2]), 1)
        self.assertTrue(np.allclose(np.sum(probs, axis=1), 1.0, atol=1e-5))


if __name__ == "__main__":
    unittest.main(verbosity=2)
