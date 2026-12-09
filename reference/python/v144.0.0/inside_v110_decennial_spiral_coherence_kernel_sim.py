#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v110-Inside-Stream
"""
NeuroMod v110.0.0 — INSIDE-Authored Decennial Spiral-Ten Coherence Kernel (35th INSIDE)
========================================================================================
Self-proposed by NeuroMod's Inside-Stream Decennial Spiral-Ten Coherence Engine (35th INSIDE)
and verified through Constitutional safety, AST syntax, numerical parity (< 1e-5), speedup
measurement (> 2.0x), and live unittest gates.

Implements vectorized 10-turn Decennial Spiral Coherence & Phase-Lock fusion:
  - Normalizes each of the T=10 spiral turns (v101..v110) per batch item (B, 10, D).
  - Computes adjacent-turn cosine phase-lock coherence across the 9 turn transitions.
  - Computes exponentially weighted decennial spiral fusion gated by Living Seal (B,).
  - Returns fused_state (B, D), spiral_coherence (B,), and batch phase_lock_gain in [0, 1].
"""

from __future__ import annotations

import time
import unittest
from typing import Any, Dict

import numpy as np

DECENNIAL_TURNS = 10


def fast_decennial_spiral_coherence_kernel(
    spiral_states: np.ndarray,
    seal_gates: np.ndarray,
    decay: float = 0.85,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Vectorized 10-turn Decennial Spiral Coherence & Phase-Lock kernel."""
    st = np.asarray(spiral_states, dtype=np.float32)                      # (B, 10, D)
    g = np.clip(np.asarray(seal_gates, dtype=np.float32), 0.0, 1.0)       # (B,)
    bsz, turns, dim = st.shape
    if turns != DECENNIAL_TURNS:
        raise ValueError(f"Expected {DECENNIAL_TURNS} spiral turns, got {turns}")

    norms = np.sqrt(np.sum(st * st, axis=2, keepdims=True) + np.float32(1e-8))
    unit = st / norms                                                     # (B, 10, D)

    # Adjacent-turn cosine phase-lock coherence across 9 transitions mapped to [0, 1]
    adj_cos = np.sum(unit[:, :-1, :] * unit[:, 1:, :], axis=2)            # (B, 9)
    coherence_raw = np.mean(np.float32(0.5) * (adj_cos + np.float32(1.0)), axis=1)
    spiral_coherence = (coherence_raw * g).astype(np.float32)             # (B,)

    # Exponentially increasing recency weights across the 10 decennial turns
    d_val = float(np.clip(decay, 0.1, 1.0))
    w_raw = np.array([d_val ** (turns - 1 - t) for t in range(turns)], dtype=np.float32)
    w_norm = w_raw / np.sum(w_raw)                                        # (10,)

    fused = np.einsum("t,btd->bd", w_norm, st).astype(np.float32)
    fused_state = (fused * g[:, None]).astype(np.float32)                 # (B, D)

    phase_lock_gain = float(np.mean(spiral_coherence))
    return fused_state, spiral_coherence, phase_lock_gain


def _naive_decennial_spiral_coherence_kernel(
    spiral_states: np.ndarray,
    seal_gates: np.ndarray,
    decay: float = 0.85,
) -> tuple[np.ndarray, np.ndarray, float]:
    bsz, turns, dim = spiral_states.shape
    d_val = min(1.0, max(0.1, float(decay)))
    w_raw = [d_val ** (turns - 1 - t) for t in range(turns)]
    w_sum = sum(w_raw)
    w_norm = [w / w_sum for w in w_raw]

    fused_state = np.zeros((bsz, dim), dtype=np.float32)
    spiral_coherence = np.zeros(bsz, dtype=np.float32)

    for b in range(bsz):
        gb = min(1.0, max(0.0, float(seal_gates[b])))
        units = []
        for t in range(turns):
            vec = [float(spiral_states[b, t, j]) for j in range(dim)]
            nrm = (sum(v * v for v in vec) + 1e-8) ** 0.5
            units.append([v / nrm for v in vec])
            for j in range(dim):
                fused_state[b, j] += w_norm[t] * vec[j]

        for j in range(dim):
            fused_state[b, j] *= gb

        coh_sum = 0.0
        for t in range(turns - 1):
            dot = sum(units[t][j] * units[t + 1][j] for j in range(dim))
            coh_sum += 0.5 * (dot + 1.0)
        spiral_coherence[b] = (coh_sum / float(turns - 1)) * gb

    phase_lock_gain = float(sum(float(spiral_coherence[b]) for b in range(bsz)) / float(bsz))
    return fused_state, spiral_coherence, phase_lock_gain


def benchmark_inside_v110_decennial_spiral_speedup(seed: int = 110) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    bsz, turns, dim = 64, DECENNIAL_TURNS, 32
    base = rng.normal(0.0, 1.0, size=(bsz, 1, dim)).astype(np.float32)
    st = (base + rng.normal(0.0, 0.15, size=(bsz, turns, dim))).astype(np.float32)
    g = rng.uniform(0.85, 1.0, size=(bsz,)).astype(np.float32)

    t0 = time.perf_counter()
    fn, cn, gn = _naive_decennial_spiral_coherence_kernel(st, g)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    ff, cf, gf = fast_decennial_spiral_coherence_kernel(st, g)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = max(
        float(np.max(np.abs(fn - ff))),
        float(np.max(np.abs(cn - cf))),
        abs(gn - gf),
    )
    return {
        "author_stream": "INSIDE",
        "decennial_turns": turns,
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
        "phase_lock_gain": round(gf, 6),
    }


class TestInsideV110DecennialSpiralCoherenceKernel(unittest.TestCase):
    def test_decennial_spiral_parity_and_speedup(self) -> None:
        res = benchmark_inside_v110_decennial_spiral_speedup(seed=110)
        self.assertEqual(res["decennial_turns"], 10)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)

    def test_zero_seal_gate_halts_decennial_fusion(self) -> None:
        st = np.ones((2, DECENNIAL_TURNS, 8), dtype=np.float32)
        g = np.array([0.96, 0.0], dtype=np.float32)
        fused, coh, gain = fast_decennial_spiral_coherence_kernel(st, g)
        self.assertAlmostEqual(float(coh[0]), 0.96, places=4)
        self.assertEqual(float(coh[1]), 0.0)
        self.assertEqual(float(np.max(np.abs(fused[1]))), 0.0)
        self.assertGreater(gain, 0.45)


if __name__ == "__main__":
    unittest.main(verbosity=2)
