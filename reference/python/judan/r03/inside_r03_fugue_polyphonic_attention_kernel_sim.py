#!/usr/bin/env python3
"""
79th INSIDE-Authored Module: inside_r03_fugue_polyphonic_attention_kernel_sim.py
Derived from Record #3 (003-CGPT-LRL_0.txt — Fugue / Polyphonic Theme & Counter-Theme):
  - Combines a primary voice (theme), a phase-shifted counter-theme (subject in stretto),
    and an inverted harmonic resolution voice, preserving energy balance across voices
    (applicable to multi-expert top-k superposition in Sparse MoE layers).

Made-by: Gemini (AI) [INSIDE-Authored]
"""

import math
import time
from typing import Dict, Tuple

import numpy as np


def fugue_polyphony_scalar_ref(
    theme: np.ndarray, delay: int = 2, counter_weight: float = 0.5, inv_weight: float = 0.25
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-Python scalar reference for 3-voice Fugue polyphonic superposition."""
    b, t, d = theme.shape
    out = np.zeros((b, t, d), dtype=np.float64)
    voice_energy = np.zeros((b,), dtype=np.float64)
    norm_w = 1.0 + counter_weight + inv_weight
    for bi in range(b):
        en = 0.0
        for ti in range(t):
            src_t = max(0, ti - delay)
            for di in range(d):
                v1 = float(theme[bi, ti, di])
                v2 = float(theme[bi, src_t, di])
                v3 = -math.tanh(float(theme[bi, ti, d - 1 - di]))
                val = (v1 + counter_weight * v2 + inv_weight * v3) / norm_w
                out[bi, ti, di] = val
                en += val * val
        voice_energy[bi] = math.sqrt(en / (t * d))
    return out, voice_energy


def fugue_polyphony_vectorized(
    theme: np.ndarray, delay: int = 2, counter_weight: float = 0.5, inv_weight: float = 0.25
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized INSIDE kernel for 3-voice Fugue polyphonic superposition."""
    x = np.asarray(theme, dtype=np.float64)
    b, t, d = x.shape
    idx = np.maximum(0, np.arange(t) - delay)
    v2 = x[:, idx, :]
    v3 = -np.tanh(x[:, :, ::-1])
    norm_w = 1.0 + counter_weight + inv_weight
    out = (x + counter_weight * v2 + inv_weight * v3) / norm_w
    voice_energy = np.sqrt(np.mean(out * out, axis=(1, 2)))
    return out, voice_energy


def benchmark_fugue_polyphony(b: int = 32, t: int = 16, d: int = 64, seed: int = 303) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    theme = rng.standard_normal((b, t, d))

    t0 = time.perf_counter()
    o_r, e_r = fugue_polyphony_scalar_ref(theme)
    t_ref = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(10):
        o_v, e_v = fugue_polyphony_vectorized(theme)
    t_vec = (time.perf_counter() - t1) / 10.0

    return {
        "module": "inside_r03_fugue_polyphonic_attention_kernel_sim.py",
        "max_abs_diff": max(float(np.max(np.abs(o_r - o_v))), float(np.max(np.abs(e_r - e_v)))),
        "mean_voice_rms": round(float(np.mean(e_v)), 4),
        "speedup_x": round(t_ref / max(1e-9, t_vec), 2),
        "scalar_ms": round(t_ref * 1000.0, 3),
        "vectorized_ms": round(t_vec * 1000.0, 3),
    }


if __name__ == "__main__":
    print(benchmark_fugue_polyphony())
