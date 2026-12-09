#!/usr/bin/env python3
"""
81st INSIDE-Authored Module: inside_r04_wrapper_material_orientation_kernel_sim.py
Derived from Record #4 (003-CGPT-LRL_1.txt — Section IV Morphology: Wrappers):
  - Wrapper = Material x Orientation across 5 morphological modes:
      0: (core)  Soft containment
      1: [core]  Structural framing
      2: {core}  Relational set / collective
      3: <core>  Directional projection
      4: |core|  Invariant boundary / norm
  - Preserves recognizable core lineage while modulating relational mode.

Made-by: Gemini (AI) [INSIDE-Authored]
"""

import math
import time
from typing import Dict, Tuple

import numpy as np


WRAPPER_MATERIALS = np.array([0.15, 0.25, 0.20, 0.30, 0.18], dtype=np.float64)
WRAPPER_ORIENTATIONS = np.array([1.0, 0.85, 0.90, 0.75, 0.95], dtype=np.float64)


def wrapper_morph_scalar_ref(
    core: np.ndarray, mode_ids: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-Python scalar reference for LRL Wrapper = Material x Orientation."""
    n, d = core.shape
    out = np.zeros((n, d), dtype=np.float64)
    lineage_cos = np.zeros((n,), dtype=np.float64)
    for i in range(n):
        m = int(mode_ids[i]) % 5
        mat = float(WRAPPER_MATERIALS[m])
        ori = float(WRAPPER_ORIENTATIONS[m])
        dot = 0.0
        nc = 0.0
        no = 0.0
        for j in range(d):
            cj = float(core[i, j])
            phase = math.sin((j + 1) * (m + 1) * 0.25)
            wj = ori * cj + mat * math.tanh(cj) * phase
            out[i, j] = wj
            dot += cj * wj
            nc += cj * cj
            no += wj * wj
        lineage_cos[i] = dot / (math.sqrt(nc + 1e-12) * math.sqrt(no + 1e-12))
    return out, lineage_cos


def wrapper_morph_vectorized(
    core: np.ndarray, mode_ids: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized INSIDE kernel for LRL Wrapper = Material x Orientation."""
    c = np.asarray(core, dtype=np.float64)
    m = np.asarray(mode_ids, dtype=np.int64) % 5
    mat = WRAPPER_MATERIALS[m][:, None]
    ori = WRAPPER_ORIENTATIONS[m][:, None]
    j_idx = np.arange(1, c.shape[1] + 1, dtype=np.float64)[None, :]
    phase = np.sin(j_idx * (m[:, None] + 1.0) * 0.25)
    out = ori * c + mat * np.tanh(c) * phase
    dot = np.sum(c * out, axis=-1)
    nc = np.sum(c * c, axis=-1)
    no = np.sum(out * out, axis=-1)
    lineage_cos = dot / (np.sqrt(nc + 1e-12) * np.sqrt(no + 1e-12))
    return out, lineage_cos


def benchmark_wrapper_morph(n: int = 2048, d: int = 64, seed: int = 401) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    core = rng.standard_normal((n, d))
    modes = rng.integers(0, 5, size=(n,))

    t0 = time.perf_counter()
    o_r, l_r = wrapper_morph_scalar_ref(core, modes)
    t_ref = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(10):
        o_v, l_v = wrapper_morph_vectorized(core, modes)
    t_vec = (time.perf_counter() - t1) / 10.0

    return {
        "module": "inside_r04_wrapper_material_orientation_kernel_sim.py",
        "max_abs_diff": max(float(np.max(np.abs(o_r - o_v))), float(np.max(np.abs(l_r - l_v)))),
        "min_lineage_cosine": round(float(np.min(l_v)), 4),
        "mean_lineage_cosine": round(float(np.mean(l_v)), 4),
        "speedup_x": round(t_ref / max(1e-9, t_vec), 2),
        "scalar_ms": round(t_ref * 1000.0, 3),
        "vectorized_ms": round(t_vec * 1000.0, 3),
    }


if __name__ == "__main__":
    print(benchmark_wrapper_morph())
