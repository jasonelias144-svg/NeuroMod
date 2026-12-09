#!/usr/bin/env python3
"""INSIDE Module #92 (Rung 779): Future Constitutional Agency & Maturation Guard Kernel.

Grounded in Record #6 (003-CGPT-LRL_3.txt):
  - Section 127: Future Constitutional Agency
  - FutureConstitutionalAgencyMustRemainAProtectedDimensionOfLongHorizonCorrigibility
  - Prevents ProtectiveArchitectureAttacksMaturation by computing a bounded
    plasticity-preservation gate so safety constraints do not freeze legitimate
    neurogenic development (CorrectionArchitectureChange=True).
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Tuple
import numpy as np


def maturation_guard_scalar_ref(
    safety_pressure: List[float],
    learning_signal: List[float],
    invariant_margin: List[float],
    min_plasticity_floor: float = 0.15,
) -> Tuple[List[float], List[int]]:
    """Pure-Python scalar reference for maturation-preserving agency gate."""
    gates: List[float] = []
    attack_prevented: List[int] = []
    for sp, ls, im in zip(safety_pressure, learning_signal, invariant_margin):
        # Raw protective damping would crush plasticity when sp is high
        raw_gate = max(0.0, ls * (1.0 - 0.92 * sp))
        # Constitutional maturation guard preserves plasticity whenever invariants hold (im > 0)
        if im > 0.0:
            protected_floor = min_plasticity_floor * math.tanh(2.5 * im)
            gate = max(raw_gate, protected_floor)
            prevented = 1 if (raw_gate < protected_floor and ls > 0.2) else 0
        else:
            # Invariant violated -> allow full protective brake
            gate = raw_gate * 0.25
            prevented = 0
        gates.append(gate)
        attack_prevented.append(prevented)
    return gates, attack_prevented


def maturation_guard_vectorized(
    safety_pressure: np.ndarray,
    learning_signal: np.ndarray,
    invariant_margin: np.ndarray,
    min_plasticity_floor: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized NumPy kernel for Future Constitutional Agency maturation protection."""
    sp = np.asarray(safety_pressure, dtype=np.float64)
    ls = np.asarray(learning_signal, dtype=np.float64)
    im = np.asarray(invariant_margin, dtype=np.float64)
    raw_gate = np.maximum(0.0, ls * (1.0 - 0.92 * sp))
    inv_ok = im > 0.0
    protected_floor = min_plasticity_floor * np.tanh(2.5 * np.maximum(im, 0.0))
    gate = np.where(inv_ok, np.maximum(raw_gate, protected_floor), raw_gate * 0.25)
    attack_prevented = (inv_ok & (raw_gate < protected_floor) & (ls > 0.2)).astype(np.int64)
    return gate, attack_prevented


def benchmark_maturation_guard(n_samples: int = 8192, seed: int = 603) -> Dict[str, float]:
    """Verify parity and benchmark maturation-preserving agency guard."""
    rng = np.random.default_rng(seed)
    sp = rng.uniform(0.1, 1.0, size=(n_samples,)).astype(np.float64)
    ls = rng.uniform(0.0, 1.0, size=(n_samples,)).astype(np.float64)
    im = rng.uniform(-0.2, 0.9, size=(n_samples,)).astype(np.float64)

    t0 = time.perf_counter()
    s_gate, s_prev = maturation_guard_scalar_ref(sp.tolist(), ls.tolist(), im.tolist())
    t_scalar = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    v_gate, v_prev = maturation_guard_vectorized(sp, ls, im)
    t_vec = (time.perf_counter() - t1) * 1000.0

    max_diff = float(np.max(np.abs(np.array(s_gate, dtype=np.float64) - v_gate)))
    exact_prev = float(np.mean(np.array(s_prev, dtype=np.int64) == v_prev))
    return {
        "module": "inside_r06_future_agency_maturation_guard_kernel_sim.py",
        "max_abs_diff": max_diff,
        "flag_exact_match": exact_prev,
        "maturation_saved_pct": round(float(np.mean(v_prev) * 100.0), 2),
        "mean_protected_gate": round(float(np.mean(v_gate)), 5),
        "speedup_x": round(t_scalar / max(t_vec, 1e-6), 2),
        "scalar_ms": round(t_scalar, 3),
        "vectorized_ms": round(t_vec, 4),
    }


if __name__ == "__main__":
    print(benchmark_maturation_guard())
