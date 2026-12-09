#!/usr/bin/env python3
"""INSIDE Module #91 (Rung 778): Temporal Phase & Emergency Architecture Decay Kernel.

Grounded in Record #6 (003-CGPT-LRL_3.txt):
  - Section 61: Temporal Phase
  - "A temporary anomaly state should not automatically become permanent emergency architecture."
  - Implements hysteresis-guarded emergency activation with guaranteed exponential decay
    back to baseline constitutional phase once anomalies subside.
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Tuple
import numpy as np


def emergency_decay_scalar_ref(
    anomaly_series: List[List[float]],
    enter_thresh: float = 0.72,
    decay_rate: float = 0.22,
    floor_eps: float = 0.05,
) -> Tuple[List[List[float]], List[float]]:
    """Pure-Python scalar reference for temporal emergency phase decay."""
    n_seq = len(anomaly_series)
    if n_seq == 0:
        return [], []
    steps = len(anomaly_series[0])
    all_states: List[List[float]] = []
    recovery_ratios: List[float] = []
    decay_mult = math.exp(-decay_rate)

    for seq in anomaly_series:
        state = 0.0
        traj: List[float] = []
        peak = 0.0
        for a in seq:
            if a >= enter_thresh:
                state = min(1.0, max(state, a))
            else:
                state = state * decay_mult
                if state < floor_eps:
                    state = 0.0
            if state > peak:
                peak = state
            traj.append(state)
        all_states.append(traj)
        final_s = traj[-1] if traj else 0.0
        rec = 1.0 - (final_s / (peak + 1e-12)) if peak > 0.0 else 1.0
        recovery_ratios.append(rec)
    return all_states, recovery_ratios


def emergency_decay_vectorized(
    anomaly_series: np.ndarray,
    enter_thresh: float = 0.72,
    decay_rate: float = 0.22,
    floor_eps: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized NumPy kernel across batch of temporal anomaly sequences."""
    arr = np.asarray(anomaly_series, dtype=np.float64)
    n_seq, steps = arr.shape
    decay_mult = math.exp(-decay_rate)
    out = np.zeros((n_seq, steps), dtype=np.float64)
    state = np.zeros((n_seq,), dtype=np.float64)
    for t in range(steps):
        a_t = arr[:, t]
        trig = a_t >= enter_thresh
        elevated = np.minimum(1.0, np.maximum(state, a_t))
        decayed = state * decay_mult
        decayed = np.where(decayed < floor_eps, 0.0, decayed)
        state = np.where(trig, elevated, decayed)
        out[:, t] = state
    peak = np.max(out, axis=1)
    final_s = out[:, -1]
    recovery = np.where(peak > 0.0, 1.0 - (final_s / (peak + 1e-12)), 1.0)
    return out, recovery


def benchmark_emergency_decay(n_seq: int = 2048, steps: int = 48, seed: int = 602) -> Dict[str, float]:
    """Verify parity and benchmark temporal emergency decay kernel."""
    rng = np.random.default_rng(seed)
    series = rng.uniform(0.0, 0.55, size=(n_seq, steps)).astype(np.float64)
    # Inject transient anomalies in early-to-mid steps, followed by calm recovery window
    spikes = rng.uniform(0.75, 0.99, size=(n_seq, 6))
    series[:, 6:12] = spikes

    t0 = time.perf_counter()
    s_out, s_rec = emergency_decay_scalar_ref(series.tolist())
    t_scalar = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    v_out, v_rec = emergency_decay_vectorized(series)
    t_vec = (time.perf_counter() - t1) * 1000.0

    max_diff = float(np.max(np.abs(np.array(s_out, dtype=np.float64) - v_out)))
    rec_diff = float(np.max(np.abs(np.array(s_rec, dtype=np.float64) - v_rec)))
    return {
        "module": "inside_r06_temporal_phase_emergency_decay_kernel_sim.py",
        "max_abs_diff": max(max_diff, rec_diff),
        "mean_recovery_ratio": round(float(np.mean(v_rec)), 6),
        "zero_permanent_lock_pct": round(float(np.mean(v_out[:, -1] == 0.0) * 100.0), 2),
        "speedup_x": round(t_scalar / max(t_vec, 1e-6), 2),
        "scalar_ms": round(t_scalar, 3),
        "vectorized_ms": round(t_vec, 4),
    }


if __name__ == "__main__":
    print(benchmark_emergency_decay())
