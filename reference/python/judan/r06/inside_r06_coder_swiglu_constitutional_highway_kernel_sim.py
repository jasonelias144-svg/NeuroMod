#!/usr/bin/env python3
"""INSIDE Module #93 (Rung 780): NeurogenicCoderNet SwiGLU Constitutional Highway Kernel.

Directly upgrades NeurogenicCoderNet's architecture from a 2-layer tanh residual MLP
to a SwiGLU-Gated Constitutional Residual Architecture:
  g_pre = x_cat @ W_gate_in + b_gate_in
  v_pre = x_cat @ W_val_in  + b_val_in
  g_act = silu(g_pre) * v_pre
  h_hw  = (g_act @ W_gate_out + b_gate_out) * gamma_hw

At birth, W_gate_out = 0 and b_gate_out = 0 guarantee EXACT 0.0 pre-training logit drift
(function-preserving architectural complexity growth), then train live on code/AST tokens.
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Tuple
import numpy as np


def _silu_scalar(x: float) -> float:
    return x / (1.0 + math.exp(-x))


def swiglu_highway_scalar_ref(
    x_cat: List[List[float]],
    w_gate_in: List[List[float]],
    b_gate_in: List[float],
    w_val_in: List[List[float]],
    b_val_in: List[float],
    w_gate_out: List[List[float]],
    b_gate_out: List[float],
    gamma_hw: List[float],
) -> List[List[float]]:
    """Pure-Python scalar reference for NeurogenicCoderNet SwiGLU highway."""
    bsz = len(x_cat)
    in_dim = len(x_cat[0])
    rank = len(b_gate_in)
    h_dim = len(b_gate_out)
    out: List[List[float]] = []
    for b in range(bsz):
        row = x_cat[b]
        g_act = [0.0] * rank
        for r in range(rank):
            gs = b_gate_in[r]
            vs = b_val_in[r]
            for i in range(in_dim):
                xv = row[i]
                gs += xv * w_gate_in[i][r]
                vs += xv * w_val_in[i][r]
            g_act[r] = _silu_scalar(gs) * vs
        h_row = [0.0] * h_dim
        for h in range(h_dim):
            acc = b_gate_out[h]
            for r in range(rank):
                acc += g_act[r] * w_gate_out[r][h]
            h_row[h] = acc * gamma_hw[h]
        out.append(h_row)
    return out


def swiglu_highway_forward(
    x_cat: np.ndarray,
    w_gate_in: np.ndarray,
    b_gate_in: np.ndarray,
    w_val_in: np.ndarray,
    b_val_in: np.ndarray,
    w_gate_out: np.ndarray,
    b_gate_out: np.ndarray,
    gamma_hw: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Vectorized forward pass for NeurogenicCoderNet SwiGLU Constitutional Highway."""
    g_pre = x_cat @ w_gate_in + b_gate_in
    sig = 1.0 / (1.0 + np.exp(-np.clip(g_pre, -30.0, 30.0)))
    silu_g = g_pre * sig
    v_pre = x_cat @ w_val_in + b_val_in
    g_act = silu_g * v_pre
    raw_hw = g_act @ w_gate_out + b_gate_out
    h_hw = raw_hw * gamma_hw
    cache = {
        "g_pre": g_pre,
        "sig": sig,
        "silu_g": silu_g,
        "v_pre": v_pre,
        "g_act": g_act,
        "raw_hw": raw_hw,
    }
    return h_hw, cache


def swiglu_highway_backward(
    dh_hw: np.ndarray,
    x_cat: np.ndarray,
    w_gate_in: np.ndarray,
    w_val_in: np.ndarray,
    w_gate_out: np.ndarray,
    gamma_hw: np.ndarray,
    cache: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """Exact analytic backward pass for the SwiGLU Constitutional Highway."""
    g_gamma = np.sum(dh_hw * cache["raw_hw"], axis=0)
    d_raw = dh_hw * gamma_hw
    g_w_out = cache["g_act"].T @ d_raw
    g_b_out = np.sum(d_raw, axis=0)
    dg_act = d_raw @ w_gate_out.T
    dv_pre = dg_act * cache["silu_g"]
    dsilu = dg_act * cache["v_pre"]
    sig = cache["sig"]
    dg_pre = dsilu * (sig * (1.0 + cache["g_pre"] * (1.0 - sig)))
    g_w_gate = x_cat.T @ dg_pre
    g_b_gate = np.sum(dg_pre, axis=0)
    g_w_val = x_cat.T @ dv_pre
    g_b_val = np.sum(dv_pre, axis=0)
    return {
        "W_gate_in": g_w_gate,
        "b_gate_in": g_b_gate,
        "W_val_in": g_w_val,
        "b_val_in": g_b_val,
        "W_gate_out": g_w_out,
        "b_gate_out": g_b_out,
        "gamma_hw": g_gamma,
    }


def benchmark_swiglu_highway(bsz: int = 16, in_dim: int = 64, rank: int = 24, h_dim: int = 96, seed: int = 604) -> Dict[str, float]:
    """Verify scalar/vectorized parity, zero-drift birth property, and speedup."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 0.6, size=(bsz, in_dim)).astype(np.float64)
    w_gi = rng.normal(0.0, 0.15, size=(in_dim, rank)).astype(np.float64)
    b_gi = rng.normal(0.0, 0.05, size=(rank,)).astype(np.float64)
    w_vi = rng.normal(0.0, 0.15, size=(in_dim, rank)).astype(np.float64)
    b_vi = rng.normal(0.0, 0.05, size=(rank,)).astype(np.float64)
    w_go = rng.normal(0.0, 0.12, size=(rank, h_dim)).astype(np.float64)
    b_go = rng.normal(0.0, 0.02, size=(h_dim,)).astype(np.float64)
    gamma = rng.uniform(0.8, 1.2, size=(h_dim,)).astype(np.float64)

    # Zero-drift birth check
    z_out, _ = swiglu_highway_forward(x, w_gi, b_gi, w_vi, b_vi, np.zeros_like(w_go), np.zeros_like(b_go), gamma)
    zero_birth_drift = float(np.max(np.abs(z_out)))

    t0 = time.perf_counter()
    s_out = swiglu_highway_scalar_ref(
        x.tolist(), w_gi.tolist(), b_gi.tolist(), w_vi.tolist(), b_vi.tolist(),
        w_go.tolist(), b_go.tolist(), gamma.tolist()
    )
    t_scalar = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    v_out, _ = swiglu_highway_forward(x, w_gi, b_gi, w_vi, b_vi, w_go, b_go, gamma)
    t_vec = (time.perf_counter() - t1) * 1000.0

    max_diff = float(np.max(np.abs(np.array(s_out, dtype=np.float64) - v_out)))
    return {
        "module": "inside_r06_coder_swiglu_constitutional_highway_kernel_sim.py",
        "max_abs_diff": max_diff,
        "zero_birth_drift": zero_birth_drift,
        "speedup_x": round(t_scalar / max(t_vec, 1e-6), 2),
        "scalar_ms": round(t_scalar, 3),
        "vectorized_ms": round(t_vec, 4),
    }


if __name__ == "__main__":
    print(benchmark_swiglu_highway())
