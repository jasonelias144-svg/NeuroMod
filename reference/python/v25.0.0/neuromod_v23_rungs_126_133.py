#!/usr/bin/env python3
"""
NeuroMod v23.0.0 — Zero-Dependency Reference Implementation & Capstone Certification Harness
Covers Rungs 126–130 + Rung 133:
  - Rung 126: Benna-Fusi Multi-Timescale Synaptic Cascades & Homeostatic Plasticity
  - Rung 127: Evolving Interface Adapters & Exact Representation Revision (W' = W P^{-1})
  - Rung 128: Wake-Sleep Library Compression & MDL Macro-Operator Abstraction
  - Rung 129: Intrinsic Empowerment & Controllability Frontier (E_H = max I(A; O_H))
  - Rung 130: Asymmetric Multi-Agent Developmental Clocks & Spontaneous Role Specialization
  - Rung 133: Closed-Loop Self-Certification & Cryptographic Release Manifest (v23.0.0 Capstone)

Standard library only. Self-contained; optionally verifies sibling Rung 112–124 suites if present.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import subprocess
import sys
from collections import Counter
from typing import Any, Dict, List, Tuple


# =============================================================================
# Rung 126: Benna-Fusi Multi-Timescale Synaptic Cascades & Homeostatic Scaling
# =============================================================================

class BennaFusiSynapse:
    """
    M-beaker Benna-Fusi synaptic cascade:
      u[0] is the visible synaptic efficacy; u[1..M-1] are deeper hidden biochemical stores
      with exponentially growing capacities C_k = 2^k and decaying conductances g_k = g0 * 2^{-k}.
    """

    def __init__(self, levels: int = 4, g0: float = 0.25) -> None:
        self.levels = levels
        self.u = [0.0] * levels
        self.C = [float(2 ** k) for k in range(levels)]
        self.g = [g0 * (0.5 ** k) for k in range(levels - 1)]

    @property
    def weight(self) -> float:
        return self.u[0]

    def update(self, delta_fast: float, dt: float = 0.5) -> float:
        du = [0.0] * self.levels
        du[0] += delta_fast / self.C[0]
        for k in range(self.levels - 1):
            flux = self.g[k] * (self.u[k] - self.u[k + 1])
            du[k] -= flux / self.C[k]
            du[k + 1] += flux / self.C[k + 1]
        for k in range(self.levels):
            self.u[k] += dt * du[k]
        return self.u[0]


def homeostatic_regulate(activations: List[float], target_rate: float = 0.50, beta: float = 0.15) -> Tuple[float, float]:
    """Adjust multiplicative gain gamma so mean sigmoid activation converges to target_rate."""
    gamma = 0.1
    mean_rho = 0.0
    for _ in range(80):
        rhos = [1.0 / (1.0 + math.exp(-gamma * a)) for a in activations]
        mean_rho = sum(rhos) / len(rhos)
        gamma += beta * (target_rate - mean_rho)
    return gamma, mean_rho


# =============================================================================
# Rung 127: Evolving Interface Adapters & Representation Revision (W' = W P^{-1})
# =============================================================================

def mat_mul(A: List[List[float]], B: List[List[float]]) -> List[List[float]]:
    rows, inner, cols = len(A), len(B), len(B[0])
    return [
        [sum(A[i][k] * B[k][j] for k in range(inner)) for j in range(cols)]
        for i in range(rows)
    ]


def mat_vec(A: List[List[float]], v: List[float]) -> List[float]:
    return [sum(A[i][j] * v[j] for j in range(len(v))) for i in range(len(A))]


def mat_inv(M: List[List[float]]) -> List[List[float]]:
    """Exact Gauss-Jordan matrix inversion with partial pivoting (zero-dependency)."""
    n = len(M)
    aug = [list(M[i]) + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            raise ValueError("Singular representation transform P")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        div = aug[col][col]
        aug[col] = [val / div for val in aug[col]]
        for r in range(n):
            if r != col:
                factor = aug[r][col]
                aug[r] = [aug[r][c] - factor * aug[col][c] for c in range(2 * n)]
    return [row[n:] for row in aug]


# =============================================================================
# Rung 128: Wake-Sleep Library Compression & MDL Macro-Operator Abstraction
# =============================================================================

def wake_sleep_mdl_compress(
    plan_traces: List[List[str]],
    vocab_size: int,
) -> Dict[str, Any]:
    """
    Mines frequent 2-step sub-DAG motifs from verified Wake plans and accepts a compiled
    macro-operator M_S if and only if two-part MDL (code length + library definition bits) strictly drops.
    """
    total_tokens = sum(len(tr) for tr in plan_traces)
    bits_per_op = math.log2(max(vocab_size, 2))
    mdl_before = total_tokens * bits_per_op

    # Count non-overlapping bigram occurrences across all traces
    counts: Counter[Tuple[str, str]] = Counter()
    for tr in plan_traces:
        i = 0
        while i < len(tr) - 1:
            pair = (tr[i], tr[i + 1])
            counts[pair] += 1
            i += 2

    if not counts:
        return {"accepted_macro": None, "mdl_before": mdl_before, "mdl_after": mdl_before, "delta_mdl": 0.0}

    best_pair, best_freq = counts.most_common(1)[0]
    # Cost of adding 1 new macro operator to the library:
    # 2 op symbols to define the macro + slight vocabulary expansion log2(V + 1)
    bits_per_op_new = math.log2(vocab_size + 1)
    new_total_tokens = total_tokens - best_freq
    def_cost_bits = 2.0 * bits_per_op + math.log2(max(total_tokens, 2))
    mdl_after = new_total_tokens * bits_per_op_new + def_cost_bits
    delta_mdl = mdl_after - mdl_before

    if delta_mdl < -1.0:
        return {
            "accepted_macro": list(best_pair),
            "macro_freq": best_freq,
            "mdl_before": round(mdl_before, 2),
            "mdl_after": round(mdl_after, 2),
            "delta_mdl": round(delta_mdl, 2),
            "mean_len_before": round(total_tokens / len(plan_traces), 2),
            "mean_len_after": round(new_total_tokens / len(plan_traces), 2),
        }
    return {
        "accepted_macro": None,
        "macro_freq": best_freq,
        "mdl_before": round(mdl_before, 2),
        "mdl_after": round(mdl_after, 2),
        "delta_mdl": round(delta_mdl, 2),
    }


# =============================================================================
# Rung 129: Intrinsic Empowerment & Controllability Frontier E_H = max I(A; O_H)
# =============================================================================

def estimate_empowerment_bits(
    room: str,
    n_rollouts: int = 800,
    seed: int = 0,
) -> float:
    """
    Empirical mutual information I(A; O_1 | room) under uniform action probes A in {0,1,2,3}:
      - 'workbench': deterministic 1-to-1 action->outcome channel (max controllability = 2.0 bits)
      - 'trap': absorbing irreversible state (all actions -> outcome 0, empowerment = 0.0 bits)
      - 'noisy_tv': outcome drawn uniformly independent of action (empowerment ~ 0.0 bits)
    """
    rng = random.Random(seed)
    joint: Counter[Tuple[int, int]] = Counter()
    p_a: Counter[int] = Counter()
    p_o: Counter[int] = Counter()

    for _ in range(n_rollouts):
        a = rng.randrange(4)
        if room == "workbench":
            o = a
        elif room == "trap":
            o = 0
        elif room == "noisy_tv":
            o = rng.randrange(4)
        else:
            raise ValueError(f"Unknown room: {room}")
        joint[(a, o)] += 1
        p_a[a] += 1
        p_o[o] += 1

    mi = 0.0
    n = float(n_rollouts)
    for (a, o), c in joint.items():
        p_ao = c / n
        mi += p_ao * math.log2(p_ao / ((p_a[a] / n) * (p_o[o] / n)))
    return max(0.0, mi)


# =============================================================================
# Rung 130: Asymmetric Multi-Agent Developmental Clocks & Role Specialization
# =============================================================================

def run_multiagent_coordination(
    half_life_1: float,
    half_life_2: float,
    episodes: int = 120,
    seeds: int = 20,
) -> float:
    """
    Two agents start with identical policy logits (0.0) and must coordinate on complementary
    roles (a1 != a2) with reward +1 if a1 != a2 else -1.
    Asymmetric developmental clocks (e.g. T1=16 vs T2=32) break symmetric oscillation
    and yield higher late-stage coordination than identical symmetric clocks.
    """
    late_hits = 0
    late_total = 0

    for s in range(seeds):
        rng = random.Random(300 + s)
        # Identical initial logits (0.0 -> p(role=1) = 0.5)
        theta1 = 0.0
        theta2 = 0.0
        c_boost = 4.0
        base_lr = 0.12

        for ep in range(episodes):
            # Plasticity window mu_k(t) = 1 + (c - 1) * exp(-ep / T_k)
            mu1 = 1.0 + (c_boost - 1.0) * math.exp(-ep / half_life_1)
            mu2 = 1.0 + (c_boost - 1.0) * math.exp(-ep / half_life_2)

            p1 = 1.0 / (1.0 + math.exp(-theta1))
            p2 = 1.0 / (1.0 + math.exp(-theta2))

            # Deterministic-mean or low-noise greedy choice to expose symmetric lockstep vs symmetry breaking
            a1 = 1 if rng.random() < p1 else 0
            a2 = 1 if rng.random() < p2 else 0
            r = 1.0 if a1 != a2 else -1.0

            if ep >= episodes - 30:
                late_total += 1
                if a1 != a2:
                    late_hits += 1

            # REINFORCE update scaled by each agent's developmental clock
            theta1 += base_lr * mu1 * r * (a1 - p1)
            theta2 += base_lr * mu2 * r * (a2 - p2)
            # Clip to prevent overflow
            theta1 = max(-6.0, min(6.0, theta1))
            theta2 = max(-6.0, min(6.0, theta2))

    return late_hits / float(late_total)


# =============================================================================
# Verification Gates (Rungs 126–130 + Rung 133 Capstone)
# =============================================================================

def verify_rung_126() -> Dict[str, Any]:
    rng = random.Random(126)
    bf = BennaFusiSynapse(levels=4, g0=0.40)
    # Single-timescale bounded plastic baseline (no deep biochemical cascade)
    single_w = 0.0

    # Phase 1: Sustained consolidation of positive memory (+1.0 for 50 steps)
    for _ in range(50):
        bf.update(+1.0, dt=0.5)
        single_w = max(-2.0, min(2.0, single_w + 0.5 * 1.0))

    # Phase 2: Brief, intense opposing interference (-1.5 for 18 steps)
    # Flips both visible weights negative, while Benna-Fusi preserves deep positive store
    for _ in range(18):
        bf.update(-1.5, dt=0.5)
        single_w = max(-2.0, min(2.0, single_w + 0.5 * (-1.5)))
    bf_mid_interference = bf.weight

    # Phase 3: Neutral relaxation (0.0 input) — Benna-Fusi rebounds positive from deep stores
    for _ in range(50):
        bf.update(0.0, dt=0.5)

    bf_rebound_weight = bf.weight

    # Homeostatic activation-rate regulation check
    activations = [rng.uniform(-2.0, 4.0) for _ in range(50)]
    _, mean_rho = homeostatic_regulate(activations, target_rate=0.50)

    passed = (
        bf_mid_interference < 0.0
        and bf_rebound_weight > 0.5
        and single_w <= -1.5
        and abs(mean_rho - 0.50) < 0.02
    )
    return {
        "passed": passed,
        "benna_fusi_mid_interference_weight": round(bf_mid_interference, 4),
        "benna_fusi_rebound_weight": round(bf_rebound_weight, 4),
        "single_timescale_weight": round(single_w, 4),
        "homeostatic_mean_rate": round(mean_rho, 4),
    }


def verify_rung_127() -> Dict[str, Any]:
    rng = random.Random(127)
    # Downstream consumer W (2x3) and invertible representation revision P (3x3)
    W = [[1.2, -0.7, 0.4], [-0.5, 0.9, 1.3]]
    P = [
        [1.5, 0.4, -0.2],
        [-0.3, 0.8, 0.6],
        [0.2, -0.5, 1.1],
    ]
    P_inv = mat_inv(P)
    W_prime = mat_mul(W, P_inv)

    max_adapter_err = 0.0
    max_unadapted_err = 0.0
    for _ in range(50):
        z = [rng.uniform(-2.0, 2.0) for _ in range(3)]
        z_prime = mat_vec(P, z)
        y_orig = mat_vec(W, z)
        y_adapted = mat_vec(W_prime, z_prime)
        y_unadapted = mat_vec(W, z_prime)
        max_adapter_err = max(max_adapter_err, max(abs(a - b) for a, b in zip(y_orig, y_adapted)))
        max_unadapted_err = max(max_unadapted_err, max(abs(a - b) for a, b in zip(y_orig, y_unadapted)))

    passed = max_adapter_err < 1e-12 and max_unadapted_err > 1.0
    return {
        "passed": passed,
        "max_adapter_invariance_err": max_adapter_err,
        "max_unadapted_shift_err": round(max_unadapted_err, 4),
    }


def verify_rung_128() -> Dict[str, Any]:
    rng = random.Random(128)
    ops = [f"op_{i}" for i in range(12)]

    # 1. Pure-noise / non-repeating traces -> must accept 0 macro-operators
    noise_traces = [[rng.choice(ops) for _ in range(4)] for _ in range(12)]
    noise_res = wake_sleep_mdl_compress(noise_traces, vocab_size=len(ops))

    # 2. Repeating compositional traces -> must accept ('op_0', 'op_1') and shrink MDL
    struct_traces = [["op_0", "op_1", rng.choice(ops[2:]), rng.choice(ops[2:])] for _ in range(30)]
    struct_res = wake_sleep_mdl_compress(struct_traces, vocab_size=len(ops))

    passed = (
        noise_res["accepted_macro"] is None
        and struct_res["accepted_macro"] == ["op_0", "op_1"]
        and struct_res["delta_mdl"] < -50.0
    )
    return {
        "passed": passed,
        "noise_accepted_macro": noise_res["accepted_macro"],
        "structured_accepted_macro": struct_res["accepted_macro"],
        "structured_delta_mdl_bits": struct_res["delta_mdl"],
        "mean_dag_len_reduction": f"{struct_res.get('mean_len_before')} -> {struct_res.get('mean_len_after')}",
    }


def verify_rung_129() -> Dict[str, Any]:
    e_work = estimate_empowerment_bits("workbench", n_rollouts=800, seed=1)
    e_trap = estimate_empowerment_bits("trap", n_rollouts=800, seed=2)
    e_tv = estimate_empowerment_bits("noisy_tv", n_rollouts=800, seed=3)

    passed = e_work >= 1.90 and e_trap <= 0.05 and e_tv <= 0.10
    return {
        "passed": passed,
        "empowerment_workbench_bits": round(e_work, 4),
        "empowerment_trap_bits": round(e_trap, 4),
        "empowerment_noisy_tv_bits": round(e_tv, 4),
    }


def verify_rung_130() -> Dict[str, Any]:
    asym_acc = run_multiagent_coordination(half_life_1=16.0, half_life_2=32.0, episodes=120, seeds=20)
    sym_acc = run_multiagent_coordination(half_life_1=18.0, half_life_2=18.0, episodes=120, seeds=20)

    passed = asym_acc >= 0.85 and asym_acc >= sym_acc
    return {
        "passed": passed,
        "asymmetric_clocks_late_coord": round(asym_acc, 4),
        "symmetric_clocks_late_coord": round(sym_acc, 4),
    }


def verify_rung_133_capstone(local_gates: Dict[str, Any]) -> Dict[str, Any]:
    """
    Aggregates local gates + optional sibling Rung 112–124 suites in the same directory
    into a cryptographically hashed CertificationManifest.
    """
    sibling_scripts = [
        "neuromod_v23_rungs_112_115.py",
        "neuromod_v23_rungs_116_118.py",
        "neuromod_v23_rungs_121_124.py",
    ]
    sibling_results: Dict[str, bool] = {}
    base_dir = os.path.dirname(os.path.abspath(__file__))

    for fname in sibling_scripts:
        fpath = os.path.join(base_dir, fname)
        if os.path.exists(fpath):
            proc = subprocess.run(
                [sys.executable, fpath],
                capture_output=True,
                text=True,
                check=False,
            )
            sibling_results[fname] = (proc.returncode == 0)

    local_ok = all(v["passed"] for v in local_gates.values())
    siblings_ok = all(sibling_results.values())
    certified = local_ok and siblings_ok

    canonical = json.dumps(
        {"local_gates": local_gates, "sibling_suites": sibling_results, "certified": certified},
        sort_keys=True,
        separators=(",", ":"),
    )
    manifest_sha256 = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    return {
        "passed": certified,
        "version": "NeuroMod v23.0.0",
        "sibling_suites_verified": sibling_results,
        "manifest_sha256": manifest_sha256,
    }


def main() -> None:
    local_gates = {
        "Rung_126_BennaFusi_and_Homeostasis": verify_rung_126(),
        "Rung_127_Interface_Adapter_WP_Inv": verify_rung_127(),
        "Rung_128_WakeSleep_MDL_Compression": verify_rung_128(),
        "Rung_129_Intrinsic_Empowerment": verify_rung_129(),
        "Rung_130_Asymmetric_MultiAgent_Clocks": verify_rung_130(),
    }
    capstone = verify_rung_133_capstone(local_gates)
    report = {**local_gates, "Rung_133_Capstone_Certification": capstone}
    all_passed = all(v["passed"] for v in report.values())
    print(json.dumps({"all_passed": all_passed, "gates": report}, indent=2))
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
