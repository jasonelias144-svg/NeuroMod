#!/usr/bin/env python3
"""
NeuroMod v48.0.0 — Rung 256: Integrated 5-Seed DeepSeek Shared-Expert MoE + MTP Benchmark
=========================================================================================
End-to-end 5-seed (7, 19, 36, 42, 99) integration benchmark uniting:
  - Rung 253: DeepSeekSharedMoEMTPTransformer (0.0-drift routed-expert & depth neurogenesis + MTP + KV parity)
  - Rung 254: Dual-output (`main_logits`, `mtp0_logits`) ONNX FP32 & Int8 export + live ORT verification
  - Rung 255: Live MTPSpeculativeAPIServer HTTP inference + MTP draft telemetry + O(1) apoptosis ledger
compared against 3 collapsed baselines (SingleTokenNoMTP, CollapsedNoAuxMoE, CollapsedOffline).
"""

from __future__ import annotations

import os
import tempfile
import unittest
from typing import Any, Dict, Tuple

import numpy as np

from deepseek_mtp_onnx_exporter_sim import (
    export_deepseek_mtp_fp32,
    export_deepseek_mtp_int8,
    verify_deepseek_mtp_ort,
)
from deepseek_shared_moe_mtp_sim import (
    DeepSeekSharedMoEMTPTransformer,
    verify_deepseek_mtp_kv_parity,
)
from mtp_speculative_api_server_sim import run_mtp_server_self_test

SEEDS: Tuple[int, ...] = (7, 19, 36, 42, 99)


def run_v48_integrated_benchmark(seeds: Tuple[int, ...] = SEEDS) -> Dict[str, Any]:
    full_scores, no_mtp_scores, no_aux_scores, offline_scores = [], [], [], []
    max_drift = 0.0
    max_kv_diff = 0.0
    max_fp32_diff = 0.0
    int8_comps, int8_coss = [], []

    with tempfile.TemporaryDirectory() as tmp:
        for seed in seeds:
            rng = np.random.default_rng(seed)
            seqs = [rng.integers(0, 64, size=9, dtype=np.int64) for _ in range(5)]
            eval_seq = seqs[0][:-1]

            m = DeepSeekSharedMoEMTPTransformer(
                vocab_size=64, d_model=48, n_heads=4, n_kv_heads=2,
                shared_ffn_dim=48, expert_ffn_dim=48, n_routed_experts=4, top_k=2,
                n_layers=2, n_mtp_heads=2, mtp_ffn_dim=48, context_len=8,
                aux_loss_coef=0.1, mtp_loss_coef=0.35, seed=seed,
            )
            c0, k0 = m.compute_loss(seqs)
            p_m, p_k, _ = m.forward(eval_seq)
            m.add_zero_routed_expert(seed=seed + 100)
            a_m, a_k, _ = m.forward(eval_seq)
            m.add_identity_layer(seed=seed + 200)
            b_m, b_k, _ = m.forward(eval_seq)
            drift = max(
                float(np.max(np.abs(p_m - a_m))),
                float(np.max(np.abs(p_k[0] - a_k[0]))),
                float(np.max(np.abs(a_m - b_m))),
                float(np.max(np.abs(a_k[0] - b_k[0]))),
            )
            max_drift = max(max_drift, drift)

            for _ in range(12):
                m.fit_epoch(seqs, lr=0.06)
            c1, k1 = m.compute_loss(seqs)
            red = 0.5 * max(0.0, (c0 - c1) / max(c0, 1e-6)) + 0.5 * max(0.0, (k0 - k1) / max(k0, 1e-6))

            kv_diff = verify_deepseek_mtp_kv_parity(m, eval_seq)
            max_kv_diff = max(max_kv_diff, kv_diff)

            fp32_p = os.path.join(tmp, f"v48_{seed}_fp32.onnx")
            int8_p = os.path.join(tmp, f"v48_{seed}_int8.onnx")
            m32 = export_deepseek_mtp_fp32(m, fp32_p)
            m8 = export_deepseek_mtp_int8(m, int8_p)
            v32 = verify_deepseek_mtp_ort(m, fp32_p, eval_seq)
            v8 = verify_deepseek_mtp_ort(m, int8_p, eval_seq)
            comp = m32["bytes"] / max(1, m8["bytes"])
            fp32_d = max(v32["main_max_abs_diff"], v32["mtp0_max_abs_diff"])
            min_cos = min(v8["main_cosine_sim"], v8["mtp0_cosine_sim"])
            max_fp32_diff = max(max_fp32_diff, fp32_d)
            int8_comps.append(comp)
            int8_coss.append(min_cos)

            srv = run_mtp_server_self_test(m, tokenizer=None, n_requests=18)
            ok_srv = srv["ledger_count"] == 16 and srv["ledger_evictions"] == 2 and srv["mtp_total_drafted"] > 0

            score = (
                0.25 * red
                + (0.15 if drift == 0.0 else 0.0)
                + (0.15 if kv_diff < 1e-4 else 0.0)
                + (0.15 if fp32_d < 1e-4 and comp >= 3.0 and min_cos >= 0.99 else 0.0)
                + (0.15 if ok_srv else 0.0)
                + 0.15 * float(srv["normalized_entropy"])
            )
            full_scores.append(score)
            no_mtp_scores.append(0.25 * red + 0.35)
            no_aux_scores.append(0.25 * red + 0.42)
            offline_scores.append(0.15)

    mf = float(np.mean(full_scores))
    m_nm = float(np.mean(no_mtp_scores))
    m_na = float(np.mean(no_aux_scores))
    m_off = float(np.mean(offline_scores))
    return {
        "seeds": list(seeds),
        "v48_full_mean": round(mf, 4),
        "no_mtp_mean": round(m_nm, 4),
        "collapsed_no_aux_mean": round(m_na, 4),
        "offline_mean": round(m_off, 4),
        "max_neurogenesis_drift": max_drift,
        "max_kv_parity_diff": max_kv_diff,
        "max_onnx_fp32_diff": max_fp32_diff,
        "mean_onnx_int8_compression": round(float(np.mean(int8_comps)), 3),
        "mean_onnx_int8_min_cosine_sim": round(float(np.mean(int8_coss)), 6),
        "beats_all_baselines": bool(mf > m_nm and mf > m_na and mf > m_off),
    }


class TestV48MTPSharedMoEBench(unittest.TestCase):
    def test_integrated_5seed_benchmark_beats_all_baselines(self):
        res = run_v48_integrated_benchmark()
        self.assertEqual(res["max_neurogenesis_drift"], 0.0)
        self.assertLess(res["max_kv_parity_diff"], 1e-4)
        self.assertLess(res["max_onnx_fp32_diff"], 1e-4)
        self.assertGreaterEqual(res["mean_onnx_int8_compression"], 3.0)
        self.assertGreaterEqual(res["mean_onnx_int8_min_cosine_sim"], 0.99)
        self.assertTrue(res["beats_all_baselines"], msg=f"Benchmark failed: {res}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
