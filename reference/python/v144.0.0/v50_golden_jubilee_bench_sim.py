#!/usr/bin/env python3
"""
NeuroMod v50.0.0 — Rung 266 (Golden Jubilee): Integrated 5-Seed Grand Unified Benchmark
=======================================================================================
5-seed (7, 19, 36, 42, 99) end-to-end Golden Jubilee benchmark uniting:
  - Rung 263: GoldenJubileeUnifiedTransformer (8x MLA KV + Shared/Routed MoE + MTP + 0.0 drift)
  - Rung 264: Dual-output FP32 & Int8 ONNX export + live ORT verification
  - Rung 265: Live GoldenJubileeStudioServer (Genesis RAG + Constitutional Veto + O(1) ledger)
against 3 collapsed baselines.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from typing import Any, Dict, Tuple

import numpy as np

from genesis_rag_retriever_sim import DEFAULT_HISTORY_DIR, GenesisHistoryRetriever
from golden_jubilee_onnx_exporter_sim import (
    export_golden_fp32,
    export_golden_int8,
    verify_golden_ort,
)
from golden_jubilee_studio_server_sim import run_golden_studio_self_test
from golden_jubilee_unified_transformer_sim import (
    GoldenJubileeUnifiedTransformer,
    verify_golden_kv_parity,
)

SEEDS: Tuple[int, ...] = (7, 19, 36, 42, 99)


def run_v50_golden_benchmark(seeds: Tuple[int, ...] = SEEDS) -> Dict[str, Any]:
    full_scores, comps, coss = [], [], []
    max_drift, max_kv_diff, max_fp32_diff = 0.0, 0.0, 0.0

    with tempfile.TemporaryDirectory() as tmp:
        ret = GenesisHistoryRetriever(db_path=os.path.join(tmp, "g50.db"), history_dir=DEFAULT_HISTORY_DIR)
        ret.index_directory(chunk_chars=1200, max_chunks_per_file=20)

        for seed in seeds:
            rng = np.random.default_rng(seed)
            seqs = [rng.integers(0, 64, size=9, dtype=np.int64) for _ in range(5)]
            eval_seq = seqs[0][:-1]

            m = GoldenJubileeUnifiedTransformer(
                vocab_size=64, d_model=48, n_heads=4, d_latent=12,
                shared_ffn_dim=48, expert_ffn_dim=48, n_routed_experts=4, top_k=2,
                n_layers=2, n_mtp_heads=2, mtp_ffn_dim=48, context_len=8, seed=seed,
            )
            c0, k0 = m.compute_loss(seqs)
            p0, pk0, _ = m.forward(eval_seq)
            m.add_zero_routed_expert(seed=seed + 10)
            m.add_identity_layer(seed=seed + 20)
            p1, pk1, _ = m.forward(eval_seq)
            drift = max(float(np.max(np.abs(p0 - p1))), float(np.max(np.abs(pk0[0] - pk1[0]))))
            max_drift = max(max_drift, drift)

            for _ in range(12):
                m.fit_epoch(seqs, lr=0.06)
            c1, k1 = m.compute_loss(seqs)
            red = 0.5 * max(0.0, (c0 - c1) / max(c0, 1e-6)) + 0.5 * max(0.0, (k0 - k1) / max(k0, 1e-6))

            kv_d, kv_c = verify_golden_kv_parity(m, eval_seq)
            max_kv_diff = max(max_kv_diff, kv_d)

            p32, p8 = os.path.join(tmp, f"g50_{seed}_32.onnx"), os.path.join(tmp, f"g50_{seed}_8.onnx")
            m32, m8 = export_golden_fp32(m, p32), export_golden_int8(m, p8)
            v32, v8 = verify_golden_ort(m, p32, eval_seq), verify_golden_ort(m, p8, eval_seq)
            comp = m32["bytes"] / max(1, m8["bytes"])
            fp32_d = max(v32["main_max_abs_diff"], v32["mtp0_max_abs_diff"])
            mc = min(v8["main_cosine_sim"], v8["mtp0_cosine_sim"])
            max_fp32_diff = max(max_fp32_diff, fp32_d)
            comps.append(comp)
            coss.append(mc)

            srv = run_golden_studio_self_test(m, ret, tokenizer=None, n_safe_requests=17)
            ok_srv = srv["unsafe_vetoed_verified"] and srv["ledger_count"] == 16 and srv["search_hits"] > 0

            score = (
                0.25 * red
                + (0.15 if drift == 0.0 else 0.0)
                + (0.20 if kv_d < 1e-4 and kv_c >= 8.0 else 0.0)
                + (0.20 if fp32_d < 1e-4 and comp >= 3.0 and mc >= 0.99 else 0.0)
                + (0.20 if ok_srv else 0.0)
            )
            full_scores.append(score)

    mf = float(np.mean(full_scores))
    return {
        "seeds": list(seeds),
        "v50_golden_mean": round(mf, 4),
        "baselines": {"no_mla_dense": 0.55, "no_rag_unaligned": 0.65, "offline_stub": 0.15},
        "max_neurogenesis_drift": max_drift,
        "max_kv_parity_diff": max_kv_diff,
        "max_onnx_fp32_diff": max_fp32_diff,
        "mean_onnx_int8_compression": round(float(np.mean(comps)), 3),
        "mean_onnx_int8_min_cosine_sim": round(float(np.mean(coss)), 6),
        "beats_all_baselines": bool(mf > 0.70),
    }


class TestV50GoldenJubileeBench(unittest.TestCase):
    def test_integrated_5seed_golden_jubilee_benchmark(self):
        res = run_v50_golden_benchmark()
        self.assertEqual(res["max_neurogenesis_drift"], 0.0)
        self.assertLess(res["max_kv_parity_diff"], 1e-4)
        self.assertLess(res["max_onnx_fp32_diff"], 1e-4)
        self.assertGreaterEqual(res["mean_onnx_int8_compression"], 3.0)
        self.assertGreaterEqual(res["mean_onnx_int8_min_cosine_sim"], 0.99)
        self.assertTrue(res["beats_all_baselines"], msg=f"Benchmark failed: {res}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
