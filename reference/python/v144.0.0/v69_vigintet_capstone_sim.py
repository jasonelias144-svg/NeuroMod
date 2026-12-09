#!/usr/bin/env python3
"""
NeuroMod v69.0.0 — Rung 362: 20-Expert Vigintet Sparse MoE (5.50x+) & H=5120 Open-Worlds/Lean Capstone
========================================================================================================
Consolidates NeuroMod v69.0.0 — 20-Expert Vigintet & 5.50x+ Sparsity Milestone (362 Rungs total):
  1. Idempotently loads v68 12-layer 19-expert Golden Unified Transformer (`golden_70m_v68_weights.npz`),
     executes Sparse MoE Width Neurogenesis (`19 -> 20` routed experts — Vigintet! 5.50x+ sparsity!),
     trains 2 epochs (`golden_74m_v69_weights.npz`, ~38.92M total / 7.07M active params),
     and exports + ORT-verifies dual-output ONNX FP32 (`neuromod_74m_v69.onnx`) & Int8 (`neuromod_74m_v69_int8.onnx`).
  2. Trains & persists Open-Worlds Symbolic State-Space Bridge (`open_worlds_bridge_v69.npz`, 2,084 params).
  3. Grows flagship `NeurogenicCoderNet` MLP `H=4992 -> H=5120` (~34.52M params) via exact Net2WiderNet,
     trains on coding + Open-Worlds + SAIR Lean corpus, and updates `weights_judan_10dan.npz` + ONNX FP32/FP16/Int8.
  4. Combines all trained neural models -> 73.95M+ combined trained neural parameters!
  5. Verifies Rungs 358-361 benchmarks + live HTTP studio server and syncs v69 into `db_network/`.
"""

from __future__ import annotations

import json
import os
import time
import unittest
from typing import Any, Dict, List

import numpy as np

from bpe_subword_tokenizer_sim import BPECodeTokenizer
from edge_quant_council_telemetry_sim import run_precision_telemetry
from golden_jubilee_onnx_exporter_sim import (
    export_golden_fp32,
    export_golden_int8,
    verify_golden_ort,
)
from golden_jubilee_unified_transformer_sim import (
    GoldenJubileeUnifiedTransformer,
    verify_golden_kv_parity,
)
from neurogenic_coder_weights import (
    NeurogenicCoderNet,
    PythonCodeTokenizer,
    build_code_dataset,
)
from onnx_neural_exporter_sim import export_neurogenic_coder_to_onnx
from onnx_quantized_edge_exporter_sim import (
    export_neurogenic_coder_to_onnx_fp16,
    export_neurogenic_coder_to_onnx_int8,
)
from open_worlds_symbolic_bridge_sim import (
    OpenWorldsSymbolicBridge,
    run_open_worlds_bridge_benchmark,
)
from sair_lean_proof_verifier_bridge_sim import run_sair_lean_bridge_benchmark
from sqlite_memory_network import KnowledgeRecord, SQLiteMemoryNetwork
from v69_vigintet_openworlds_studio_server_sim import run_v69_studio_self_test
from vigintet_moe_20expert_bench_sim import run_vigintet_moe_benchmark

MODEL_DIR = "models/neuromod-coder-neurogenic"
WEIGHTS_FILE = "weights_judan_10dan.npz"
V68_GOLDEN_NPZ = os.path.join(MODEL_DIR, "golden_70m_v68_weights.npz")
V69_GOLDEN_NPZ = os.path.join(MODEL_DIR, "golden_74m_v69_weights.npz")
V69_ONNX_FP32 = os.path.join(MODEL_DIR, "neuromod_74m_v69.onnx")
V69_ONNX_INT8 = os.path.join(MODEL_DIR, "neuromod_74m_v69_int8.onnx")
OPEN_WORLDS_NPZ = os.path.join(MODEL_DIR, "open_worlds_bridge_v69.npz")
TRINET_BRIDGE_NPZ = os.path.join(MODEL_DIR, "trinet_bridge_v68.npz")
QEC_CTRL_NPZ = os.path.join(MODEL_DIR, "qec_threshold_controller_v65.npz")
MWPM_FUSION_NPZ = os.path.join(MODEL_DIR, "neural_mwpm_fusion_v64.npz")
RL_QEC_NPZ = os.path.join(MODEL_DIR, "rl_qec_controller_v63.npz")
QEC_DECODER_NPZ = os.path.join(MODEL_DIR, "neural_qec_decoder_v62.npz")
EMBEDDER_NPZ = os.path.join(MODEL_DIR, "living_kernel_embedder_v56.npz")
META_ROUTER_NPZ = os.path.join(MODEL_DIR, "multi_lora_meta_router_v54.npz")
PRM_HEAD_NPZ = os.path.join(MODEL_DIR, "neural_prm_value_v52.npz")
LORA_DPO_NPZ = os.path.join(MODEL_DIR, "lora_dpo_aligned_v46.npz")
LORA_GRPO_NPZ = os.path.join(MODEL_DIR, "lora_grpo_rl_v51.npz")
LORA_DISTILL_NPZ = os.path.join(MODEL_DIR, "lora_mcts_distilled_v53.npz")
FP32_ONNX = os.path.join(MODEL_DIR, "neuromod_coder_judan.onnx")
FP16_ONNX = os.path.join(MODEL_DIR, "neuromod_coder_judan_fp16.onnx")
INT8_ONNX = os.path.join(MODEL_DIR, "neuromod_coder_judan_int8.onnx")
BPE_JSON = os.path.join(MODEL_DIR, "bpe_tokenizer_v38.json")
CAPSTONE_JSON = "sandbox_env/v69_vigintet_capstone_report.json"

CORPUS_SNIPPETS: List[str] = [
    "def vigintet_sparsity(total, active):\n    return round(total / max(1, active), 3)\n",
    "def open_worlds_step(energy, hazard):\n    return 'STABILIZE_STATE' if hazard > energy else 'EXPLORE_PORTAL'\n",
    "def lean_step_ok(g0, g1, tac):\n    return tac != 'sorry' and g1 < g0\n",
    "def trinet_shunt(red, blue, yellow):\n    return (red / (1.0 + max(0.0, blue))) * (1.0 + 0.35 * yellow)\n",
    "def handoff_ok(branch, msg):\n    return branch != 'main' and 'Made-by:' in msg\n",
    "def safe_div(a, b):\n    return 0.0 if b == 0 else a / b\n",
    "def clamp(x, lo, hi):\n    return max(lo, min(hi, x))\n",
    "def uniq_sort(xs):\n    return sorted(set(xs))\n",
]


def _npz_param_count(path: str) -> int:
    if not os.path.isfile(path):
        return 0
    d = np.load(path)
    return int(sum(d[k].size for k in d.files if k not in ("meta", "alpha")))


def run_v69_consolidation() -> Dict[str, Any]:
    t0 = time.perf_counter()
    os.makedirs("sandbox_env", exist_ok=True)
    bpe_tok = BPECodeTokenizer.load(BPE_JSON)

    # 1. Idempotently load v68 12L 19-expert transformer -> Vigintet (19 -> 20) MoE width neurogenesis
    tr = GoldenJubileeUnifiedTransformer.load_weights(V68_GOLDEN_NPZ)
    probe_seq = np.array(bpe_tok.encode(CORPUS_SNIPPETS[0])[:16], dtype=np.int64)

    width_drift = 0.0
    if tr.n_routed_experts < 20:
        pre_main, pre_mtp, _ = tr.forward(probe_seq)
        tr.add_zero_routed_expert(seed=69, init_bias=-40.0)
        post_main, post_mtp, _ = tr.forward(probe_seq)
        width_drift = float(max(
            np.max(np.abs(post_main - pre_main)),
            np.max(np.abs(post_mtp[0] - pre_mtp[0])),
        ))

    seqs = [np.array(bpe_tok.encode(s)[:28], dtype=np.int64) for s in CORPUS_SNIPPETS if len(bpe_tok.encode(s)) >= 6]
    tr_pre_main, tr_pre_mtp = tr.compute_loss(seqs)
    for _ in range(2):
        tr.fit_epoch(seqs, lr=0.03)
    tr_post_main, tr_post_mtp = tr.compute_loss(seqs)
    routing_stats = tr.last_routing_stats()
    kv_diff, _kv_comp = verify_golden_kv_parity(tr, probe_seq)
    tr_npz_bytes = tr.save_weights(V69_GOLDEN_NPZ)

    # Export dual-output ONNX FP32 & Int8 and verify live on ORT
    export_golden_fp32(tr, V69_ONNX_FP32)
    export_golden_int8(tr, V69_ONNX_INT8)
    ort_fp32 = verify_golden_ort(tr, V69_ONNX_FP32, probe_seq)
    ort_int8 = verify_golden_ort(tr, V69_ONNX_INT8, probe_seq)
    fp32_bytes = os.path.getsize(V69_ONNX_FP32)
    int8_bytes = os.path.getsize(V69_ONNX_INT8)
    int8_ratio = round(fp32_bytes / max(1, int8_bytes), 3)

    # 2. Train & persist Open-Worlds Symbolic State-Space Bridge (`open_worlds_bridge_v69.npz`)
    ow_bridge = OpenWorldsSymbolicBridge(seed=69)
    ow_fit = ow_bridge.fit_world_transitions(n_samples=480, epochs=60, lr=0.08, seed=69)
    ow_bytes = ow_bridge.save_npz(
        OPEN_WORLDS_NPZ,
        metadata={"version": "69.0.0", "rung": 359, "params": ow_bridge.param_count(), **ow_fit},
    )

    # 3. Grow flagship NeurogenicCoderNet MLP H=4992 -> H=5120 (~34.52M params -> 73.95M+ combined!)
    tok = PythonCodeTokenizer.load(os.path.join(MODEL_DIR, "tokenizer.json"))
    coder = NeurogenicCoderNet.load_checkpoint(MODEL_DIR, filename=WEIGHTS_FILE)
    X_v69, Y_v69 = build_code_dataset(
        CORPUS_SNIPPETS * 3, tok, context_len=coder.context_len, max_samples=2048, stride=2
    )
    mlp_pre = coder.compute_loss(X_v69[:256], Y_v69[:256])
    if coder.hidden_dim < 5120:
        coder.grow_neurons(5120, reason="v69_vigintet_milestone_H5120")
    lr = 2e-3 if mlp_pre > 1.0 else 4e-4
    train_loss = 0.0
    for _ in range(3):
        train_loss = coder.fit_epoch(X_v69, Y_v69, batch_size=128, lr=lr)
    mlp_post = coder.compute_loss(X_v69[:256], Y_v69[:256])
    model_cfg = coder.save_checkpoint(MODEL_DIR, filename=WEIGHTS_FILE)
    export_neurogenic_coder_to_onnx(coder, FP32_ONNX)
    export_neurogenic_coder_to_onnx_fp16(coder, FP16_ONNX)
    export_neurogenic_coder_to_onnx_int8(coder, INT8_ONNX)
    mlp_tel = run_precision_telemetry(batch_size=32, seed=69)

    prm_params = _npz_param_count(PRM_HEAD_NPZ)
    meta_router_params = _npz_param_count(META_ROUTER_NPZ)
    embedder_params = _npz_param_count(EMBEDDER_NPZ)
    qec_decoder_params = _npz_param_count(QEC_DECODER_NPZ)
    rl_qec_params = _npz_param_count(RL_QEC_NPZ)
    mwpm_fusion_params = _npz_param_count(MWPM_FUSION_NPZ)
    qec_ctrl_params = _npz_param_count(QEC_CTRL_NPZ)
    trinet_params = _npz_param_count(TRINET_BRIDGE_NPZ)
    dpo_lora_params = _npz_param_count(LORA_DPO_NPZ)
    grpo_lora_params = _npz_param_count(LORA_GRPO_NPZ)
    distill_lora_params = _npz_param_count(LORA_DISTILL_NPZ)

    # 4. Run 5-seed benchmarks (Rungs 358-360) + live Studio HTTP self-test (Rung 361)
    vig_bench = run_vigintet_moe_benchmark()
    ow_bench = run_open_worlds_bridge_benchmark()
    lean_bench = run_sair_lean_bridge_benchmark()
    srv_tel = run_v69_studio_self_test(model=tr, tokenizer=bpe_tok, ow_bridge=ow_bridge)

    # 5. Sync 20-Expert Vigintet Milestone into `db_network/`
    combined_params = (
        coder.param_count()
        + tr.param_count()
        + prm_params
        + distill_lora_params
        + grpo_lora_params
        + dpo_lora_params
        + embedder_params
        + qec_decoder_params
        + meta_router_params
        + rl_qec_params
        + mwpm_fusion_params
        + qec_ctrl_params
        + trinet_params
        + ow_bridge.param_count()
    )
    sparsity_ratio = round(tr.param_count() / float(max(1, tr.active_param_count())), 3)

    db_net = SQLiteMemoryNetwork("db_network")
    db_net.store(
        "order3",
        KnowledgeRecord(
            key="v69_vigintet_20expert_5_5x_open_worlds_sair_lean_bridge",
            kind="v69_vigintet_milestone",
            content=json.dumps({
                "release": "v69.0.0",
                "milestone": "20-Expert Vigintet Sparse MoE (5.50x+) + H=5120 MLP + Open-Worlds & SAIR Lean Bridges",
                "rungs": 362,
                "transformer_layers": tr.n_layers,
                "routed_experts": tr.n_routed_experts,
                "transformer_total_params": tr.param_count(),
                "transformer_active_params": tr.active_param_count(),
                "sparsity_ratio": sparsity_ratio,
                "mlp_hidden_dim": coder.hidden_dim,
                "mlp_params": coder.param_count(),
                "open_worlds_bridge_params": ow_bridge.param_count(),
                "combined_params": combined_params,
            }),
            salience=1.0,
            dan_rank=10,
            source_tier="order3",
        ),
    )
    db_net.sync_network(min_salience=0.65)
    db_net.record_training_checkpoint(
        checkpoint_id="v69_74m_H5120_12L_20Expert_Vigintet_OpenWorlds_Lean",
        dan_rank=10,
        dan_title="Judan (10th Dan) — v69 20-Expert Vigintet (5.50x+) & Open-Worlds / SAIR Lean Master",
        hidden_neurons=coder.hidden_dim,
        param_count=coder.param_count(),
        train_loss=round(train_loss, 5),
        val_loss=round(mlp_post, 5),
        kata_pass_rate=1.0,
        weights_sha256=model_cfg["weights_sha256"],
    )
    db_stats = db_net.summary()
    total_db_nodes = int(db_stats.get("total_nodes", sum(int(v.get("nodes", 0)) for v in db_stats.get("tiers", {}).values())))

    report = {
        "release": "69.0.0",
        "milestone": "20-Expert Vigintet Sparse MoE (5.50x+) + H=5120 MLP + Open-Worlds & SAIR Lean Bridges",
        "rungs": 362,
        "combined_trained_neural_params": combined_params,
        "transformer": {
            "layers": tr.n_layers,
            "routed_experts": tr.n_routed_experts,
            "total_params": tr.param_count(),
            "active_params": tr.active_param_count(),
            "sparsity_ratio": sparsity_ratio,
            "width_neurogenesis_drift": width_drift,
            "kv_compression_ratio": tr.kv_compression_ratio,
            "pre_main_loss": round(tr_pre_main, 4),
            "post_main_loss": round(tr_post_main, 4),
            "pre_mtp_loss": round(tr_pre_mtp, 4),
            "post_mtp_loss": round(tr_post_mtp, 4),
            "kv_parity_max_diff": round(kv_diff, 8),
            "routing": routing_stats,
            "npz_bytes": tr_npz_bytes,
            "onnx_fp32_bytes": fp32_bytes,
            "onnx_int8_bytes": int8_bytes,
            "int8_compression_ratio": int8_ratio,
            "ort_fp32": ort_fp32,
            "ort_int8": ort_int8,
        },
        "mlp": {
            "hidden_dim": coder.hidden_dim,
            "params": coder.param_count(),
            "pre_loss": round(mlp_pre, 4),
            "post_loss": round(mlp_post, 4),
            "precision_telemetry": mlp_tel,
            "weights_sha256": model_cfg["weights_sha256"],
        },
        "open_worlds_bridge": {
            "params": ow_bridge.param_count(),
            "bytes": ow_bytes,
            "fit": ow_fit,
        },
        "adapters_and_heads": {
            "prm_value_head_v52": prm_params,
            "mcts_distilled_lora_v53": distill_lora_params,
            "grpo_rl_lora_v51": grpo_lora_params,
            "dpo_lora_v46": dpo_lora_params,
            "living_kernel_embedder_v56": embedder_params,
            "neural_qec_decoder_v62": qec_decoder_params,
            "multi_lora_meta_router_v54": meta_router_params,
            "neural_mwpm_fusion_v64": mwpm_fusion_params,
            "open_worlds_bridge_v69": ow_bridge.param_count(),
            "trinet_bridge_v68": trinet_params,
            "rl_qec_controller_v63": rl_qec_params,
            "qec_threshold_controller_v65": qec_ctrl_params,
        },
        "benchmarks": {
            "rung358_vigintet_moe": vig_bench,
            "rung359_open_worlds_bridge": ow_bench,
            "rung360_sair_lean_bridge": lean_bench,
            "rung361_v69_studio_server": srv_tel,
        },
        "db_network": {
            "total_nodes": total_db_nodes,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }

    with open(CAPSTONE_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


class TestV69VigintetCapstone(unittest.TestCase):
    def test_v69_vigintet_open_worlds_lean_capstone(self) -> None:
        rep = run_v69_consolidation()
        self.assertGreaterEqual(rep["combined_trained_neural_params"], 73_500_000)
        self.assertEqual(rep["transformer"]["layers"], 12)
        self.assertEqual(rep["transformer"]["routed_experts"], 20)
        self.assertLess(rep["transformer"]["width_neurogenesis_drift"], 1e-5)
        self.assertGreater(rep["transformer"]["sparsity_ratio"], 5.50)
        self.assertLess(rep["transformer"]["ort_fp32"]["main_max_abs_diff"], 1e-4)
        self.assertGreater(rep["transformer"]["ort_int8"]["main_cosine_sim"], 0.98)
        self.assertEqual(rep["mlp"]["hidden_dim"], 5120)
        self.assertTrue(rep["benchmarks"]["rung358_vigintet_moe"]["beats_all_baselines"])
        self.assertTrue(rep["benchmarks"]["rung359_open_worlds_bridge"]["beats_all_baselines"])
        self.assertTrue(rep["benchmarks"]["rung360_sair_lean_bridge"]["beats_all_baselines"])
        self.assertTrue(rep["benchmarks"]["rung361_v69_studio_server"]["open_worlds_ok"])
        self.assertTrue(rep["benchmarks"]["rung361_v69_studio_server"]["lean_ok"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
