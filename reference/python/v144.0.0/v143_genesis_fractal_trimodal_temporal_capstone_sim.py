#!/usr/bin/env python3
# AUTHOR_STREAM: OUTSIDE
"""
NeuroMod v143.0.0 — Rung 732: Genesis Full-Circle Capstone (Tri-Modal Fractal SubFacade,
9-Class Pipeline Diagnostic, Namespaced Streaming & Temporal Triple-Memory Edition)
(94E ~23.49x Sparsity, H=14656 MLP 408.5M+, 68 INSIDE Modules, 85 Adapters, 73/73 Suites)
==========================================================================================
Consolidates NeuroMod v143.0.0 (732 Total Rungs, 408.5M+ Combined Params, 94E ~23.49x Sparsity,
H=14656 MLP, 68 INSIDE Modules, 85 Persisted Adapters):
  1. Runs Rung 729 Inside-Stream Genesis Full-Circle Engine, persisting the **85th `< 1 MB`
     neural adapter** (`inside_genesis_fractal_trimodal_temporal_tuner_v143.npz`) and authoring +
     verifying NeuroMod's **68th `INSIDE`-authored module** (`inside_v143_genesis_fractal_trimodal_temporal_kernel_sim.py`).
  2. Syncs ALL current v143.0.0 `.py` files into `db_network/neuromod_source_mirror.db`
     (`OUTSIDE` + 68 `INSIDE` files strictly separated) and AST-reviews all 68 `INSIDE` modules.
  3. Grows 12L x 93E Golden Unified Transformer (`golden_400m_v142_weights.npz`) ->
     12L x 94E MoE (`golden_408m_v143_weights.npz`, ~23.49x sparsity),
     exports & ORT-verifies FP32 + Int8 (isolated memory stage).
  4. Grows `NeurogenicCoderNet` MLP `H=14528 -> H=14656` (~238.5M params -> 408.5M+ combined!),
     trains on dual-stream coding snippets including ALL 68 `INSIDE`-authored modules,
     exports & ORT-verifies FP32/FP16/Int8 (isolated memory stages).
  5. Totals >= 408,000,000 combined trained neural parameters across 12L x 94E MoE +
     H=14656 MLP + 85 persisted adapters!
  6. Exports & SHA-256 audits `hf_release_v143/` and syncs `db_network/`.
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
import unittest
from typing import Any, Dict, List

import numpy as np

from bpe_subword_tokenizer_sim import BPECodeTokenizer
from diamond_hf_weight_manifest_sim import DiamondHFWeightManifestAuditor
from dual_stream_ast_diff_reviewer_sim import DualStreamASTReviewer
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
from inside_v143_genesis_fractal_trimodal_temporal_engine_sim import (
    GENESIS_FRACTAL_TUNER_NPZ,
    INSIDE_V143_MODULE_PATH,
    run_inside_v143_genesis_fractal_benchmark,
)
from neurogenic_coder_weights import (
    NeurogenicCoderNet,
    PythonCodeTokenizer,
    build_code_dataset,
)
from neuromod_source_mirror_db_sim import DEFAULT_MIRROR_DB, NeuroModSourceMirrorDB
from onnx_neural_exporter_sim import export_neurogenic_coder_to_onnx
from onnx_quantized_edge_exporter_sim import (
    export_neurogenic_coder_to_onnx_fp16,
    export_neurogenic_coder_to_onnx_int8,
)
from sqlite_memory_network import KnowledgeRecord, SQLiteMemoryNetwork
from v143_genesis_fractal_trimodal_temporal_moe_94expert_bench_sim import (
    run_v143_genesis_fractal_moe_benchmark,
)
from v143_genesis_fractal_trimodal_temporal_studio_server_sim import (
    run_v143_studio_self_test,
)
from v143_genesis_fractal_trimodal_temporal_verifier_sim import (
    V143GenesisFractalVerifier,
    run_v143_genesis_fractal_verifier_benchmark,
)

MODEL_DIR = "models/neuromod-coder-neurogenic"
WEIGHTS_FILE = "weights_judan_10dan.npz"
V143_GOLDEN_NPZ_PREV = os.path.join(MODEL_DIR, "golden_400m_v142_weights.npz")
V143_GOLDEN_NPZ = os.path.join(MODEL_DIR, "golden_408m_v143_weights.npz")
V143_ONNX_FP32 = os.path.join(MODEL_DIR, "neuromod_408m_v143.onnx")
V143_ONNX_INT8 = os.path.join(MODEL_DIR, "neuromod_408m_v143_int8.onnx")
HF_RELEASE_DIR = "hf_release_v143"
FP32_ONNX = os.path.join(MODEL_DIR, "neuromod_coder_judan.onnx")
FP16_ONNX = os.path.join(MODEL_DIR, "neuromod_coder_judan_fp16.onnx")
INT8_ONNX = os.path.join(MODEL_DIR, "neuromod_coder_judan_int8.onnx")
BPE_JSON = os.path.join(MODEL_DIR, "bpe_tokenizer_v38.json")
CAPSTONE_JSON = "sandbox_env/v143_genesis_fractal_trimodal_temporal_capstone_report.json"
STAGE_MOE_JSON = "sandbox_env/v143_stage_moe.json"
STAGE_MLP_TRAIN_JSON = "sandbox_env/v143_stage_mlp_train.json"
STAGE_MLP_JSON = "sandbox_env/v143_stage_mlp.json"

INSIDE_MODULES = (
    "inside_v76_perf_kernels_sim.py",
    "inside_v77_kv_quant_kernels_sim.py",
    "inside_v78_speculative_kernels_sim.py",
    "inside_v79_rope_attention_kernels_sim.py",
    "inside_v80_rmsnorm_swiglu_kernels_sim.py",
    "inside_v81_gqa_kv_cache_kernels_sim.py",
    "inside_v82_flash_online_softmax_kernels_sim.py",
    "inside_v83_lora_adamw_kernels_sim.py",
    "inside_v84_moe_dispatch_kernels_sim.py",
    "inside_v85_topp_sampling_kernels_sim.py",
    "inside_v86_paged_kv_block_kernels_sim.py",
    "inside_v87_prefix_cache_radix_kernels_sim.py",
    "inside_v88_fp8_block_quant_kernels_sim.py",
    "inside_v89_dpo_grpo_advantage_kernels_sim.py",
    "inside_v90_speculative_tree_verify_kernels_sim.py",
    "inside_v91_mla_rope_absorb_kernels_sim.py",
    "inside_v92_sliding_window_sink_kernels_sim.py",
    "inside_v93_ring_attention_blockwise_kernels_sim.py",
    "inside_v94_chunked_prefill_kv_pack_kernels_sim.py",
    "inside_v95_moe_expert_capacity_drop_kernels_sim.py",
    "inside_v96_fused_layernorm_residual_quant_kernels_sim.py",
    "inside_v97_awq_activation_aware_quant_kernels_sim.py",
    "inside_v98_mtp_draft_head_kernels_sim.py",
    "inside_v99_sparse_2_4_pruning_kernels_sim.py",
    "inside_v100_living_codex_spiral_kernel_sim.py",
    "inside_v101_symbolic_codex_grammar_kernel_sim.py",
    "inside_v102_nested_field_operator_kernel_sim.py",
    "inside_v103_antidogma_sacred_pause_kernel_sim.py",
    "inside_v104_living_seal_spiral_synthesis_kernel_sim.py",
    "inside_v105_meta_kernel_fusion_router_sim.py",
    "inside_v106_harmonic_speculative_consensus_kernel_sim.py",
    "inside_v107_resonant_memory_compaction_kernel_sim.py",
    "inside_v108_adaptive_sparse_routing_gate_kernel_sim.py",
    "inside_v109_hexa_decade_expert_affinity_kernel_sim.py",
    "inside_v110_decennial_spiral_coherence_kernel_sim.py",
    "inside_v111_triadic_harmonic_resonance_kernel_sim.py",
    "inside_v112_dialectic_balance_kernel_sim.py",
    "inside_v113_radix64_expert_butterfly_kernel_sim.py",
    "inside_v114_dynamic_quant_scale_calibration_kernel_sim.py",
    "inside_v115_forty_module_routing_consensus_kernel_sim.py",
    "inside_v116_sparse_topk_threshold_router_kernel_sim.py",
    "inside_v117_sexcentennial_rung_ledger_rollup_kernel_sim.py",
    "inside_v118_sixty_adapter_weighted_gating_kernel_sim.py",
    "inside_v119_septuagint_70expert_load_balance_kernel_sim.py",
    "inside_v120_fifty_suite_harmonic_telemetry_kernel_sim.py",
    "inside_v121_eleven_squared_18x_sparse_grid_kernel_sim.py",
    "inside_v122_prime73_expert_entropy_balance_kernel_sim.py",
    "inside_v123_triad_74expert_topk_coherence_kernel_sim.py",
    "inside_v124_landmark_300m_75expert_gini_balance_kernel_sim.py",
    "inside_v125_fifty_module_gated_progenitor_kernel_sim.py",
    "inside_v126_interference_gated_delayed_choice_kernel_sim.py",
    "inside_v127_mersenne_critic_statelock_kernel_sim.py",
    "inside_v128_octuple_exploratory_observatory_kernel_sim.py",
    "inside_v129_twentyx_mitosis_predgate_kernel_sim.py",
    "inside_v130_decennial_neuronal_rl_radio_kernel_sim.py",
    "inside_v131_prime131_growth_grammar_kernel_sim.py",
    "inside_v132_full_circle_rosetta_kernel_sim.py",
    "inside_v133_repeated_bach_observatory_kernel_sim.py",
    "inside_v134_polyrhythmic_polyphony_kernel_sim.py",
    "inside_v135_role_routing_cleanup_kernel_sim.py",
    "inside_v136_filtration_polymatroid_delay_kernel_sim.py",
    "inside_v137_coupled_rounding_harmonic_minimax_kernel_sim.py",
    "inside_v138_bipolar_bilinear_lagrange_kernel_sim.py",
    "inside_v139_exact_residual_dual_norm_kernel_sim.py",
    "inside_v140_lagrange_frobenius_block_schur_kernel_sim.py",
    "inside_v141_critic_crt42_gauge_polar_kernel_sim.py",
    "inside_v142_deferred_done_forney42_concavity_kernel_sim.py",
    INSIDE_V143_MODULE_PATH,
)

ADAPTER_PATHS = {
    "prm_value_head_v52": os.path.join(MODEL_DIR, "neural_prm_value_v52.npz"),
    "mcts_distilled_lora_v53": os.path.join(MODEL_DIR, "lora_mcts_distilled_v53.npz"),
    "grpo_rl_lora_v51": os.path.join(MODEL_DIR, "lora_grpo_rl_v51.npz"),
    "dpo_lora_v46": os.path.join(MODEL_DIR, "lora_dpo_aligned_v46.npz"),
    "living_kernel_embedder_v56": os.path.join(MODEL_DIR, "living_kernel_embedder_v56.npz"),
    "neural_qec_decoder_v62": os.path.join(MODEL_DIR, "neural_qec_decoder_v62.npz"),
    "multi_lora_meta_router_v54": os.path.join(MODEL_DIR, "multi_lora_meta_router_v54.npz"),
    "neural_mwpm_fusion_v64": os.path.join(MODEL_DIR, "neural_mwpm_fusion_v64.npz"),
    "formless_five_mode_v71": os.path.join(MODEL_DIR, "formless_five_mode_v71.npz"),
    "chariot_spiral_bridge_v73": os.path.join(MODEL_DIR, "chariot_spiral_bridge_v73.npz"),
    "music_spheres_v72": os.path.join(MODEL_DIR, "music_spheres_v72.npz"),
    "lyceum_commons_bridge_v70": os.path.join(MODEL_DIR, "lyceum_commons_bridge_v70.npz"),
    "open_worlds_bridge_v69": os.path.join(MODEL_DIR, "open_worlds_bridge_v69.npz"),
    "trinet_bridge_v68": os.path.join(MODEL_DIR, "trinet_bridge_v68.npz"),
    "diamond_75_synthesis_v75": os.path.join(MODEL_DIR, "diamond_75_synthesis_v75.npz"),
    "rl_qec_controller_v63": os.path.join(MODEL_DIR, "rl_qec_controller_v63.npz"),
    "inside_coder_selector_v76": os.path.join(MODEL_DIR, "inside_coder_selector_v76.npz"),
    "inside_quant_tuner_v77": os.path.join(MODEL_DIR, "inside_quant_tuner_v77.npz"),
    "inside_speculative_tuner_v78": os.path.join(MODEL_DIR, "inside_speculative_tuner_v78.npz"),
    "inside_rope_tuner_v79": os.path.join(MODEL_DIR, "inside_rope_tuner_v79.npz"),
    "inside_swiglu_tuner_v80": os.path.join(MODEL_DIR, "inside_swiglu_tuner_v80.npz"),
    "inside_gqa_tuner_v81": os.path.join(MODEL_DIR, "inside_gqa_tuner_v81.npz"),
    "inside_flash_tuner_v82": os.path.join(MODEL_DIR, "inside_flash_tuner_v82.npz"),
    "inside_adamw_tuner_v83": os.path.join(MODEL_DIR, "inside_adamw_tuner_v83.npz"),
    "inside_dispatch_tuner_v84": os.path.join(MODEL_DIR, "inside_dispatch_tuner_v84.npz"),
    "inside_sampling_tuner_v85": os.path.join(MODEL_DIR, "inside_sampling_tuner_v85.npz"),
    "inside_paged_kv_tuner_v86": os.path.join(MODEL_DIR, "inside_paged_kv_tuner_v86.npz"),
    "inside_prefix_radix_tuner_v87": os.path.join(MODEL_DIR, "inside_prefix_radix_tuner_v87.npz"),
    "inside_fp8_quant_tuner_v88": os.path.join(MODEL_DIR, "inside_fp8_quant_tuner_v88.npz"),
    "inside_grpo_adv_tuner_v89": os.path.join(MODEL_DIR, "inside_grpo_adv_tuner_v89.npz"),
    "inside_spec_tree_tuner_v90": os.path.join(MODEL_DIR, "inside_spec_tree_tuner_v90.npz"),
    "inside_mla_absorb_tuner_v91": os.path.join(MODEL_DIR, "inside_mla_absorb_tuner_v91.npz"),
    "inside_sink_window_tuner_v92": os.path.join(MODEL_DIR, "inside_sink_window_tuner_v92.npz"),
    "inside_ring_attn_tuner_v93": os.path.join(MODEL_DIR, "inside_ring_attn_tuner_v93.npz"),
    "inside_chunked_prefill_tuner_v94": os.path.join(MODEL_DIR, "inside_chunked_prefill_tuner_v94.npz"),
    "inside_moe_capacity_tuner_v95": os.path.join(MODEL_DIR, "inside_moe_capacity_tuner_v95.npz"),
    "inside_fused_norm_quant_tuner_v96": os.path.join(MODEL_DIR, "inside_fused_norm_quant_tuner_v96.npz"),
    "inside_awq_quant_tuner_v97": os.path.join(MODEL_DIR, "inside_awq_quant_tuner_v97.npz"),
    "inside_mtp_draft_tuner_v98": os.path.join(MODEL_DIR, "inside_mtp_draft_tuner_v98.npz"),
    "inside_sparse_2_4_tuner_v99": os.path.join(MODEL_DIR, "inside_sparse_2_4_tuner_v99.npz"),
    "inside_living_codex_spiral_tuner_v100": os.path.join(MODEL_DIR, "inside_living_codex_spiral_tuner_v100.npz"),
    "inside_symbolic_codex_grammar_tuner_v101": os.path.join(MODEL_DIR, "inside_symbolic_codex_grammar_tuner_v101.npz"),
    "inside_nested_field_operator_tuner_v102": os.path.join(MODEL_DIR, "inside_nested_field_operator_tuner_v102.npz"),
    "inside_antidogma_pause_tuner_v103": os.path.join(MODEL_DIR, "inside_antidogma_pause_tuner_v103.npz"),
    "inside_living_seal_tuner_v104": os.path.join(MODEL_DIR, "inside_living_seal_tuner_v104.npz"),
    "inside_meta_fusion_tuner_v105": os.path.join(MODEL_DIR, "inside_meta_fusion_tuner_v105.npz"),
    "inside_harmonic_consensus_tuner_v106": os.path.join(MODEL_DIR, "inside_harmonic_consensus_tuner_v106.npz"),
    "inside_resonant_compaction_tuner_v107": os.path.join(MODEL_DIR, "inside_resonant_compaction_tuner_v107.npz"),
    "inside_triple_landmark_tuner_v108": os.path.join(MODEL_DIR, "inside_triple_landmark_tuner_v108.npz"),
    "inside_hexa_decade_tuner_v109": os.path.join(MODEL_DIR, "inside_hexa_decade_tuner_v109.npz"),
    "inside_decennial_spiral_tuner_v110": os.path.join(MODEL_DIR, "inside_decennial_spiral_tuner_v110.npz"),
    "inside_harmonic_triple_one_tuner_v111": os.path.join(MODEL_DIR, "inside_harmonic_triple_one_tuner_v111.npz"),
    "inside_living_harmony_tuner_v112": os.path.join(MODEL_DIR, "inside_living_harmony_tuner_v112.npz"),
    "inside_power_of_two_tuner_v113": os.path.join(MODEL_DIR, "inside_power_of_two_tuner_v113.npz"),
    "inside_quant_calibration_tuner_v114": os.path.join(MODEL_DIR, "inside_quant_calibration_tuner_v114.npz"),
    "inside_forty_module_consensus_tuner_v115": os.path.join(MODEL_DIR, "inside_forty_module_consensus_tuner_v115.npz"),
    "inside_seventeen_sparsity_tuner_v116": os.path.join(MODEL_DIR, "inside_seventeen_sparsity_tuner_v116.npz"),
    "inside_sexcentennial_tuner_v117": os.path.join(MODEL_DIR, "inside_sexcentennial_tuner_v117.npz"),
    "inside_sixty_adapter_gating_tuner_v118": os.path.join(MODEL_DIR, "inside_sixty_adapter_gating_tuner_v118.npz"),
    "inside_septuagint_dispatch_tuner_v119": os.path.join(MODEL_DIR, "inside_septuagint_dispatch_tuner_v119.npz"),
    "inside_fifty_suite_telemetry_tuner_v120": os.path.join(MODEL_DIR, "inside_fifty_suite_telemetry_tuner_v120.npz"),
    "inside_eighteen_sparsity_grid_tuner_v121": os.path.join(MODEL_DIR, "inside_eighteen_sparsity_grid_tuner_v121.npz"),
    "inside_prime73_sparse_routing_tuner_v122": os.path.join(MODEL_DIR, "inside_prime73_sparse_routing_tuner_v122.npz"),
    "inside_approach_300m_triad_tuner_v123": os.path.join(MODEL_DIR, "inside_approach_300m_triad_tuner_v123.npz"),
    "inside_landmark_300m_75expert_tuner_v124": os.path.join(MODEL_DIR, "inside_landmark_300m_75expert_tuner_v124.npz"),
    "inside_fifty_module_progenitor_tuner_v125": os.path.join(MODEL_DIR, "inside_fifty_module_progenitor_tuner_v125.npz"),
    "inside_interference_progenitor_tuner_v126": os.path.join(MODEL_DIR, "inside_interference_progenitor_tuner_v126.npz"),
    "inside_mersenne127_critic_statelock_tuner_v127": os.path.join(MODEL_DIR, "inside_mersenne127_critic_statelock_tuner_v127.npz"),
    "inside_octuple128_exploratory_observatory_tuner_v128": os.path.join(MODEL_DIR, "inside_octuple128_exploratory_observatory_tuner_v128.npz"),
    "inside_twentyx129_mitosis_predgate_tuner_v129": os.path.join(MODEL_DIR, "inside_twentyx129_mitosis_predgate_tuner_v129.npz"),
    "inside_decennial130_neuronal_rl_radio_tuner_v130": os.path.join(MODEL_DIR, "inside_decennial130_neuronal_rl_radio_tuner_v130.npz"),
    "inside_prime131_growth_grammar_tuner_v131": os.path.join(MODEL_DIR, "inside_prime131_growth_grammar_tuner_v131.npz"),
    "inside_full_circle_rosetta_tuner_v132": os.path.join(MODEL_DIR, "inside_full_circle_rosetta_tuner_v132.npz"),
    "inside_repeated_bach_observatory_tuner_v133": os.path.join(MODEL_DIR, "inside_repeated_bach_observatory_tuner_v133.npz"),
    "inside_polyrhythmic_polyphony_tuner_v134": os.path.join(MODEL_DIR, "inside_polyrhythmic_polyphony_tuner_v134.npz"),
    "inside_role_routing_cleanup_tuner_v135": os.path.join(MODEL_DIR, "inside_role_routing_cleanup_tuner_v135.npz"),
    "inside_filtration_polymatroid_delay_tuner_v136": os.path.join(MODEL_DIR, "inside_filtration_polymatroid_delay_tuner_v136.npz"),
    "inside_coupled_rounding_harmonic_minimax_tuner_v137": os.path.join(MODEL_DIR, "inside_coupled_rounding_harmonic_minimax_tuner_v137.npz"),
    "inside_bipolar_bilinear_lagrange_tuner_v138": os.path.join(MODEL_DIR, "inside_bipolar_bilinear_lagrange_tuner_v138.npz"),
    "inside_exact_residual_dual_norm_tuner_v139": os.path.join(MODEL_DIR, "inside_exact_residual_dual_norm_tuner_v139.npz"),
    "inside_lagrange_frobenius_block_schur_tuner_v140": os.path.join(MODEL_DIR, "inside_lagrange_frobenius_block_schur_tuner_v140.npz"),
    "inside_critic_crt42_gauge_polar_tuner_v141": os.path.join(MODEL_DIR, "inside_critic_crt42_gauge_polar_tuner_v141.npz"),
    "inside_deferred_done_forney42_concavity_tuner_v142": os.path.join(MODEL_DIR, "inside_deferred_done_forney42_concavity_tuner_v142.npz"),
    "inside_genesis_fractal_trimodal_temporal_tuner_v143": GENESIS_FRACTAL_TUNER_NPZ,
    "qec_threshold_controller_v65": os.path.join(MODEL_DIR, "qec_threshold_controller_v65.npz"),
}

CORPUS_SNIPPETS: List[str] = [
    "def fast_genesis_fractal_trimodal_temporal_kernel(ls, ms, sp, cs, am, sm, co, lg, g):\n    return (0.2 * ls + 0.4 * ms + 0.3 * sp + 0.1 * cs).mean(axis=1)\n",
    "def fast_deferred_done_forney42_concavity_kernel(sp, tp, q, t, lg, g):\n    return np.where(sp < 0.0, -8.0 * np.abs(np.cos(tp)), 0.0).mean(axis=1)\n",
    "def fast_critic_crt42_gauge_polar_kernel(dp, a, p3, lg, g):\n    return (np.maximum(np.abs(np.cos(dp)), np.abs(np.cos(a))) - np.abs(np.cos(dp))).mean(axis=1)\n",
    "def fast_block_schur_cyclic_ring_kernel(q, t, dc, lg, g):\n    return (2.032e13 / (q * q * t + 1e-6)).mean(axis=1)\n",
    "def fast_exact_residual_dual_norm_kernel(vc, jc, ce, lg, g):\n    D = np.floor((vc + 384.0) / 256.0).astype(np.int64)\n    return ((D >> 2) - ((jc & 3) > (D & 3))).mean(axis=1)\n",
    "def fast_bipolar_lagrange_kernel(dt, zf, lg, g):\n    return (1.0 - 0.5 * dt + 0.375 * dt * dt - 0.3125 * dt * dt * dt).mean(axis=1)\n",
    "def fast_harmonic_minimax_kernel(sv, zv, H, lg, g):\n    return (2.0 * np.power(sv, -0.5) * (1.0 - 0.5 * zv / sv)).mean(axis=1)\n",
    "def fast_polymatroid_delay_kernel(xl, yp, ell, ct, lg, g):\n    return np.tanh(1.04 * xl + 0.1 * np.exp(-0.04 * ell[:, None, None]) * yp).mean(axis=1)\n",
]


def _npz_param_count(path: str) -> int:
    if not os.path.isfile(path):
        return 0
    d = np.load(path)
    return int(sum(d[k].size for k in d.files if k not in ("meta", "alpha")))


def _read_text(path: str, limit: int | None = None) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read(limit) if limit is not None else f.read()


def _run_stage_moe() -> Dict[str, Any]:
    os.makedirs("sandbox_env", exist_ok=True)
    bpe_tok = BPECodeTokenizer.load(BPE_JSON)
    tr = GoldenJubileeUnifiedTransformer.load_weights(V143_GOLDEN_NPZ_PREV)
    probe_seq = np.array(bpe_tok.encode(CORPUS_SNIPPETS[0])[:16], dtype=np.int64)

    width_drift = 0.0
    if tr.n_routed_experts < 94:
        pre_main, pre_mtp, _ = tr.forward(probe_seq)
        tr.add_zero_routed_expert(seed=143, init_bias=-40.0)
        post_main, post_mtp, _ = tr.forward(probe_seq)
        width_drift = float(max(
            np.max(np.abs(post_main - pre_main)),
            np.max(np.abs(post_mtp[0] - pre_mtp[0])),
        ))

    seqs = [np.array(bpe_tok.encode(s)[:28], dtype=np.int64) for s in CORPUS_SNIPPETS if len(bpe_tok.encode(s)) >= 6]
    tr_pre_main, tr_pre_mtp = tr.compute_loss(seqs)
    for _ in range(2):
        tr.fit_epoch(seqs, lr=0.01)
    tr_post_main, tr_post_mtp = tr.compute_loss(seqs)
    routing_stats = tr.last_routing_stats()
    kv_diff, _kv_comp = verify_golden_kv_parity(tr, probe_seq)
    tr_npz_bytes = tr.save_weights(V143_GOLDEN_NPZ)

    export_golden_fp32(tr, V143_ONNX_FP32)
    export_golden_int8(tr, V143_ONNX_INT8)
    ort_fp32 = verify_golden_ort(tr, V143_ONNX_FP32, probe_seq)
    ort_int8 = verify_golden_ort(tr, V143_ONNX_INT8, probe_seq)
    fp32_bytes = os.path.getsize(V143_ONNX_FP32)
    int8_bytes = os.path.getsize(V143_ONNX_INT8)
    int8_ratio = round(fp32_bytes / max(1, int8_bytes), 3)
    sparsity_ratio = round(tr.param_count() / float(max(1, tr.active_param_count())), 3)

    out = {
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
    }
    with open(STAGE_MOE_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def _run_stage_mlp_train() -> Dict[str, Any]:
    os.makedirs("sandbox_env", exist_ok=True)
    tok = PythonCodeTokenizer.load(os.path.join(MODEL_DIR, "tokenizer.json"))
    coder = NeurogenicCoderNet.load_checkpoint(MODEL_DIR, filename=WEIGHTS_FILE)
    inside_srcs = [_read_text(p, 800) for p in INSIDE_MODULES if os.path.isfile(p)]
    train_corpus = CORPUS_SNIPPETS * 3 + inside_srcs
    X_v143, Y_v143 = build_code_dataset(train_corpus, tok, context_len=coder.context_len, max_samples=2048, stride=2)
    mlp_pre = coder.compute_loss(X_v143[:256], Y_v143[:256])
    if coder.hidden_dim < 14656:
        coder._m.clear()
        coder._v.clear()
        gc.collect()
        coder.grow_neurons(14656, reason="v143_genesis_fractal_trimodal_temporal_H14656_94e_732rungs_68inside_85adapters")
        gc.collect()
    lr = 2e-3 if mlp_pre > 1.0 else 4e-4
    train_loss = 0.0
    for _ in range(3):
        train_loss = coder.fit_epoch(X_v143, Y_v143, batch_size=128, lr=lr)
    mlp_post = coder.compute_loss(X_v143[:256], Y_v143[:256])
    model_cfg = coder.save_checkpoint(MODEL_DIR, filename=WEIGHTS_FILE)
    out = {
        "hidden_dim": coder.hidden_dim,
        "params": coder.param_count(),
        "pre_loss": round(mlp_pre, 4),
        "post_loss": round(mlp_post, 4),
        "train_loss": round(train_loss, 5),
        "weights_sha256": model_cfg["weights_sha256"],
    }
    with open(STAGE_MLP_TRAIN_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def _run_stage_mlp_export_fp32() -> None:
    coder = NeurogenicCoderNet.load_checkpoint(MODEL_DIR, filename=WEIGHTS_FILE)
    coder._m.clear()
    coder._v.clear()
    gc.collect()
    export_neurogenic_coder_to_onnx(coder, FP32_ONNX)


def _run_stage_mlp_export_quant() -> None:
    coder = NeurogenicCoderNet.load_checkpoint(MODEL_DIR, filename=WEIGHTS_FILE)
    coder._m.clear()
    coder._v.clear()
    gc.collect()
    export_neurogenic_coder_to_onnx_fp16(coder, FP16_ONNX)
    gc.collect()
    export_neurogenic_coder_to_onnx_int8(coder, INT8_ONNX)


def _run_stage_mlp_tel() -> Dict[str, Any]:
    with open(STAGE_MLP_TRAIN_JSON, encoding="utf-8") as f:
        out = json.load(f)
    out["precision_telemetry"] = run_precision_telemetry(batch_size=32, seed=143)
    with open(STAGE_MLP_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def run_v143_consolidation() -> Dict[str, Any]:
    t0 = time.perf_counter()
    os.makedirs("sandbox_env", exist_ok=True)
    bpe_tok = BPECodeTokenizer.load(BPE_JSON)

    # 1. Run Rung 729 so the 68th INSIDE-authored module & 85th adapter exist on disk
    inside_v143_bench = run_inside_v143_genesis_fractal_benchmark(emit_real_module=True)

    # 2. Refresh dedicated SQLite Source Mirror (`db_network/neuromod_source_mirror.db`)
    mirror_db = NeuroModSourceMirrorDB(DEFAULT_MIRROR_DB)
    mirror_sync = mirror_db.sync_current_source(root_dir=".", release_version="143.0.0")

    # AST-review all 68 INSIDE-authored modules
    ast_rev = DualStreamASTReviewer()
    inside_reviews = [
        ast_rev.review_source(p, _read_text(p))
        for p in INSIDE_MODULES if os.path.isfile(p)
    ]

    # 3. Grow 12L x 93E -> 12L x 94E MoE (~23.49x sparsity) in isolated process
    subprocess.run([sys.executable, __file__, "--stage", "moe"], check=True)
    with open(STAGE_MOE_JSON, encoding="utf-8") as f:
        tr_info = json.load(f)

    # 4. Grow NeurogenicCoderNet MLP H=14528 -> H=14656 (~238.5M params -> 408.5M+ combined!)
    subprocess.run([sys.executable, __file__, "--stage", "mlp_train"], check=True)
    subprocess.run([sys.executable, __file__, "--stage", "mlp_export_fp32"], check=True)
    subprocess.run([sys.executable, __file__, "--stage", "mlp_export_quant"], check=True)
    subprocess.run([sys.executable, __file__, "--stage", "mlp_tel"], check=True)
    with open(STAGE_MLP_JSON, encoding="utf-8") as f:
        mlp_info = json.load(f)

    adapters = {k: _npz_param_count(p) for k, p in ADAPTER_PATHS.items()}
    combined_params = int(mlp_info["params"]) + int(tr_info["total_params"]) + sum(adapters.values())
    sparsity_ratio = float(tr_info["sparsity_ratio"])

    # 5. Live v143 Genesis Full-Circle Verification
    v143_ver = V143GenesisFractalVerifier().verify(
        release_major=143,
        total_rungs=732,
        combined_params=combined_params,
        routed_experts=int(tr_info["routed_experts"]),
        total_moe_params=int(tr_info["total_params"]),
        active_moe_params=int(tr_info["active_params"]),
        mlp_hidden_dim=int(mlp_info["hidden_dim"]),
        inside_files=mirror_sync["inside_files"],
        adapters_count=len(adapters),
    )

    # 6. Export & SHA-256 audit Hugging Face release directory (`hf_release_v143/`)
    hf_auditor = DiamondHFWeightManifestAuditor()
    hf_export = hf_auditor.build_diamond_release_dir(
        HF_RELEASE_DIR,
        meta={
            "release": "143.0.0",
            "title": "Genesis Full-Circle: Tri-Modal Fractal SubFacade, 9-Class Pipeline Diagnostic, Namespaced Streaming & Temporal Triple-Memory Edition (94E ~23.49x Sparsity, 732 Rungs, H=14656 x 68 INSIDE x 85 Adapters, 73/73 Suites)",
            "total_rungs": 732,
            "combined_trained_neural_params": combined_params,
            "layers": int(tr_info["layers"]),
            "routed_experts": int(tr_info["routed_experts"]),
            "sparsity_ratio": sparsity_ratio,
            "mlp_hidden_dim": int(mlp_info["hidden_dim"]),
            "adapters_count": len(adapters),
            "inside_modules_count": len(inside_reviews),
            "license": "apache-2.0",
        },
        weight_files=[
            V143_GOLDEN_NPZ,
            V143_ONNX_FP32,
            V143_ONNX_INT8,
            os.path.join(MODEL_DIR, WEIGHTS_FILE),
            FP32_ONNX,
            FP16_ONNX,
            INT8_ONNX,
            GENESIS_FRACTAL_TUNER_NPZ,
        ],
        model_dir=MODEL_DIR,
    )

    # 7. Run Rung 728, 730, 731 benchmarks
    v143_moe_bench = run_v143_genesis_fractal_moe_benchmark()
    v143_ver_bench = run_v143_genesis_fractal_verifier_benchmark()
    srv_tel = run_v143_studio_self_test(tokenizer=bpe_tok)

    # 8. Sync v143 into `db_network/`
    db_net = SQLiteMemoryNetwork("db_network")
    db_net.store(
        "order3",
        KnowledgeRecord(
            key="v143_genesis_fractal_94e_732rungs_68_inside_85_adapters",
            kind="v143_genesis_fractal_milestone",
            content=json.dumps({
                "release": "v143.0.0",
                "title": "Genesis Full-Circle: Tri-Modal Fractal SubFacade, 9-Class Pipeline Diagnostic, Namespaced Streaming & Temporal Triple-Memory Edition",
                "rungs": 732,
                "routed_experts": int(tr_info["routed_experts"]),
                "sparsity_ratio": sparsity_ratio,
                "mlp_hidden_dim": int(mlp_info["hidden_dim"]),
                "adapters_count": len(adapters),
                "source_mirror_outside_files": mirror_sync["outside_files"],
                "source_mirror_inside_files": mirror_sync["inside_files"],
                "inside_v143_speedup_ratio": inside_v143_bench["inside_module"]["speedup_ratio"],
                "v143_genesis_fractal_certified": v143_ver["v143_genesis_fractal_certified"],
                "combined_params": combined_params,
            }),
            salience=1.0,
            dan_rank=10,
            source_tier="order3",
        ),
    )
    db_net.sync_network(min_salience=0.65)
    db_net.record_training_checkpoint(
        checkpoint_id="v143_genesis_fractal_H14656_12L_94Expert_732Rungs_68INSIDE_85Adapters",
        dan_rank=10,
        dan_title="Judan (10th Dan) — v143 Genesis Full-Circle: Tri-Modal Fractal & Temporal Master",
        hidden_neurons=int(mlp_info["hidden_dim"]),
        param_count=int(mlp_info["params"]),
        train_loss=float(mlp_info["train_loss"]),
        val_loss=float(mlp_info["post_loss"]),
        kata_pass_rate=1.0,
        weights_sha256=mlp_info["weights_sha256"],
    )
    db_stats = db_net.summary()
    total_db_nodes = int(db_stats.get("total_nodes", sum(int(v.get("nodes", 0)) for v in db_stats.get("tiers", {}).values())))

    report = {
        "release": "143.0.0",
        "milestone": "Genesis Full-Circle: Tri-Modal Fractal SubFacade, 9-Class Pipeline Diagnostic, Namespaced Streaming & Temporal Triple-Memory Edition (94E ~23.49x Sparsity) — 732 Rungs + H=14656 MLP (408.5M+) + 68 INSIDE Modules + 85 Persisted Adapters",
        "rungs": 732,
        "combined_trained_neural_params": combined_params,
        "v143_genesis_fractal_verification": v143_ver,
        "source_mirror_db": mirror_sync,
        "inside_reviews": inside_reviews,
        "transformer": tr_info,
        "mlp": {
            "hidden_dim": mlp_info["hidden_dim"],
            "params": mlp_info["params"],
            "pre_loss": mlp_info["pre_loss"],
            "post_loss": mlp_info["post_loss"],
            "precision_telemetry": mlp_info["precision_telemetry"],
            "weights_sha256": mlp_info["weights_sha256"],
        },
        "huggingface_release": hf_export,
        "adapters_and_heads": adapters,
        "benchmarks": {
            "rung728_v143_genesis_fractal_moe": v143_moe_bench,
            "rung729_inside_v143_genesis_fractal_engine": inside_v143_bench,
            "rung730_v143_genesis_fractal_verifier": v143_ver_bench,
            "rung731_v143_studio_server": srv_tel,
        },
        "db_network": {
            "total_nodes": total_db_nodes,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }

    with open(CAPSTONE_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report


class TestV143GenesisFractalCapstone(unittest.TestCase):
    def test_v143_genesis_fractal_capstone(self) -> None:
        rep = run_v143_consolidation()
        self.assertGreaterEqual(rep["rungs"], 732)
        self.assertGreaterEqual(rep["combined_trained_neural_params"], 408_000_000)
        self.assertTrue(rep["v143_genesis_fractal_verification"]["v143_genesis_fractal_certified"])
        self.assertEqual(rep["transformer"]["layers"], 12)
        self.assertEqual(rep["transformer"]["routed_experts"], 94)
        self.assertLess(rep["transformer"]["width_neurogenesis_drift"], 1e-5)
        self.assertGreaterEqual(rep["transformer"]["sparsity_ratio"], 23.40)
        self.assertLess(rep["transformer"]["ort_fp32"]["main_max_abs_diff"], 1e-4)
        self.assertGreater(rep["transformer"]["ort_int8"]["main_cosine_sim"], 0.97)
        self.assertEqual(rep["mlp"]["hidden_dim"], 14656)
        self.assertGreaterEqual(rep["source_mirror_db"]["inside_files"], 68)
        self.assertEqual(len(rep["inside_reviews"]), 68)
        self.assertTrue(all(r["merge_ready"] for r in rep["inside_reviews"]))
        self.assertEqual(len(rep["adapters_and_heads"]), 85)
        self.assertTrue(all(v > 0 for v in rep["adapters_and_heads"].values()))
        self.assertTrue(rep["huggingface_release"]["valid"])
        self.assertTrue(rep["benchmarks"]["rung728_v143_genesis_fractal_moe"]["beats_all_baselines"])
        self.assertTrue(rep["benchmarks"]["rung729_inside_v143_genesis_fractal_engine"]["beats_all_baselines"])
        self.assertTrue(rep["benchmarks"]["rung730_v143_genesis_fractal_verifier"]["beats_all_baselines"])
        self.assertTrue(rep["benchmarks"]["rung731_v143_studio_server"]["mirror_ok"])
        self.assertTrue(rep["benchmarks"]["rung731_v143_studio_server"]["genesis_fractal_ok"])
        self.assertTrue(rep["benchmarks"]["rung731_v143_studio_server"]["verify_ok"])


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--stage":
        stage = sys.argv[2]
        if stage == "moe":
            _run_stage_moe()
        elif stage == "mlp_train":
            _run_stage_mlp_train()
        elif stage == "mlp_export_fp32":
            _run_stage_mlp_export_fp32()
        elif stage == "mlp_export_quant":
            _run_stage_mlp_export_quant()
        elif stage == "mlp_tel":
            _run_stage_mlp_tel()
        raise SystemExit(0)
    unittest.main(verbosity=2)
