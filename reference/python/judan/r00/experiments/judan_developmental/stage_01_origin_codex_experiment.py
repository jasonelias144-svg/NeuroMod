#!/usr/bin/env python3
"""
Judan Developmental Learning Protocol — Stage 1: Planting the Acorn
Records #1 (living_harmony_origin_seed.txt) & #2 (002-CGPT-Living_Codex.txt)

Scientific Design:
  - Fixed Architecture: NeuroMod v144.0.0 (GoldenJubileeUnifiedTransformer, 12L x 95E)
  - Frozen Stage 0 Baseline: models/neuromod-coder-neurogenic/golden_414m_v144_weights.npz
  - Strict Chronological 80/20 Train/Val Splits (zero window overlap)
  - Catastrophic Forgetting Control: Held-out Python Code Retention Anchor
  - Matched Two-Arm Comparison (identical data, order, LR, grad clip, epochs):
      Arm A (Fixed Active-Set Control): Fine-tune Stage 0 as-is (dormant experts left at -12/-40).
      Arm B (Dormant Expert Awakening): Awaken 2 dormant reserve experts per layer (setting
             b_router=0.0 and tiny W_router symmetry-breaking N(0, 1e-3), W_down remains 0.0)
             with ZERO added parameters (still 171,803,124 MoE / 414,720,579 combined).
  - Save/Restore Continuity Verification: Reload saved Stage 1 checkpoint into a fresh model
    and verify 0.0 max absolute logit difference and identical validation loss.
"""

import gc
import hashlib
import json
import math
import os
import time
from datetime import datetime, timezone
from typing import Dict, List, Tuple

import numpy as np

from bpe_subword_tokenizer_sim import BPECodeTokenizer
from golden_jubilee_unified_transformer_sim import GoldenJubileeUnifiedTransformer


BASELINE_WEIGHTS = "models/neuromod-coder-neurogenic/golden_414m_v144_weights.npz"
TOKENIZER_PATH = "models/neuromod-coder-neurogenic/bpe_tokenizer_v38.json"
MANIFEST_PATH = "project_history/corpus_100_manifest.json"
RECORD_1_PATH = "project_history/living_harmony_origin_seed.txt"
RECORD_2_PATH = "project_history/002-CGPT-Living_Codex.txt"
CODE_ANCHOR_PATH = "golden_jubilee_unified_transformer_sim.py"

OUT_DIR = "experiments/judan_developmental"
MODEL_OUT_DIR = "models/judan_developmental"
STAGE1_WEIGHTS_OUT = os.path.join(MODEL_OUT_DIR, "stage_01_judan_weights.npz")
RESULTS_JSON_OUT = os.path.join(OUT_DIR, "stage_01_protocol_and_results.json")
LEDGER_JSON_OUT = os.path.join(OUT_DIR, "developmental_ledger.json")

SEED = 144
EPOCHS = 3
LR = 0.02
GRAD_CLIP = 1.0
N_TRAIN_R1 = 20
N_TRAIN_R2 = 28
N_VAL_R1 = 60
N_VAL_R2 = 80
N_VAL_CODE = 60
AWAKEN_PER_LAYER = 2


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_record_texts() -> Tuple[str, str, str, str, str]:
    with open(RECORD_1_PATH, "rb") as f:
        r1_bytes = f.read()
    r1_sha = sha256_bytes(r1_bytes)
    r1_text = r1_bytes.decode("utf-8", errors="replace")

    with open(RECORD_2_PATH, "rb") as f:
        r2_bytes = f.read()
    r2_sha = sha256_bytes(r2_bytes)
    r2_text = r2_bytes.decode("utf-8", errors="replace")

    with open(CODE_ANCHOR_PATH, "r", encoding="utf-8", errors="replace") as f:
        code_text = f.read()

    return r1_text, r1_sha, r2_text, r2_sha, code_text


def make_non_overlapping_windows(token_ids: List[int], seq_len: int) -> List[np.ndarray]:
    n_win = len(token_ids) // seq_len
    return [
        np.array(token_ids[i * seq_len : (i + 1) * seq_len], dtype=np.int64)
        for i in range(n_win)
    ]


def sample_evenly(items: List[np.ndarray], k: int) -> List[np.ndarray]:
    if len(items) <= k:
        return list(items)
    idx = np.linspace(0, len(items) - 1, k, dtype=int)
    return [items[int(i)] for i in idx]


def chronological_split(
    token_ids: List[int], seq_len: int, train_frac: float = 0.8
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    windows = make_non_overlapping_windows(token_ids, seq_len)
    split_idx = int(len(windows) * train_frac)
    return windows[:split_idx], windows[split_idx:]


def inspect_expert_anatomy(model: GoldenJubileeUnifiedTransformer) -> Dict:
    per_layer = []
    total_active_bias = 0
    total_nonzero_wdown = 0
    total_slots = 0
    for li, blk in enumerate(model.blocks):
        n_e = blk.b_router.shape[0]
        total_slots += n_e
        b_active = int((blk.b_router > -1.0).sum())
        w_norms = np.linalg.norm(blk.W_down.reshape(n_e, -1), axis=1)
        w_nz = int((w_norms > 1e-6).sum())
        total_active_bias += b_active
        total_nonzero_wdown += w_nz
        per_layer.append({
            "layer": li,
            "experts_total": n_e,
            "b_router_gt_neg1": b_active,
            "w_down_nonzero": w_nz,
        })
    return {
        "total_expert_slots": total_slots,
        "total_b_router_gt_neg1": total_active_bias,
        "total_w_down_nonzero": total_nonzero_wdown,
        "dormant_slots": total_slots - total_nonzero_wdown,
        "active_slot_pct": round(100.0 * total_nonzero_wdown / max(1, total_slots), 2),
        "per_layer": per_layer,
    }


def evaluate_suite(
    model: GoldenJubileeUnifiedTransformer,
    val_r1: List[np.ndarray],
    val_r2: List[np.ndarray],
    val_code: List[np.ndarray],
) -> Dict:
    r1_main, r1_mtp = model.compute_loss(val_r1)
    r2_main, r2_mtp = model.compute_loss(val_r2)
    r2_routing = model.last_routing_stats()
    code_main, code_mtp = model.compute_loss(val_code)

    usage = np.array(r2_routing["routed_expert_usage"], dtype=np.float64)
    active_routed = int((usage > 0.0001).sum())
    top5_idx = np.argsort(-usage)[:5].tolist()
    top5 = [{"expert": int(i), "share": round(float(usage[i]), 4)} for i in top5_idx]

    return {
        "val_record1_origin_seed": {
            "main_loss": round(float(r1_main), 4),
            "perplexity": round(float(math.exp(min(20.0, r1_main))), 2),
            "mtp_loss": round(float(r1_mtp), 4),
            "n_seqs": len(val_r1),
        },
        "val_record2_living_codex": {
            "main_loss": round(float(r2_main), 4),
            "perplexity": round(float(math.exp(min(20.0, r2_main))), 2),
            "mtp_loss": round(float(r2_mtp), 4),
            "n_seqs": len(val_r2),
        },
        "val_code_retention_anchor": {
            "main_loss": round(float(code_main), 4),
            "perplexity": round(float(math.exp(min(20.0, code_main))), 2),
            "mtp_loss": round(float(code_mtp), 4),
            "n_seqs": len(val_code),
        },
        "routing_telemetry_on_val_r2": {
            "aux_loss": r2_routing["aux_loss"],
            "normalized_entropy": r2_routing["normalized_entropy"],
            "active_experts_gt_0p01pct": active_routed,
            "top5_experts": top5,
        },
    }


def awaken_dormant_experts(
    model: GoldenJubileeUnifiedTransformer, k_per_layer: int, seed: int
) -> Dict[int, List[int]]:
    rng = np.random.default_rng(seed)
    awakened = {}
    for li, blk in enumerate(model.blocks):
        dormant_idx = [int(i) for i in range(blk.b_router.shape[0]) if blk.b_router[i] < -1.0]
        chosen = dormant_idx[:k_per_layer]
        for idx in chosen:
            blk.b_router[idx] = np.float32(0.0)
            blk.W_router[:, idx] = (rng.standard_normal((model.d_model,)) * 1e-3).astype(np.float32)
        awakened[li] = chosen
    return awakened


def measure_awakened_usage(
    model: GoldenJubileeUnifiedTransformer,
    seqs: List[np.ndarray],
    awakened_map: Dict[int, List[int]],
) -> Dict:
    total_awakened_hits = 0
    total_slots = 0
    for seq in seqs[:20]:
        _, _, cache = model.forward(seq[:-1], return_cache=True)
        for li, blk_cache in enumerate(cache["layer_caches"]):
            topk = blk_cache["topk_idx"]
            aw = list(awakened_map[li])
            hits = int(np.isin(topk, aw).sum())
            total_awakened_hits += hits
            total_slots += int(topk.size)

    awakened_wnorms = []
    for li, slots in awakened_map.items():
        for s in slots:
            awakened_wnorms.append(float(np.linalg.norm(model.blocks[li].W_down[s])))

    return {
        "awakened_routing_share_pct": round(100.0 * total_awakened_hits / max(1, total_slots), 2),
        "awakened_w_down_l2_min": round(min(awakened_wnorms), 5) if awakened_wnorms else 0.0,
        "awakened_w_down_l2_mean": round(float(np.mean(awakened_wnorms)), 5) if awakened_wnorms else 0.0,
        "awakened_w_down_l2_max": round(max(awakened_wnorms), 5) if awakened_wnorms else 0.0,
        "awakened_slots_per_layer": {str(k): v for k, v in awakened_map.items()},
    }


def run_arm(
    arm_name: str,
    train_seqs: List[np.ndarray],
    val_r1: List[np.ndarray],
    val_r2: List[np.ndarray],
    val_code: List[np.ndarray],
    awaken: bool = False,
    save_path: str = "",
) -> Tuple[Dict, GoldenJubileeUnifiedTransformer]:
    t0 = time.time()
    model = GoldenJubileeUnifiedTransformer.load_weights(BASELINE_WEIGHTS)
    awakened_map = None
    post_awaken_pre_train = None

    if awaken:
        awakened_map = awaken_dormant_experts(model, AWAKEN_PER_LAYER, seed=SEED + 77)
        post_awaken_pre_train = evaluate_suite(model, val_r1, val_r2, val_code)

    rng = np.random.default_rng(SEED)
    epoch_logs = []
    for ep in range(1, EPOCHS + 1):
        order = rng.permutation(len(train_seqs))
        ep_seqs = [train_seqs[int(i)] for i in order]
        ep_t0 = time.time()
        tr_main, tr_mtp, tr_aux = model.fit_epoch(ep_seqs, lr=LR, grad_clip=GRAD_CLIP)
        ep_dt = time.time() - ep_t0
        epoch_logs.append({
            "epoch": ep,
            "train_main_loss": round(float(tr_main), 4),
            "train_mtp_loss": round(float(tr_mtp), 4),
            "train_aux_loss": round(float(tr_aux), 4),
            "elapsed_sec": round(ep_dt, 2),
        })
        print(
            f"[{arm_name}] Epoch {ep}/{EPOCHS}: train_main={tr_main:.4f}, "
            f"train_mtp={tr_mtp:.4f}, aux={tr_aux:.4f} ({ep_dt:.1f}s)",
            flush=True,
        )

    final_eval = evaluate_suite(model, val_r1, val_r2, val_code)
    anatomy_after = inspect_expert_anatomy(model)
    arm_result = {
        "arm_name": arm_name,
        "awaken_dormant_experts": awaken,
        "param_count": model.param_count(),
        "active_param_count": model.active_param_count(),
        "post_awaken_pre_train_eval": post_awaken_pre_train,
        "epoch_logs": epoch_logs,
        "final_eval": final_eval,
        "anatomy_after": {
            "total_expert_slots": anatomy_after["total_expert_slots"],
            "total_b_router_gt_neg1": anatomy_after["total_b_router_gt_neg1"],
            "total_w_down_nonzero": anatomy_after["total_w_down_nonzero"],
            "active_slot_pct": anatomy_after["active_slot_pct"],
        },
        "total_elapsed_sec": round(time.time() - t0, 2),
    }
    if awakened_map is not None:
        arm_result["awakened_telemetry"] = measure_awakened_usage(model, val_r2, awakened_map)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        model.save_weights(save_path)

    return arm_result, model


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(MODEL_OUT_DIR, exist_ok=True)
    t_start = time.time()

    tok = BPECodeTokenizer.load(TOKENIZER_PATH)
    r1_text, r1_sha, r2_text, r2_sha, code_text = load_record_texts()

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    assert manifest["records"][0]["sha256"] == r1_sha, "Record #1 SHA-256 mismatch!"
    assert manifest["records"][1]["sha256"] == r2_sha, "Record #2 SHA-256 mismatch!"

    r1_ids = tok.encode(r1_text)
    r2_ids = tok.encode(r2_text)
    code_ids = tok.encode(code_text)

    seq_len = 17  # context_len (16) + 1 target token
    r1_tr_pool, r1_va_pool = chronological_split(r1_ids, seq_len, 0.8)
    r2_tr_pool, r2_va_pool = chronological_split(r2_ids, seq_len, 0.8)
    code_windows = make_non_overlapping_windows(code_ids, seq_len)

    train_r1 = sample_evenly(r1_tr_pool, N_TRAIN_R1)
    train_r2 = sample_evenly(r2_tr_pool, N_TRAIN_R2)
    train_seqs = train_r1 + train_r2

    val_r1 = sample_evenly(r1_va_pool, N_VAL_R1)
    val_r2 = sample_evenly(r2_va_pool, N_VAL_R2)
    val_code = sample_evenly(code_windows, N_VAL_CODE)

    print(
        f"Data prepared: R1={len(r1_ids):,} toks ({len(train_r1)} tr / {len(val_r1)} val), "
        f"R2={len(r2_ids):,} toks ({len(train_r2)} tr / {len(val_r2)} val), "
        f"CodeAnchor={len(val_code)} val seqs",
        flush=True,
    )

    # 1. Stage 0 Frozen Baseline Evaluation
    print("Evaluating Stage 0 frozen baseline...", flush=True)
    m0 = GoldenJubileeUnifiedTransformer.load_weights(BASELINE_WEIGHTS)
    stage0_anatomy = inspect_expert_anatomy(m0)
    stage0_eval = evaluate_suite(m0, val_r1, val_r2, val_code)
    baseline_params = m0.param_count()
    baseline_active = m0.active_param_count()
    baseline_sha = sha256_file(BASELINE_WEIGHTS)
    del m0
    gc.collect()

    print(
        f"[Stage 0] R1_val={stage0_eval['val_record1_origin_seed']['main_loss']:.4f}, "
        f"R2_val={stage0_eval['val_record2_living_codex']['main_loss']:.4f}, "
        f"Code_val={stage0_eval['val_code_retention_anchor']['main_loss']:.4f}, "
        f"ActiveSlots={stage0_anatomy['total_w_down_nonzero']}/{stage0_anatomy['total_expert_slots']}",
        flush=True,
    )

    # 2. Arm A: Fixed Active-Set Control
    arm_a_res, m_a = run_arm(
        "Arm_A_Fixed_Active_Set",
        train_seqs,
        val_r1,
        val_r2,
        val_code,
        awaken=False,
        save_path=os.path.join(MODEL_OUT_DIR, "stage_01_arm_a_tmp.npz"),
    )
    del m_a
    gc.collect()

    # 3. Arm B: Dormant Expert Awakening (+2 dormant slots/layer)
    arm_b_res, m_b = run_arm(
        "Arm_B_Dormant_Awakening",
        train_seqs,
        val_r1,
        val_r2,
        val_code,
        awaken=True,
        save_path=os.path.join(MODEL_OUT_DIR, "stage_01_arm_b_tmp.npz"),
    )

    score_a = 0.5 * (
        arm_a_res["final_eval"]["val_record1_origin_seed"]["main_loss"]
        + arm_a_res["final_eval"]["val_record2_living_codex"]["main_loss"]
    )
    score_b = 0.5 * (
        arm_b_res["final_eval"]["val_record1_origin_seed"]["main_loss"]
        + arm_b_res["final_eval"]["val_record2_living_codex"]["main_loss"]
    )
    winner = "Arm_B_Dormant_Awakening" if score_b <= score_a else "Arm_A_Fixed_Active_Set"

    if winner == "Arm_B_Dormant_Awakening":
        os.replace(os.path.join(MODEL_OUT_DIR, "stage_01_arm_b_tmp.npz"), STAGE1_WEIGHTS_OUT)
        os.remove(os.path.join(MODEL_OUT_DIR, "stage_01_arm_a_tmp.npz"))
        winner_model = m_b
    else:
        os.replace(os.path.join(MODEL_OUT_DIR, "stage_01_arm_a_tmp.npz"), STAGE1_WEIGHTS_OUT)
        os.remove(os.path.join(MODEL_OUT_DIR, "stage_01_arm_b_tmp.npz"))
        del m_b
        gc.collect()
        winner_model = GoldenJubileeUnifiedTransformer.load_weights(STAGE1_WEIGHTS_OUT)

    # 4. Save / Restore Continuity Verification
    probe_seq = val_r2[0][:-1]
    logits_before, _, _ = winner_model.forward(probe_seq, return_cache=False)
    r2_loss_before, _ = winner_model.compute_loss(val_r2[:10])
    del winner_model
    gc.collect()

    reloaded = GoldenJubileeUnifiedTransformer.load_weights(STAGE1_WEIGHTS_OUT)
    logits_after, _, _ = reloaded.forward(probe_seq, return_cache=False)
    r2_loss_after, _ = reloaded.compute_loss(val_r2[:10])
    max_abs_logit_diff = float(np.max(np.abs(logits_before - logits_after)))
    loss_diff = abs(float(r2_loss_before) - float(r2_loss_after))
    stage1_sha = sha256_file(STAGE1_WEIGHTS_OUT)
    del reloaded
    gc.collect()

    results = {
        "experiment": "Judan_Developmental_Stage_01_Origin_and_Living_Codex",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "architecture_version": "NeuroMod v144.0.0",
        "records_covered": [
            {
                "index": 1,
                "filename": "living_harmony_origin_seed.txt",
                "sha256": r1_sha,
                "total_tokens": len(r1_ids),
                "train_seqs": len(train_r1),
                "val_seqs": len(val_r1),
            },
            {
                "index": 2,
                "filename": "002-CGPT-Living_Codex.txt",
                "sha256": r2_sha,
                "total_tokens": len(r2_ids),
                "train_seqs": len(train_r2),
                "val_seqs": len(val_r2),
            },
        ],
        "hyperparameters": {
            "seed": SEED,
            "epochs": EPOCHS,
            "lr": LR,
            "grad_clip": GRAD_CLIP,
            "seq_len": seq_len,
            "awaken_per_layer": AWAKEN_PER_LAYER,
        },
        "stage_0_baseline": {
            "weights_path": BASELINE_WEIGHTS,
            "sha256": baseline_sha,
            "moe_param_count": baseline_params,
            "moe_active_param_count": baseline_active,
            "anatomy": {
                "total_expert_slots": stage0_anatomy["total_expert_slots"],
                "total_b_router_gt_neg1": stage0_anatomy["total_b_router_gt_neg1"],
                "total_w_down_nonzero": stage0_anatomy["total_w_down_nonzero"],
                "dormant_slots": stage0_anatomy["dormant_slots"],
                "active_slot_pct": stage0_anatomy["active_slot_pct"],
            },
            "eval": stage0_eval,
        },
        "arm_a_fixed_active_set": arm_a_res,
        "arm_b_dormant_awakening": arm_b_res,
        "selection": {
            "arm_a_mean_record_val_loss": round(score_a, 4),
            "arm_b_mean_record_val_loss": round(score_b, 4),
            "selected_winner": winner,
            "saved_checkpoint": STAGE1_WEIGHTS_OUT,
            "saved_checkpoint_sha256": stage1_sha,
        },
        "save_restore_parity": {
            "max_abs_logit_diff": max_abs_logit_diff,
            "val_loss_abs_diff": loss_diff,
            "bit_exact": bool(max_abs_logit_diff == 0.0 and loss_diff == 0.0),
        },
        "total_wall_time_sec": round(time.time() - t_start, 2),
    }

    with open(RESULTS_JSON_OUT, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    ledger = {
        "architecture_version": "NeuroMod v144.0.0",
        "corpus_manifest": MANIFEST_PATH,
        "stages": [
            {
                "stage": 0,
                "name": "Frozen Acorn Baseline (Judan-414M)",
                "records": [],
                "checkpoint": BASELINE_WEIGHTS,
                "checkpoint_sha256": baseline_sha,
                "moe_params": baseline_params,
                "combined_params": 414720579,
                "active_expert_slots": f"{stage0_anatomy['total_w_down_nonzero']}/{stage0_anatomy['total_expert_slots']}",
            },
            {
                "stage": 1,
                "name": "Origin Seed + Living Codex",
                "records": [1, 2],
                "selected_arm": winner,
                "checkpoint": STAGE1_WEIGHTS_OUT,
                "checkpoint_sha256": stage1_sha,
                "moe_params": baseline_params,
                "combined_params": 414720579,
                "results_file": RESULTS_JSON_OUT,
                "bit_exact_reload": results["save_restore_parity"]["bit_exact"],
            },
        ],
    }
    with open(LEDGER_JSON_OUT, "w", encoding="utf-8") as f:
        json.dump(ledger, f, indent=2)

    print("\n=== STAGE 1 COMPLETE ===")
    print(json.dumps(results["selection"], indent=2))
    print(json.dumps(results["save_restore_parity"], indent=2))


if __name__ == "__main__":
    main()
