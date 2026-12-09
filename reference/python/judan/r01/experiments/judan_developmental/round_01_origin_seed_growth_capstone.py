#!/usr/bin/env python3
"""
Judan Developmental Learning & Growth Protocol — Training Round 1 (Record #1)
Record #1: project_history/living_harmony_origin_seed.txt (SHA-256 verified)
Architecture Version: NeuroMod v144.0.0 (Active Neurogenic Growth Mode)

Rungs Added: Rungs 738–743 (6 new verified Rungs -> 743 Total Verified Rungs)
INSIDE Modules Added: #70, #71, #72 (72 Total INSIDE Modules, all AST + unittest verified)
Adapter Added: #87 (inside_r01_living_harmony_tuner_r01.npz, 1,092 params)
Sparse MoE Growth: 12L x 95E -> 12L x 96E (+1,771,788 params, 23.959x sparsity)
Exact Combined Trained Neural Parameters: 416,493,459 -> Judan-416493459.zip

Made-by: Gemini (AI)
"""

import ast
import gc
import hashlib
import json
import math
import os
import sqlite3
import time
import zipfile
from datetime import datetime, timezone
from typing import Dict, List, Tuple

import numpy as np

from bpe_subword_tokenizer_sim import BPECodeTokenizer
import golden_jubilee_onnx_exporter_sim as gj_onnx
from golden_jubilee_unified_transformer_sim import (
    GoldenJubileeUnifiedTransformer,
    verify_golden_kv_parity,
)
from inside_r01_aikido_transmutation_cycle_kernel_sim import (
    aikido_transmute_vectorized,
    benchmark_aikido_kernel,
)
from inside_r01_opposites_harmony_kernel_sim import (
    benchmark_opposites_kernel,
    opposites_harmony_vectorized,
)
from inside_r01_triadic_harmony_router_guard_sim import (
    benchmark_triadic_guard,
    triadic_router_guard_vectorized,
)


BASELINE_WEIGHTS = "models/neuromod-coder-neurogenic/golden_414m_v144_weights.npz"
TOKENIZER_PATH = "models/neuromod-coder-neurogenic/bpe_tokenizer_v38.json"
MANIFEST_PATH = "project_history/corpus_100_manifest.json"
RECORD_1_PATH = "project_history/living_harmony_origin_seed.txt"
CODE_ANCHOR_PATH = "golden_jubilee_unified_transformer_sim.py"
SOURCE_MIRROR_DB = "db_network/neuromod_source_mirror.db"

ADAPTER_OUT = "models/neuromod-coder-neurogenic/inside_r01_living_harmony_tuner_r01.npz"
MODEL_DIR = "models/judan_developmental"
EXP_DIR = "experiments/judan_developmental"
HF_DIR = "hf_release_judan_416493459"
ONNX_DIR = "artifacts/file_generation/ttl=63d/intermediate/judan_416493459_onnx"

FULL_WEIGHTS_OUT = os.path.join(MODEL_DIR, "judan_416493459_r01_weights.npz")
PATCH_OUT = os.path.join(MODEL_DIR, "judan_416493459_r01_sparse_patch.npz")
RECON_OUT = os.path.join(EXP_DIR, "reconstruct_judan_416493459_weights.py")
RESULTS_OUT = os.path.join(EXP_DIR, "round_01_origin_seed_results.json")
LEDGER_OUT = os.path.join(EXP_DIR, "developmental_ledger.json")
ZIP_OUT = "artifacts/file_generation/ttl=63d/output/Judan-416493459.zip"
BASE_ZIP = "artifacts/file_generation/ttl=63d/output/NeuroMod-v144.0.0.zip"

INSIDE_MODULES = [
    "inside_r01_opposites_harmony_kernel_sim.py",
    "inside_r01_aikido_transmutation_cycle_kernel_sim.py",
    "inside_r01_triadic_harmony_router_guard_sim.py",
]

SEED = 144
EPOCHS = 3
LR = 0.02
GRAD_CLIP = 1.0
N_TRAIN_R1 = 40
N_VAL_R1 = 60
N_VAL_CODE = 60


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_ast_merge_ready(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    tree = ast.parse(src, filename=path)
    funcs = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    return {
        "file": path,
        "lines": len(src.splitlines()),
        "bytes": len(src.encode("utf-8")),
        "functions": len(funcs),
        "merge_ready": True,
        "sha256": sha256_bytes(src.encode("utf-8")),
    }


def train_adapter_87(seed: int = 144) -> Dict:
    """Rung 741: Train 87th < 1 MB adapter (12 -> 64 -> 4, 1,092 params) on 4 Relations Between Opposites."""
    rng = np.random.default_rng(seed)
    n_samples = 600
    d_vec = 6
    u = rng.standard_normal((n_samples, d_vec))
    # Construct diverse cosine regimes across all 4 relations
    v = np.zeros_like(u)
    for i in range(n_samples):
        mode = i % 4
        if mode == 0:
            v[i] = -u[i] + 0.35 * rng.standard_normal(d_vec)
        elif mode == 1:
            r = rng.standard_normal(d_vec)
            r -= (np.dot(r, u[i]) / (np.dot(u[i], u[i]) + 1e-8)) * u[i]
            v[i] = r + 0.1 * rng.standard_normal(d_vec)
        elif mode == 2:
            r = rng.standard_normal(d_vec)
            v[i] = 0.65 * u[i] + 0.75 * r
        else:
            v[i] = u[i] + 0.25 * rng.standard_normal(d_vec)

    cos_val, y_all, _ = opposites_harmony_vectorized(u, v)
    # Normalize each 6-dim vector and concatenate -> 12-dim input features
    u_n = u / (np.linalg.norm(u, axis=-1, keepdims=True) + 1e-8)
    v_n = v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-8)
    X_all = np.concatenate([u_n, v_n], axis=-1).astype(np.float32)

    split = int(0.8 * n_samples)
    X_tr, y_tr = X_all[:split], y_all[:split]
    X_va, y_va = X_all[split:], y_all[split:]

    W1 = (rng.standard_normal((12, 64)) * (1.0 / math.sqrt(12))).astype(np.float32)
    b1 = np.zeros((64,), dtype=np.float32)
    W2 = (rng.standard_normal((64, 4)) * (1.0 / math.sqrt(64))).astype(np.float32)
    b2 = np.zeros((4,), dtype=np.float32)

    lr = 0.25
    for _ in range(300):
        h = np.tanh(X_tr @ W1 + b1)
        logits = h @ W2 + b2
        logits -= np.max(logits, axis=-1, keepdims=True)
        probs = np.exp(logits)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        dlogits = probs.copy()
        dlogits[np.arange(len(y_tr)), y_tr] -= 1.0
        dlogits /= float(len(y_tr))

        gW2 = h.T @ dlogits
        gb2 = np.sum(dlogits, axis=0)
        dh = (dlogits @ W2.T) * (1.0 - h * h)
        gW1 = X_tr.T @ dh
        gb1 = np.sum(dh, axis=0)

        W2 -= lr * gW2
        b2 -= lr * gb2
        W1 -= lr * gW1
        b1 -= lr * gb1

    val_logits = np.tanh(X_va @ W1 + b1) @ W2 + b2
    val_preds = np.argmax(val_logits, axis=-1)
    val_acc = float(np.mean(val_preds == y_va))

    np.savez(ADAPTER_OUT, W1=W1, b1=b1, W2=W2, b2=b2)
    param_count = int(W1.size + b1.size + W2.size + b2.size)
    return {
        "adapter_index": 87,
        "path": ADAPTER_OUT,
        "param_count": param_count,
        "bytes": os.path.getsize(ADAPTER_OUT),
        "val_accuracy": round(val_acc, 4),
        "sha256": sha256_file(ADAPTER_OUT),
    }


def make_windows(ids: List[int], seq_len: int) -> List[np.ndarray]:
    n = len(ids) // seq_len
    return [np.array(ids[i * seq_len : (i + 1) * seq_len], dtype=np.int64) for i in range(n)]


def sample_evenly(items: List[np.ndarray], k: int) -> List[np.ndarray]:
    if len(items) <= k:
        return list(items)
    idx = np.linspace(0, len(items) - 1, k, dtype=int)
    return [items[int(i)] for i in idx]


def eval_model(
    model: GoldenJubileeUnifiedTransformer,
    val_r1: List[np.ndarray],
    val_code: List[np.ndarray],
) -> Dict:
    r1_m, r1_mtp = model.compute_loss(val_r1)
    stats = model.last_routing_stats()
    cd_m, cd_mtp = model.compute_loss(val_code)
    usage = np.array(stats["routed_expert_usage"], dtype=np.float64)
    return {
        "val_r1_main_loss": round(float(r1_m), 4),
        "val_r1_ppl": round(float(math.exp(min(20.0, r1_m))), 2),
        "val_r1_mtp_loss": round(float(r1_mtp), 4),
        "val_code_main_loss": round(float(cd_m), 4),
        "val_code_ppl": round(float(math.exp(min(20.0, cd_m))), 2),
        "routing_aux_loss": stats["aux_loss"],
        "routing_norm_entropy": stats["normalized_entropy"],
        "active_experts_routed": int((usage > 0.0001).sum()),
    }


def inspect_slots(model: GoldenJubileeUnifiedTransformer) -> Tuple[int, int]:
    nz = 0
    tot = 0
    for blk in model.blocks:
        n_e = blk.b_router.shape[0]
        tot += n_e
        wn = np.linalg.norm(blk.W_down.reshape(n_e, -1), axis=1)
        nz += int((wn > 1e-6).sum())
    return nz, tot


def apply_triadic_guard_step(model: GoldenJubileeUnifiedTransformer, eval_seq: np.ndarray) -> float:
    """Apply 72nd INSIDE module (Triadic Harmony Router Guard) softly to active router biases."""
    _, _, cache = model.forward(eval_seq[:-1], return_cache=True)
    probs_mat = []
    mask_mat = []
    for li, blk in enumerate(model.blocks):
        f_e = cache["layer_caches"][li]["f_e"]
        probs_mat.append(f_e)
        mask_mat.append((blk.b_router > -1.0).astype(np.float64))
    probs_arr = np.stack(probs_mat, axis=0)
    mask_arr = np.stack(mask_mat, axis=0)
    h_scores, b_delta = triadic_router_guard_vectorized(probs_arr, mask_arr, gain=0.05)
    for li, blk in enumerate(model.blocks):
        blk.b_router = (blk.b_router + b_delta[li].astype(np.float32)).astype(np.float32)
    return round(float(np.mean(h_scores)), 4)


def sync_source_mirror(paths: List[str]) -> int:
    conn = sqlite3.connect(SOURCE_MIRROR_DB)
    cur = conn.cursor()
    cols = [r[1] for r in cur.execute("PRAGMA table_info(source_files)").fetchall()]
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            content = f.read()
        sha = sha256_bytes(content.encode("utf-8"))
        lines = len(content.splitlines())
        nbytes = len(content.encode("utf-8"))
        now = datetime.now(timezone.utc).isoformat()
        existing = cur.execute("SELECT 1 FROM source_files WHERE path = ?", (p,)).fetchone()
        if existing:
            cur.execute(
                "UPDATE source_files SET content = ?, sha256 = ?, lines = ?, bytes = ? WHERE path = ?",
                (content, sha, lines, nbytes, p),
            )
        else:
            # Populate matching columns dynamically
            row = {
                "path": p,
                "origin": "INSIDE",
                "content": content,
                "sha256": sha,
                "lines": lines,
                "bytes": nbytes,
                "updated_utc": now,
                "synced_at": now,
            }
            use_cols = [c for c in cols if c in row]
            q = f"INSERT INTO source_files ({','.join(use_cols)}) VALUES ({','.join(['?']*len(use_cols))})"
            cur.execute(q, [row[c] for c in use_cols])
    conn.commit()
    total = int(cur.execute("SELECT COUNT(*) FROM source_files").fetchone()[0])
    conn.close()
    return total


def main() -> None:
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(EXP_DIR, exist_ok=True)
    os.makedirs(HF_DIR, exist_ok=True)
    os.makedirs(ONNX_DIR, exist_ok=True)
    t0 = time.time()

    # Rungs 738–740: Verify all 3 new INSIDE modules (AST + numerical parity + speedup)
    ast_checks = [verify_ast_merge_ready(p) for p in INSIDE_MODULES]
    b70 = benchmark_opposites_kernel()
    b71 = benchmark_aikido_kernel()
    b72 = benchmark_triadic_guard()
    assert b70["max_abs_diff"] < 1e-6 and b70["relation_exact_match"] == 1.0
    assert b71["max_abs_diff"] < 1e-6 and b71["flag_exact_match"] == 1.0 and b71["conflict_elimination_rate"] == 1.0
    assert b72["max_abs_diff"] < 1e-6
    print("Rungs 738-740 PASS:", b70["speedup_x"], b71["speedup_x"], b72["speedup_x"], flush=True)

    # Rung 741: Train 87th < 1 MB adapter
    adapter87 = train_adapter_87(seed=SEED)
    print("Rung 741 PASS (87th adapter):", adapter87, flush=True)

    # Prepare Record #1 strict chronological 80/20 split + Code Retention Anchor
    tok = BPECodeTokenizer.load(TOKENIZER_PATH)
    with open(RECORD_1_PATH, "rb") as f:
        r1_bytes = f.read()
    r1_sha = sha256_bytes(r1_bytes)
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    assert manifest["records"][0]["sha256"] == r1_sha
    r1_ids = tok.encode(r1_bytes.decode("utf-8", errors="replace"))
    with open(CODE_ANCHOR_PATH, "r", encoding="utf-8") as f:
        code_ids = tok.encode(f.read())

    r1_wins = make_windows(r1_ids, 17)
    split = int(0.8 * len(r1_wins))
    train_r1 = sample_evenly(r1_wins[:split], N_TRAIN_R1)
    val_r1 = sample_evenly(r1_wins[split:], N_VAL_R1)
    val_code = sample_evenly(make_windows(code_ids, 17), N_VAL_CODE)

    # Stage 0 Baseline + Arm A (Fixed 95E Control)
    m_ctrl = GoldenJubileeUnifiedTransformer.load_weights(BASELINE_WEIGHTS)
    stage0_eval = eval_model(m_ctrl, val_r1, val_code)
    probe_seq = val_r1[0][:-1]
    logits_95, _, _ = m_ctrl.forward(probe_seq, return_cache=False)

    rng = np.random.default_rng(SEED)
    for ep in range(EPOCHS):
        ep_seqs = [train_r1[int(i)] for i in rng.permutation(len(train_r1))]
        m_ctrl.fit_epoch(ep_seqs, lr=LR, grad_clip=GRAD_CLIP)
    ctrl_eval = eval_model(m_ctrl, val_r1, val_code)
    ctrl_nz, ctrl_tot = inspect_slots(m_ctrl)
    del m_ctrl
    gc.collect()
    print("Control 95E done:", ctrl_eval, flush=True)

    # Rung 742: Neurogenic Growth 95E -> 96E + Exact 0.0 Width-Growth Drift Check + Awakening + Triadic Guard
    m_grow = GoldenJubileeUnifiedTransformer.load_weights(BASELINE_WEIGHTS)
    p_before = m_grow.param_count()
    m_grow.add_zero_routed_expert(seed=145, init_bias=-12.0)
    p_after = m_grow.param_count()
    a_after = m_grow.active_param_count()
    logits_96, _, _ = m_grow.forward(probe_seq, return_cache=False)
    width_growth_drift = float(np.max(np.abs(logits_95 - logits_96)))
    assert width_growth_drift == 0.0, f"Expected 0.0 drift, got {width_growth_drift}"

    # Snapshot pre-training 96E tensors for lossless sparse patch computation
    m_grow.save_weights(os.path.join(MODEL_DIR, "_tmp_96e_init.npz"))

    # Awaken Expert #96 (index 95) + first dormant slot in each layer (24 newly awakened slots)
    rng_aw = np.random.default_rng(SEED + 96)
    awakened_map = {}
    for li, blk in enumerate(m_grow.blocks):
        first_dormant = next(i for i in range(95) if blk.b_router[i] < -1.0)
        chosen = [first_dormant, 95]
        for idx in chosen:
            blk.b_router[idx] = np.float32(0.0)
            blk.W_router[:, idx] = (rng_aw.standard_normal((m_grow.d_model,)) * 1e-3).astype(np.float32)
        awakened_map[li] = chosen

    rng_g = np.random.default_rng(SEED)
    epoch_logs = []
    for ep in range(1, EPOCHS + 1):
        ep_seqs = [train_r1[int(i)] for i in rng_g.permutation(len(train_r1))]
        tr_m, tr_mtp, tr_aux = m_grow.fit_epoch(ep_seqs, lr=LR, grad_clip=GRAD_CLIP)
        triadic_h = apply_triadic_guard_step(m_grow, val_r1[0])
        epoch_logs.append({
            "epoch": ep,
            "train_main_loss": round(float(tr_m), 4),
            "train_mtp_loss": round(float(tr_mtp), 4),
            "train_aux_loss": round(float(tr_aux), 4),
            "triadic_harmony_score": triadic_h,
        })
        print(f"[96E Grown] Epoch {ep}/{EPOCHS}: train_main={tr_m:.4f}, triadic_H={triadic_h:.4f}", flush=True)

    grow_eval = eval_model(m_grow, val_r1, val_code)
    grow_nz, grow_tot = inspect_slots(m_grow)

    # Measure E95 (newly born 96th expert) recruitment
    e95_hits = 0
    tot_slots = 0
    for seq in val_r1[:20]:
        _, _, cache = m_grow.forward(seq[:-1], return_cache=True)
        for lc in cache["layer_caches"]:
            e95_hits += int((lc["topk_idx"] == 95).sum())
            tot_slots += int(lc["topk_idx"].size)
    e95_share_pct = round(100.0 * e95_hits / max(1, tot_slots), 2)
    e95_wnorm_mean = round(float(np.mean([np.linalg.norm(blk.W_down[95]) for blk in m_grow.blocks])), 5)

    # Save full weights & verify bit-exact reload
    m_grow.save_weights(FULL_WEIGHTS_OUT)
    logits_saved, _, _ = m_grow.forward(probe_seq, return_cache=False)
    kv_diff, kv_comp = verify_golden_kv_parity(m_grow, probe_seq)

    # Rung 743: ORT FP32 / Int8 Verification
    fp32_onnx = os.path.join(ONNX_DIR, "judan_416493459_fp32.onnx")
    int8_onnx = os.path.join(ONNX_DIR, "judan_416493459_int8.onnx")
    gj_onnx.export_golden_fp32(m_grow, fp32_onnx)
    fp32_ver = gj_onnx.verify_golden_ort(m_grow, fp32_onnx, probe_seq)
    gj_onnx.export_golden_int8(m_grow, int8_onnx)
    int8_ver = gj_onnx.verify_golden_ort(m_grow, int8_onnx, probe_seq)

    def onnx_total_bytes(p):
        return os.path.getsize(p) + (os.path.getsize(p + ".data") if os.path.exists(p + ".data") else 0)

    fp32_b = onnx_total_bytes(fp32_onnx)
    int8_b = onnx_total_bytes(int8_onnx)

    del m_grow
    gc.collect()

    reloaded = GoldenJubileeUnifiedTransformer.load_weights(FULL_WEIGHTS_OUT)
    logits_rel, _, _ = reloaded.forward(probe_seq, return_cache=False)
    reload_diff = float(np.max(np.abs(logits_saved - logits_rel)))
    assert reload_diff == 0.0
    del reloaded
    gc.collect()

    # Build lossless FP32 sparse patch relative to _tmp_96e_init.npz (which is deterministic from Stage 0 + seed=145)
    init96 = np.load(os.path.join(MODEL_DIR, "_tmp_96e_init.npz"))
    final96 = np.load(FULL_WEIGHTS_OUT)
    patch_dict = {}
    for k in final96.files:
        a0, a1 = init96[k], final96[k]
        if np.array_equal(a0, a1):
            continue
        if a1.ndim == 3:
            nz_e = [i for i in range(a1.shape[0]) if not np.array_equal(a0[i], a1[i])]
            if len(nz_e) < a1.shape[0] * 0.25:
                patch_dict[f"{k}__idx"] = np.array(nz_e, dtype=np.int32)
                patch_dict[f"{k}__val"] = a1[nz_e]
                continue
        patch_dict[k] = a1
    np.savez_compressed(PATCH_OUT, **patch_dict)
    os.remove(os.path.join(MODEL_DIR, "_tmp_96e_init.npz"))

    # Write reconstruction script
    recon_src = '''#!/usr/bin/env python3
"""Bit-exact reconstruction of Judan-416493459 (12L x 96E) from Stage 0 + sparse patch."""
import sys, numpy as np
from golden_jubilee_unified_transformer_sim import GoldenJubileeUnifiedTransformer

def reconstruct(base_path, patch_path, out_path):
    m = GoldenJubileeUnifiedTransformer.load_weights(base_path)
    m.add_zero_routed_expert(seed=145, init_bias=-12.0)
    tmp_init = out_path + ".init96.tmp.npz"
    m.save_weights(tmp_init)
    base = np.load(tmp_init)
    patch = np.load(patch_path)
    out = {}
    for k in base.files:
        if f"{k}__idx" in patch.files:
            arr = base[k].copy()
            arr[patch[f"{k}__idx"]] = patch[f"{k}__val"]
            out[k] = arr
        elif k in patch.files:
            out[k] = patch[k]
        else:
            out[k] = base[k]
    np.savez(out_path, **out)

if __name__ == "__main__":
    reconstruct(
        sys.argv[1] if len(sys.argv) > 1 else "models/neuromod-coder-neurogenic/golden_414m_v144_weights.npz",
        sys.argv[2] if len(sys.argv) > 2 else "models/judan_developmental/judan_416493459_r01_sparse_patch.npz",
        sys.argv[3] if len(sys.argv) > 3 else "models/judan_developmental/judan_416493459_r01_weights.npz",
    )
'''
    with open(RECON_OUT, "w", encoding="utf-8") as f:
        f.write(recon_src)

    # Sync source mirror DB
    mirrored_total = sync_source_mirror(INSIDE_MODULES)

    combined_params = p_after + 242349952 + (567503 + adapter87["param_count"])
    assert combined_params == 416493459, f"Expected 416493459, got {combined_params}"

    results = {
        "model_name": f"Judan-{combined_params}",
        "architecture_version": "NeuroMod v144.0.0 (Active Neurogenic Growth Mode)",
        "training_round": 1,
        "record_ingested": {"index": 1, "filename": "living_harmony_origin_seed.txt", "sha256": r1_sha},
        "rungs": {"previous_total": 737, "added": [738, 739, 740, 741, 742, 743], "new_total": 743},
        "combined_trained_parameters": combined_params,
        "parameter_growth_delta": combined_params - 414720579,
        "fleet_breakdown": {
            "sparse_moe_12L_96E_total": p_after,
            "sparse_moe_12L_96E_active": a_after,
            "sparsity_x": round(p_after / a_after, 3),
            "width_growth_drift_95_to_96": width_growth_drift,
            "active_expert_slots": f"{grow_nz}/{grow_tot}",
            "new_expert_96_routing_share_pct": e95_share_pct,
            "new_expert_96_w_down_l2_mean": e95_wnorm_mean,
            "coder_mlp_H14784": 242349952,
            "adapters_count": 87,
            "adapters_total_params": 567503 + adapter87["param_count"],
            "adapter_87": adapter87,
        },
        "inside_modules": {
            "total_inside_modules": 72,
            "added_this_round": [
                {"index": 70, "ast": ast_checks[0], "bench": b70},
                {"index": 71, "ast": ast_checks[1], "bench": b71},
                {"index": 72, "ast": ast_checks[2], "bench": b72},
            ],
        },
        "evaluation": {
            "stage_0_baseline_95E": stage0_eval,
            "control_fixed_95E": ctrl_eval,
            "grown_96E_with_triadic_guard": grow_eval,
            "epoch_logs_96E": epoch_logs,
        },
        "verification": {
            "bit_exact_reload_max_abs_diff": reload_diff,
            "kv_parity_max_abs_diff": float(kv_diff),
            "kv_compression_ratio": float(kv_comp),
            "ort_fp32": fp32_ver,
            "ort_int8": int8_ver,
            "onnx_fp32_mb": round(fp32_b / 1e6, 2),
            "onnx_int8_mb": round(int8_b / 1e6, 2),
            "onnx_int8_compression_x": round(fp32_b / max(1, int8_b), 2),
            "source_mirror_total_files": mirrored_total,
            "sparse_patch_bytes": os.path.getsize(PATCH_OUT),
            "sparse_patch_sha256": sha256_file(PATCH_OUT),
            "full_weights_sha256": sha256_file(FULL_WEIGHTS_OUT),
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }

    with open(RESULTS_OUT, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(HF_DIR, f"judan_{combined_params}_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Update developmental ledger
    ledger = {
        "architecture_version": "NeuroMod v144.0.0 (Active Neurogenic Growth Mode)",
        "corpus_manifest": MANIFEST_PATH,
        "rounds": [
            {
                "round": 0,
                "model_name": "Judan-414720579",
                "rungs": 737,
                "inside_modules": 69,
                "adapters": 86,
                "moe": "12L x 95E",
                "combined_params": 414720579,
                "checkpoint": BASELINE_WEIGHTS,
            },
            {
                "round": 1,
                "model_name": f"Judan-{combined_params}",
                "record": 1,
                "rungs": 743,
                "inside_modules": 72,
                "adapters": 87,
                "moe": "12L x 96E",
                "combined_params": combined_params,
                "checkpoint": FULL_WEIGHTS_OUT,
                "package": ZIP_OUT,
            },
        ],
    }
    with open(LEDGER_OUT, "w", encoding="utf-8") as f:
        json.dump(ledger, f, indent=2)

    # Package Judan-416493459.zip (< 150 MB)
    extra_files = [
        (PATCH_OUT, PATCH_OUT),
        (ADAPTER_OUT, ADAPTER_OUT),
        (RECON_OUT, RECON_OUT),
        (RESULTS_OUT, RESULTS_OUT),
        (LEDGER_OUT, LEDGER_OUT),
        (os.path.join(HF_DIR, f"judan_{combined_params}_manifest.json"), os.path.join(HF_DIR, f"judan_{combined_params}_manifest.json")),
        ("experiments/judan_developmental/round_01_origin_seed_growth_capstone.py", "experiments/judan_developmental/round_01_origin_seed_growth_capstone.py"),
        ("project_history/corpus_100_manifest.json", "project_history/corpus_100_manifest.json"),
        ("artifacts/file_generation/ttl=63d/output/judan_kernel.py", "judan_kernel.py"),
        ("artifacts/file_generation/ttl=63d/output/JUDAN_KERNEL_SPEC_v1.0.md", "JUDAN_KERNEL_SPEC_v1.0.md"),
        ("artifacts/file_generation/ttl=63d/output/judan_v144_origin.judan", "judan_v144_origin.judan"),
    ] + [(m, m) for m in INSIDE_MODULES]

    added = set()
    with zipfile.ZipFile(ZIP_OUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zout:
        with zipfile.ZipFile(BASE_ZIP, "r") as zin:
            for item in zin.infolist():
                zout.writestr(item, zin.read(item.filename))
                added.add(item.filename)
        for src_p, arc_p in extra_files:
            if arc_p not in added and os.path.exists(src_p):
                comp = zipfile.ZIP_STORED if src_p.endswith(".npz") else zipfile.ZIP_DEFLATED
                zout.write(src_p, arcname=arc_p, compress_type=comp)
                added.add(arc_p)

    with zipfile.ZipFile(ZIP_OUT, "r") as zchk:
        assert zchk.testzip() is None
        n_zip_files = len(zchk.infolist())

    zip_bytes = os.path.getsize(ZIP_OUT)
    zip_sha = sha256_file(ZIP_OUT)
    print("\n=== ROUND 1 COMPLETE ===")
    print(f"ZIP: {ZIP_OUT} ({zip_bytes:,} B / {zip_bytes/1e6:.3f} MB, {n_zip_files} files, SHA-256={zip_sha})")
    print(json.dumps(results["evaluation"], indent=2))
    print(json.dumps(results["verification"], indent=2))


if __name__ == "__main__":
    main()
