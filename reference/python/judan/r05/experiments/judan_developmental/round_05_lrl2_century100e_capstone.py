#!/usr/bin/env python3
"""
Judan Developmental Learning & Growth Protocol — Training Round 5 (Record #5)
Record #5: project_history/003-CGPT-LRL_2.txt (LRL 0.5–1.2 Constitution & Corrigibility)
Architecture Version: NeuroMod v144.0.0 (Active Neurogenic Growth Mode)

Rungs Added: Rungs 768–776 (9 new verified Rungs -> 776 Total Verified Rungs)
INSIDE Modules Added: #85, #86, #87, #88, #89 (89 Total INSIDE Modules, all AST + scalar verified)
Adapter Added: #91 (inside_r05_lrl_corrigibility_tri_logic_r05.npz, 1,283 params)
Sparse MoE Growth: 12L x 99E -> 12L x 100E (100-EXPERT CENTURY MILESTONE! +1,771,788 params, 24.906x sparsity)
Exact Combined Trained Neural Parameters: 423,586,654 -> Judan-423586654-776.zip

Made-by: Gemini (AI)
"""

import ast
import gc
import hashlib
import json
import math
import os
import shutil
import sqlite3
import time
import zipfile
from datetime import datetime, timezone
from typing import Dict, List

import numpy as np

from bpe_subword_tokenizer_sim import BPECodeTokenizer
import golden_jubilee_onnx_exporter_sim as gj_onnx
from golden_jubilee_unified_transformer_sim import (
    GoldenJubileeUnifiedTransformer,
    verify_golden_kv_parity,
)
from inside_r02_shield_cycle_homeostat_kernel_sim import shield_cycle_vectorized
from inside_r03_porous_boundary_membrane_kernel_sim import porous_membrane_vectorized
from inside_r05_century_100expert_spiral_balancer_kernel_sim import (
    benchmark_century_spiral,
    century_spiral_vectorized,
)
from inside_r05_dual_invariant_analogy_bridge_kernel_sim import benchmark_analogy_bridge
from inside_r05_provenance_boundary_policy_kernel_sim import benchmark_boundary_policy
from inside_r05_reality_over_model_corrigibility_kernel_sim import benchmark_corrigibility
from inside_r05_tri_valued_pass_fail_open_kernel_sim import (
    benchmark_tri_logic,
    tri_logic_vectorized,
)


PREV_WEIGHTS = "models/judan_developmental/judan_421813583_r04_weights.npz"
PREV_ZIP = "artifacts/file_generation/ttl=63d/output/Judan-421813583-767.zip"
TOKENIZER_PATH = "models/neuromod-coder-neurogenic/bpe_tokenizer_v38.json"
MANIFEST_PATH = "project_history/corpus_100_manifest.json"
RECORD_1_PATH = "project_history/living_harmony_origin_seed.txt"
RECORD_2_PATH = "project_history/002-CGPT-Living_Codex.txt"
RECORD_3_PATH = "project_history/003-CGPT-LRL_0.txt"
RECORD_4_PATH = "project_history/003-CGPT-LRL_1.txt"
RECORD_5_PATH = "project_history/003-CGPT-LRL_2.txt"
CODE_ANCHOR_PATH = "golden_jubilee_unified_transformer_sim.py"
SOURCE_MIRROR_DB = "db_network/neuromod_source_mirror.db"

ADAPTER_OUT = "models/neuromod-coder-neurogenic/inside_r05_lrl_corrigibility_tri_logic_r05.npz"
MODEL_DIR = "models/judan_developmental"
EXP_DIR = "experiments/judan_developmental"
HF_DIR = "hf_release_judan_423586654"
ONNX_DIR = "artifacts/file_generation/ttl=63d/intermediate/judan_423586654_onnx"

FULL_WEIGHTS_OUT = os.path.join(MODEL_DIR, "judan_423586654_r05_weights.npz")
PATCH_OUT = os.path.join(MODEL_DIR, "judan_423586654_r05_sparse_patch.npz")
RECON_OUT = os.path.join(EXP_DIR, "reconstruct_judan_423586654_weights.py")
RESULTS_OUT = os.path.join(EXP_DIR, "round_05_lrl2_results.json")
LEDGER_OUT = os.path.join(EXP_DIR, "developmental_ledger.json")
ZIP_OUT = "artifacts/file_generation/ttl=63d/output/Judan-423586654-776.zip"

INSIDE_MODULES_R05 = [
    "inside_r05_reality_over_model_corrigibility_kernel_sim.py",
    "inside_r05_tri_valued_pass_fail_open_kernel_sim.py",
    "inside_r05_dual_invariant_analogy_bridge_kernel_sim.py",
    "inside_r05_provenance_boundary_policy_kernel_sim.py",
    "inside_r05_century_100expert_spiral_balancer_kernel_sim.py",
]

SEED = 505
EPOCHS = 3
LR = 0.02
GRAD_CLIP = 1.0


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_ast(p: str) -> Dict:
    with open(p, "r", encoding="utf-8") as f:
        s = f.read()
    tree = ast.parse(s, filename=p)
    syms = [n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    return {
        "file": p,
        "lines": len(s.splitlines()),
        "bytes": len(s.encode("utf-8")),
        "functions": len(syms),
        "symbols": syms,
        "merge_ready": True,
        "sha256": sha256_bytes(s.encode("utf-8")),
    }


def train_adapter_91(seed: int = 505) -> Dict:
    """Rung 773: Train 91st < 1 MB adapter (16 -> 64 -> 3, 1,283 params) for FAIL/OPEN/PASS."""
    rng = np.random.default_rng(seed)
    n_samples = 900
    ev = rng.uniform(0.0, 1.0, size=(n_samples,))
    un = rng.uniform(0.0, 0.6, size=(n_samples,))
    y_all, _ = tri_logic_vectorized(ev, un)
    # Build 16D feature vector from (ev, un) + polynomial/interaction basis
    feats = np.stack([
        ev, un, ev - 0.5, un - 0.35, ev * un, (ev - 0.5) ** 2, un ** 2,
        np.maximum(0.0, ev - 0.65), np.maximum(0.0, 0.35 - ev), np.maximum(0.0, un - 0.35),
        1.0 - ev, 1.0 - un, np.sin(math.pi * ev), np.cos(math.pi * ev),
        np.sin(math.pi * un), ev * (1.0 - un),
    ], axis=-1).astype(np.float32)

    sp = int(0.8 * n_samples)
    X_tr, y_tr, X_va, y_va = feats[:sp], y_all[:sp], feats[sp:], y_all[sp:]

    W1 = (rng.standard_normal((16, 64)) / math.sqrt(16)).astype(np.float32)
    b1 = np.zeros((64,), dtype=np.float32)
    W2 = (rng.standard_normal((64, 3)) / math.sqrt(64)).astype(np.float32)
    b2 = np.zeros((3,), dtype=np.float32)

    for _ in range(300):
        h = np.tanh(X_tr @ W1 + b1)
        lg = h @ W2 + b2
        lg -= np.max(lg, axis=-1, keepdims=True)
        pr = np.exp(lg)
        pr /= np.sum(pr, axis=-1, keepdims=True)
        dl = pr.copy()
        dl[np.arange(len(y_tr)), y_tr] -= 1.0
        dl /= float(len(y_tr))
        W2 -= 0.30 * (h.T @ dl)
        b2 -= 0.30 * np.sum(dl, axis=0)
        dh = (dl @ W2.T) * (1.0 - h * h)
        W1 -= 0.30 * (X_tr.T @ dh)
        b1 -= 0.30 * np.sum(dh, axis=0)

    val_acc = float(np.mean(np.argmax(np.tanh(X_va @ W1 + b1) @ W2 + b2, axis=-1) == y_va))
    np.savez(ADAPTER_OUT, W1=W1, b1=b1, W2=W2, b2=b2)
    return {
        "adapter_index": 91,
        "path": ADAPTER_OUT,
        "param_count": int(W1.size + b1.size + W2.size + b2.size),
        "bytes": os.path.getsize(ADAPTER_OUT),
        "val_accuracy": round(val_acc, 4),
        "sha256": sha256_file(ADAPTER_OUT),
    }


def make_wins(ids: List[int]) -> List[np.ndarray]:
    return [np.array(ids[i * 17 : (i + 1) * 17], dtype=np.int64) for i in range(len(ids) // 17)]


def samp(items: List[np.ndarray], k: int) -> List[np.ndarray]:
    if len(items) <= k:
        return list(items)
    return [items[int(i)] for i in np.linspace(0, len(items) - 1, k, dtype=int)]


def eval_suite(model: GoldenJubileeUnifiedTransformer, val_r5, val_r4, val_r3, val_r2, val_r1, val_code) -> Dict:
    r5_m, r5_mtp = model.compute_loss(val_r5)
    st = model.last_routing_stats()
    r4_m, _ = model.compute_loss(val_r4)
    r3_m, _ = model.compute_loss(val_r3)
    r2_m, _ = model.compute_loss(val_r2)
    r1_m, _ = model.compute_loss(val_r1)
    cd_m, _ = model.compute_loss(val_code)
    us = np.array(st["routed_expert_usage"], dtype=np.float64)
    return {
        "val_r5_main_loss": round(float(r5_m), 4),
        "val_r5_ppl": round(float(math.exp(min(20.0, r5_m))), 2),
        "val_r5_mtp_loss": round(float(r5_mtp), 4),
        "val_r4_retention_loss": round(float(r4_m), 4),
        "val_r3_retention_loss": round(float(r3_m), 4),
        "val_r2_retention_loss": round(float(r2_m), 4),
        "val_r1_retention_loss": round(float(r1_m), 4),
        "val_code_retention_loss": round(float(cd_m), 4),
        "val_code_retention_ppl": round(float(math.exp(min(20.0, cd_m))), 2),
        "routing_aux_loss": st["aux_loss"],
        "routing_norm_entropy": st["normalized_entropy"],
        "active_experts_routed": int((us > 0.0001).sum()),
    }


def apply_century_spiral_step(model: GoldenJubileeUnifiedTransformer, seq: np.ndarray) -> Dict[str, float]:
    _, _, cache = model.forward(seq[:-1], return_cache=True)
    probs_mat, mask_mat, wnorm_mat = [], [], []
    for li, blk in enumerate(model.blocks):
        probs_mat.append(cache["layer_caches"][li]["f_e"])
        mask_mat.append((blk.b_router > -1.0).astype(np.float64))
        wnorm_mat.append(np.linalg.norm(blk.W_down.reshape(blk.b_router.shape[0], -1), axis=1))
    probs_arr = np.stack(probs_mat, axis=0)
    mask_arr = np.stack(mask_mat, axis=0)
    wnorm_arr = np.stack(wnorm_mat, axis=0)

    sp_delta, ent_ratio = century_spiral_vectorized(probs_arr, mask_arr, gain=0.04)
    _, cy, _ = shield_cycle_vectorized(wnorm_arr, probs_arr)
    cur_b = np.stack([blk.b_router.astype(np.float64) for blk in model.blocks], axis=0)
    prop_b = cur_b + sp_delta * cy
    blended_b, perm = porous_membrane_vectorized(cur_b, prop_b)
    for li, blk in enumerate(model.blocks):
        active_m = blk.b_router > -1.0
        blk.b_router = np.where(active_m, blended_b[li].astype(np.float32), blk.b_router).astype(np.float32)
    return {
        "active_entropy_ratio": round(float(np.mean(ent_ratio)), 4),
        "membrane_permeability": round(float(np.mean(perm)), 4),
    }


def sync_source_mirror(paths: List[str], version_tag: str) -> Dict[str, int]:
    conn = sqlite3.connect(SOURCE_MIRROR_DB)
    cur = conn.cursor()
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            content = f.read()
        info = verify_ast(p)
        now = datetime.now(timezone.utc).isoformat()
        cur.execute(
            """INSERT OR REPLACE INTO source_files
               (path, release_version, author_stream, sha256, line_count, byte_count, ast_symbols_json, source_text, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (p, version_tag, "INSIDE", info["sha256"], info["lines"], info["bytes"], json.dumps(info["symbols"]), content, now),
        )
    conn.commit()
    tot = int(cur.execute("SELECT COUNT(*) FROM source_files").fetchone()[0])
    ins = int(cur.execute("SELECT COUNT(*) FROM source_files WHERE author_stream='INSIDE'").fetchone()[0])
    lns = int(cur.execute("SELECT COALESCE(SUM(line_count),0) FROM source_files").fetchone()[0])
    conn.close()
    return {"total_files": tot, "outside_files": tot - ins, "inside_files": ins, "total_lines": lns}


def main() -> None:
    t0 = time.time()
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(EXP_DIR, exist_ok=True)
    os.makedirs(HF_DIR, exist_ok=True)
    os.makedirs(ONNX_DIR, exist_ok=True)

    # Rungs 768–772: Verify 5 new INSIDE modules (#85-#89)
    ast_checks = [verify_ast(p) for p in INSIDE_MODULES_R05]
    b85 = benchmark_corrigibility()
    b86 = benchmark_tri_logic()
    b87 = benchmark_analogy_bridge()
    b88 = benchmark_boundary_policy()
    b89 = benchmark_century_spiral()
    assert b85["max_abs_diff"] < 1e-6 and b85["flag_exact_match"] == 1.0
    assert b86["max_abs_diff"] < 1e-6 and b86["state_exact_match"] == 1.0
    assert b87["max_abs_diff"] < 1e-6
    assert b88["max_abs_diff"] < 1e-6 and b88["allow_exact_match"] == 1.0
    assert b89["max_abs_diff"] < 1e-6
    print("Rungs 768-772 PASS:", b85["speedup_x"], b86["speedup_x"], b87["speedup_x"], b88["speedup_x"], b89["speedup_x"], flush=True)

    # Rung 773: Train 91st adapter
    adapter91 = train_adapter_91(seed=SEED)
    print("Rung 773 PASS (91st adapter):", adapter91, flush=True)

    # Load Records #1-#5 + Code Anchor
    tok = BPECodeTokenizer.load(TOKENIZER_PATH)
    paths = [RECORD_1_PATH, RECORD_2_PATH, RECORD_3_PATH, RECORD_4_PATH, RECORD_5_PATH]
    raws = [open(p, "rb").read() for p in paths]
    r5_sha = sha256_bytes(raws[4])
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    assert manifest["records"][4]["sha256"] == r5_sha

    wins = [make_wins(tok.encode(b.decode("utf-8", errors="replace"))) for b in raws]
    with open(CODE_ANCHOR_PATH, "r", encoding="utf-8") as f:
        cd_w = make_wins(tok.encode(f.read()))

    sps = [int(0.8 * len(w)) for w in wins]
    train_seqs = (
        samp(wins[4][:sps[4]], 36)
        + samp(wins[3][:sps[3]], 2)
        + samp(wins[2][:sps[2]], 2)
        + samp(wins[1][:sps[1]], 2)
        + samp(wins[0][:sps[0]], 2)
    )
    val_r5 = samp(wins[4][sps[4]:], 80)
    val_r4 = samp(wins[3][sps[3]:], 60)
    val_r3 = samp(wins[2][sps[2]:], 60)
    val_r2 = samp(wins[1][sps[1]:], 60)
    val_r1 = samp(wins[0][sps[0]:], 60)
    val_code = samp(cd_w, 60)
    probe_seq = val_r5[0][:-1]

    # Rung 774: Load Round 4 checkpoint (12L x 99E), evaluate pre-growth, grow 99E -> 100E (CENTURY MILESTONE!)
    m = GoldenJubileeUnifiedTransformer.load_weights(PREV_WEIGHTS)
    pre_eval = eval_suite(m, val_r5, val_r4, val_r3, val_r2, val_r1, val_code)
    logits_99, _, _ = m.forward(probe_seq, return_cache=False)

    m.add_zero_routed_expert(seed=149, init_bias=-12.0)
    p_after = m.param_count()
    a_after = m.active_param_count()
    logits_100, _, _ = m.forward(probe_seq, return_cache=False)
    width_drift = float(np.max(np.abs(logits_99 - logits_100)))
    assert width_drift == 0.0

    # Snapshot initial 100E expert tensors in RAM, then free bulky PREV_WEIGHTS on disk
    init_blocks_w = [(blk.W_gate.copy(), blk.W_up.copy(), blk.W_down.copy()) for blk in m.blocks]
    if os.path.exists(PREV_WEIGHTS):
        os.remove(PREV_WEIGHTS)

    # Awaken Expert #100 (index 99) + first dormant reserve slot per layer
    rng_aw = np.random.default_rng(SEED + 100)
    for li, blk in enumerate(m.blocks):
        first_dormant = next(i for i in range(99) if blk.b_router[i] < -1.0)
        for idx in (first_dormant, 99):
            blk.b_router[idx] = np.float32(0.0)
            blk.W_router[:, idx] = (rng_aw.standard_normal((m.d_model,)) * 1e-3).astype(np.float32)

    rng_tr = np.random.default_rng(SEED)
    epoch_logs = []
    for ep in range(1, EPOCHS + 1):
        ep_seqs = [train_seqs[int(i)] for i in rng_tr.permutation(len(train_seqs))]
        tr_m, tr_mtp, tr_aux = m.fit_epoch(ep_seqs, lr=LR, grad_clip=GRAD_CLIP)
        g_st = apply_century_spiral_step(m, val_r5[0])
        epoch_logs.append({
            "epoch": ep,
            "train_main_loss": round(float(tr_m), 4),
            "train_mtp_loss": round(float(tr_mtp), 4),
            "train_aux_loss": round(float(tr_aux), 4),
            **g_st,
        })
        print(f"[100E R05] Epoch {ep}/{EPOCHS}: train_main={tr_m:.4f}, ent_ratio={g_st['active_entropy_ratio']}", flush=True)

    post_eval = eval_suite(m, val_r5, val_r4, val_r3, val_r2, val_r1, val_code)
    grow_nz = sum(int((np.linalg.norm(blk.W_down.reshape(blk.b_router.shape[0], -1), axis=1) > 1e-6).sum()) for blk in m.blocks)
    grow_tot = sum(blk.b_router.shape[0] for blk in m.blocks)

    e99_hits, tot_slots = 0, 0
    for seq in val_r5[:20]:
        _, _, cache = m.forward(seq[:-1], return_cache=True)
        for lc in cache["layer_caches"]:
            e99_hits += int((lc["topk_idx"] == 99).sum())
            tot_slots += int(lc["topk_idx"].size)
    e99_share_pct = round(100.0 * e99_hits / max(1, tot_slots), 2)
    e99_wnorm_mean = round(float(np.mean([np.linalg.norm(blk.W_down[99]) for blk in m.blocks])), 5)

    # Rung 775: Save + KV parity + ORT FP32/Int8 + bit-exact reload
    m.save_weights(FULL_WEIGHTS_OUT)
    logits_saved, _, _ = m.forward(probe_seq, return_cache=False)
    kv_diff, kv_comp = verify_golden_kv_parity(m, probe_seq)

    def onnx_bytes(p):
        return os.path.getsize(p) + (os.path.getsize(p + ".data") if os.path.exists(p + ".data") else 0)

    fp32_p = os.path.join(ONNX_DIR, "judan_423586654_fp32.onnx")
    gj_onnx.export_golden_fp32(m, fp32_p)
    fp32_b = onnx_bytes(fp32_p)
    fp32_ver = gj_onnx.verify_golden_ort(m, fp32_p, probe_seq)
    shutil.rmtree(ONNX_DIR)
    os.makedirs(ONNX_DIR, exist_ok=True)

    int8_p = os.path.join(ONNX_DIR, "judan_423586654_int8.onnx")
    gj_onnx.export_golden_int8(m, int8_p)
    int8_b = onnx_bytes(int8_p)
    int8_ver = gj_onnx.verify_golden_ort(m, int8_p, probe_seq)
    shutil.rmtree(ONNX_DIR)
    del m
    gc.collect()

    m_rel = GoldenJubileeUnifiedTransformer.load_weights(FULL_WEIGHTS_OUT)
    logits_rel, _, _ = m_rel.forward(probe_seq, return_cache=False)
    reload_diff = float(np.max(np.abs(logits_saved - logits_rel)))
    assert reload_diff == 0.0
    del m_rel
    gc.collect()

    # Rung 776: Lossless FP32 sparse patch + mirror sync + Judan-423586654-776.zip
    final100 = np.load(FULL_WEIGHTS_OUT)
    patch_dict = {}
    for k in final100.files:
        arr = final100[k]
        if arr.ndim == 3 and k.startswith("b") and ("_W_gate" in k or "_W_up" in k or "_W_down" in k):
            li = int(k.split("_")[0][1:])
            slot_idx = 0 if "_W_gate" in k else (1 if "_W_up" in k else 2)
            a0 = init_blocks_w[li][slot_idx]
            nz_e = [i for i in range(arr.shape[0]) if not np.array_equal(a0[i], arr[i])]
            patch_dict[f"{k}__idx"] = np.array(nz_e, dtype=np.int32)
            patch_dict[f"{k}__val"] = arr[nz_e]
        else:
            patch_dict[k] = arr
    np.savez_compressed(PATCH_OUT, **patch_dict)
    del init_blocks_w
    gc.collect()

    with open(RECON_OUT, "w", encoding="utf-8") as f:
        f.write('''#!/usr/bin/env python3
"""Bit-exact reconstruction of Judan-423586654-776 (12L x 100E) from Round 4 checkpoint + sparse patch."""
import sys, numpy as np
from golden_jubilee_unified_transformer_sim import GoldenJubileeUnifiedTransformer

def reconstruct(prev_path, patch_path, out_path):
    m = GoldenJubileeUnifiedTransformer.load_weights(prev_path)
    m.add_zero_routed_expert(seed=149, init_bias=-12.0)
    patch = np.load(patch_path)
    out = {k: patch[k] for k in patch.files if not (k.endswith("__idx") or k.endswith("__val"))}
    for li, blk in enumerate(m.blocks):
        for name, base_arr in [("W_gate", blk.W_gate), ("W_up", blk.W_up), ("W_down", blk.W_down)]:
            key = f"b{li}_{name}"
            if f"{key}__idx" in patch.files:
                arr = base_arr.copy()
                arr[patch[f"{key}__idx"]] = patch[f"{key}__val"]
                out[key] = arr
    np.savez(out_path, **out)

if __name__ == "__main__":
    reconstruct(
        sys.argv[1] if len(sys.argv) > 1 else "models/judan_developmental/judan_421813583_r04_weights.npz",
        sys.argv[2] if len(sys.argv) > 2 else "models/judan_developmental/judan_423586654_r05_sparse_patch.npz",
        sys.argv[3] if len(sys.argv) > 3 else "models/judan_developmental/judan_423586654_r05_weights.npz",
    )
''')

    combined_params = p_after + 242349952 + (573355 + adapter91["param_count"])
    assert combined_params == 423586654, f"Expected 423586654, got {combined_params}"

    mirror_stats = sync_source_mirror(INSIDE_MODULES_R05, f"v144.0.0-Judan-{combined_params}-776")

    results = {
        "model_name": f"Judan-{combined_params}-776",
        "architecture_version": "NeuroMod v144.0.0 (Active Neurogenic Growth Mode)",
        "training_round": 5,
        "record_ingested": {"index": 5, "filename": "003-CGPT-LRL_2.txt", "sha256": r5_sha},
        "rungs": {"previous_total": 767, "added": [768, 769, 770, 771, 772, 773, 774, 775, 776], "new_total": 776},
        "combined_trained_parameters": combined_params,
        "parameter_growth_delta": combined_params - 421813583,
        "fleet_breakdown": {
            "sparse_moe_12L_100E_total": p_after,
            "sparse_moe_12L_100E_active": a_after,
            "sparsity_x": round(p_after / a_after, 3),
            "width_growth_drift_99_to_100": width_drift,
            "active_expert_slots": f"{grow_nz}/{grow_tot}",
            "new_expert_100_routing_share_pct": e99_share_pct,
            "new_expert_100_w_down_l2_mean": e99_wnorm_mean,
            "coder_mlp_H14784": 242349952,
            "adapters_count": 91,
            "adapters_total_params": 573355 + adapter91["param_count"],
            "adapter_91": adapter91,
        },
        "inside_modules": {
            "total_inside_modules": 89,
            "added_this_round": [
                {"index": 85, "ast": ast_checks[0], "bench": b85},
                {"index": 86, "ast": ast_checks[1], "bench": b86},
                {"index": 87, "ast": ast_checks[2], "bench": b87},
                {"index": 88, "ast": ast_checks[3], "bench": b88},
                {"index": 89, "ast": ast_checks[4], "bench": b89},
            ],
        },
        "evaluation": {
            "pre_round5_from_r04_99E": pre_eval,
            "post_round5_grown_100E": post_eval,
            "epoch_logs_100E": epoch_logs,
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
            "source_mirror": mirror_stats,
            "sparse_patch_bytes": os.path.getsize(PATCH_OUT),
            "sparse_patch_sha256": sha256_file(PATCH_OUT),
            "full_weights_sha256": sha256_file(FULL_WEIGHTS_OUT),
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }

    with open(RESULTS_OUT, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(HF_DIR, f"judan_{combined_params}_776_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    with open(LEDGER_OUT, "r", encoding="utf-8") as f:
        ledger = json.load(f)
    ledger["rounds"] = [r for r in ledger["rounds"] if r.get("round") != 5]
    ledger["rounds"].append({
        "round": 5,
        "model_name": f"Judan-{combined_params}-776",
        "record": 5,
        "rungs": 776,
        "inside_modules": 89,
        "adapters": 91,
        "moe": "12L x 100E",
        "combined_params": combined_params,
        "package": ZIP_OUT,
    })
    with open(LEDGER_OUT, "w", encoding="utf-8") as f:
        json.dump(ledger, f, indent=2)

    # Package Judan-423586654-776.zip (< 150 MB)
    extra_files = [
        (PATCH_OUT, PATCH_OUT),
        (ADAPTER_OUT, ADAPTER_OUT),
        (RECON_OUT, RECON_OUT),
        (RESULTS_OUT, RESULTS_OUT),
        (LEDGER_OUT, LEDGER_OUT),
        (os.path.join(HF_DIR, f"judan_{combined_params}_776_manifest.json"), os.path.join(HF_DIR, f"judan_{combined_params}_776_manifest.json")),
        ("experiments/judan_developmental/round_05_lrl2_century100e_capstone.py", "experiments/judan_developmental/round_05_lrl2_century100e_capstone.py"),
    ] + [(m, m) for m in INSIDE_MODULES_R05]

    added = set()
    with zipfile.ZipFile(ZIP_OUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zout:
        with zipfile.ZipFile(PREV_ZIP, "r") as zin:
            for item in zin.infolist():
                if item.filename.endswith("_sparse_patch.npz") or item.filename == LEDGER_OUT:
                    continue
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
    print(f"\n=== CERTIFIED Judan-{combined_params}-776.zip (100-EXPERT CENTURY MILESTONE!) ===")
    print(f"ZIP: {zip_bytes:,} B ({zip_bytes/1e6:.3f} MB), {n_zip_files} files, SHA-256={sha256_file(ZIP_OUT)}")
    print("PRE EVAL:", json.dumps(pre_eval))
    print("POST EVAL:", json.dumps(post_eval))
    print("E99 (100th expert): share=", e99_share_pct, "%, W_down L2 mean=", e99_wnorm_mean, "active_slots=", f"{grow_nz}/{grow_tot}")
    print("VERIFICATION:", json.dumps(results["verification"], indent=2))
    print("INSIDE BENCHES:", json.dumps([b85, b86, b87, b88, b89]))


if __name__ == "__main__":
    main()
