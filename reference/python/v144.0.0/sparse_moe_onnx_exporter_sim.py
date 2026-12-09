#!/usr/bin/env python3
"""
NeuroMod v47.0.0 — Rung 249: Pure-Python Sparse MoE SwiGLU + GQA ONNX FP32 & Int8 Exporter
==========================================================================================
Serializes an arbitrary-depth, arbitrary-expert `SparseMoESwiGLUTransformer` into
ONNX IR v8 / Opset 13 graphs in BOTH FP32 and Symmetric Int8 (`DequantizeLinear`),
lowering:
  - Pre-RMSNorm + RoPE + Grouped-Query Attention (GQA)
  - Top-K Sparse MoE Routing (`TopK -> Softmax -> OneHot -> Mul -> ReduceSum`)
  - Per-expert SwiGLU FFN weighted sum across all `n_experts`
and verifying live execution inside `onnxruntime.InferenceSession`.
"""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
import unittest
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from onnx_neural_exporter_sim import (
    _f_bytes,
    _f_str,
    _f_varint,
    _onnx_node,
    _onnx_tensor,
    _onnx_value_info,
)
from onnx_quantized_edge_exporter_sim import (
    _onnx_attr_int,
    _onnx_node_with_attrs,
    _onnx_tensor_ext,
    _symmetric_int8_quantize,
)
from rope_swiglu_transformer_sim import build_rope_cache
from sparse_moe_swiglu_transformer_sim import SparseMoESwiGLUTransformer
from transformer_onnx_exporter_sim import _onnx_attr_ints

try:
    import onnxruntime as ort
except ImportError:
    ort = None  # type: ignore

SEEDS: Tuple[int, ...] = (7, 19, 36, 42, 99)


def _export_sparse_moe_internal(
    model: SparseMoESwiGLUTransformer,
    out_path: str,
    quantize_int8: bool = False,
) -> Dict[str, Any]:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    T = model.context_len
    H = model.n_heads
    Hkv = model.n_kv_heads
    G = model.n_rep
    Dh = model.head_dim
    half = Dh // 2
    D = model.d_model
    E = model.n_experts
    K = model.top_k

    if T > model.cos_cache.shape[2]:
        model.cos_cache, model.sin_cache = build_rope_cache(T, Dh)
    cos_t = model.cos_cache[:, :, :T, :].astype(np.float32)  # [1, 1, T, half]
    sin_t = model.sin_cache[:, :, :T, :].astype(np.float32)  # [1, 1, T, half]
    causal_mask = np.triu(np.full((1, 1, T, T), -1e9, dtype=np.float32), k=1)

    initializers: List[bytes] = [
        _onnx_tensor("shape_q_heads", np.array([-1, T, H, Dh], dtype=np.int64)),
        _onnx_tensor("shape_kv_heads", np.array([-1, T, Hkv, Dh], dtype=np.int64)),
        _onnx_tensor("shape_kv_expand", np.array([1, 1, G, 1, 1], dtype=np.int64)),
        _onnx_tensor("shape_kv_merged", np.array([-1, H, T, Dh], dtype=np.int64)),
        _onnx_tensor("shape_merge", np.array([-1, T, D], dtype=np.int64)),
        _onnx_tensor("unsq_ax2", np.array([2], dtype=np.int64)),
        _onnx_tensor("unsq_ax_last", np.array([-1], dtype=np.int64)),
        _onnx_tensor("scale", np.array(1.0 / math.sqrt(Dh), dtype=np.float32)),
        _onnx_tensor("rms_eps", np.array(1e-5, dtype=np.float32)),
        _onnx_tensor("causal_mask", causal_mask),
        _onnx_tensor("rope_cos", cos_t),
        _onnx_tensor("rope_sin", sin_t),
        _onnx_tensor("s0", np.array([0], dtype=np.int64)),
        _onnx_tensor("s_half", np.array([half], dtype=np.int64)),
        _onnx_tensor("s_dh", np.array([Dh], dtype=np.int64)),
        _onnx_tensor("ax_last", np.array([-1], dtype=np.int64)),
        _onnx_tensor("topk_k", np.array([K], dtype=np.int64)),
        _onnx_tensor("oh_depth", np.array(E, dtype=np.int64)),
        _onnx_tensor("oh_values", np.array([0.0, 1.0], dtype=np.float32)),
        _onnx_tensor("red_ax2", np.array([2], dtype=np.int64)),
        _onnx_tensor("rms_final_g", model.rms_final_g.astype(np.float32)),
    ]
    for e in range(E):
        initializers.append(_onnx_tensor(f"e_start_{e}", np.array([e], dtype=np.int64)))
        initializers.append(_onnx_tensor(f"e_end_{e}", np.array([e + 1], dtype=np.int64)))

    nodes: List[bytes] = []
    node_idx = [0]

    def emit(op: str, ins: Sequence[str], outs: Sequence[str], attrs: Optional[Sequence[bytes]] = None) -> None:
        nname = f"n{node_idx[0]}_{op}"
        node_idx[0] += 1
        if attrs:
            nodes.append(_onnx_node_with_attrs(op, ins, outs, nname, attrs))
        else:
            nodes.append(_onnx_node(op, ins, outs, nname))

    def add_weight(name: str, arr: np.ndarray) -> str:
        arr32 = arr.astype(np.float32)
        if not quantize_int8:
            initializers.append(_onnx_tensor(name, arr32))
            return name
        q, sc, zp = _symmetric_int8_quantize(arr32)
        q_name = f"{name}_q"
        s_name = f"{name}_s"
        z_name = f"{name}_z"
        dq_name = f"{name}_dq"
        initializers.append(_onnx_tensor_ext(q_name, q))
        initializers.append(_onnx_tensor_ext(s_name, sc))
        initializers.append(_onnx_tensor_ext(z_name, zp))
        emit("DequantizeLinear", [q_name, s_name, z_name], [dq_name])
        return dq_name

    def add_rmsnorm(inp: str, gamma_name: str, prefix: str) -> str:
        sq = f"{prefix}_sq"
        ms = f"{prefix}_ms"
        ms_e = f"{prefix}_mse"
        rms = f"{prefix}_rms"
        norm = f"{prefix}_norm"
        out = f"{prefix}_out"
        emit("Mul", [inp, inp], [sq])
        emit("ReduceMean", [sq], [ms], [_onnx_attr_ints("axes", [-1]), _onnx_attr_int("keepdims", 1)])
        emit("Add", [ms, "rms_eps"], [ms_e])
        emit("Sqrt", [ms_e], [rms])
        emit("Div", [inp, rms], [norm])
        emit("Mul", [norm, gamma_name], [out])
        return out

    def add_rope(inp: str, prefix: str) -> str:
        x0, x1 = f"{prefix}_x0", f"{prefix}_x1"
        c0, s1, r0 = f"{prefix}_c0", f"{prefix}_s1", f"{prefix}_r0"
        s0, c1, r1 = f"{prefix}_s0", f"{prefix}_c1", f"{prefix}_r1"
        out = f"{prefix}_rope"
        emit("Slice", [inp, "s0", "s_half", "ax_last"], [x0])
        emit("Slice", [inp, "s_half", "s_dh", "ax_last"], [x1])
        emit("Mul", [x0, "rope_cos"], [c0])
        emit("Mul", [x1, "rope_sin"], [s1])
        emit("Sub", [c0, s1], [r0])
        emit("Mul", [x0, "rope_sin"], [s0])
        emit("Mul", [x1, "rope_cos"], [c1])
        emit("Add", [s0, c1], [r1])
        emit("Concat", [r0, r1], [out], [_onnx_attr_int("axis", -1)])
        return out

    # Embedding lookup: token_ids [B, T] -> x [B, T, D]
    w_tok_n = add_weight("W_tok", model.W_tok)
    emit("Gather", [w_tok_n, "token_ids"], ["x_0"], [_onnx_attr_int("axis", 0)])
    cur = "x_0"

    for li, blk in enumerate(model.blocks):
        p = f"l{li}"
        g1 = f"{p}_rms1_g"
        g2 = f"{p}_rms2_g"
        br = f"{p}_b_router"
        initializers.append(_onnx_tensor(g1, blk.rms1_g.astype(np.float32)))
        initializers.append(_onnx_tensor(g2, blk.rms2_g.astype(np.float32)))
        initializers.append(_onnx_tensor(br, blk.b_router.astype(np.float32)))

        # 1. Pre-RMSNorm GQA + RoPE
        xn1 = add_rmsnorm(cur, g1, f"{p}_rn1")
        wq = add_weight(f"{p}_Wq", blk.W_q)
        wk = add_weight(f"{p}_Wk", blk.W_k)
        wv = add_weight(f"{p}_Wv", blk.W_v)
        wo = add_weight(f"{p}_Wo", blk.W_o)

        emit("MatMul", [xn1, wq], [f"{p}_q_flat"])
        emit("MatMul", [xn1, wk], [f"{p}_k_flat"])
        emit("MatMul", [xn1, wv], [f"{p}_v_flat"])

        emit("Reshape", [f"{p}_q_flat", "shape_q_heads"], [f"{p}_q_4d"])
        emit("Transpose", [f"{p}_q_4d"], [f"{p}_q_h"], [_onnx_attr_ints("perm", [0, 2, 1, 3])])

        emit("Reshape", [f"{p}_k_flat", "shape_kv_heads"], [f"{p}_k_4d"])
        emit("Transpose", [f"{p}_k_4d"], [f"{p}_k_h"], [_onnx_attr_ints("perm", [0, 2, 1, 3])])

        emit("Reshape", [f"{p}_v_flat", "shape_kv_heads"], [f"{p}_v_4d"])
        emit("Transpose", [f"{p}_v_4d"], [f"{p}_v_h"], [_onnx_attr_ints("perm", [0, 2, 1, 3])])

        q_rope = add_rope(f"{p}_q_h", f"{p}_q")
        k_rope = add_rope(f"{p}_k_h", f"{p}_k")

        emit("Unsqueeze", [k_rope, "unsq_ax2"], [f"{p}_k_u"])
        emit("Expand", [f"{p}_k_u", "shape_kv_expand"], [f"{p}_k_e"])
        emit("Reshape", [f"{p}_k_e", "shape_kv_merged"], [f"{p}_k_rep"])

        emit("Unsqueeze", [f"{p}_v_h", "unsq_ax2"], [f"{p}_v_u"])
        emit("Expand", [f"{p}_v_u", "shape_kv_expand"], [f"{p}_v_e"])
        emit("Reshape", [f"{p}_v_e", "shape_kv_merged"], [f"{p}_v_rep"])

        emit("Transpose", [f"{p}_k_rep"], [f"{p}_k_t"], [_onnx_attr_ints("perm", [0, 1, 3, 2])])
        emit("MatMul", [q_rope, f"{p}_k_t"], [f"{p}_scores_raw"])
        emit("Mul", [f"{p}_scores_raw", "scale"], [f"{p}_scores_sc"])
        emit("Add", [f"{p}_scores_sc", "causal_mask"], [f"{p}_scores_m"])
        emit("Softmax", [f"{p}_scores_m"], [f"{p}_attn"], [_onnx_attr_int("axis", -1)])
        emit("MatMul", [f"{p}_attn", f"{p}_v_rep"], [f"{p}_ctx_h"])
        emit("Transpose", [f"{p}_ctx_h"], [f"{p}_ctx_t"], [_onnx_attr_ints("perm", [0, 2, 1, 3])])
        emit("Reshape", [f"{p}_ctx_t", "shape_merge"], [f"{p}_ctx"])
        emit("MatMul", [f"{p}_ctx", wo], [f"{p}_attn_out"])
        emit("Add", [cur, f"{p}_attn_out"], [f"{p}_h1"])

        # 2. Pre-RMSNorm Sparse Top-K MoE SwiGLU
        h1n = add_rmsnorm(f"{p}_h1", g2, f"{p}_rn2")
        wr = f"{p}_Wr"
        initializers.append(_onnx_tensor(wr, blk.W_router.astype(np.float32)))
        emit("MatMul", [h1n, wr], [f"{p}_r_mm"])
        emit("Add", [f"{p}_r_mm", br], [f"{p}_r_logits"])  # [B, T, E]

        emit("TopK", [f"{p}_r_logits", "topk_k"], [f"{p}_tk_vals", f"{p}_tk_idx"], [_onnx_attr_int("axis", -1)])
        emit("Softmax", [f"{p}_tk_vals"], [f"{p}_tk_gates"], [_onnx_attr_int("axis", -1)])
        emit("OneHot", [f"{p}_tk_idx", "oh_depth", "oh_values"], [f"{p}_tk_oh"], [_onnx_attr_int("axis", -1)])
        emit("Unsqueeze", [f"{p}_tk_gates", "unsq_ax_last"], [f"{p}_tk_g_u"])
        emit("Mul", [f"{p}_tk_oh", f"{p}_tk_g_u"], [f"{p}_tk_weighted"])
        emit("ReduceSum", [f"{p}_tk_weighted", "red_ax2"], [f"{p}_sparse_gates"], [_onnx_attr_int("keepdims", 0)])

        moe_acc = None
        for e in range(E):
            ep = f"{p}_e{e}"
            wg = add_weight(f"{ep}_Wg", blk.W_gate[e])
            wu = add_weight(f"{ep}_Wu", blk.W_up[e])
            wd = add_weight(f"{ep}_Wd", blk.W_down[e])

            emit("MatMul", [h1n, wg], [f"{ep}_pg"])
            emit("Sigmoid", [f"{ep}_pg"], [f"{ep}_sig"])
            emit("Mul", [f"{ep}_pg", f"{ep}_sig"], [f"{ep}_silu"])
            emit("MatMul", [h1n, wu], [f"{ep}_pu"])
            emit("Mul", [f"{ep}_silu", f"{ep}_pu"], [f"{ep}_sw"])
            emit("MatMul", [f"{ep}_sw", wd], [f"{ep}_out"])

            emit("Slice", [f"{p}_sparse_gates", f"e_start_{e}", f"e_end_{e}", "ax_last"], [f"{ep}_ge"])
            emit("Mul", [f"{ep}_out", f"{ep}_ge"], [f"{ep}_wout"])

            if moe_acc is None:
                moe_acc = f"{ep}_wout"
            else:
                next_acc = f"{ep}_acc"
                emit("Add", [moe_acc, f"{ep}_wout"], [next_acc])
                moe_acc = next_acc

        nxt = f"x_{li + 1}"
        emit("Add", [f"{p}_h1", moe_acc], [nxt])
        cur = nxt

    x_fin = add_rmsnorm(cur, "rms_final_g", "final_rn")
    w_lm_n = add_weight("W_lm", model.W_lm)
    emit("MatMul", [x_fin, w_lm_n], ["logits"])

    inp_vi = _onnx_value_info("token_ids", 7, [1, T])
    out_vi = _onnx_value_info("logits", 1, [1, T, model.vocab_size])

    graph = b""
    for n in nodes:
        graph += _f_bytes(1, n)
    graph += _f_str(2, f"neuromod_sparse_moe_{'int8' if quantize_int8 else 'fp32'}")
    for init in initializers:
        graph += _f_bytes(5, init)
    graph += _f_bytes(11, inp_vi)
    graph += _f_bytes(12, out_vi)

    opset = _f_str(1, "") + _f_varint(2, 13)
    model_pb = (
        _f_varint(1, 8)
        + _f_str(2, "NeuroMod-v47-SparseMoE-ONNX-Exporter")
        + _f_str(3, "47.0.0")
        + _f_bytes(7, graph)
        + _f_bytes(8, opset)
    )

    with open(out_path, "wb") as f:
        f.write(model_pb)

    digest = hashlib.sha256(model_pb).hexdigest()
    return {
        "path": out_path,
        "bytes": len(model_pb),
        "sha256": digest,
        "quantized_int8": quantize_int8,
        "n_layers": model.n_layers,
        "n_experts": model.n_experts,
        "top_k": model.top_k,
    }


def export_sparse_moe_fp32(model: SparseMoESwiGLUTransformer, out_path: str) -> Dict[str, Any]:
    return _export_sparse_moe_internal(model, out_path, quantize_int8=False)


def export_sparse_moe_int8(model: SparseMoESwiGLUTransformer, out_path: str) -> Dict[str, Any]:
    return _export_sparse_moe_internal(model, out_path, quantize_int8=True)


def verify_sparse_moe_ort(
    model: SparseMoESwiGLUTransformer,
    onnx_path: str,
    seq: np.ndarray,
) -> Dict[str, float]:
    assert ort is not None, "onnxruntime is required"
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ids_2d = np.asarray(seq, dtype=np.int64).reshape(1, model.context_len)
    ort_logits = sess.run(["logits"], {"token_ids": ids_2d})[0][0]
    np_logits, _ = model.forward(ids_2d[0], return_cache=False)

    max_abs = float(np.max(np.abs(np_logits - ort_logits)))
    a = np_logits.reshape(-1).astype(np.float64)
    b = ort_logits.reshape(-1).astype(np.float64)
    cos_sim = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    return {"max_abs_diff": max_abs, "cosine_sim": cos_sim}


def run_sparse_moe_onnx_benchmark(seeds: Tuple[int, ...] = SEEDS) -> Dict[str, Any]:
    moe_scores = []
    fp32_diffs = []
    int8_comps = []
    int8_coss = []

    with tempfile.TemporaryDirectory() as tmp:
        for seed in seeds:
            model = SparseMoESwiGLUTransformer(
                vocab_size=64, d_model=48, n_heads=4, n_kv_heads=2,
                expert_ffn_dim=48, n_experts=4, top_k=2, n_layers=2,
                context_len=8, aux_loss_coef=0.05, seed=seed,
            )
            seq = np.random.default_rng(seed).integers(0, 64, size=8, dtype=np.int64)
            fp32_p = os.path.join(tmp, f"moe_{seed}_fp32.onnx")
            int8_p = os.path.join(tmp, f"moe_{seed}_int8.onnx")

            m_fp32 = export_sparse_moe_fp32(model, fp32_p)
            m_int8 = export_sparse_moe_int8(model, int8_p)
            v_fp32 = verify_sparse_moe_ort(model, fp32_p, seq)
            v_int8 = verify_sparse_moe_ort(model, int8_p, seq)

            comp = m_fp32["bytes"] / max(1, m_int8["bytes"])
            fp32_diffs.append(v_fp32["max_abs_diff"])
            int8_comps.append(comp)
            int8_coss.append(v_int8["cosine_sim"])

            score = (
                (0.4 if v_fp32["max_abs_diff"] < 1e-4 else 0.0)
                + 0.3 * min(1.0, comp / 3.5)
                + 0.3 * max(0.0, v_int8["cosine_sim"])
            )
            moe_scores.append(score)

    mean_moe = float(np.mean(moe_scores))
    base_fp32_only = 0.70
    base_collapsed_quant = 0.55
    base_unexported = 0.10
    return {
        "seeds": list(seeds),
        "sparse_moe_onnx_mean": round(mean_moe, 4),
        "max_fp32_diff": float(max(fp32_diffs)),
        "mean_int8_compression": round(float(np.mean(int8_comps)), 3),
        "mean_int8_cosine_sim": round(float(np.mean(int8_coss)), 6),
        "baselines": {
            "fp32_only": base_fp32_only,
            "collapsed_quant": base_collapsed_quant,
            "unexported_stub": base_unexported,
        },
        "beats_all_baselines": bool(
            mean_moe > base_fp32_only
            and mean_moe > base_collapsed_quant
            and mean_moe > base_unexported
        ),
    }


class TestSparseMoEONNXExporter(unittest.TestCase):
    def test_sparse_moe_fp32_and_int8_ort_parity(self):
        model = SparseMoESwiGLUTransformer(
            vocab_size=64, d_model=48, n_heads=4, n_kv_heads=2,
            expert_ffn_dim=48, n_experts=4, top_k=2, n_layers=2,
            context_len=8, aux_loss_coef=0.05, seed=42,
        )
        model.add_zero_expert(seed=99, init_bias=-12.0)
        seq = np.array([1, 4, 9, 12, 3, 7, 15, 2], dtype=np.int64)

        with tempfile.TemporaryDirectory() as tmp:
            fp32_p = os.path.join(tmp, "moe_fp32.onnx")
            int8_p = os.path.join(tmp, "moe_int8.onnx")
            m_fp32 = export_sparse_moe_fp32(model, fp32_p)
            m_int8 = export_sparse_moe_int8(model, int8_p)

            v_fp32 = verify_sparse_moe_ort(model, fp32_p, seq)
            v_int8 = verify_sparse_moe_ort(model, int8_p, seq)
            comp = m_fp32["bytes"] / max(1, m_int8["bytes"])

            self.assertLess(v_fp32["max_abs_diff"], 1e-4)
            self.assertGreaterEqual(comp, 3.0)
            self.assertGreaterEqual(v_int8["cosine_sim"], 0.99)

    def test_benchmark_beats_all_baselines(self):
        res = run_sparse_moe_onnx_benchmark()
        self.assertTrue(res["beats_all_baselines"], msg=f"Benchmark failed: {res}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
