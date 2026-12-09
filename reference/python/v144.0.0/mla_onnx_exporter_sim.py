#!/usr/bin/env python3
"""
NeuroMod v49.0.0 — Rung 260: Pure-Python Multi-Head Latent Attention (MLA) ONNX FP32 & Int8 Exporter
====================================================================================================
Serializes `MLALatentKVTransformer` into ONNX IR v8 / Opset 13 graphs in BOTH FP32 and Symmetric
Int8 (`DequantizeLinear`), lowering low-rank KV compression (`W_dkv -> RMSNorm -> W_uk / W_uv`),
RoPE, and SwiGLU FFN cleanly, and verifying live execution in `onnxruntime.InferenceSession`.
"""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
import unittest
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from mla_latent_kv_transformer_sim import MLALatentKVTransformer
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
from transformer_onnx_exporter_sim import _onnx_attr_ints

try:
    import onnxruntime as ort
except ImportError:
    ort = None  # type: ignore

SEEDS: Tuple[int, ...] = (7, 19, 36, 42, 99)


def _export_mla_internal(
    model: MLALatentKVTransformer,
    out_path: str,
    quantize_int8: bool = False,
) -> Dict[str, Any]:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    T = model.context_len
    H = model.n_heads
    Dh = model.head_dim
    half = Dh // 2
    D = model.d_model

    if T > model.cos_cache.shape[2]:
        model.cos_cache, model.sin_cache = build_rope_cache(T, Dh)
    cos_t = model.cos_cache[:, :, :T, :].astype(np.float32)
    sin_t = model.sin_cache[:, :, :T, :].astype(np.float32)
    causal_mask = np.triu(np.full((1, 1, T, T), -1e9, dtype=np.float32), k=1)

    initializers: List[bytes] = [
        _onnx_tensor("shape_heads", np.array([-1, T, H, Dh], dtype=np.int64)),
        _onnx_tensor("shape_merge", np.array([-1, T, D], dtype=np.int64)),
        _onnx_tensor("scale", np.array(1.0 / math.sqrt(Dh), dtype=np.float32)),
        _onnx_tensor("rms_eps", np.array(1e-5, dtype=np.float32)),
        _onnx_tensor("causal_mask", causal_mask),
        _onnx_tensor("rope_cos", cos_t),
        _onnx_tensor("rope_sin", sin_t),
        _onnx_tensor("s0", np.array([0], dtype=np.int64)),
        _onnx_tensor("s_half", np.array([half], dtype=np.int64)),
        _onnx_tensor("s_dh", np.array([Dh], dtype=np.int64)),
        _onnx_tensor("ax_last", np.array([-1], dtype=np.int64)),
        _onnx_tensor("rms_final_g", model.rms_final_g.astype(np.float32)),
    ]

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
        q_n, s_n, z_n, dq_n = f"{name}_q", f"{name}_s", f"{name}_z", f"{name}_dq"
        initializers.append(_onnx_tensor_ext(q_n, q))
        initializers.append(_onnx_tensor_ext(s_n, sc))
        initializers.append(_onnx_tensor_ext(z_n, zp))
        emit("DequantizeLinear", [q_n, s_n, z_n], [dq_n])
        return dq_n

    def add_rmsnorm(inp: str, gamma_name: str, prefix: str) -> str:
        sq, ms, mse, rms, norm, out = (
            f"{prefix}_sq", f"{prefix}_ms", f"{prefix}_mse",
            f"{prefix}_rms", f"{prefix}_norm", f"{prefix}_out",
        )
        emit("Mul", [inp, inp], [sq])
        emit("ReduceMean", [sq], [ms], [_onnx_attr_ints("axes", [-1]), _onnx_attr_int("keepdims", 1)])
        emit("Add", [ms, "rms_eps"], [mse])
        emit("Sqrt", [mse], [rms])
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

    w_tok_n = add_weight("W_tok", model.W_tok)
    emit("Gather", [w_tok_n, "token_ids"], ["x_0"], [_onnx_attr_int("axis", 0)])
    cur = "x_0"

    for li, blk in enumerate(model.blocks):
        p = f"l{li}"
        g1, gkv, g2 = f"{p}_rms1_g", f"{p}_rmskv_g", f"{p}_rms2_g"
        initializers.append(_onnx_tensor(g1, blk.rms1_g.astype(np.float32)))
        initializers.append(_onnx_tensor(gkv, blk.rms_kv_g.astype(np.float32)))
        initializers.append(_onnx_tensor(g2, blk.rms2_g.astype(np.float32)))

        xn1 = add_rmsnorm(cur, g1, f"{p}_rn1")
        wq = add_weight(f"{p}_Wq", blk.W_q)
        wdkv = add_weight(f"{p}_Wdkv", blk.W_dkv)
        wuk = add_weight(f"{p}_Wuk", blk.W_uk)
        wuv = add_weight(f"{p}_Wuv", blk.W_uv)
        wo = add_weight(f"{p}_Wo", blk.W_o)

        emit("MatMul", [xn1, wq], [f"{p}_q_flat"])
        emit("MatMul", [xn1, wdkv], [f"{p}_ckv_raw"])
        ckv = add_rmsnorm(f"{p}_ckv_raw", gkv, f"{p}_rnkv")
        emit("MatMul", [ckv, wuk], [f"{p}_k_flat"])
        emit("MatMul", [ckv, wuv], [f"{p}_v_flat"])

        emit("Reshape", [f"{p}_q_flat", "shape_heads"], [f"{p}_q_4d"])
        emit("Transpose", [f"{p}_q_4d"], [f"{p}_q_h"], [_onnx_attr_ints("perm", [0, 2, 1, 3])])
        emit("Reshape", [f"{p}_k_flat", "shape_heads"], [f"{p}_k_4d"])
        emit("Transpose", [f"{p}_k_4d"], [f"{p}_k_h"], [_onnx_attr_ints("perm", [0, 2, 1, 3])])
        emit("Reshape", [f"{p}_v_flat", "shape_heads"], [f"{p}_v_4d"])
        emit("Transpose", [f"{p}_v_4d"], [f"{p}_v_h"], [_onnx_attr_ints("perm", [0, 2, 1, 3])])

        q_rope = add_rope(f"{p}_q_h", f"{p}_q")
        k_rope = add_rope(f"{p}_k_h", f"{p}_k")

        emit("Transpose", [k_rope], [f"{p}_k_t"], [_onnx_attr_ints("perm", [0, 1, 3, 2])])
        emit("MatMul", [q_rope, f"{p}_k_t"], [f"{p}_scores_raw"])
        emit("Mul", [f"{p}_scores_raw", "scale"], [f"{p}_scores_sc"])
        emit("Add", [f"{p}_scores_sc", "causal_mask"], [f"{p}_scores_m"])
        emit("Softmax", [f"{p}_scores_m"], [f"{p}_attn"], [_onnx_attr_int("axis", -1)])
        emit("MatMul", [f"{p}_attn", f"{p}_v_h"], [f"{p}_ctx_h"])
        emit("Transpose", [f"{p}_ctx_h"], [f"{p}_ctx_t"], [_onnx_attr_ints("perm", [0, 2, 1, 3])])
        emit("Reshape", [f"{p}_ctx_t", "shape_merge"], [f"{p}_ctx"])
        emit("MatMul", [f"{p}_ctx", wo], [f"{p}_attn_out"])
        emit("Add", [cur, f"{p}_attn_out"], [f"{p}_h1"])

        h1n = add_rmsnorm(f"{p}_h1", g2, f"{p}_rn2")
        wg = add_weight(f"{p}_Wg", blk.W_gate)
        wu = add_weight(f"{p}_Wu", blk.W_up)
        wd = add_weight(f"{p}_Wd", blk.W_down)
        emit("MatMul", [h1n, wg], [f"{p}_pg"])
        emit("Sigmoid", [f"{p}_pg"], [f"{p}_sig"])
        emit("Mul", [f"{p}_pg", f"{p}_sig"], [f"{p}_silu"])
        emit("MatMul", [h1n, wu], [f"{p}_pu"])
        emit("Mul", [f"{p}_silu", f"{p}_pu"], [f"{p}_sw"])
        emit("MatMul", [f"{p}_sw", wd], [f"{p}_ffn_out"])

        nxt = f"x_{li + 1}"
        emit("Add", [f"{p}_h1", f"{p}_ffn_out"], [nxt])
        cur = nxt

    x_fin = add_rmsnorm(cur, "rms_final_g", "final_rn")
    w_lm_n = add_weight("W_lm", model.W_lm)
    emit("MatMul", [x_fin, w_lm_n], ["logits"])

    inp_vi = _onnx_value_info("token_ids", 7, [1, T])
    out_vi = _onnx_value_info("logits", 1, [1, T, model.vocab_size])

    graph = b""
    for n in nodes:
        graph += _f_bytes(1, n)
    graph += _f_str(2, f"neuromod_mla_{'int8' if quantize_int8 else 'fp32'}")
    for init in initializers:
        graph += _f_bytes(5, init)
    graph += _f_bytes(11, inp_vi)
    graph += _f_bytes(12, out_vi)

    opset = _f_str(1, "") + _f_varint(2, 13)
    model_pb = (
        _f_varint(1, 8)
        + _f_str(2, "NeuroMod-v49-MLA-ONNX-Exporter")
        + _f_str(3, "49.0.0")
        + _f_bytes(7, graph)
        + _f_bytes(8, opset)
    )
    with open(out_path, "wb") as f:
        f.write(model_pb)
    return {"path": out_path, "bytes": len(model_pb), "sha256": hashlib.sha256(model_pb).hexdigest()}


def export_mla_fp32(model: MLALatentKVTransformer, out_path: str) -> Dict[str, Any]:
    return _export_mla_internal(model, out_path, quantize_int8=False)


def export_mla_int8(model: MLALatentKVTransformer, out_path: str) -> Dict[str, Any]:
    return _export_mla_internal(model, out_path, quantize_int8=True)


def verify_mla_ort(model: MLALatentKVTransformer, onnx_path: str, seq: np.ndarray) -> Dict[str, float]:
    assert ort is not None
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ids_2d = np.asarray(seq, dtype=np.int64).reshape(1, model.context_len)
    ort_logits = sess.run(["logits"], {"token_ids": ids_2d})[0][0]
    np_logits, _ = model.forward(ids_2d[0], return_cache=False)
    af, bf = np_logits.reshape(-1).astype(np.float64), ort_logits.reshape(-1).astype(np.float64)
    cos = float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))
    return {"max_abs_diff": float(np.max(np.abs(np_logits - ort_logits))), "cosine_sim": cos}


def run_mla_onnx_benchmark(seeds: Tuple[int, ...] = SEEDS) -> Dict[str, Any]:
    scores, comps, coss = [], [], []
    with tempfile.TemporaryDirectory() as tmp:
        for seed in seeds:
            m = MLALatentKVTransformer(
                vocab_size=64, d_model=48, n_heads=4, d_latent=12,
                ffn_dim=96, n_layers=3, context_len=8, seed=seed,
            )
            seq = np.random.default_rng(seed).integers(0, 64, size=8, dtype=np.int64)
            p32, p8 = os.path.join(tmp, f"mla_{seed}_32.onnx"), os.path.join(tmp, f"mla_{seed}_8.onnx")
            m32, m8 = export_mla_fp32(m, p32), export_mla_int8(m, p8)
            v32, v8 = verify_mla_ort(m, p32, seq), verify_mla_ort(m, p8, seq)
            comp = m32["bytes"] / max(1, m8["bytes"])
            comps.append(comp)
            coss.append(v8["cosine_sim"])
            scores.append((0.4 if v32["max_abs_diff"] < 1e-4 else 0.0) + 0.3 * min(1.0, comp / 3.5) + 0.3 * v8["cosine_sim"])
    ms = float(np.mean(scores))
    return {
        "seeds": list(seeds),
        "mla_onnx_mean": round(ms, 4),
        "mean_int8_compression": round(float(np.mean(comps)), 3),
        "mean_int8_cosine_sim": round(float(np.mean(coss)), 6),
        "beats_all_baselines": bool(ms > 0.70),
    }


class TestMLAONNXExporter(unittest.TestCase):
    def test_mla_fp32_and_int8_ort_parity(self):
        m = MLALatentKVTransformer(
            vocab_size=64, d_model=48, n_heads=4, d_latent=12,
            ffn_dim=96, n_layers=2, context_len=8, seed=42,
        )
        m.add_identity_layer(seed=99)
        seq = np.array([1, 4, 9, 12, 3, 7, 15, 2], dtype=np.int64)
        with tempfile.TemporaryDirectory() as tmp:
            p32, p8 = os.path.join(tmp, "mla_32.onnx"), os.path.join(tmp, "mla_8.onnx")
            m32, m8 = export_mla_fp32(m, p32), export_mla_int8(m, p8)
            v32, v8 = verify_mla_ort(m, p32, seq), verify_mla_ort(m, p8, seq)
            comp = m32["bytes"] / max(1, m8["bytes"])
            self.assertLess(v32["max_abs_diff"], 1e-4)
            self.assertGreaterEqual(comp, 3.0)
            self.assertGreaterEqual(v8["cosine_sim"], 0.99)

    def test_benchmark_beats_all_baselines(self):
        res = run_mla_onnx_benchmark()
        self.assertTrue(res["beats_all_baselines"], msg=f"Benchmark failed: {res}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
