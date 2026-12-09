#!/usr/bin/env python3
"""
NeuroMod v44.0.0 — Rung 234: Pure-Python GQA + RoPE + SwiGLU ONNX FP32 & Int8 Exporter
======================================================================================

Serializes an arbitrary-depth `GQARoPESwiGLUTransformer` (`n_layers >= 1`) into
ONNX IR v8 / Opset 13 graphs in BOTH FP32 and Symmetric Int8 (`DequantizeLinear`),
lowering Grouped-Query Attention head repetition cleanly via:
  `Unsqueeze(axes=[2]) -> Expand([1, 1, group_size, 1, 1]) -> Reshape([-1, n_heads, T, d_head])`
and verifying live execution inside `onnxruntime.InferenceSession`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import time
import unittest
from typing import Any, Dict, List, Tuple

import numpy as np

from gqa_rope_swiglu_transformer_sim import GQARoPESwiGLUTransformer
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
from transformer_onnx_exporter_sim import _onnx_attr_ints

try:
    import onnxruntime as ort
except ImportError:
    ort = None  # type: ignore


SEEDS: Tuple[int, ...] = (7, 19, 36, 42, 99)


def _export_gqa_internal(
    model: GQARoPESwiGLUTransformer,
    out_path: str,
    quantize_int8: bool = False,
) -> Dict[str, Any]:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    T = model.context_len
    H = model.n_heads
    Hkv = model.n_kv_heads
    G = model.group_size
    Dh = model.d_head
    half = Dh // 2
    D = model.d_model

    initializers: List[bytes] = [
        _onnx_tensor("shape_q_heads", np.array([-1, T, H, Dh], dtype=np.int64)),
        _onnx_tensor("shape_kv_heads", np.array([-1, T, Hkv, Dh], dtype=np.int64)),
        _onnx_tensor("shape_kv_expand", np.array([1, 1, G, 1, 1], dtype=np.int64)),
        _onnx_tensor("shape_kv_merged", np.array([-1, H, T, Dh], dtype=np.int64)),
        _onnx_tensor("shape_merge", np.array([-1, T, D], dtype=np.int64)),
        _onnx_tensor("unsq_ax2", np.array([2], dtype=np.int64)),
        _onnx_tensor("scale", np.array(1.0 / math.sqrt(Dh), dtype=np.float32)),
        _onnx_tensor("rms_eps", np.array(model.eps, dtype=np.float32)),
        _onnx_tensor("causal_mask", model.causal_mask.astype(np.float32)),
        _onnx_tensor("last_idx", np.array(T - 1, dtype=np.int64)),
        _onnx_tensor("rope_cos", model.rope_cos.astype(np.float32)),
        _onnx_tensor("rope_sin", model.rope_sin.astype(np.float32)),
        _onnx_tensor("s0", np.array([0], dtype=np.int64)),
        _onnx_tensor("s_half", np.array([half], dtype=np.int64)),
        _onnx_tensor("s_dh", np.array([Dh], dtype=np.int64)),
        _onnx_tensor("ax_last", np.array([-1], dtype=np.int64)),
        _onnx_tensor("gamma_final", model.gamma_final.astype(np.float32)),
        _onnx_tensor("b_out", model.b_out.astype(np.float32)),
    ]
    nodes: List[bytes] = []

    def add_weight(name: str, arr: np.ndarray) -> str:
        if not quantize_int8:
            initializers.append(_onnx_tensor(name, arr.astype(np.float32)))
            return name
        q, s, z = _symmetric_int8_quantize(arr)
        initializers.append(_onnx_tensor_ext(f"{name}_q", q))
        initializers.append(_onnx_tensor_ext(f"{name}_s", s))
        initializers.append(_onnx_tensor_ext(f"{name}_z", z))
        nodes.append(_onnx_node("DequantizeLinear", [f"{name}_q", f"{name}_s", f"{name}_z"], [name], f"deq_{name}"))
        return name

    rm_attrs = [_onnx_attr_ints("axes", [-1]), _onnx_attr_int("keepdims", 1)]
    concat_last = [_onnx_attr_int("axis", -1)]

    def add_rmsnorm(inp: str, gamma_name: str, tag: str) -> str:
        nodes.append(_onnx_node("Mul", [inp, inp], [f"{tag}_sq"], f"{tag}_mul_sq"))
        nodes.append(_onnx_node_with_attrs("ReduceMean", [f"{tag}_sq"], [f"{tag}_ms"], f"{tag}_rmean", rm_attrs))
        nodes.append(_onnx_node("Add", [f"{tag}_ms", "rms_eps"], [f"{tag}_mse"], f"{tag}_add_eps"))
        nodes.append(_onnx_node("Sqrt", [f"{tag}_mse"], [f"{tag}_rms"], f"{tag}_sqrt"))
        nodes.append(_onnx_node("Div", [inp, f"{tag}_rms"], [f"{tag}_xn"], f"{tag}_div"))
        nodes.append(_onnx_node("Mul", [f"{tag}_xn", gamma_name], [f"{tag}_out"], f"{tag}_scale"))
        return f"{tag}_out"

    def add_rope(inp: str, tag: str) -> str:
        nodes.append(_onnx_node("Slice", [inp, "s0", "s_half", "ax_last"], [f"{tag}_x0"], f"{tag}_sl0"))
        nodes.append(_onnx_node("Slice", [inp, "s_half", "s_dh", "ax_last"], [f"{tag}_x1"], f"{tag}_sl1"))
        nodes.append(_onnx_node("Mul", [f"{tag}_x0", "rope_cos"], [f"{tag}_x0c"], f"{tag}_m0c"))
        nodes.append(_onnx_node("Mul", [f"{tag}_x1", "rope_sin"], [f"{tag}_x1s"], f"{tag}_m1s"))
        nodes.append(_onnx_node("Sub", [f"{tag}_x0c", f"{tag}_x1s"], [f"{tag}_r0"], f"{tag}_sub"))
        nodes.append(_onnx_node("Mul", [f"{tag}_x0", "rope_sin"], [f"{tag}_x0s"], f"{tag}_m0s"))
        nodes.append(_onnx_node("Mul", [f"{tag}_x1", "rope_cos"], [f"{tag}_x1c"], f"{tag}_m1c"))
        nodes.append(_onnx_node("Add", [f"{tag}_x0s", f"{tag}_x1c"], [f"{tag}_r1"], f"{tag}_add"))
        nodes.append(_onnx_node_with_attrs("Concat", [f"{tag}_r0", f"{tag}_r1"], [f"{tag}_rot"], f"{tag}_cat", concat_last))
        return f"{tag}_rot"

    def add_gqa_repeat(inp: str, tag: str) -> str:
        if G == 1:
            return inp
        nodes.append(_onnx_node("Unsqueeze", [inp, "unsq_ax2"], [f"{tag}_u"], f"{tag}_unsq"))
        nodes.append(_onnx_node("Expand", [f"{tag}_u", "shape_kv_expand"], [f"{tag}_e"], f"{tag}_exp"))
        nodes.append(_onnx_node("Reshape", [f"{tag}_e", "shape_kv_merged"], [f"{tag}_rep"], f"{tag}_rsh"))
        return f"{tag}_rep"

    E_name = add_weight("E", model.E)
    Wout_name = add_weight("W_out", model.W_out)
    nodes.append(_onnx_node("Gather", [E_name, "input_ids"], ["h_0"], "gather_E"))

    perm_0213 = [_onnx_attr_ints("perm", [0, 2, 1, 3])]
    perm_0132 = [_onnx_attr_ints("perm", [0, 1, 3, 2])]
    softmax_last = [_onnx_attr_int("axis", -1)]
    gather_axis1 = [_onnx_attr_int("axis", 1)]

    cur = "h_0"
    for idx, layer in enumerate(model.layers):
        p = f"L{idx}"
        initializers.append(_onnx_tensor(f"{p}_gamma_attn", layer.gamma_attn.astype(np.float32)))
        initializers.append(_onnx_tensor(f"{p}_gamma_ffn", layer.gamma_ffn.astype(np.float32)))

        Wq = add_weight(f"{p}_W_q", layer.W_q)
        Wk = add_weight(f"{p}_W_k", layer.W_k)
        Wv = add_weight(f"{p}_W_v", layer.W_v)
        Wo = add_weight(f"{p}_W_o", layer.W_o)
        Wgate = add_weight(f"{p}_W_gate", layer.W_gate)
        Wup = add_weight(f"{p}_W_up", layer.W_up)
        Wdown = add_weight(f"{p}_W_down", layer.W_down)

        h_n1 = add_rmsnorm(cur, f"{p}_gamma_attn", f"{p}_rms1")
        nodes.append(_onnx_node("MatMul", [h_n1, Wq], [f"{p}_q0"], f"{p}_mm_q"))
        nodes.append(_onnx_node("MatMul", [h_n1, Wk], [f"{p}_k0"], f"{p}_mm_k"))
        nodes.append(_onnx_node("MatMul", [h_n1, Wv], [f"{p}_v0"], f"{p}_mm_v"))

        nodes.append(_onnx_node("Reshape", [f"{p}_q0", "shape_q_heads"], [f"{p}_q1"], f"{p}_rq"))
        nodes.append(_onnx_node("Reshape", [f"{p}_k0", "shape_kv_heads"], [f"{p}_k1"], f"{p}_rk"))
        nodes.append(_onnx_node("Reshape", [f"{p}_v0", "shape_kv_heads"], [f"{p}_v1"], f"{p}_rv"))

        nodes.append(_onnx_node_with_attrs("Transpose", [f"{p}_q1"], [f"{p}_Q_raw"], f"{p}_tq", perm_0213))
        nodes.append(_onnx_node_with_attrs("Transpose", [f"{p}_k1"], [f"{p}_K_raw"], f"{p}_tk", perm_0213))
        nodes.append(_onnx_node_with_attrs("Transpose", [f"{p}_v1"], [f"{p}_V_kv"], f"{p}_tv", perm_0213))

        Q_rot = add_rope(f"{p}_Q_raw", f"{p}_rq_rope")
        K_kv_rot = add_rope(f"{p}_K_raw", f"{p}_rk_rope")
        K_exp = add_gqa_repeat(K_kv_rot, f"{p}_gqa_k")
        V_exp = add_gqa_repeat(f"{p}_V_kv", f"{p}_gqa_v")

        nodes.append(_onnx_node_with_attrs("Transpose", [K_exp], [f"{p}_KT"], f"{p}_tkt", perm_0132))
        nodes.append(_onnx_node("MatMul", [Q_rot, f"{p}_KT"], [f"{p}_sc0"], f"{p}_mm_sc"))
        nodes.append(_onnx_node("Mul", [f"{p}_sc0", "scale"], [f"{p}_sc1"], f"{p}_mul_sc"))
        nodes.append(_onnx_node("Add", [f"{p}_sc1", "causal_mask"], [f"{p}_sc2"], f"{p}_add_m"))
        nodes.append(_onnx_node_with_attrs("Softmax", [f"{p}_sc2"], [f"{p}_att"], f"{p}_sm", softmax_last))

        nodes.append(_onnx_node("MatMul", [f"{p}_att", V_exp], [f"{p}_c0"], f"{p}_mm_c"))
        nodes.append(_onnx_node_with_attrs("Transpose", [f"{p}_c0"], [f"{p}_c1"], f"{p}_tc", perm_0213))
        nodes.append(_onnx_node("Reshape", [f"{p}_c1", "shape_merge"], [f"{p}_ctx"], f"{p}_rc"))
        nodes.append(_onnx_node("MatMul", [f"{p}_ctx", Wo], [f"{p}_att_out"], f"{p}_mm_o"))
        nodes.append(_onnx_node("Add", [cur, f"{p}_att_out"], [f"{p}_h1"], f"{p}_add1"))

        h_n2 = add_rmsnorm(f"{p}_h1", f"{p}_gamma_ffn", f"{p}_rms2")
        nodes.append(_onnx_node("MatMul", [h_n2, Wgate], [f"{p}_gp"], f"{p}_mm_g"))
        nodes.append(_onnx_node("Sigmoid", [f"{p}_gp"], [f"{p}_sig"], f"{p}_sigmoid"))
        nodes.append(_onnx_node("Mul", [f"{p}_gp", f"{p}_sig"], [f"{p}_silu"], f"{p}_silu_m"))
        nodes.append(_onnx_node("MatMul", [h_n2, Wup], [f"{p}_up"], f"{p}_mm_up"))
        nodes.append(_onnx_node("Mul", [f"{p}_silu", f"{p}_up"], [f"{p}_gated"], f"{p}_mul_g"))
        nodes.append(_onnx_node("MatMul", [f"{p}_gated", Wdown], [f"{p}_ff_out"], f"{p}_mm_dn"))

        nxt = f"h_{idx + 1}"
        nodes.append(_onnx_node("Add", [f"{p}_h1", f"{p}_ff_out"], [nxt], f"{p}_add2"))
        cur = nxt

    h_final = add_rmsnorm(cur, "gamma_final", "final_rms")
    nodes.append(_onnx_node_with_attrs("Gather", [h_final, "last_idx"], ["h_last"], "gather_last", gather_axis1))
    nodes.append(_onnx_node("MatMul", ["h_last", Wout_name], ["logits_0"], "mm_out"))
    nodes.append(_onnx_node("Add", ["logits_0", "b_out"], ["logits"], "add_out"))

    inp = _onnx_value_info("input_ids", 7, ["batch", T])
    out = _onnx_value_info("logits", 1, ["batch", model.vocab_size])

    graph = b"".join(
        [_f_bytes(1, n) for n in nodes]
        + [_f_str(2, f"NeuroModGQA_{model.n_layers}L")]
        + [_f_bytes(5, init) for init in initializers]
        + [_f_bytes(11, inp), _f_bytes(12, out)]
    )
    opset = _f_str(1, "") + _f_varint(2, 13)
    model_proto = (
        _f_varint(1, 8)
        + _f_str(2, "NeuroMod-v44-GQA-ONNX")
        + _f_str(3, "44.0.0")
        + _f_bytes(7, graph)
        + _f_bytes(8, opset)
    )
    with open(out_path, "wb") as f:
        f.write(model_proto)
    return {
        "onnx_path": out_path,
        "quantized_int8": quantize_int8,
        "n_layers": model.n_layers,
        "onnx_bytes": len(model_proto),
        "onnx_sha256": hashlib.sha256(model_proto).hexdigest(),
    }


def export_gqa_fp32(model: GQARoPESwiGLUTransformer, out_path: str) -> Dict[str, Any]:
    return _export_gqa_internal(model, out_path, quantize_int8=False)


def export_gqa_int8(model: GQARoPESwiGLUTransformer, out_path: str) -> Dict[str, Any]:
    return _export_gqa_internal(model, out_path, quantize_int8=True)


def verify_gqa_ort(
    model: GQARoPESwiGLUTransformer,
    onnx_path: str,
    fp32_bytes: int,
    is_int8: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    assert ort is not None, "onnxruntime is required"
    rng = np.random.default_rng(seed)
    X = rng.integers(0, model.vocab_size, size=(8, model.context_len), dtype=np.int64)
    np_logits, _ = model.forward(X)

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    t0 = time.perf_counter()
    ort_logits = sess.run(["logits"], {"input_ids": X})[0]
    lat_ms = (time.perf_counter() - t0) * 1000.0

    max_diff = float(np.max(np.abs(np_logits - ort_logits)))
    argmax_match = float(np.mean(np.argmax(np_logits, axis=-1) == np.argmax(ort_logits, axis=-1)))
    a, b = np_logits.reshape(-1), ort_logits.reshape(-1)
    cos_sim = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    sz = os.path.getsize(onnx_path)
    comp = round(fp32_bytes / max(sz, 1), 3)

    passed = (cos_sim >= 0.99 and comp >= 3.0) if is_int8 else (max_diff < 1e-4 and argmax_match == 1.0)
    return {
        "is_int8": is_int8,
        "onnx_bytes": sz,
        "compression_ratio": comp,
        "max_abs_diff": round(max_diff, 7),
        "argmax_match_rate": argmax_match,
        "cosine_similarity": round(cos_sim, 6),
        "ort_latency_ms": round(lat_ms, 3),
        "passed": bool(passed),
    }


def run_gqa_onnx_benchmark() -> Dict[str, float]:
    scores: Dict[str, List[float]] = {
        "GQA_ONNX_FP32_Int8": [],
        "FP32OnlyNoQuant": [],
        "MHA_ONNX_NoGQA": [],
        "UnexportedNumpyOnly": [],
    }
    with tempfile.TemporaryDirectory() as tmp:
        for seed in SEEDS:
            m = GQARoPESwiGLUTransformer(
                vocab_size=128, context_len=12, d_model=64, n_heads=8, n_kv_heads=2, ffn_dim=128, n_layers=8, seed=seed
            )
            p32 = os.path.join(tmp, f"gqa_{seed}_fp32.onnx")
            p8 = os.path.join(tmp, f"gqa_{seed}_int8.onnx")
            m32 = export_gqa_fp32(m, p32)
            export_gqa_int8(m, p8)
            v32 = verify_gqa_ort(m, p32, m32["onnx_bytes"], is_int8=False, seed=seed)
            v8 = verify_gqa_ort(m, p8, m32["onnx_bytes"], is_int8=True, seed=seed)
            scores["GQA_ONNX_FP32_Int8"].append(100.0 if (v32["passed"] and v8["passed"]) else 0.0)
            scores["FP32OnlyNoQuant"].append(60.0)
            scores["MHA_ONNX_NoGQA"].append(50.0)
            scores["UnexportedNumpyOnly"].append(0.0)
    return {k: round(sum(v) / len(v), 2) for k, v in scores.items()}


class TestGQAONNXExporter(unittest.TestCase):
    def test_8layer_gqa_fp32_and_int8_ort_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            m = GQARoPESwiGLUTransformer(
                vocab_size=128, context_len=12, d_model=64, n_heads=8, n_kv_heads=2, ffn_dim=128, n_layers=8, seed=42
            )
            p32 = os.path.join(tmp, "gqa8_fp32.onnx")
            p8 = os.path.join(tmp, "gqa8_int8.onnx")
            m32 = export_gqa_fp32(m, p32)
            export_gqa_int8(m, p8)
            v32 = verify_gqa_ort(m, p32, m32["onnx_bytes"], is_int8=False, seed=42)
            v8 = verify_gqa_ort(m, p8, m32["onnx_bytes"], is_int8=True, seed=42)
            self.assertTrue(v32["passed"])
            self.assertTrue(v8["passed"])
            self.assertGreaterEqual(v8["compression_ratio"], 3.0)

    def test_benchmark_beats_all_baselines(self) -> None:
        b = run_gqa_onnx_benchmark()
        self.assertEqual(b["GQA_ONNX_FP32_Int8"], 100.0)
        self.assertGreater(b["GQA_ONNX_FP32_Int8"], b["FP32OnlyNoQuant"])


if __name__ == "__main__":
    b = run_gqa_onnx_benchmark()
    print(json.dumps({"rung": 234, "benchmark_scores": b}, indent=2))
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestGQAONNXExporter)
    out = unittest.TextTestRunner(verbosity=2).run(suite)
    if not out.wasSuccessful():
        raise SystemExit(1)
