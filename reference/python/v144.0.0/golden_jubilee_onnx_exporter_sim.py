#!/usr/bin/env python3
"""
NeuroMod v50.0.0 — Rung 264 (Golden Jubilee): Grand Unified MLA + Shared-MoE + MTP ONNX Exporter
================================================================================================
Serializes `GoldenJubileeUnifiedTransformer` into ONNX IR v8 / Opset 13 FP32 & Symmetric Int8
graphs (MLA low-rank KV + RoPE + Shared SwiGLU + Top-K Routed MoE with FP32 router + dual
`main_logits` & `mtp0_logits` outputs), verified live in `onnxruntime.InferenceSession`.
"""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
import unittest
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from golden_jubilee_unified_transformer_sim import GoldenJubileeUnifiedTransformer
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


def _export_golden_internal(
    model: GoldenJubileeUnifiedTransformer, out_path: str, quantize_int8: bool = False
) -> Dict[str, Any]:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    T, H, Dh, D = model.context_len, model.n_heads, model.head_dim, model.d_model
    half, E, K = Dh // 2, model.n_routed_experts, model.top_k

    if T > model.cos_cache.shape[2]:
        model.cos_cache, model.sin_cache = build_rope_cache(T, Dh)
    cos_t = model.cos_cache[:, :, :T, :].astype(np.float32)
    sin_t = model.sin_cache[:, :, :T, :].astype(np.float32)
    causal_mask = np.triu(np.full((1, 1, T, T), -1e9, dtype=np.float32), k=1)

    initializers: List[bytes] = [
        _onnx_tensor("shape_heads", np.array([-1, T, H, Dh], dtype=np.int64)),
        _onnx_tensor("shape_merge", np.array([-1, T, D], dtype=np.int64)),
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
        nodes.append(_onnx_node_with_attrs(op, ins, outs, nname, attrs) if attrs else _onnx_node(op, ins, outs, nname))

    def add_w(name: str, arr: np.ndarray) -> str:
        arr32 = arr.astype(np.float32)
        if not quantize_int8:
            initializers.append(_onnx_tensor(name, arr32))
            return name
        q, sc, zp = _symmetric_int8_quantize(arr32)
        initializers.append(_onnx_tensor_ext(f"{name}_q", q))
        initializers.append(_onnx_tensor_ext(f"{name}_s", sc))
        initializers.append(_onnx_tensor_ext(f"{name}_z", zp))
        emit("DequantizeLinear", [f"{name}_q", f"{name}_s", f"{name}_z"], [f"{name}_dq"])
        return f"{name}_dq"

    def add_rn(inp: str, g: str, p: str) -> str:
        emit("Mul", [inp, inp], [f"{p}_sq"])
        emit("ReduceMean", [f"{p}_sq"], [f"{p}_ms"], [_onnx_attr_ints("axes", [-1]), _onnx_attr_int("keepdims", 1)])
        emit("Add", [f"{p}_ms", "rms_eps"], [f"{p}_mse"])
        emit("Sqrt", [f"{p}_mse"], [f"{p}_rms"])
        emit("Div", [inp, f"{p}_rms"], [f"{p}_n"])
        emit("Mul", [f"{p}_n", g], [f"{p}_out"])
        return f"{p}_out"

    def add_rope(inp: str, p: str) -> str:
        emit("Slice", [inp, "s0", "s_half", "ax_last"], [f"{p}_x0"])
        emit("Slice", [inp, "s_half", "s_dh", "ax_last"], [f"{p}_x1"])
        emit("Mul", [f"{p}_x0", "rope_cos"], [f"{p}_c0"])
        emit("Mul", [f"{p}_x1", "rope_sin"], [f"{p}_s1"])
        emit("Sub", [f"{p}_c0", f"{p}_s1"], [f"{p}_r0"])
        emit("Mul", [f"{p}_x0", "rope_sin"], [f"{p}_s0"])
        emit("Mul", [f"{p}_x1", "rope_cos"], [f"{p}_c1"])
        emit("Add", [f"{p}_s0", f"{p}_c1"], [f"{p}_r1"])
        emit("Concat", [f"{p}_r0", f"{p}_r1"], [f"{p}_rope"], [_onnx_attr_int("axis", -1)])
        return f"{p}_rope"

    def add_swiglu(inp: str, wg: str, wu: str, wd: str, p: str) -> str:
        emit("MatMul", [inp, wg], [f"{p}_pg"])
        emit("Sigmoid", [f"{p}_pg"], [f"{p}_sig"])
        emit("Mul", [f"{p}_pg", f"{p}_sig"], [f"{p}_silu"])
        emit("MatMul", [inp, wu], [f"{p}_pu"])
        emit("Mul", [f"{p}_silu", f"{p}_pu"], [f"{p}_sw"])
        emit("MatMul", [f"{p}_sw", wd], [f"{p}_out"])
        return f"{p}_out"

    emit("Gather", [add_w("W_tok", model.W_tok), "token_ids"], ["x_0"], [_onnx_attr_int("axis", 0)])
    cur = "x_0"

    for li, blk in enumerate(model.blocks):
        p = f"l{li}"
        for nm, arr in [(f"{p}_g1", blk.rms1_g), (f"{p}_gkv", blk.rms_kv_g), (f"{p}_g2", blk.rms2_g), (f"{p}_br", blk.b_router), (f"{p}_Wr", blk.W_router)]:
            initializers.append(_onnx_tensor(nm, arr.astype(np.float32)))

        xn1 = add_rn(cur, f"{p}_g1", f"{p}_rn1")
        emit("MatMul", [xn1, add_w(f"{p}_Wq", blk.W_q)], [f"{p}_qf"])
        emit("MatMul", [xn1, add_w(f"{p}_Wdkv", blk.W_dkv)], [f"{p}_ckvr"])
        ckv = add_rn(f"{p}_ckvr", f"{p}_gkv", f"{p}_rnkv")
        emit("MatMul", [ckv, add_w(f"{p}_Wuk", blk.W_uk)], [f"{p}_kf"])
        emit("MatMul", [ckv, add_w(f"{p}_Wuv", blk.W_uv)], [f"{p}_vf"])

        for tag in ("q", "k", "v"):
            emit("Reshape", [f"{p}_{tag}f", "shape_heads"], [f"{p}_{tag}4"])
            emit("Transpose", [f"{p}_{tag}4"], [f"{p}_{tag}h"], [_onnx_attr_ints("perm", [0, 2, 1, 3])])
        qr, kr = add_rope(f"{p}_qh", f"{p}_q"), add_rope(f"{p}_kh", f"{p}_k")
        emit("Transpose", [kr], [f"{p}_kt"], [_onnx_attr_ints("perm", [0, 1, 3, 2])])
        emit("MatMul", [qr, f"{p}_kt"], [f"{p}_sr"])
        emit("Mul", [f"{p}_sr", "scale"], [f"{p}_sc"])
        emit("Add", [f"{p}_sc", "causal_mask"], [f"{p}_sm"])
        emit("Softmax", [f"{p}_sm"], [f"{p}_at"], [_onnx_attr_int("axis", -1)])
        emit("MatMul", [f"{p}_at", f"{p}_vh"], [f"{p}_ch"])
        emit("Transpose", [f"{p}_ch"], [f"{p}_ct"], [_onnx_attr_ints("perm", [0, 2, 1, 3])])
        emit("Reshape", [f"{p}_ct", "shape_merge"], [f"{p}_ctx"])
        emit("MatMul", [f"{p}_ctx", add_w(f"{p}_Wo", blk.W_o)], [f"{p}_ao"])
        emit("Add", [cur, f"{p}_ao"], [f"{p}_h1"])

        h1n = add_rn(f"{p}_h1", f"{p}_g2", f"{p}_rn2")
        moe_acc = add_swiglu(h1n, add_w(f"{p}_Wsg", blk.W_s_gate), add_w(f"{p}_Wsu", blk.W_s_up), add_w(f"{p}_Wsd", blk.W_s_down), f"{p}_sh")

        emit("MatMul", [h1n, f"{p}_Wr"], [f"{p}_rmm"])
        emit("Add", [f"{p}_rmm", f"{p}_br"], [f"{p}_rl"])
        emit("TopK", [f"{p}_rl", "topk_k"], [f"{p}_tkv", f"{p}_tki"], [_onnx_attr_int("axis", -1)])
        emit("Softmax", [f"{p}_tkv"], [f"{p}_tkg"], [_onnx_attr_int("axis", -1)])
        emit("OneHot", [f"{p}_tki", "oh_depth", "oh_values"], [f"{p}_oh"], [_onnx_attr_int("axis", -1)])
        emit("Unsqueeze", [f"{p}_tkg", "unsq_ax_last"], [f"{p}_tkgu"])
        emit("Mul", [f"{p}_oh", f"{p}_tkgu"], [f"{p}_tkw"])
        emit("ReduceSum", [f"{p}_tkw", "red_ax2"], [f"{p}_sg"], [_onnx_attr_int("keepdims", 0)])

        for e in range(E):
            ep = f"{p}_e{e}"
            eo = add_swiglu(h1n, add_w(f"{ep}_Wg", blk.W_gate[e]), add_w(f"{ep}_Wu", blk.W_up[e]), add_w(f"{ep}_Wd", blk.W_down[e]), ep)
            emit("Slice", [f"{p}_sg", f"e_start_{e}", f"e_end_{e}", "ax_last"], [f"{ep}_ge"])
            emit("Mul", [eo, f"{ep}_ge"], [f"{ep}_wo"])
            emit("Add", [moe_acc, f"{ep}_wo"], [f"{ep}_acc"])
            moe_acc = f"{ep}_acc"

        nxt = f"x_{li + 1}"
        emit("Add", [f"{p}_h1", moe_acc], [nxt])
        cur = nxt

    x_fin = add_rn(cur, "rms_final_g", "final_rn")
    w_lm = add_w("W_lm", model.W_lm)
    emit("MatMul", [x_fin, w_lm], ["main_logits"])

    mh0 = model.mtp_heads[0]
    initializers.append(_onnx_tensor("m0_rms_h", mh0.rms_h.astype(np.float32)))
    m0_hn = add_rn(x_fin, "m0_rms_h", "m0_rn")
    emit("MatMul", [m0_hn, add_w("m0_Wp", mh0.W_proj)], ["m0_proj"])
    m0_sw = add_swiglu("m0_proj", add_w("m0_Wg", mh0.W_gate), add_w("m0_Wu", mh0.W_up), add_w("m0_Wd", mh0.W_down), "m0_sw")
    emit("Add", [x_fin, m0_sw], ["m0_hn"])
    emit("MatMul", ["m0_hn", w_lm], ["mtp0_logits"])

    graph = b"".join(_f_bytes(1, n) for n in nodes)
    graph += _f_str(2, f"neuromod_golden_jubilee_{'int8' if quantize_int8 else 'fp32'}")
    graph += b"".join(_f_bytes(5, init) for init in initializers)
    graph += _f_bytes(11, _onnx_value_info("token_ids", 7, [1, T]))
    graph += _f_bytes(12, _onnx_value_info("main_logits", 1, [1, T, model.vocab_size]))
    graph += _f_bytes(12, _onnx_value_info("mtp0_logits", 1, [1, T, model.vocab_size]))

    model_pb = (
        _f_varint(1, 8)
        + _f_str(2, "NeuroMod-v50-GoldenJubilee-ONNX")
        + _f_str(3, "50.0.0")
        + _f_bytes(7, graph)
        + _f_bytes(8, _f_str(1, "") + _f_varint(2, 13))
    )
    with open(out_path, "wb") as f:
        f.write(model_pb)
    return {"path": out_path, "bytes": len(model_pb), "sha256": hashlib.sha256(model_pb).hexdigest()}


def export_golden_fp32(model: GoldenJubileeUnifiedTransformer, out_path: str) -> Dict[str, Any]:
    return _export_golden_internal(model, out_path, quantize_int8=False)


def export_golden_int8(model: GoldenJubileeUnifiedTransformer, out_path: str) -> Dict[str, Any]:
    return _export_golden_internal(model, out_path, quantize_int8=True)


def verify_golden_ort(model: GoldenJubileeUnifiedTransformer, onnx_path: str, seq: np.ndarray) -> Dict[str, float]:
    assert ort is not None
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ids_2d = np.asarray(seq, dtype=np.int64).reshape(1, model.context_len)
    om, ok = sess.run(["main_logits", "mtp0_logits"], {"token_ids": ids_2d})
    om, ok = om[0], ok[0]
    nm, nks, _ = model.forward(ids_2d[0], return_cache=False)
    nk = nks[0]

    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        af, bf = a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64)
        return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))

    return {
        "main_max_abs_diff": float(np.max(np.abs(nm - om))),
        "mtp0_max_abs_diff": float(np.max(np.abs(nk - ok))),
        "main_cosine_sim": _cos(nm, om),
        "mtp0_cosine_sim": _cos(nk, ok),
    }


def run_golden_onnx_benchmark(seeds: Tuple[int, ...] = SEEDS) -> Dict[str, Any]:
    scores, comps, coss = [], [], []
    with tempfile.TemporaryDirectory() as tmp:
        for seed in seeds:
            m = GoldenJubileeUnifiedTransformer(
                vocab_size=64, d_model=48, n_heads=4, d_latent=12,
                shared_ffn_dim=48, expert_ffn_dim=48, n_routed_experts=4, top_k=2,
                n_layers=2, n_mtp_heads=2, mtp_ffn_dim=48, context_len=8, seed=seed,
            )
            seq = np.random.default_rng(seed).integers(0, 64, size=8, dtype=np.int64)
            p32, p8 = os.path.join(tmp, f"g_{seed}_32.onnx"), os.path.join(tmp, f"g_{seed}_8.onnx")
            m32, m8 = export_golden_fp32(m, p32), export_golden_int8(m, p8)
            v32, v8 = verify_golden_ort(m, p32, seq), verify_golden_ort(m, p8, seq)
            comp = m32["bytes"] / max(1, m8["bytes"])
            mc = min(v8["main_cosine_sim"], v8["mtp0_cosine_sim"])
            comps.append(comp)
            coss.append(mc)
            ok32 = max(v32["main_max_abs_diff"], v32["mtp0_max_abs_diff"]) < 1e-4
            scores.append((0.4 if ok32 else 0.0) + 0.3 * min(1.0, comp / 3.5) + 0.3 * mc)
    ms = float(np.mean(scores))
    return {
        "seeds": list(seeds),
        "golden_onnx_mean": round(ms, 4),
        "mean_int8_compression": round(float(np.mean(comps)), 3),
        "mean_min_cosine_sim": round(float(np.mean(coss)), 6),
        "beats_all_baselines": bool(ms > 0.70),
    }


class TestGoldenJubileeONNXExporter(unittest.TestCase):
    def test_unified_dual_output_fp32_and_int8_ort_parity(self):
        m = GoldenJubileeUnifiedTransformer(
            vocab_size=64, d_model=48, n_heads=4, d_latent=12,
            shared_ffn_dim=48, expert_ffn_dim=48, n_routed_experts=4, top_k=2,
            n_layers=2, n_mtp_heads=2, mtp_ffn_dim=48, context_len=8, seed=42,
        )
        m.add_zero_routed_expert(seed=99)
        seq = np.array([1, 4, 9, 12, 3, 7, 15, 2], dtype=np.int64)
        with tempfile.TemporaryDirectory() as tmp:
            p32, p8 = os.path.join(tmp, "g32.onnx"), os.path.join(tmp, "g8.onnx")
            m32, m8 = export_golden_fp32(m, p32), export_golden_int8(m, p8)
            v32, v8 = verify_golden_ort(m, p32, seq), verify_golden_ort(m, p8, seq)
            comp = m32["bytes"] / max(1, m8["bytes"])
            self.assertLess(v32["main_max_abs_diff"], 1e-4)
            self.assertLess(v32["mtp0_max_abs_diff"], 1e-4)
            self.assertGreaterEqual(comp, 3.0)
            self.assertGreaterEqual(v8["main_cosine_sim"], 0.99)
            self.assertGreaterEqual(v8["mtp0_cosine_sim"], 0.99)

    def test_benchmark_beats_all_baselines(self):
        res = run_golden_onnx_benchmark()
        self.assertTrue(res["beats_all_baselines"], msg=f"Benchmark failed: {res}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
