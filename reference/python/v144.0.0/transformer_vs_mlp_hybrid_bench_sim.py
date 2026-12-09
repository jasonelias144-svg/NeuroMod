#!/usr/bin/env python3
"""
NeuroMod v38.0.0 — Rung 206: Hybrid Dual-Architecture (Transformer + MLP) ORT Benchmark
=======================================================================================

Benchmarks BOTH persisted ONNX neural cores side-by-side inside live
`onnxruntime 1.31.1`:
  1. Flagship `NeurogenicCoderNet` (MLP core, `H=1472`, Int8 & FP32 ONNX)
  2. New `NeurogenicTransformerCoder` (Causal Multi-Head Self-Attention + BPE
     subword tokenizer, `neuromod_transformer_v38.onnx`)

Persists `sandbox_env/v38_transformer_hybrid_bench.json`.
"""

from __future__ import annotations

import json
import os
import time
import unittest
from typing import Any, Dict

import numpy as np

from bpe_subword_tokenizer_sim import BPECodeTokenizer

try:
    import onnxruntime as ort
except ImportError:
    ort = None  # type: ignore


MODEL_DIR = os.path.join("models", "neuromod-coder-neurogenic")
MLP_INT8_ONNX = os.path.join(MODEL_DIR, "neuromod_coder_judan_int8.onnx")
TR_ONNX = os.path.join(MODEL_DIR, "neuromod_transformer_v38.onnx")
BPE_JSON = os.path.join(MODEL_DIR, "bpe_tokenizer_v38.json")
BENCH_PATH = os.path.join("sandbox_env", "v38_transformer_hybrid_bench.json")


def run_hybrid_bench() -> Dict[str, Any]:
    tok = BPECodeTokenizer.load(BPE_JSON)
    sample = "def safe_ratio(a: float, b: float) -> float:\n    return 0.0 if b == 0 else a / b\n"
    bpe_ids = tok.encode(sample)
    roundtrip_ok = tok.decode(bpe_ids) == sample
    bpe_ratio = round(len(sample.encode("utf-8")) / max(len(bpe_ids), 1), 3)

    # Benchmark Transformer ONNX
    tr_sess = ort.InferenceSession(TR_ONNX, providers=["CPUExecutionProvider"])
    tr_ctx = int(tr_sess.get_inputs()[0].shape[1])
    x_tr = np.array([(bpe_ids + [0] * tr_ctx)[:tr_ctx]], dtype=np.int64)
    _ = tr_sess.run(["logits"], {"input_ids": x_tr})[0]
    t0 = time.perf_counter()
    tr_logits = tr_sess.run(["logits"], {"input_ids": x_tr})[0]
    tr_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    # Benchmark MLP Int8 ONNX
    mlp_sess = ort.InferenceSession(MLP_INT8_ONNX, providers=["CPUExecutionProvider"])
    mlp_ctx = int(mlp_sess.get_inputs()[0].shape[1])
    x_mlp = np.array([[10] * mlp_ctx], dtype=np.int64)
    _ = mlp_sess.run(["logits"], {"input_ids": x_mlp})[0]
    t1 = time.perf_counter()
    mlp_logits = mlp_sess.run(["logits"], {"input_ids": x_mlp})[0]
    mlp_ms = round((time.perf_counter() - t1) * 1000.0, 3)

    rep = {
        "rung": 206,
        "ort_version": ort.__version__,
        "bpe_vocab_size": tok.vocab_size,
        "bpe_roundtrip_exact": roundtrip_ok,
        "bpe_compression_ratio": bpe_ratio,
        "transformer_onnx_bytes": os.path.getsize(TR_ONNX),
        "transformer_context_len": tr_ctx,
        "transformer_latency_ms": tr_ms,
        "transformer_top_token_id": int(np.argmax(tr_logits[0])),
        "mlp_int8_onnx_bytes": os.path.getsize(MLP_INT8_ONNX),
        "mlp_int8_latency_ms": mlp_ms,
        "mlp_top_token_id": int(np.argmax(mlp_logits[0])),
        "hybrid_verified": bool(roundtrip_ok and tr_logits.shape[1] == tok.vocab_size and mlp_logits.shape[1] > 100),
    }

    os.makedirs(os.path.dirname(BENCH_PATH), exist_ok=True)
    with open(BENCH_PATH, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    return rep


class TestHybridDualArchBench(unittest.TestCase):
    def test_both_transformer_and_mlp_run_live_in_ort(self) -> None:
        rep = run_hybrid_bench()
        self.assertTrue(rep["hybrid_verified"])
        self.assertTrue(rep["bpe_roundtrip_exact"])
        self.assertGreaterEqual(rep["bpe_compression_ratio"], 2.0)


if __name__ == "__main__":
    rep = run_hybrid_bench()
    print(json.dumps(rep, indent=2))
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestHybridDualArchBench)
    out = unittest.TextTestRunner(verbosity=2).run(suite)
    if not out.wasSuccessful():
        raise SystemExit(1)
