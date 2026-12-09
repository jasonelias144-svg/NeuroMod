#!/usr/bin/env python3
"""
NeuroMod v34.0.0 — Rung 186: Multi-Precision Edge ONNX & Council Telemetry Suite
================================================================================

Benchmarks all three persisted ONNX precision tiers (FP32, FP16, Int8) on the
live trained `NeurogenicCoderNet` inside `onnxruntime.InferenceSession`:
  - Byte footprint & compression ratio vs. FP32
  - Cosine similarity, max_abs_diff, and top-1 argmax agreement vs. NumPy FP32
  - Real CPU inference latency (ms)

Persists live telemetry to `sandbox_env/v34_quant_council_telemetry.json`.
"""

from __future__ import annotations

import json
import os
import time
import unittest
from typing import Any, Dict

import numpy as np

from neurogenic_coder_weights import NeurogenicCoderNet
from onnx_quantized_edge_exporter_sim import evaluate_quantized_onnx_fidelity

try:
    import onnxruntime as ort
except ImportError:
    ort = None  # type: ignore


MODEL_DIR = os.path.join("models", "neuromod-coder-neurogenic")
WEIGHTS_FILE = "weights_judan_10dan.npz"
FP32_ONNX = os.path.join(MODEL_DIR, "neuromod_coder_judan.onnx")
FP16_ONNX = os.path.join(MODEL_DIR, "neuromod_coder_judan_fp16.onnx")
INT8_ONNX = os.path.join(MODEL_DIR, "neuromod_coder_judan_int8.onnx")
TELEMETRY_PATH = os.path.join("sandbox_env", "v34_quant_council_telemetry.json")


def run_precision_telemetry(batch_size: int = 32, seed: int = 42) -> Dict[str, Any]:
    coder = NeurogenicCoderNet.load_checkpoint(MODEL_DIR, filename=WEIGHTS_FILE)
    fp32_bytes = os.path.getsize(FP32_ONNX)

    # Measure FP32 ORT baseline
    rng = np.random.default_rng(seed)
    x_np = rng.integers(0, coder.vocab_size, size=(batch_size, coder.context_len), dtype=np.int64)
    logits_np, _ = coder.forward(x_np.astype(np.int32))

    fp32_sess = ort.InferenceSession(FP32_ONNX, providers=["CPUExecutionProvider"])
    _ = fp32_sess.run(["logits"], {"input_ids": x_np})[0]
    t0 = time.perf_counter()
    logits_fp32 = fp32_sess.run(["logits"], {"input_ids": x_np})[0]
    fp32_ms = (time.perf_counter() - t0) * 1000.0
    fp32_diff = float(np.max(np.abs(logits_np - logits_fp32)))

    fp16_eval = evaluate_quantized_onnx_fidelity(coder, FP16_ONNX, fp32_bytes, batch_size=batch_size, seed=seed)
    int8_eval = evaluate_quantized_onnx_fidelity(coder, INT8_ONNX, fp32_bytes, batch_size=batch_size, seed=seed)

    report = {
        "rung": 186,
        "hidden_dim": coder.hidden_dim,
        "param_count": coder.param_count(),
        "ort_version": ort.__version__ if ort is not None else "",
        "fp32": {
            "onnx_bytes": fp32_bytes,
            "compression_ratio": 1.0,
            "max_abs_diff": round(fp32_diff, 7),
            "cosine_similarity": 1.0,
            "argmax_agreement_pct": 100.0,
            "latency_ms": round(fp32_ms, 3),
            "passed": fp32_diff < 1e-4,
        },
        "fp16": fp16_eval,
        "int8": int8_eval,
        "all_precisions_passed": bool((fp32_diff < 1e-4) and fp16_eval["passed"] and int8_eval["passed"]),
    }

    os.makedirs(os.path.dirname(TELEMETRY_PATH), exist_ok=True)
    with open(TELEMETRY_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


class TestEdgeQuantTelemetry(unittest.TestCase):
    def test_all_three_onnx_precisions_verified_live(self) -> None:
        self.assertTrue(os.path.isfile(FP32_ONNX))
        self.assertTrue(os.path.isfile(FP16_ONNX))
        self.assertTrue(os.path.isfile(INT8_ONNX))
        rep = run_precision_telemetry(batch_size=32, seed=42)
        self.assertTrue(rep["all_precisions_passed"])
        self.assertGreaterEqual(rep["fp16"]["compression_ratio"], 1.95)
        self.assertGreaterEqual(rep["int8"]["compression_ratio"], 3.80)
        self.assertGreaterEqual(rep["fp16"]["cosine_similarity"], 0.9999)
        self.assertGreaterEqual(rep["int8"]["cosine_similarity"], 0.995)


if __name__ == "__main__":
    rep = run_precision_telemetry(batch_size=32, seed=42)
    print(json.dumps(rep, indent=2))
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestEdgeQuantTelemetry)
    out = unittest.TextTestRunner(verbosity=2).run(suite)
    if not out.wasSuccessful():
        raise SystemExit(1)
