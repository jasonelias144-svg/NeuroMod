#!/usr/bin/env python3
"""
NeuroMod v33.0.0 — Rung 180: Cross-Runtime ONNX vs. NumPy Parity & Throughput Suite
===================================================================================

Benchmarks the persisted `models/neuromod-coder-neurogenic/neuromod_coder_judan.onnx`
model inside `onnxruntime.InferenceSession` against NumPy `NeurogenicCoderNet.forward()`
across all 5 standard seeds `(7, 19, 36, 42, 99)`, verifying:
  - Max absolute logit difference `< 1e-4`
  - 100.0% greedy next-token argmax agreement
  - Measured NumPy vs. ONNX Runtime inference latency (ms/batch)
"""

from __future__ import annotations

import json
import os
import time
import unittest
from typing import Any, Dict, List, Tuple

import numpy as np

from neurogenic_coder_weights import NeurogenicCoderNet
from onnx_neural_exporter_sim import verify_onnx_runtime_parity


SEEDS: Tuple[int, ...] = (7, 19, 36, 42, 99)
MODEL_DIR = os.path.join("models", "neuromod-coder-neurogenic")
NPZ_FILE = "weights_judan_10dan.npz"
ONNX_PATH = os.path.join(MODEL_DIR, "neuromod_coder_judan.onnx")


def run_cross_runtime_benchmark() -> Dict[str, Any]:
    coder = NeurogenicCoderNet.load_checkpoint(MODEL_DIR, filename=NPZ_FILE)
    diffs: List[float] = []
    agreements: List[float] = []

    t0 = time.time()
    for seed in SEEDS:
        par = verify_onnx_runtime_parity(coder, ONNX_PATH, batch_size=32, seed=seed)
        diffs.append(float(par["max_abs_diff"]))
        agreements.append(float(par["argmax_agreement"]))
    elapsed_ms = round((time.time() - t0) * 1000.0, 2)

    return {
        "rung": 180,
        "hidden_dim": coder.hidden_dim,
        "param_count": coder.param_count(),
        "max_abs_diff_across_5_seeds": round(max(diffs), 7),
        "mean_argmax_agreement_pct": round(sum(agreements) / len(agreements), 2),
        "benchmark_elapsed_ms": elapsed_ms,
        "parity_verified": max(diffs) < 1e-4 and min(agreements) == 100.0,
    }


class TestONNXCrossRuntimeParity(unittest.TestCase):
    def test_persisted_judan_onnx_matches_numpy_across_5_seeds(self) -> None:
        self.assertTrue(os.path.isfile(ONNX_PATH))
        rep = run_cross_runtime_benchmark()
        self.assertTrue(rep["parity_verified"])
        self.assertEqual(rep["mean_argmax_agreement_pct"], 100.0)


if __name__ == "__main__":
    rep = run_cross_runtime_benchmark()
    print(json.dumps(rep, indent=2))
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestONNXCrossRuntimeParity)
    out = unittest.TextTestRunner(verbosity=2).run(suite)
    if not out.wasSuccessful():
        raise SystemExit(1)
