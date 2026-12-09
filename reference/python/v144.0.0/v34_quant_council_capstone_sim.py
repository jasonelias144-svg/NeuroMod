#!/usr/bin/env python3
"""
NeuroMod v34.0.0 — Rung 187: Quantized Edge ONNX & Multi-Agent Council Capstone (H=1216, 3.53M Params)
======================================================================================================

Completes NeuroMod v34.0.0 (Rungs 183–187):
  1. Grows `NeurogenicCoderNet` via function-preserving neurogenesis from
     `H=1152` -> `H=1216` (**3,525,888 real float32 parameters**, ~14.10 MB)
     and trains on the v34 quantized exporter + multi-agent council codebase.
  2. Exports ALL THREE standards-compliant ONNX IR v8 / Opset 13 models:
     - `neuromod_coder_judan.onnx`      (FP32, ~14.10 MB)
     - `neuromod_coder_judan_fp16.onnx` (FP16, ~7.06 MB, ~2.0x compression)
     - `neuromod_coder_judan_int8.onnx` (Int8, ~3.54 MB, ~4.0x compression)
  3. Verifies live `onnxruntime 1.31.1` numerical parity, cosine similarity,
     and CPU inference latency across FP32, FP16, and Int8.
  4. Executes the 5-domain Multi-Agent Coding Council Arena and syncs all
     ratified verdicts + `v34_quant_council_H1216` checkpoint across the
     4-tier `SQLiteMemoryNetwork` (`db_network/`).
  5. Refreshes the signed reproducibility snapshot (`sandbox_env/studio_session_snapshot.json`)
     and writes `sandbox_env/v34_quant_council_report.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import unittest
from typing import Any, Dict, List

from council_parallel_patch_arena_sim import run_council_arena
from edge_quant_council_telemetry_sim import run_precision_telemetry
from neurogenic_coder_weights import (
    NeurogenicCoderNet,
    PythonCodeTokenizer,
    build_code_dataset,
)
from onnx_neural_exporter_sim import export_neurogenic_coder_to_onnx
from onnx_quantized_edge_exporter_sim import (
    export_neurogenic_coder_to_onnx_fp16,
    export_neurogenic_coder_to_onnx_int8,
)
from sqlite_memory_network import SQLiteMemoryNetwork
from studio_session_export_sim import export_reproducibility_snapshot


DB_NETWORK_DIR = "db_network"
MODEL_DIR = os.path.join("models", "neuromod-coder-neurogenic")
WEIGHTS_FILE = "weights_judan_10dan.npz"
FP32_ONNX = os.path.join(MODEL_DIR, "neuromod_coder_judan.onnx")
FP16_ONNX = os.path.join(MODEL_DIR, "neuromod_coder_judan_fp16.onnx")
INT8_ONNX = os.path.join(MODEL_DIR, "neuromod_coder_judan_int8.onnx")
REPORT_PATH = os.path.join("sandbox_env", "v34_quant_council_report.json")


def run_v34_consolidation() -> Dict[str, Any]:
    t0 = time.time()
    db_net = SQLiteMemoryNetwork(root_dir=DB_NETWORK_DIR)

    tok = PythonCodeTokenizer.load(os.path.join(MODEL_DIR, "tokenizer.json"))
    coder = NeurogenicCoderNet.load_checkpoint(MODEL_DIR, filename=WEIGHTS_FILE)

    corpus: List[str] = []
    for fn in (
        "onnx_quantized_edge_exporter_sim.py",
        "multi_agent_coding_council_sim.py",
        "council_parallel_patch_arena_sim.py",
        "edge_quant_council_telemetry_sim.py",
    ):
        if os.path.isfile(fn):
            with open(fn, "r", encoding="utf-8") as f:
                corpus.append(f.read())

    X_v34, Y_v34 = build_code_dataset(corpus * 2, tok, context_len=coder.context_len, max_samples=2048, stride=2)
    pre_loss = coder.compute_loss(X_v34[:256], Y_v34[:256])
    if coder.hidden_dim < 1216:
        coder.grow_neurons(1216, reason="v34_quant_council_H1216")
    lr = 2e-3 if pre_loss > 1.0 else 4e-4
    train_loss = 0.0
    for _ in range(3):
        train_loss = coder.fit_epoch(X_v34, Y_v34, batch_size=128, lr=lr)
    post_loss = coder.compute_loss(X_v34[:256], Y_v34[:256])

    model_cfg = coder.save_checkpoint(MODEL_DIR, filename=WEIGHTS_FILE)
    fp32_meta = export_neurogenic_coder_to_onnx(coder, FP32_ONNX)
    fp16_meta = export_neurogenic_coder_to_onnx_fp16(coder, FP16_ONNX)
    int8_meta = export_neurogenic_coder_to_onnx_int8(coder, INT8_ONNX)

    telemetry = run_precision_telemetry(batch_size=32, seed=42)
    arena = run_council_arena(db_dir=DB_NETWORK_DIR)

    db_net.record_training_checkpoint(
        checkpoint_id="v34_quant_council_H1216",
        dan_rank=10,
        dan_title="Judan (10th Dan) — Quantized Edge & Multi-Agent Council Master",
        hidden_neurons=coder.hidden_dim,
        param_count=coder.param_count(),
        train_loss=round(train_loss, 5),
        val_loss=round(post_loss, 5),
        kata_pass_rate=arena["pass_rate_pct"] / 100.0,
        weights_sha256=model_cfg["weights_sha256"],
    )

    snap = export_reproducibility_snapshot()

    report = {
        "release": "NeuroMod v34.0.0",
        "rung": 187,
        "elapsed_seconds": round(time.time() - t0, 2),
        "neural_hidden_dim": coder.hidden_dim,
        "neural_param_count": coder.param_count(),
        "npz_bytes": model_cfg["weights_bytes"],
        "fp32_onnx_bytes": fp32_meta["onnx_bytes"],
        "fp32_onnx_sha256": fp32_meta["onnx_sha256"],
        "fp16_onnx_bytes": fp16_meta["onnx_bytes"],
        "fp16_onnx_sha256": fp16_meta["onnx_sha256"],
        "fp16_compression_ratio": telemetry["fp16"]["compression_ratio"],
        "fp16_cosine_similarity": telemetry["fp16"]["cosine_similarity"],
        "fp16_argmax_agreement_pct": telemetry["fp16"]["argmax_agreement_pct"],
        "int8_onnx_bytes": int8_meta["onnx_bytes"],
        "int8_onnx_sha256": int8_meta["onnx_sha256"],
        "int8_compression_ratio": telemetry["int8"]["compression_ratio"],
        "int8_cosine_similarity": telemetry["int8"]["cosine_similarity"],
        "int8_argmax_agreement_pct": telemetry["int8"]["argmax_agreement_pct"],
        "all_precisions_passed": telemetry["all_precisions_passed"],
        "council_arena_tasks": arena["tasks_total"],
        "council_arena_ratified": arena["ratified_count"],
        "council_arena_repaired_after_veto": arena["repaired_after_veto"],
        "council_arena_pass_rate_pct": arena["pass_rate_pct"],
        "v34_loss_before": round(pre_loss, 4),
        "v34_loss_after": round(post_loss, 4),
        "master_bundle_sha256": snap["master_bundle_sha256"],
        "sqlite_total_nodes": snap["sqlite_total_nodes"],
    }

    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


class TestV34Capstone(unittest.TestCase):
    def test_v34_quant_edge_and_council_h1216_verified(self) -> None:
        self.assertTrue(os.path.isfile(REPORT_PATH))
        with open(REPORT_PATH, "r", encoding="utf-8") as f:
            rep = json.load(f)
        self.assertEqual(rep["neural_hidden_dim"], 1216)
        self.assertGreater(rep["neural_param_count"], 3_500_000)
        self.assertTrue(rep["all_precisions_passed"])
        self.assertGreaterEqual(rep["fp16_compression_ratio"], 1.95)
        self.assertGreaterEqual(rep["int8_compression_ratio"], 3.80)
        self.assertEqual(rep["council_arena_ratified"], 5)
        self.assertLess(rep["v34_loss_after"], 0.65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NeuroMod v34.0.0 Quantized Edge & Council Capstone")
    parser.add_argument("--train", action="store_true", help="Grow to H=1216, export FP32/FP16/Int8 ONNX, run Council")
    args = parser.parse_args()

    if args.train:
        rep = run_v34_consolidation()
        print(json.dumps(rep, indent=2))
    else:
        with open(REPORT_PATH, "r", encoding="utf-8") as f:
            print(f.read())
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestV34Capstone)
        out = unittest.TextTestRunner(verbosity=2).run(suite)
        if not out.wasSuccessful():
            raise SystemExit(1)
