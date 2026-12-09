#!/usr/bin/env python3
"""
NeuroMod v36.0.0 — Rung 197: 4M-Parameter Autonomous Self-Improving Capstone (H=1344)
=====================================================================================

Completes NeuroMod v36.0.0 (Rungs 193–197):
  1. Runs the Continuous Self-Improving Dojo Loop (Rung 194): synthesizes 3 new
     Rung modules into `proposed_rungs_v36/`, council-reviews & transactionally
     commits them, and syncs them into the 4-tier `SQLiteMemoryNetwork`.
  2. Grows `NeurogenicCoderNet` via function-preserving neurogenesis from
     `H=1280` -> `H=1344` (**4,058,752 real float32 parameters — 4M milestone!**)
     and distills BOTH the v36 modules AND NeuroMod's own synthesized Rungs.
  3. Re-exports ALL THREE standards-compliant ONNX IR v8 / Opset 13 tiers at `H=1344`:
     - `neuromod_coder_judan.onnx`      (FP32, ~16.24 MB)
     - `neuromod_coder_judan_fp16.onnx` (FP16, ~8.12 MB, ~2.0x)
     - `neuromod_coder_judan_int8.onnx` (Int8, ~4.07 MB, ~4.0x)
  4. Runs live 3-precision `onnxruntime 1.31.1` telemetry, records
     `v36_autonomous_4m_H1344` in `db_network/apex_command.db`, runs the
     Longitudinal Lineage Auditor (Rung 196), refreshes
     `sandbox_env/studio_session_snapshot.json`, and writes
     `sandbox_env/v36_autonomous_4m_report.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import unittest
from typing import Any, Dict, List

from autonomous_lineage_auditor_sim import run_lineage_audit
from continuous_dojo_self_improvement_sim import run_continuous_dojo_cycle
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
PROPOSED_DIR = "proposed_rungs_v36"
REPORT_PATH = os.path.join("sandbox_env", "v36_autonomous_4m_report.json")


def run_v36_consolidation() -> Dict[str, Any]:
    t0 = time.time()
    db_net = SQLiteMemoryNetwork(root_dir=DB_NETWORK_DIR)

    # 1. Run autonomous synthesis + council-gated promotion + SQLite gossip sync
    dojo_rep = run_continuous_dojo_cycle(out_rungs_dir=PROPOSED_DIR, db_dir=DB_NETWORK_DIR)

    # 2. Load tokenizer & weights, build corpus from v36 + self-synthesized Rungs
    tok = PythonCodeTokenizer.load(os.path.join(MODEL_DIR, "tokenizer.json"))
    coder = NeurogenicCoderNet.load_checkpoint(MODEL_DIR, filename=WEIGHTS_FILE)

    corpus: List[str] = []
    for fn in (
        "autonomous_rung_synthesizer_sim.py",
        "continuous_dojo_self_improvement_sim.py",
        "self_distillation_weight_updater_sim.py",
        "autonomous_lineage_auditor_sim.py",
    ):
        if os.path.isfile(fn):
            with open(fn, "r", encoding="utf-8") as f:
                corpus.append(f.read())
    if os.path.isdir(PROPOSED_DIR):
        for fn in sorted(os.listdir(PROPOSED_DIR)):
            if fn.endswith(".py"):
                with open(os.path.join(PROPOSED_DIR, fn), "r", encoding="utf-8") as f:
                    corpus.append(f.read())

    X_v36, Y_v36 = build_code_dataset(corpus * 2, tok, context_len=coder.context_len, max_samples=2048, stride=2)
    pre_loss = coder.compute_loss(X_v36[:256], Y_v36[:256])
    if coder.hidden_dim < 1344:
        coder.grow_neurons(1344, reason="v36_autonomous_4m_H1344")
    lr = 2e-3 if pre_loss > 1.0 else 4e-4
    train_loss = 0.0
    for _ in range(3):
        train_loss = coder.fit_epoch(X_v36, Y_v36, batch_size=128, lr=lr)
    post_loss = coder.compute_loss(X_v36[:256], Y_v36[:256])

    model_cfg = coder.save_checkpoint(MODEL_DIR, filename=WEIGHTS_FILE)
    fp32_meta = export_neurogenic_coder_to_onnx(coder, FP32_ONNX)
    fp16_meta = export_neurogenic_coder_to_onnx_fp16(coder, FP16_ONNX)
    int8_meta = export_neurogenic_coder_to_onnx_int8(coder, INT8_ONNX)

    telemetry = run_precision_telemetry(batch_size=32, seed=42)

    db_net.record_training_checkpoint(
        checkpoint_id="v36_autonomous_4m_H1344",
        dan_rank=10,
        dan_title="Judan (10th Dan) — 4M-Param Autonomous Self-Coding Master",
        hidden_neurons=coder.hidden_dim,
        param_count=coder.param_count(),
        train_loss=round(train_loss, 5),
        val_loss=round(post_loss, 5),
        kata_pass_rate=dojo_rep["promotion_rate_pct"] / 100.0,
        weights_sha256=model_cfg["weights_sha256"],
    )

    lineage = run_lineage_audit()
    snap = export_reproducibility_snapshot()

    report = {
        "release": "NeuroMod v36.0.0",
        "rung": 197,
        "elapsed_seconds": round(time.time() - t0, 2),
        "neural_hidden_dim": coder.hidden_dim,
        "neural_param_count": coder.param_count(),
        "crossed_4m_milestone": coder.param_count() >= 4_000_000,
        "npz_bytes": model_cfg["weights_bytes"],
        "fp32_onnx_bytes": fp32_meta["onnx_bytes"],
        "fp16_onnx_bytes": fp16_meta["onnx_bytes"],
        "fp16_compression_ratio": telemetry["fp16"]["compression_ratio"],
        "int8_onnx_bytes": int8_meta["onnx_bytes"],
        "int8_compression_ratio": telemetry["int8"]["compression_ratio"],
        "int8_cosine_similarity": telemetry["int8"]["cosine_similarity"],
        "int8_latency_ms": telemetry["int8"]["latency_ms"],
        "all_precisions_passed": telemetry["all_precisions_passed"],
        "dojo_rungs_proposed": dojo_rep["rungs_proposed"],
        "dojo_rungs_promoted": dojo_rep["rungs_promoted"],
        "dojo_promotion_rate_pct": dojo_rep["promotion_rate_pct"],
        "lineage_audit_passed": lineage["audit_passed"],
        "v36_loss_before": round(pre_loss, 4),
        "v36_loss_after": round(post_loss, 4),
        "master_bundle_sha256": snap["master_bundle_sha256"],
        "sqlite_total_nodes": snap["sqlite_total_nodes"],
    }

    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


class TestV36Capstone(unittest.TestCase):
    def test_v36_4m_milestone_dojo_and_lineage_verified(self) -> None:
        self.assertTrue(os.path.isfile(REPORT_PATH))
        with open(REPORT_PATH, "r", encoding="utf-8") as f:
            rep = json.load(f)
        self.assertEqual(rep["neural_hidden_dim"], 1344)
        self.assertGreaterEqual(rep["neural_param_count"], 4_000_000)
        self.assertTrue(rep["crossed_4m_milestone"])
        self.assertTrue(rep["all_precisions_passed"])
        self.assertEqual(rep["dojo_rungs_promoted"], 3)
        self.assertTrue(rep["lineage_audit_passed"])
        self.assertLess(rep["v36_loss_after"], 0.65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NeuroMod v36.0.0 4M-Param Autonomous Capstone")
    parser.add_argument("--train", action="store_true", help="Run Dojo, grow to H=1344 (4M+ params), export 3 ONNX tiers")
    args = parser.parse_args()

    if args.train:
        rep = run_v36_consolidation()
        print(json.dumps(rep, indent=2))
    else:
        with open(REPORT_PATH, "r", encoding="utf-8") as f:
            print(f.read())
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestV36Capstone)
        out = unittest.TextTestRunner(verbosity=2).run(suite)
        if not out.wasSuccessful():
            raise SystemExit(1)
