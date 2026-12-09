#!/usr/bin/env python3
"""
NeuroMod v40.0.0 — Rung 216: Grand Unified Architecture & 6.8M+ Manifest Auditor
================================================================================

Audits the complete NeuroMod v40.0.0 Grand Unified Edition stack across:
  - 4-Layer Deep Causal Transformer (`neuromod_deep_transformer_v40.onnx` & `_int8.onnx`)
  - Flagship `H=1600` Neurogenic MLP (`.npz`, FP32/FP16/Int8 `.onnx`)
  - Lossless BPE (`bpe_tokenizer_v38.json`) & Python code (`tokenizer.json`) tokenizers
  - 4-tier `SQLiteMemoryNetwork` (`order1`..`apex`) & monotonic `training_lineage`
  - Persists `sandbox_env/v40_grand_manifest_audit.json`
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import unittest
from typing import Any, Dict, List


MODEL_DIR = os.path.join("models", "neuromod-coder-neurogenic")
APEX_DB = os.path.join("db_network", "apex_command.db")
REPORT_V40 = os.path.join("sandbox_env", "v40_grand_unified_report.json")
AUDIT_PATH = os.path.join("sandbox_env", "v40_grand_manifest_audit.json")


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_v40_grand_manifest_audit() -> Dict[str, Any]:
    required_models = [
        "weights_judan_10dan.npz",
        "neuromod_coder_judan.onnx",
        "neuromod_coder_judan_fp16.onnx",
        "neuromod_coder_judan_int8.onnx",
        "bpe_tokenizer_v38.json",
        "tokenizer.json",
        "deep_transformer_v40_weights.npz",
        "neuromod_deep_transformer_v40.onnx",
        "neuromod_deep_transformer_v40_int8.onnx",
    ]
    model_inventory: Dict[str, Any] = {}
    all_models_ok = True
    total_model_bytes = 0
    for mf in required_models:
        p = os.path.join(MODEL_DIR, mf)
        ok = os.path.isfile(p) and os.path.getsize(p) > 0
        if not ok:
            all_models_ok = False
        sz = os.path.getsize(p) if ok else 0
        total_model_bytes += sz
        model_inventory[mf] = {"exists": ok, "bytes": sz, "sha256": _sha256(p) if ok else ""}

    conn = sqlite3.connect(APEX_DB)
    rows = conn.execute(
        "SELECT checkpoint_id, hidden_neurons, param_count FROM training_lineage ORDER BY recorded_ts ASC"
    ).fetchall()
    conn.close()

    hidden_seq = [int(r[1]) for r in rows]
    monotonic = all(hidden_seq[i] <= hidden_seq[i + 1] for i in range(len(hidden_seq) - 1))
    peak_h = max(hidden_seq) if hidden_seq else 0

    rep = json.load(open(REPORT_V40, "r", encoding="utf-8")) if os.path.isfile(REPORT_V40) else {}
    combined_params = int(rep.get("combined_neural_param_count", 0))

    audit = {
        "rung": 216,
        "release": "NeuroMod v40.0.0 Grand Unified Edition",
        "lineage_checkpoints": len(rows),
        "monotonic_hidden_growth": monotonic,
        "peak_mlp_hidden_dim": peak_h,
        "combined_neural_param_count": combined_params,
        "crossed_6_5m_milestone": combined_params >= 6_500_000,
        "all_nine_model_assets_present": all_models_ok,
        "total_model_bundle_mb": round(total_model_bytes / (1024 * 1024), 2),
        "model_inventory": model_inventory,
        "audit_passed": bool(monotonic and peak_h >= 1600 and combined_params >= 6_500_000 and all_models_ok),
    }

    os.makedirs(os.path.dirname(AUDIT_PATH), exist_ok=True)
    with open(AUDIT_PATH, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    return audit


class TestV40GrandManifestAuditor(unittest.TestCase):
    def test_v40_grand_unified_manifest_passed(self) -> None:
        rep = run_v40_grand_manifest_audit()
        self.assertTrue(rep["audit_passed"])
        self.assertTrue(rep["crossed_6_5m_milestone"])
        self.assertTrue(rep["all_nine_model_assets_present"])
        self.assertGreaterEqual(rep["peak_mlp_hidden_dim"], 1600)


if __name__ == "__main__":
    rep = run_v40_grand_manifest_audit()
    print(json.dumps(rep, indent=2))
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestV40GrandManifestAuditor)
    out = unittest.TextTestRunner(verbosity=2).run(suite)
    if not out.wasSuccessful():
        raise SystemExit(1)
