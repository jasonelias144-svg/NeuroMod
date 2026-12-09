#!/usr/bin/env python3
"""
NeuroMod v36.0.0 — Rung 196: Full Longitudinal Lineage & 4M-Parameter Integrity Auditor
=======================================================================================

Audits the complete dual-memory growth lineage across `db_network/apex_command.db`,
`models/neuromod-coder-neurogenic/`, and `proposed_rungs_v36/`:
  - Verifies monotonic hidden-dimension neurogenesis up to `H >= 1344`
  - Verifies the **4,000,000+ parameter milestone**
  - Verifies all 4 persisted model formats (`.npz`, FP32/FP16/Int8 `.onnx`) exist
    with non-empty SHA-256 digests
  - Verifies all 3 autonomously synthesized Rungs in `proposed_rungs_v36/`
  - Persists `sandbox_env/v36_autonomous_lineage_audit.json`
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
PROPOSED_DIR = "proposed_rungs_v36"
AUDIT_PATH = os.path.join("sandbox_env", "v36_autonomous_lineage_audit.json")


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_lineage_audit() -> Dict[str, Any]:
    conn = sqlite3.connect(APEX_DB)
    rows = conn.execute(
        "SELECT checkpoint_id, hidden_neurons, param_count, val_loss, weights_sha256 "
        "FROM training_lineage ORDER BY recorded_ts ASC"
    ).fetchall()
    conn.close()

    checkpoints: List[Dict[str, Any]] = [
        {
            "checkpoint_id": r[0],
            "hidden_neurons": int(r[1]),
            "param_count": int(r[2]),
            "val_loss": float(r[3]),
            "weights_sha256": r[4],
        }
        for r in rows
    ]

    hidden_seq = [c["hidden_neurons"] for c in checkpoints]
    monotonic_growth = all(hidden_seq[i] <= hidden_seq[i + 1] for i in range(len(hidden_seq) - 1))
    peak_hidden = max(hidden_seq) if hidden_seq else 0
    peak_params = max((c["param_count"] for c in checkpoints), default=0)

    model_files = [
        "weights_judan_10dan.npz",
        "neuromod_coder_judan.onnx",
        "neuromod_coder_judan_fp16.onnx",
        "neuromod_coder_judan_int8.onnx",
    ]
    model_audit: Dict[str, Any] = {}
    all_models_present = True
    for mf in model_files:
        p = os.path.join(MODEL_DIR, mf)
        ok = os.path.isfile(p) and os.path.getsize(p) > 0
        if not ok:
            all_models_present = False
        model_audit[mf] = {
            "exists": ok,
            "bytes": os.path.getsize(p) if ok else 0,
            "sha256": _sha256_file(p) if ok else "",
        }

    synthesized_files = (
        sorted(fn for fn in os.listdir(PROPOSED_DIR) if fn.endswith(".py"))
        if os.path.isdir(PROPOSED_DIR)
        else []
    )

    audit = {
        "rung": 196,
        "checkpoint_count": len(checkpoints),
        "monotonic_hidden_growth": monotonic_growth,
        "peak_hidden_dim": peak_hidden,
        "peak_param_count": peak_params,
        "crossed_4m_milestone": peak_params >= 4_000_000,
        "all_four_model_formats_present": all_models_present,
        "synthesized_rungs_count": len(synthesized_files),
        "synthesized_rungs": synthesized_files,
        "model_audit": model_audit,
        "audit_passed": bool(
            monotonic_growth
            and peak_hidden >= 1344
            and peak_params >= 4_000_000
            and all_models_present
            and len(synthesized_files) >= 3
        ),
    }

    os.makedirs(os.path.dirname(AUDIT_PATH), exist_ok=True)
    with open(AUDIT_PATH, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    return audit


class TestAutonomousLineageAuditor(unittest.TestCase):
    def test_lineage_4m_milestone_and_synthesized_rungs(self) -> None:
        rep = run_lineage_audit()
        self.assertTrue(rep["audit_passed"])
        self.assertTrue(rep["monotonic_hidden_growth"])
        self.assertTrue(rep["crossed_4m_milestone"])
        self.assertGreaterEqual(rep["peak_hidden_dim"], 1344)
        self.assertGreaterEqual(rep["synthesized_rungs_count"], 3)


if __name__ == "__main__":
    rep = run_lineage_audit()
    print(json.dumps(rep, indent=2))
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestAutonomousLineageAuditor)
    out = unittest.TextTestRunner(verbosity=2).run(suite)
    if not out.wasSuccessful():
        raise SystemExit(1)
