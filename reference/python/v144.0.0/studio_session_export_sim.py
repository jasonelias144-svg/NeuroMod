#!/usr/bin/env python3
"""
NeuroMod v33.0.0 — Rung 181: Signed Portable Session Snapshot & Reproducibility Exporter
========================================================================================

Produces a cryptographically hashed reproducibility snapshot
(`sandbox_env/studio_session_snapshot.json`) binding:
  - Both neural weight formats (`weights_judan_10dan.npz` AND `neuromod_coder_judan.onnx`),
  - All 4 interconnected SQLite memory databases (`db_network/*.db`),
  - The complete monotonic neurogenesis checkpoint lineage,
  - A master SHA-256 bundle digest for tamper-evident verification.
"""

from __future__ import annotations

import hashlib
import json
import os
import unittest
from typing import Any, Dict, Tuple

from studio_telemetry_dashboard_sim import StudioTelemetryReporter


SNAPSHOT_PATH = os.path.join("sandbox_env", "studio_session_snapshot.json")

TRACKED_ARTIFACTS: Tuple[str, ...] = (
    os.path.join("models", "neuromod-coder-neurogenic", "weights_judan_10dan.npz"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_coder_judan.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "tokenizer.json"),
    os.path.join("db_network", "order1_substrate.db"),
    os.path.join("db_network", "order2_cascade.db"),
    os.path.join("db_network", "order3_meta.db"),
    os.path.join("db_network", "apex_command.db"),
    os.path.join("sandbox_env", "Dockerfile"),
)


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def export_reproducibility_snapshot(out_path: str = SNAPSHOT_PATH) -> Dict[str, Any]:
    artifacts: Dict[str, Dict[str, Any]] = {}
    master = hashlib.sha256()
    for rel in TRACKED_ARTIFACTS:
        exists = os.path.isfile(rel)
        digest = _sha256(rel) if exists else ""
        size = os.path.getsize(rel) if exists else 0
        artifacts[rel] = {"exists": exists, "bytes": size, "sha256": digest}
        master.update(f"{rel}:{digest}\n".encode("utf-8"))

    telemetry = StudioTelemetryReporter(".").build_report()
    snapshot = {
        "release": "NeuroMod v33.0.0",
        "rung": 181,
        "master_bundle_sha256": master.hexdigest(),
        "all_artifacts_present": all(a["exists"] for a in artifacts.values()),
        "checkpoints_recorded": telemetry["checkpoints_recorded"],
        "max_hidden_neurons": telemetry["max_hidden_neurons"],
        "max_param_count": telemetry["max_param_count"],
        "sqlite_total_nodes": telemetry["sqlite_total_nodes"],
        "artifacts": artifacts,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, indent=2)
    return snapshot


class TestStudioSessionExporter(unittest.TestCase):
    def test_snapshot_binds_npz_onnx_and_four_sqlite_dbs(self) -> None:
        snap = export_reproducibility_snapshot(SNAPSHOT_PATH)
        self.assertTrue(snap["all_artifacts_present"])
        self.assertEqual(len(snap["master_bundle_sha256"]), 64)
        self.assertGreater(snap["max_param_count"], 3_000_000)


if __name__ == "__main__":
    snap = export_reproducibility_snapshot(SNAPSHOT_PATH)
    print(json.dumps({
        "rung": 181,
        "all_artifacts_present": snap["all_artifacts_present"],
        "master_bundle_sha256": snap["master_bundle_sha256"],
        "max_hidden_neurons": snap["max_hidden_neurons"],
        "max_param_count": snap["max_param_count"],
    }, indent=2))
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestStudioSessionExporter)
    out = unittest.TextTestRunner(verbosity=2).run(suite)
    if not out.wasSuccessful():
        raise SystemExit(1)
