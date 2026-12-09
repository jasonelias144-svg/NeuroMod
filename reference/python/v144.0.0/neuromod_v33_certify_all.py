#!/usr/bin/env python3
"""
NeuroMod v33.0.0 — Master Release Certifier (Rungs 178–182)
Verifies:
  - Rung 178: Pure-Python ONNX Graph Exporter & Live ORT Verifier (`onnx_neural_exporter_sim.py`)
  - Rung 179: Localhost Web Coding Studio UI & JSON API Server (`local_studio_web_server.py`)
  - Rung 180: Cross-Runtime ONNX vs. NumPy Parity Suite (`onnx_inference_bench_sim.py`)
  - Rung 181: Signed Portable Session Snapshot Exporter (`studio_session_export_sim.py`)
  - Rung 182: v33 ONNX & Web Studio Capstone (`v33_onnx_web_studio_capstone_sim.py`)
  - Both `.npz` (13.09 MB) AND `.onnx` (13.09 MB) weights (`H=1152`, 3.27M params) + 4-tier `db_network/`.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Tuple


SUITES: List[Tuple[int, str]] = [
    (178, "onnx_neural_exporter_sim.py"),
    (179, "local_studio_web_server.py"),
    (180, "onnx_inference_bench_sim.py"),
    (181, "studio_session_export_sim.py"),
    (182, "v33_onnx_web_studio_capstone_sim.py"),
]

ASSETS: Tuple[str, ...] = (
    os.path.join("models", "neuromod-coder-neurogenic", "weights_judan_10dan.npz"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_coder_judan.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "model_config.json"),
    os.path.join("sandbox_env", "v33_onnx_web_studio_report.json"),
    os.path.join("sandbox_env", "studio_session_snapshot.json"),
    os.path.join("db_network", "order1_substrate.db"),
    os.path.join("db_network", "order2_cascade.db"),
    os.path.join("db_network", "order3_meta.db"),
    os.path.join("db_network", "apex_command.db"),
)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    all_ok = True
    suite_reports: Dict[str, Any] = {}

    for rung, script in SUITES:
        full_path = os.path.join(base_dir, script)
        proc = subprocess.run(
            [sys.executable, full_path],
            cwd=base_dir,
            capture_output=True,
            text=True,
            check=False,
        )
        ok = proc.returncode == 0
        if not ok:
            all_ok = False
        suite_reports[f"rung_{rung}"] = {
            "script": script,
            "sha256": sha256_file(full_path),
            "passed": ok,
            "returncode": proc.returncode,
        }

    asset_reports: Dict[str, Any] = {}
    for rel in ASSETS:
        full_path = os.path.join(base_dir, rel)
        exists = os.path.isfile(full_path)
        if not exists:
            all_ok = False
        asset_reports[rel] = {
            "exists": exists,
            "bytes": os.path.getsize(full_path) if exists else 0,
            "sha256": sha256_file(full_path) if exists else "",
        }

    summary = {
        "release": "NeuroMod v33.0.0",
        "layer": "Portable ONNX Neural Export & Local Web Coding Studio (Rungs 178–182)",
        "certified": all_ok,
        "suites": suite_reports,
        "assets": asset_reports,
    }
    print(json.dumps(summary, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
