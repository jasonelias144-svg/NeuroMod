#!/usr/bin/env python3
"""
NeuroMod v34.0.0 — Master Release Certifier (Rungs 183–187)
Verifies:
  - Rung 183: Pure-Python FP16 & Int8 Quantized Edge ONNX Exporter (`onnx_quantized_edge_exporter_sim.py`)
  - Rung 184: Multi-Agent Coding Council (`multi_agent_coding_council_sim.py`)
  - Rung 185: Multi-Domain Parallel Patch Arena & SQLite Sync (`council_parallel_patch_arena_sim.py`)
  - Rung 186: Multi-Precision Edge ONNX Telemetry Suite (`edge_quant_council_telemetry_sim.py`)
  - Rung 187: v34 Quantized Edge & Multi-Agent Council Capstone (`v34_quant_council_capstone_sim.py`)
  - All 4 model formats (`.npz` FP32, `.onnx` FP32, `.onnx` FP16, `.onnx` Int8) at `H=1216` (~3.53M params) + 4-tier `db_network/`.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Tuple


SUITES: List[Tuple[int, str]] = [
    (183, "onnx_quantized_edge_exporter_sim.py"),
    (184, "multi_agent_coding_council_sim.py"),
    (185, "council_parallel_patch_arena_sim.py"),
    (186, "edge_quant_council_telemetry_sim.py"),
    (187, "v34_quant_council_capstone_sim.py"),
]

ASSETS: Tuple[str, ...] = (
    os.path.join("models", "neuromod-coder-neurogenic", "weights_judan_10dan.npz"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_coder_judan.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_coder_judan_fp16.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_coder_judan_int8.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "model_config.json"),
    os.path.join("sandbox_env", "v34_quant_council_report.json"),
    os.path.join("sandbox_env", "v34_quant_council_telemetry.json"),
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
        "release": "NeuroMod v34.0.0",
        "layer": "Quantized Edge ONNX (FP16/Int8) & Multi-Agent Coding Council (Rungs 183–187)",
        "certified": all_ok,
        "suites": suite_reports,
        "assets": asset_reports,
    }
    print(json.dumps(summary, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
