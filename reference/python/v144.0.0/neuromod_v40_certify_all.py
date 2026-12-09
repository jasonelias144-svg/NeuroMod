#!/usr/bin/env python3
"""
NeuroMod v40.0.0 Grand Unified Edition — Master Release Certifier (Rungs 213–217)
Verifies:
  - Rung 213: Salience-Gated MoE Dual-Core Router (`moe_dual_core_router_sim.py`)
  - Rung 214: Grand Unified MoE -> Council -> PR -> SQLite Pipeline (`moe_council_autonomous_pipeline_sim.py`)
  - Rung 215: Grand Unified MoE & Council Web Studio (`v40_grand_unified_studio_server.py`)
  - Rung 216: Grand Unified Architecture & 6.8M+ Manifest Auditor (`v40_grand_manifest_auditor_sim.py`)
  - Rung 217: v40 Grand Unified Capstone (`v40_grand_unified_capstone_sim.py`)
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Tuple


SUITES: List[Tuple[int, str]] = [
    (213, "moe_dual_core_router_sim.py"),
    (214, "moe_council_autonomous_pipeline_sim.py"),
    (215, "v40_grand_unified_studio_server.py"),
    (216, "v40_grand_manifest_auditor_sim.py"),
    (217, "v40_grand_unified_capstone_sim.py"),
]

ASSETS: Tuple[str, ...] = (
    os.path.join("models", "neuromod-coder-neurogenic", "weights_judan_10dan.npz"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_coder_judan.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_coder_judan_fp16.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_coder_judan_int8.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "bpe_tokenizer_v38.json"),
    os.path.join("models", "neuromod-coder-neurogenic", "deep_transformer_v40_weights.npz"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_deep_transformer_v40.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_deep_transformer_v40_int8.onnx"),
    os.path.join("sandbox_env", "v40_grand_unified_report.json"),
    os.path.join("sandbox_env", "v40_grand_manifest_audit.json"),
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
        "release": "NeuroMod v40.0.0 Grand Unified Edition",
        "layer": "Salience-Gated MoE Dual-Core Router, 4-Layer Transformer + H=1600 MLP & Grand Unified Studio (Rungs 213–217)",
        "certified": all_ok,
        "suites": suite_reports,
        "assets": asset_reports,
    }
    print(json.dumps(summary, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
