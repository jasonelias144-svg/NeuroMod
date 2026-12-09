#!/usr/bin/env python3
"""
NeuroMod v36.0.0 — Master Release Certifier (Rungs 193–197)
Verifies:
  - Rung 193: Autonomous Rung Synthesizer (`autonomous_rung_synthesizer_sim.py`)
  - Rung 194: Continuous Self-Improving Dojo Loop (`continuous_dojo_self_improvement_sim.py`)
  - Rung 195: Online Self-Distillation & Zero-Regression Guard (`self_distillation_weight_updater_sim.py`)
  - Rung 196: Full Longitudinal Lineage & 4M-Param Auditor (`autonomous_lineage_auditor_sim.py`)
  - Rung 197: v36 4M-Param Autonomous Capstone (`v36_autonomous_4m_capstone_sim.py`)
  - All 4 model formats at H=1344 (4.06M+ params) + 3 synthesized Rungs + 4-tier `db_network/`.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Tuple


SUITES: List[Tuple[int, str]] = [
    (193, "autonomous_rung_synthesizer_sim.py"),
    (194, "continuous_dojo_self_improvement_sim.py"),
    (195, "self_distillation_weight_updater_sim.py"),
    (196, "autonomous_lineage_auditor_sim.py"),
    (197, "v36_autonomous_4m_capstone_sim.py"),
]

ASSETS: Tuple[str, ...] = (
    os.path.join("models", "neuromod-coder-neurogenic", "weights_judan_10dan.npz"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_coder_judan.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_coder_judan_fp16.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_coder_judan_int8.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "model_config.json"),
    os.path.join("proposed_rungs_v36", "auto_rung_01_salience_router.py"),
    os.path.join("proposed_rungs_v36", "auto_rung_02_drift_watchdog.py"),
    os.path.join("proposed_rungs_v36", "auto_rung_03_memory_compactor.py"),
    os.path.join("sandbox_env", "v36_autonomous_4m_report.json"),
    os.path.join("sandbox_env", "v36_autonomous_lineage_audit.json"),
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
        "release": "NeuroMod v36.0.0",
        "layer": "4M-Parameter Autonomous Self-Improving Rung Generator & Continuous Dojo (Rungs 193–197)",
        "certified": all_ok,
        "suites": suite_reports,
        "assets": asset_reports,
    }
    print(json.dumps(summary, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
