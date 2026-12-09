#!/usr/bin/env python3
"""
NeuroMod v37.0.0 — Master Release Certifier (Rungs 198–202, Bicentennial Milestone)
Verifies:
  - Rung 198: Distributed Multi-Node SQLite Gossip Swarm (`distributed_sqlite_gossip_swarm_sim.py`)
  - Rung 199: Salience-Weighted Federated Neural Weight Merger (`federated_weight_merger_sim.py`)
  - Rung 200: Bicentennial Unified Dual-Memory Swarm (`bicentennial_dual_memory_swarm_sim.py`)
  - Rung 201: Byzantine Peer & Poisoned-Weight Guard (`swarm_byzantine_fault_guard_sim.py`)
  - Rung 202: v37 Bicentennial Swarm Capstone (`v37_bicentennial_swarm_capstone_sim.py`)
  - All 4 model formats at H=1408 (~4.34M params) + 4-tier `db_network/`.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Tuple


SUITES: List[Tuple[int, str]] = [
    (198, "distributed_sqlite_gossip_swarm_sim.py"),
    (199, "federated_weight_merger_sim.py"),
    (200, "bicentennial_dual_memory_swarm_sim.py"),
    (201, "swarm_byzantine_fault_guard_sim.py"),
    (202, "v37_bicentennial_swarm_capstone_sim.py"),
]

ASSETS: Tuple[str, ...] = (
    os.path.join("models", "neuromod-coder-neurogenic", "weights_judan_10dan.npz"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_coder_judan.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_coder_judan_fp16.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_coder_judan_int8.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "model_config.json"),
    os.path.join("sandbox_env", "v37_bicentennial_swarm_report.json"),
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
        "release": "NeuroMod v37.0.0",
        "layer": "Bicentennial Distributed Multi-Node Swarm & Federated Dual-Memory Merger (Rungs 198–202)",
        "certified": all_ok,
        "suites": suite_reports,
        "assets": asset_reports,
    }
    print(json.dumps(summary, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
