#!/usr/bin/env python3
"""
NeuroMod v29.0.0 — Master Release Certifier (Rungs 156–162: Live Execution Sandbox Layer)
Verifies:
  - Rung 156: Static Symbolic Path-Condition Tracer (`rung_156_symbolic_trace_sim.py`, promoted)
  - Rung 157: Pre/Post-Condition & Bounded-Memory Proof Gate (`rung_157_contract_proof_gate_sim.py`, promoted)
  - Rung 158: Container / VM Sandbox Readiness Manifesto (`rung_158_sandbox_bridge_spec_sim.py`, promoted)
  - Rung 159: OS-Hardened & Docker-Ready Live Execution Sandbox (`live_execution_sandbox.py`)
  - Rung 160: Live Runtime Error Diagnosis & Self-Repair (`runtime_error_self_repair_sim.py`)
  - Rung 161: Live Sandbox Self-Play Coding Arena (`sandbox_self_play_arena_sim.py`)
  - Rung 162: Live Execution Sandbox Capstone (`live_sandbox_capstone_sim.py`)
  - Bundled `sandbox_env/Dockerfile`, grown `models/neuromod-coder-neurogenic/` (2.34M params, H=896),
    and 4-tier `db_network/`.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Tuple


SUITES: List[Tuple[int, str]] = [
    (156, "rung_156_symbolic_trace_sim.py"),
    (157, "rung_157_contract_proof_gate_sim.py"),
    (158, "rung_158_sandbox_bridge_spec_sim.py"),
    (159, "live_execution_sandbox.py"),
    (160, "runtime_error_self_repair_sim.py"),
    (161, "sandbox_self_play_arena_sim.py"),
    (162, "live_sandbox_capstone_sim.py"),
]

ASSETS: Tuple[str, ...] = (
    os.path.join("sandbox_env", "Dockerfile"),
    os.path.join("sandbox_env", "v29_live_sandbox_report.json"),
    os.path.join("models", "neuromod-coder-neurogenic", "weights_judan_10dan.npz"),
    os.path.join("models", "neuromod-coder-neurogenic", "model_config.json"),
    os.path.join("db_network", "order1_substrate.db"),
    os.path.join("db_network", "order2_cascade.db"),
    os.path.join("db_network", "order3_meta.db"),
    os.path.join("db_network", "apex_command.db"),
    os.path.join("textbook", "open_python_textbook.json"),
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
        "release": "NeuroMod v29.0.0",
        "layer": "Live Execution Sandbox Layer (OS-Hardened rlimit + Docker-Ready, Rungs 156–162)",
        "certified": all_ok,
        "suites": suite_reports,
        "assets": asset_reports,
    }
    print(json.dumps(summary, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
