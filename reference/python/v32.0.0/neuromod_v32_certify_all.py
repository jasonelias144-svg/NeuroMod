#!/usr/bin/env python3
"""
NeuroMod v32.0.0 — Master Release Certifier (Rungs 173–177)
Verifies:
  - Rung 173: Natural-Language Coding Intent & RAG Router (`nl_coding_intent_router_sim.py`)
  - Rung 174: Interactive Dual-Memory Session Orchestrator (`live_session_orchestrator_sim.py`)
  - Rung 175: Interactive Coding Studio CLI & REPL (`neuromod_coder_cli.py`)
  - Rung 176: Dual-Memory Telemetry & Growth Lineage Reporter (`studio_telemetry_dashboard_sim.py`)
  - Rung 177: Interactive Coding Studio Capstone (`v32_coding_studio_capstone_sim.py`)
  - Grown 3.03M-parameter weights (`H=1088`) and 4-tier `db_network/`.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Tuple


SUITES: List[Tuple[int, str]] = [
    (173, "nl_coding_intent_router_sim.py"),
    (174, "live_session_orchestrator_sim.py"),
    (175, "neuromod_coder_cli.py"),
    (176, "studio_telemetry_dashboard_sim.py"),
    (177, "v32_coding_studio_capstone_sim.py"),
]

ASSETS: Tuple[str, ...] = (
    "neuromod_coder_cli.py",
    os.path.join("sandbox_env", "v32_coding_studio_report.json"),
    os.path.join("sandbox_env", "Dockerfile"),
    os.path.join("models", "neuromod-coder-neurogenic", "weights_judan_10dan.npz"),
    os.path.join("models", "neuromod-coder-neurogenic", "model_config.json"),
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
        "release": "NeuroMod v32.0.0",
        "layer": "Interactive Dual-Memory Coding Studio, NL Router & Telemetry CLI (Rungs 173–177)",
        "certified": all_ok,
        "suites": suite_reports,
        "assets": asset_reports,
    }
    print(json.dumps(summary, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
