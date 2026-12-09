#!/usr/bin/env python3
"""
NeuroMod v30.0.0 — Master Release Certifier (Rungs 163–167: Multi-File Repo Engineering)
Verifies:
  - Rung 163: Multi-File AST Dependency Graph & Impact Analyzer (`repo_dependency_graph_sim.py`)
  - Rung 164: Transactional Repo Patcher & Auto-Rollback (`transactional_repo_patcher_sim.py`)
  - Rung 165: Multi-File Refactoring & Cross-Module Bug-Fix Agent (`multi_file_refactor_agent_sim.py`)
  - Rung 166: Autonomous From-Scratch Multi-Module Package Synthesizer (`autonomous_repo_builder_sim.py`)
  - Rung 167: Multi-File Repository Engineering Capstone (`repo_engineering_capstone_sim.py`)
  - Bundled `neuromod_micro_pkg/`, grown `models/neuromod-coder-neurogenic/` (2.56M params, H=960),
    4-tier `db_network/`, and `sandbox_env/Dockerfile`.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Tuple


SUITES: List[Tuple[int, str]] = [
    (163, "repo_dependency_graph_sim.py"),
    (164, "transactional_repo_patcher_sim.py"),
    (165, "multi_file_refactor_agent_sim.py"),
    (166, "autonomous_repo_builder_sim.py"),
    (167, "repo_engineering_capstone_sim.py"),
]

ASSETS: Tuple[str, ...] = (
    os.path.join("neuromod_micro_pkg", "__init__.py"),
    os.path.join("neuromod_micro_pkg", "kernel.py"),
    os.path.join("neuromod_micro_pkg", "ledger.py"),
    os.path.join("neuromod_micro_pkg", "test_micro_pkg.py"),
    os.path.join("sandbox_env", "Dockerfile"),
    os.path.join("sandbox_env", "v30_repo_engineering_report.json"),
    os.path.join("models", "neuromod-coder-neurogenic", "weights_judan_10dan.npz"),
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
        "release": "NeuroMod v30.0.0",
        "layer": "Autonomous Multi-File Repository Engineering & Transactional Rollback (Rungs 163–167)",
        "certified": all_ok,
        "suites": suite_reports,
        "assets": asset_reports,
    }
    print(json.dumps(summary, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
