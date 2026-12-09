#!/usr/bin/env python3
"""
NeuroMod v31.0.0 — Master Release Certifier (Rungs 168–172)
Verifies:
  - Rung 168: Autonomous Self-Codebase Auditor (`self_codebase_auditor_sim.py`)
  - Rung 169: Transactional Self-Refactoring Sandbox (`self_refactoring_sandbox_sim.py`)
  - Rung 170: 4-Language Polyglot Grammar & Execution Engine (`polyglot_grammar_logic_sim.py`)
  - Rung 171: Cross-Language Polyglot Bridge Synthesizer (`polyglot_bridge_synthesizer_sim.py`)
  - Rung 172: v31 Self-Refactoring & Polyglot Capstone (`v31_self_refactor_polyglot_capstone_sim.py`)
  - Bundled `polyglot_bridge/`, grown `models/neuromod-coder-neurogenic/` (2.79M params, H=1024),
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
    (168, "self_codebase_auditor_sim.py"),
    (169, "self_refactoring_sandbox_sim.py"),
    (170, "polyglot_grammar_logic_sim.py"),
    (171, "polyglot_bridge_synthesizer_sim.py"),
    (172, "v31_self_refactor_polyglot_capstone_sim.py"),
]

ASSETS: Tuple[str, ...] = (
    os.path.join("polyglot_bridge", "schema.sql"),
    os.path.join("polyglot_bridge", "contract.js"),
    os.path.join("polyglot_bridge", "bridge.py"),
    os.path.join("polyglot_bridge", "test_bridge.py"),
    os.path.join("sandbox_env", "v31_self_refactor_polyglot_report.json"),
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
        "release": "NeuroMod v31.0.0",
        "layer": "Autonomous Self-Codebase Refactoring & Polyglot Engineering (Rungs 168–172)",
        "certified": all_ok,
        "suites": suite_reports,
        "assets": asset_reports,
    }
    print(json.dumps(summary, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
