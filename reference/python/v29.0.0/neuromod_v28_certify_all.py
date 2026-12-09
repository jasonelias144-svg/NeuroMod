#!/usr/bin/env python3
"""
NeuroMod v28.0.0 — Master Release Certifier (Rungs 151–155 + Proposed Rungs 156–158)
Verifies:
  - Rung 151: Zero-Exec Static Grammar & Logic Checker (`static_grammar_logic_checker.py`)
  - Rung 152: Open Python Textbook Self-Study Engine (`textbook_self_study_sim.py`)
  - Rung 153: Conversation Chronicle & Codebase Pattern Reader (`genesis_pattern_reader_sim.py`)
  - Rung 154: Zero-Exec Self-Proposal & Code Synthesis (`neuromod_self_proposal_sim.py`)
  - Rung 155: Blind First-Run Ground-Truth Capstone (`no_exec_blind_run_capstone_sim.py`)
  - Bundled `textbook/`, `proposed_rungs/` (Rungs 156–158 + manifests),
    grown `models/neuromod-coder-neurogenic/` (2.12M params, H=832),
    4-tier `db_network/`, and `genesis/` chronicle.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Tuple


SUITES: List[Tuple[int, str]] = [
    (151, "static_grammar_logic_checker.py"),
    (152, "textbook_self_study_sim.py"),
    (153, "genesis_pattern_reader_sim.py"),
    (154, "neuromod_self_proposal_sim.py"),
    (155, "no_exec_blind_run_capstone_sim.py"),
]

ASSETS: Tuple[str, ...] = (
    os.path.join("textbook", "open_python_textbook.json"),
    os.path.join("proposed_rungs", "rung_156_symbolic_trace_sim.py"),
    os.path.join("proposed_rungs", "rung_157_contract_proof_gate_sim.py"),
    os.path.join("proposed_rungs", "rung_158_sandbox_bridge_spec_sim.py"),
    os.path.join("proposed_rungs", "static_proposal_manifest.json"),
    os.path.join("proposed_rungs", "blind_first_run_report.json"),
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
        "release": "NeuroMod v28.0.0",
        "layer": "Zero-Execution Static Coding Study & Blind First-Run Proof (Rungs 151–155 + Proposed 156–158)",
        "certified": all_ok,
        "suites": suite_reports,
        "assets": asset_reports,
    }
    print(json.dumps(summary, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
