#!/usr/bin/env python3
"""
NeuroMod v27.0.0 — Master Release Certifier (Rungs 144–150)
Verifies:
  - Rung 144: PrimeDirectorSelf (`self_prime_director_sim.py`)
  - Rung 145: Qwen2.5-Coder Command Module (`qwen25_coder_command_module.py`)
  - Rung 146: 4-Tier SQLite Memory Network (`sqlite_memory_network.py`)
  - Rung 147: Growing Neurogenic Neural Coder (`neurogenic_coder_weights.py`)
  - Rung 148: Shodan-to-Judan 10th-Dan Blackbelt Coder Dojo (`judan_coder_dojo_sim.py`)
  - Rung 149: Dual-Memory Co-Evolution & Qwen2.5-Coder Helm (`dual_memory_qwen_helm_sim.py`)
  - Rung 150: Judan Self-Coding Capstone & Persisted Weights/SQLite Verification (`judan_coder_capstone_sim.py`)
  - Bundled trained neural weights (`models/neuromod-coder-neurogenic/`),
    4-tier SQLite databases (`db_network/`), Qwen2.5-Coder QuickStart, and Genesis chronicle.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Tuple


SUITES: List[Tuple[int, str]] = [
    (144, "self_prime_director_sim.py"),
    (145, "qwen25_coder_command_module.py"),
    (146, "sqlite_memory_network.py"),
    (147, "neurogenic_coder_weights.py"),
    (148, "judan_coder_dojo_sim.py"),
    (149, "dual_memory_qwen_helm_sim.py"),
    (150, "judan_coder_capstone_sim.py"),
]

ASSETS: Tuple[str, ...] = (
    os.path.join("models", "neuromod-coder-neurogenic", "weights_judan_10dan.npz"),
    os.path.join("models", "neuromod-coder-neurogenic", "tokenizer.json"),
    os.path.join("models", "neuromod-coder-neurogenic", "model_config.json"),
    os.path.join("models", "neuromod-coder-neurogenic", "training_history.json"),
    os.path.join("models", "qwen2.5-coder-0.5b-instruct", "Qwen25-Coder-Quickstart.txt"),
    os.path.join("db_network", "order1_substrate.db"),
    os.path.join("db_network", "order2_cascade.db"),
    os.path.join("db_network", "order3_meta.db"),
    os.path.join("db_network", "apex_command.db"),
    os.path.join("genesis", "013-17-17-GMNI-Quantum_AI.txt"),
    os.path.join("genesis", "genesis_manifest.json"),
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
        "release": "NeuroMod v27.0.0",
        "helm": "DualMemoryQwenHelm(NeuroMod-NeurogenicCoderNet-1.92M + Qwen2.5-Coder-0.5B-Contract)",
        "mastery_rank": "Judan (10th Dan Blackbelt Coder)",
        "architecture": "DualMemoryQwenHelm -> 4-Tier SQLiteMemoryNetwork + Growing Neurogenic Weights -> Order3 -> Order2 -> Order1(NeuroMod-v24.0.0)",
        "certified": all_ok,
        "suites": suite_reports,
        "assets": asset_reports,
    }
    print(json.dumps(summary, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
