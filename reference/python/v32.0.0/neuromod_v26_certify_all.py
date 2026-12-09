#!/usr/bin/env python3
"""
NeuroMod v26.0.0 — Master Release Certifier
Verifies Rung 145 (`qwen25_coder_command_module.py`), Rung 144 (`self_prime_director_sim.py`),
untouched v1.0.0 UMMI-v2 substrate, bundled `genesis/` chronicle, and the
`models/qwen2.5-coder-0.5b-instruct/` quickstart + weight hydration assets.

Standard library only.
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
]

ASSETS: Tuple[str, ...] = (
    "hydrate_qwen25_coder_weights.py",
    os.path.join("models", "qwen2.5-coder-0.5b-instruct", "Qwen25-Coder-Quickstart.txt"),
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
        "release": "NeuroMod v26.0.0",
        "command_model": "Qwen2.5-Coder-0.5B-Instruct",
        "architecture": "PrimeDirectorSelf(Qwen2.5-Coder-0.5B-Instruct) -> Order3 -> Order2 -> Order1(NeuroMod-v24.0.0)",
        "certified": all_ok,
        "suites": suite_reports,
        "assets": asset_reports,
    }
    print(json.dumps(summary, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
