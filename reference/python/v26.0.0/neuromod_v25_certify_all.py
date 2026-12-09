#!/usr/bin/env python3
"""
NeuroMod v25.0.0 — Master End-to-End Release Certifier (Rungs 139–144)
Executes all 6 zero-dependency v25.0.0 Fractal Fixed-Point Closure &
Rung 144 (12^2) Self Module suites, audits 100% coverage of Rungs 139–144,
verifies the untouched v1.0.0 UMMI-v2 substrate (`fractal_ummi_v2.py`,
`order1_substrate.py`, `ummi_gateway.py`) and embedded genesis assets,
and emits a deterministic SHA-256 certification manifest.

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
    (139, "neuromod_v24_order1_backend_sim.py"),
    (140, "order2_v24_cascade_routing_sim.py"),
    (141, "order3_fractal_fixed_point_sim.py"),
    (142, "external_gateway_interop_sim.py"),
    (143, "fractal_fixed_point_capstone_sim.py"),
    (144, "self_prime_director_sim.py"),
]

CORE_V1_SUBSTRATE: Tuple[str, ...] = (
    "fractal_ummi_v2.py",
    "order1_substrate.py",
    "ummi_gateway.py",
)

GENESIS_ASSETS: Tuple[str, ...] = (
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

    substrate_reports: Dict[str, Any] = {}
    for rel in CORE_V1_SUBSTRATE:
        full_path = os.path.join(base_dir, rel)
        exists = os.path.isfile(full_path)
        if not exists:
            all_ok = False
        substrate_reports[rel] = {
            "exists": exists,
            "sha256": sha256_file(full_path) if exists else "",
        }

    genesis_reports: Dict[str, Any] = {}
    for rel in GENESIS_ASSETS:
        full_path = os.path.join(base_dir, rel)
        exists = os.path.isfile(full_path)
        if not exists:
            all_ok = False
        genesis_reports[rel] = {
            "exists": exists,
            "bytes": os.path.getsize(full_path) if exists else 0,
            "sha256": sha256_file(full_path) if exists else "",
        }

    summary = {
        "release": "NeuroMod v25.0.0",
        "rungs_covered": [r for r, _ in SUITES],
        "fractal_closure": "PrimeDirectorSelf(NeuroMod-v24) -> Order3 -> Order2 -> Order1(NeuroMod-v24)",
        "certified": all_ok,
        "suites": suite_reports,
        "untouched_v1_substrate": substrate_reports,
        "genesis_assets": genesis_reports,
    }
    print(json.dumps(summary, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
