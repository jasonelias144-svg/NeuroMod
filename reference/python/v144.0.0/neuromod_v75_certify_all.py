#!/usr/bin/env python3
"""
NeuroMod v75.0.0 — Master Certification Harness (Rungs 388–392)
================================================================
Runs all 5 Diamond 75th-Release test suites sequentially and emits
`sandbox_env/v75_certification_report.json`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List

SUITES = [
    "sexvigintet_moe_26expert_bench_sim.py",
    "diamond_75_fleet_synthesis_adapter_sim.py",
    "diamond_hf_weight_manifest_sim.py",
    "v75_diamond_studio_server_sim.py",
    "v75_diamond_75_capstone_sim.py",
]


def main() -> int:
    os.makedirs("sandbox_env", exist_ok=True)
    results: List[Dict[str, Any]] = []
    t_all = time.perf_counter()
    all_ok = True

    for script in SUITES:
        t0 = time.perf_counter()
        proc = subprocess.run([sys.executable, script], capture_output=True, text=True)
        elapsed = round(time.perf_counter() - t0, 3)
        ok = proc.returncode == 0
        all_ok = all_ok and ok
        results.append({
            "script": script,
            "passed": ok,
            "returncode": proc.returncode,
            "elapsed_sec": elapsed,
        })
        print(f"[{'PASS' if ok else 'FAIL'}] {script} ({elapsed}s)")
        if not ok:
            print(proc.stdout[-1500:])
            print(proc.stderr[-1500:])

    report = {
        "release": "75.0.0",
        "milestone": "Diamond 75th Release — 26-Expert Sexvigintet (7.00x Sparsity) + H=5888 MLP + SHA-256 HF Manifest",
        "rungs": "388-392",
        "total_rungs": 392,
        "certified": all_ok,
        "suites": results,
        "total_elapsed_sec": round(time.perf_counter() - t_all, 3),
    }
    with open("sandbox_env/v75_certification_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
