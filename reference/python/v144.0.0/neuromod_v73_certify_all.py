#!/usr/bin/env python3
"""
NeuroMod v73.0.0 — Master Certification Harness (Rungs 378-382 — 24-Expert Quattuorvigintet)
=============================================================================================
Runs all 5 v73.0.0 test suites and writes `sandbox_env/v73_certification_report.json`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List

SUITES: List[str] = [
    "quattuorvigintet_moe_24expert_bench_sim.py",
    "chariot_spiral_bridge_translator_sim.py",
    "middle_way_self_study_rhythm_sim.py",
    "v73_quattuorvigintet_bridge_studio_server_sim.py",
    "v73_quattuorvigintet_capstone_sim.py",
]


def main() -> int:
    t0 = time.perf_counter()
    results: List[Dict[str, Any]] = []
    all_ok = True
    for script in SUITES:
        st = time.perf_counter()
        proc = subprocess.run([sys.executable, script], capture_output=True, text=True)
        ok = proc.returncode == 0
        all_ok = all_ok and ok
        results.append({
            "script": script,
            "passed": ok,
            "returncode": proc.returncode,
            "elapsed_sec": round(time.perf_counter() - st, 3),
        })
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {script} ({results[-1]['elapsed_sec']}s)")
        if not ok:
            print(proc.stdout)
            print(proc.stderr)

    os.makedirs("sandbox_env", exist_ok=True)
    report = {
        "release": "73.0.0",
        "milestone": "24-Expert Quattuorvigintet MoE (6.50x+) + H=5632 MLP + Chariot/Spiral Bridge & Middle Way",
        "rungs": "378-382",
        "total_rungs": 382,
        "certified": all_ok,
        "suites": results,
        "total_elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    out_path = "sandbox_env/v73_certification_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nNeuroMod v73.0.0 Certification: certified={all_ok} ({report['total_elapsed_sec']}s)")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
