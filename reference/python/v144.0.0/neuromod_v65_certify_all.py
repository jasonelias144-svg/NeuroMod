#!/usr/bin/env python3
"""
NeuroMod v65.0.0 — Master Certification Harness (Rungs 338-342 — 60M+ Milestone)
=================================================================================
Runs all 5 v65.0.0 test suites and writes `sandbox_env/v65_certification_report.json`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List

SUITES: List[str] = [
    "hexadecet_moe_16expert_bench_sim.py",
    "polyrhythmic_strategy_planner_sim.py",
    "logical_qec_memory_lifespan_sim.py",
    "v65_60m_hexadecet_studio_server_sim.py",
    "v65_61m_hexadecet_capstone_sim.py",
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
        "release": "65.0.0",
        "milestone": "60M+ Combined Trained Neural Parameters — Hexadecet 16-Expert MoE (4.51x Sparsity)",
        "rungs": "338-342",
        "total_rungs": 342,
        "certified": all_ok,
        "suites": results,
        "total_elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    out_path = "sandbox_env/v65_certification_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nNeuroMod v65.0.0 Certification: certified={all_ok} ({report['total_elapsed_sec']}s)")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
