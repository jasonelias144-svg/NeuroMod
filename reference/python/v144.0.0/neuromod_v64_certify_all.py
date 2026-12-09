#!/usr/bin/env python3
"""
NeuroMod v64.0.0 — Master Certification Harness (Rungs 333-337 — 64th Release Power-of-Two)
============================================================================================
Runs all 5 v64.0.0 test suites and writes `sandbox_env/v64_certification_report.json`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List

SUITES: List[str] = [
    "quindecet_moe_15expert_bench_sim.py",
    "author_strategy_27principles_engine_sim.py",
    "neural_surface_code_mwpm_hybrid_sim.py",
    "v64_quindecet_27principles_studio_server_sim.py",
    "v64_57m_quindecet_strategy_capstone_sim.py",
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
        "release": "64.0.0",
        "milestone": "64th Release Power-of-Two: Quindecet 15-Expert MoE (4.26x) + 27-Principle Author Strategy + Hybrid MWPM QEC",
        "rungs": "333-337",
        "total_rungs": 337,
        "certified": all_ok,
        "suites": results,
        "total_elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    out_path = "sandbox_env/v64_certification_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nNeuroMod v64.0.0 Certification: certified={all_ok} ({report['total_elapsed_sec']}s)")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
