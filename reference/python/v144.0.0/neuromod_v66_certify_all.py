#!/usr/bin/env python3
"""
NeuroMod v66.0.0 — Master Certification Harness (Rungs 343-347)
===============================================================
Runs all 5 v66.0.0 test suites and writes `sandbox_env/v66_certification_report.json`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List

SUITES: List[str] = [
    "septendecet_moe_17expert_bench_sim.py",
    "policy_handbook_handoff_verifier_sim.py",
    "strategic_game_tree_minimax_nondefeat_sim.py",
    "v66_septendecet_collab_studio_server_sim.py",
    "v66_64m_septendecet_collab_capstone_sim.py",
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
        "release": "66.0.0",
        "milestone": "64.2M+ Septendecet 17-Expert MoE (4.76x Sparsity) + Policy-Handbook Collab + Non-Defeat Tree",
        "rungs": "343-347",
        "total_rungs": 347,
        "certified": all_ok,
        "suites": results,
        "total_elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    out_path = "sandbox_env/v66_certification_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nNeuroMod v66.0.0 Certification: certified={all_ok} ({report['total_elapsed_sec']}s)")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
