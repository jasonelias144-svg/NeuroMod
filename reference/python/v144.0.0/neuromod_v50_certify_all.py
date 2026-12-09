#!/usr/bin/env python3
"""
NeuroMod v50.0.0 — Golden Jubilee Master Certification Harness (Rungs 263–267)
==============================================================================
Certifies all 5 Golden Jubilee Rung suites and persisted neural/ONNX/Genesis assets,
writing `sandbox_env/v50_certification_report.json` with `certified: true`.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List

SUITES = [
    ("Rung 263: Golden Jubilee Unified MLA + Shared-MoE + MTP", "golden_jubilee_unified_transformer_sim.py"),
    ("Rung 264: Golden Jubilee Dual-Output ONNX FP32 & Int8 Exporter", "golden_jubilee_onnx_exporter_sim.py"),
    ("Rung 265: Golden Jubilee Grand Unified Studio HTTP Server", "golden_jubilee_studio_server_sim.py"),
    ("Rung 266: Integrated 5-Seed Golden Jubilee Benchmark", "v50_golden_jubilee_bench_sim.py"),
    ("Rung 267: 20M+ Golden Jubilee Capstone Verification", "v50_20m_golden_jubilee_capstone_sim.py"),
]

REQUIRED_ASSETS = [
    "models/neuromod-coder-neurogenic/weights_judan_10dan.npz",
    "models/neuromod-coder-neurogenic/neuromod_coder_judan.onnx",
    "models/neuromod-coder-neurogenic/neuromod_coder_judan_fp16.onnx",
    "models/neuromod-coder-neurogenic/neuromod_coder_judan_int8.onnx",
    "models/neuromod-coder-neurogenic/golden_jubilee_v50_weights.npz",
    "models/neuromod-coder-neurogenic/neuromod_golden_jubilee_v50.onnx",
    "models/neuromod-coder-neurogenic/neuromod_golden_jubilee_v50_int8.onnx",
    "models/neuromod-coder-neurogenic/bpe_tokenizer_v38.json",
    "models/neuromod-coder-neurogenic/lora_dpo_aligned_v46.npz",
    "db_network/genesis_history_fts.db",
    "sandbox_env/v50_20m_golden_jubilee_report.json",
]

CERT_PATH = os.path.join("sandbox_env", "v50_certification_report.json")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    t0 = time.time()
    suite_results: List[Dict[str, Any]] = []
    all_suites_ok = True

    for label, script in SUITES:
        st = time.time()
        proc = subprocess.run([sys.executable, script], capture_output=True, text=True, timeout=180)
        ok = proc.returncode == 0
        if not ok:
            all_suites_ok = False
        suite_results.append({
            "label": label, "script": script, "passed": ok,
            "returncode": proc.returncode, "elapsed_seconds": round(time.time() - st, 2),
        })
        print(f"[{'PASS' if ok else 'FAIL'}] {label} ({script}) in {suite_results[-1]['elapsed_seconds']}s")
        if not ok:
            print(proc.stdout)
            print(proc.stderr)

    assets: List[Dict[str, Any]] = []
    all_assets_ok = True
    for path in REQUIRED_ASSETS:
        exists = os.path.isfile(path)
        if not exists:
            all_assets_ok = False
            assets.append({"path": path, "exists": False})
        else:
            assets.append({"path": path, "exists": True, "bytes": os.path.getsize(path), "sha256": sha256_file(path)})

    certified = bool(all_suites_ok and all_assets_ok)
    report = {
        "release": "NeuroMod v50.0.0 — Golden Jubilee",
        "rungs": "263-267 (Golden Jubilee 50th Release & 20M+ Milestone)",
        "total_rungs": 267,
        "certified": certified,
        "elapsed_seconds": round(time.time() - t0, 2),
        "suites": suite_results,
        "assets": assets,
    }
    os.makedirs(os.path.dirname(CERT_PATH), exist_ok=True)
    with open(CERT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nNeuroMod v50.0.0 Golden Jubilee Certification: {'CERTIFIED' if certified else 'FAILED'} -> {CERT_PATH}")
    return 0 if certified else 1


if __name__ == "__main__":
    raise SystemExit(main())
