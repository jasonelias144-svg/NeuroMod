#!/usr/bin/env python3
"""
NeuroMod v48.0.0 Master Certification Harness (Rungs 253–257)
=============================================================
Certifies all 5 v48.0.0 Rung suites and persisted neural/ONNX assets, writing
`sandbox_env/v48_certification_report.json` with `certified: true`.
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
    ("Rung 253: DeepSeek Shared-Expert MoE + MTP Transformer", "deepseek_shared_moe_mtp_sim.py"),
    ("Rung 254: Dual-Output DeepSeek MTP ONNX FP32 & Int8 Exporter", "deepseek_mtp_onnx_exporter_sim.py"),
    ("Rung 255: Live MTP Self-Speculative API Server", "mtp_speculative_api_server_sim.py"),
    ("Rung 256: Integrated 5-Seed DeepSeek MTP Benchmark", "v48_mtp_shared_moe_bench_sim.py"),
    ("Rung 257: 16.4M+ DeepSeek MTP Capstone Verification", "v48_15m_mtp_capstone_sim.py"),
]

REQUIRED_ASSETS = [
    "models/neuromod-coder-neurogenic/weights_judan_10dan.npz",
    "models/neuromod-coder-neurogenic/neuromod_coder_judan.onnx",
    "models/neuromod-coder-neurogenic/neuromod_coder_judan_fp16.onnx",
    "models/neuromod-coder-neurogenic/neuromod_coder_judan_int8.onnx",
    "models/neuromod-coder-neurogenic/deepseek_mtp_v48_weights.npz",
    "models/neuromod-coder-neurogenic/neuromod_deepseek_mtp_v48.onnx",
    "models/neuromod-coder-neurogenic/neuromod_deepseek_mtp_v48_int8.onnx",
    "models/neuromod-coder-neurogenic/bpe_tokenizer_v38.json",
    "models/neuromod-coder-neurogenic/lora_dpo_aligned_v46.npz",
    "sandbox_env/v48_15m_mtp_report.json",
]

CERT_PATH = os.path.join("sandbox_env", "v48_certification_report.json")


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
        "release": "NeuroMod v48.0.0",
        "rungs": "253-257 (DeepSeek Shared-Expert MoE & MTP Edition)",
        "total_rungs": 257,
        "certified": certified,
        "elapsed_seconds": round(time.time() - t0, 2),
        "suites": suite_results,
        "assets": assets,
    }
    os.makedirs(os.path.dirname(CERT_PATH), exist_ok=True)
    with open(CERT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nNeuroMod v48.0.0 Certification: {'CERTIFIED' if certified else 'FAILED'} -> {CERT_PATH}")
    return 0 if certified else 1


if __name__ == "__main__":
    raise SystemExit(main())
