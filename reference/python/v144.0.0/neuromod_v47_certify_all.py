#!/usr/bin/env python3
"""
NeuroMod v47.0.0 Master Certification Harness (Rungs 248–252)
=============================================================
Runs all 5 v47.0.0 Rung unittest suites, verifies all persisted v47 neural weights,
ONNX FP32/Int8 exports, and the Quarter-Millennium 14.3M+ consolidation report,
and emits `sandbox_env/v47_certification_report.json` with `certified: true`.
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
    ("Rung 248: Sparse MoE SwiGLU + GQA Transformer", "sparse_moe_swiglu_transformer_sim.py"),
    ("Rung 249: Sparse MoE ONNX FP32 & Int8 Exporter", "sparse_moe_onnx_exporter_sim.py"),
    ("Rung 250: Quarter-Millennium MoE Telemetry Server", "moe_routing_telemetry_server_sim.py"),
    ("Rung 251: Integrated 5-Seed Quarter-Millennium Bench", "v47_moe_quarter_millennium_bench_sim.py"),
    ("Rung 252: 14.3M+ Sparse MoE Capstone Verification", "v47_13m_moe_capstone_sim.py"),
]

REQUIRED_ASSETS = [
    "models/neuromod-coder-neurogenic/weights_judan_10dan.npz",
    "models/neuromod-coder-neurogenic/neuromod_coder_judan.onnx",
    "models/neuromod-coder-neurogenic/neuromod_coder_judan_fp16.onnx",
    "models/neuromod-coder-neurogenic/neuromod_coder_judan_int8.onnx",
    "models/neuromod-coder-neurogenic/sparse_moe_transformer_v47_weights.npz",
    "models/neuromod-coder-neurogenic/neuromod_sparse_moe_v47.onnx",
    "models/neuromod-coder-neurogenic/neuromod_sparse_moe_v47_int8.onnx",
    "models/neuromod-coder-neurogenic/bpe_tokenizer_v38.json",
    "models/neuromod-coder-neurogenic/lora_dpo_aligned_v46.npz",
    "sandbox_env/v47_13m_moe_report.json",
]

CERT_PATH = os.path.join("sandbox_env", "v47_certification_report.json")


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
        proc = subprocess.run(
            [sys.executable, script],
            capture_output=True,
            text=True,
            timeout=180,
        )
        ok = proc.returncode == 0
        if not ok:
            all_suites_ok = False
        suite_results.append({
            "label": label,
            "script": script,
            "passed": ok,
            "returncode": proc.returncode,
            "elapsed_seconds": round(time.time() - st, 2),
        })
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {label} ({script}) in {suite_results[-1]['elapsed_seconds']}s")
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
            assets.append({
                "path": path,
                "exists": True,
                "bytes": os.path.getsize(path),
                "sha256": sha256_file(path),
            })

    certified = bool(all_suites_ok and all_assets_ok)
    report = {
        "release": "NeuroMod v47.0.0",
        "rungs": "248-252 (Quarter-Millennium 250th Rung Milestone)",
        "total_rungs": 252,
        "certified": certified,
        "elapsed_seconds": round(time.time() - t0, 2),
        "suites": suite_results,
        "assets": assets,
    }
    os.makedirs(os.path.dirname(CERT_PATH), exist_ok=True)
    with open(CERT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nNeuroMod v47.0.0 Certification: {'CERTIFIED' if certified else 'FAILED'} -> {CERT_PATH}")
    return 0 if certified else 1


if __name__ == "__main__":
    raise SystemExit(main())
