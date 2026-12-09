#!/usr/bin/env python3
"""
NeuroMod v45.0.0 — Master Release Certifier (Rungs 238–242)
Verifies:
  - Rung 238: LoRA Low-Rank Adapter Training & Zero-Cost Merging (`lora_gqa_adapter_sim.py`)
  - Rung 239: Multi-LoRA Hot-Swap Router (`multi_lora_hot_swap_router_sim.py`)
  - Rung 240: Multi-LoRA OpenAI-Compatible Local API (`lora_openai_api_server_sim.py`)
  - Rung 241: Integrated 9L GQA + Multi-LoRA + ORT + API Bench (`v45_lora_hotswap_bench_sim.py`)
  - Rung 242: v45 11.3M+ Multi-LoRA & 2K-Neuron Capstone (`v45_11m_lora_capstone_sim.py`)
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Tuple


SUITES: List[Tuple[int, str]] = [
    (238, "lora_gqa_adapter_sim.py"),
    (239, "multi_lora_hot_swap_router_sim.py"),
    (240, "lora_openai_api_server_sim.py"),
    (241, "v45_lora_hotswap_bench_sim.py"),
    (242, "v45_11m_lora_capstone_sim.py"),
]

ASSETS: Tuple[str, ...] = (
    os.path.join("models", "neuromod-coder-neurogenic", "weights_judan_10dan.npz"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_coder_judan.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_coder_judan_fp16.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_coder_judan_int8.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "bpe_tokenizer_v38.json"),
    os.path.join("models", "neuromod-coder-neurogenic", "gqa_transformer_v45_weights.npz"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_gqa_transformer_v45.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_gqa_transformer_v45_int8.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "lora_python_algo_v45.npz"),
    os.path.join("models", "neuromod-coder-neurogenic", "lora_security_audit_v45.npz"),
    os.path.join("sandbox_env", "v45_11m_lora_report.json"),
    os.path.join("sandbox_env", "v45_lora_hotswap_bench.json"),
    os.path.join("sandbox_env", "studio_session_snapshot.json"),
    os.path.join("db_network", "order1_substrate.db"),
    os.path.join("db_network", "order2_cascade.db"),
    os.path.join("db_network", "order3_meta.db"),
    os.path.join("db_network", "apex_command.db"),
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
        "release": "NeuroMod v45.0.0",
        "layer": "LoRA Low-Rank Adapter Training, Zero-Cost Merging & Multi-Adapter Hot-Swapping (Rungs 238–242)",
        "certified": all_ok,
        "suites": suite_reports,
        "assets": asset_reports,
    }
    print(json.dumps(summary, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
