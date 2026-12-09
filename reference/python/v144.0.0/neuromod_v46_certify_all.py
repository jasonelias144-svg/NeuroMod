#!/usr/bin/env python3
"""
NeuroMod v46.0.0 — Master Release Certifier (Rungs 243–247)
Verifies:
  - Rung 243: Direct Preference Optimization (DPO) Trainer (`dpo_preference_trainer_sim.py`)
  - Rung 244: Constitutional 5-Principle Code Verifier (`constitutional_code_verifier_sim.py`)
  - Rung 245: DPO-Aligned & Constitutionally Guarded OpenAI API (`dpo_aligned_openai_server_sim.py`)
  - Rung 246: Integrated 10L GQA + DPO + Constitutional Bench (`v46_dpo_constitutional_bench_sim.py`)
  - Rung 247: v46 12.4M+ 10-Layer GQA & DPO Capstone (`v46_12m_dpo_capstone_sim.py`)
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Tuple


SUITES: List[Tuple[int, str]] = [
    (243, "dpo_preference_trainer_sim.py"),
    (244, "constitutional_code_verifier_sim.py"),
    (245, "dpo_aligned_openai_server_sim.py"),
    (246, "v46_dpo_constitutional_bench_sim.py"),
    (247, "v46_12m_dpo_capstone_sim.py"),
]

ASSETS: Tuple[str, ...] = (
    os.path.join("models", "neuromod-coder-neurogenic", "weights_judan_10dan.npz"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_coder_judan.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_coder_judan_fp16.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_coder_judan_int8.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "bpe_tokenizer_v38.json"),
    os.path.join("models", "neuromod-coder-neurogenic", "gqa_transformer_v46_weights.npz"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_gqa_transformer_v46.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_gqa_transformer_v46_int8.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "lora_dpo_aligned_v46.npz"),
    os.path.join("sandbox_env", "v46_12m_dpo_report.json"),
    os.path.join("sandbox_env", "v46_dpo_constitutional_bench.json"),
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
        "release": "NeuroMod v46.0.0",
        "layer": "Direct Preference Optimization (DPO) & Constitutional Code Verifier on 10-Layer GQA (Rungs 243–247)",
        "certified": all_ok,
        "suites": suite_reports,
        "assets": asset_reports,
    }
    print(json.dumps(summary, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
