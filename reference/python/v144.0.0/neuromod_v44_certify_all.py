#!/usr/bin/env python3
"""
NeuroMod v44.0.0 — Master Release Certifier (Rungs 233–237 — 10M+ Milestone)
Verifies:
  - Rung 233: Grouped-Query Attention (GQA) + RoPE + SwiGLU Transformer (`gqa_rope_swiglu_transformer_sim.py`)
  - Rung 234: Pure-Python GQA FP32 & Int8 ONNX Exporter (`gqa_onnx_exporter_sim.py`)
  - Rung 235: OpenAI-Compatible `/v1/chat/completions` Local API (`openai_compat_chat_api_sim.py`)
  - Rung 236: Integrated 10M+ GQA 8L + ORT + OpenAI API Bench (`v44_10m_gqa_api_bench_sim.py`)
  - Rung 237: v44 10M+ Milestone Capstone (`v44_10m_milestone_capstone_sim.py`)
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Tuple


SUITES: List[Tuple[int, str]] = [
    (233, "gqa_rope_swiglu_transformer_sim.py"),
    (234, "gqa_onnx_exporter_sim.py"),
    (235, "openai_compat_chat_api_sim.py"),
    (236, "v44_10m_gqa_api_bench_sim.py"),
    (237, "v44_10m_milestone_capstone_sim.py"),
]

ASSETS: Tuple[str, ...] = (
    os.path.join("models", "neuromod-coder-neurogenic", "weights_judan_10dan.npz"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_coder_judan.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_coder_judan_fp16.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_coder_judan_int8.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "bpe_tokenizer_v38.json"),
    os.path.join("models", "neuromod-coder-neurogenic", "gqa_transformer_v44_weights.npz"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_gqa_transformer_v44.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_gqa_transformer_v44_int8.onnx"),
    os.path.join("sandbox_env", "v44_10m_milestone_report.json"),
    os.path.join("sandbox_env", "v44_10m_gqa_api_bench.json"),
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
        "release": "NeuroMod v44.0.0 (10M+ Milestone)",
        "layer": "Grouped-Query Attention (GQA) 8-Layer Transformer & OpenAI-Compatible API (Rungs 233–237)",
        "certified": all_ok,
        "suites": suite_reports,
        "assets": asset_reports,
    }
    print(json.dumps(summary, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
