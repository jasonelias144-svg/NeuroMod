#!/usr/bin/env python3
"""
NeuroMod v43.0.0 — Master Release Certifier (Rungs 228–232)
Verifies:
  - Rung 228: RoPE + SwiGLU Pre-RMSNorm Deep Causal Transformer (`rope_swiglu_transformer_sim.py`)
  - Rung 229: Pure-Python RoPE + SwiGLU FP32 & Int8 ONNX Exporter (`rope_swiglu_onnx_sim.py`)
  - Rung 230: Live Server-Sent Events (SSE) Streaming Token Server (`sse_streaming_token_server_sim.py`)
  - Rung 231: Integrated 7-Layer RoPE + SwiGLU + ORT + SSE Bench (`v43_rope_swiglu_sse_bench_sim.py`)
  - Rung 232: v43 RoPE + SwiGLU & SSE Capstone (`v43_rope_swiglu_sse_capstone_sim.py`)
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Tuple


SUITES: List[Tuple[int, str]] = [
    (228, "rope_swiglu_transformer_sim.py"),
    (229, "rope_swiglu_onnx_sim.py"),
    (230, "sse_streaming_token_server_sim.py"),
    (231, "v43_rope_swiglu_sse_bench_sim.py"),
    (232, "v43_rope_swiglu_sse_capstone_sim.py"),
]

ASSETS: Tuple[str, ...] = (
    os.path.join("models", "neuromod-coder-neurogenic", "weights_judan_10dan.npz"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_coder_judan.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_coder_judan_fp16.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_coder_judan_int8.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "bpe_tokenizer_v38.json"),
    os.path.join("models", "neuromod-coder-neurogenic", "rope_swiglu_v43_weights.npz"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_rope_swiglu_v43.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_rope_swiglu_v43_int8.onnx"),
    os.path.join("sandbox_env", "v43_rope_swiglu_sse_report.json"),
    os.path.join("sandbox_env", "v43_rope_swiglu_sse_bench.json"),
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
        "release": "NeuroMod v43.0.0",
        "layer": "Rotary Position Embeddings (RoPE) + SwiGLU 7-Layer Transformer & SSE Streaming Server (Rungs 228–232)",
        "certified": all_ok,
        "suites": suite_reports,
        "assets": asset_reports,
    }
    print(json.dumps(summary, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
