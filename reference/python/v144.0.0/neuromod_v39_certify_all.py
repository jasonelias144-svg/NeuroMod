#!/usr/bin/env python3
"""
NeuroMod v39.0.0 — Master Release Certifier (Rungs 208–212)
Verifies:
  - Rung 208: Deep Multi-Layer Causal Transformer & Depth Neurogenesis (`deep_stacked_transformer_sim.py`)
  - Rung 209: Deep Transformer FP32 & Int8 ONNX Exporter (`deep_transformer_int8_onnx_sim.py`)
  - Rung 210: Deep Transformer Int8 BPE Code Completer (`bpe_transformer_autoregressive_studio_sim.py`)
  - Rung 211: Live Deep Transformer & Council Web Studio (`v39_deep_studio_http_server.py`)
  - Rung 212: v39 6M+ Dual-Core Deep Transformer Capstone (`v39_deep_transformer_capstone_sim.py`)
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Tuple


SUITES: List[Tuple[int, str]] = [
    (208, "deep_stacked_transformer_sim.py"),
    (209, "deep_transformer_int8_onnx_sim.py"),
    (210, "bpe_transformer_autoregressive_studio_sim.py"),
    (211, "v39_deep_studio_http_server.py"),
    (212, "v39_deep_transformer_capstone_sim.py"),
]

ASSETS: Tuple[str, ...] = (
    os.path.join("models", "neuromod-coder-neurogenic", "weights_judan_10dan.npz"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_coder_judan.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_coder_judan_fp16.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_coder_judan_int8.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "bpe_tokenizer_v38.json"),
    os.path.join("models", "neuromod-coder-neurogenic", "deep_transformer_v39_weights.npz"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_deep_transformer_v39.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_deep_transformer_v39_int8.onnx"),
    os.path.join("sandbox_env", "v39_deep_transformer_report.json"),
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
        "release": "NeuroMod v39.0.0",
        "layer": "Deep 3-Layer Causal Transformer, Int8 Transformer ONNX & Live BPE Studio (Rungs 208–212)",
        "certified": all_ok,
        "suites": suite_reports,
        "assets": asset_reports,
    }
    print(json.dumps(summary, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
