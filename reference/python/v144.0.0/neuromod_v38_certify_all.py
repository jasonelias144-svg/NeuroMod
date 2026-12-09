#!/usr/bin/env python3
"""
NeuroMod v38.0.0 — Master Release Certifier (Rungs 203–207)
Verifies:
  - Rung 203: Pure-Python BPE Subword Code Tokenizer (`bpe_subword_tokenizer_sim.py`)
  - Rung 204: Neurogenic Causal Multi-Head Self-Attention Transformer (`neurogenic_transformer_block_sim.py`)
  - Rung 205: Pure-Python Transformer ONNX Exporter & ORT Verifier (`transformer_onnx_exporter_sim.py`)
  - Rung 206: Hybrid Dual-Architecture (Transformer + MLP) ORT Benchmark (`transformer_vs_mlp_hybrid_bench_sim.py`)
  - Rung 207: v38 BPE & Transformer Capstone (`v38_transformer_bpe_capstone_sim.py`)
  - Combined 5.17M+ trained neural parameters across Transformer + H=1472 MLP + 4-tier `db_network/`.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Tuple


SUITES: List[Tuple[int, str]] = [
    (203, "bpe_subword_tokenizer_sim.py"),
    (204, "neurogenic_transformer_block_sim.py"),
    (205, "transformer_onnx_exporter_sim.py"),
    (206, "transformer_vs_mlp_hybrid_bench_sim.py"),
    (207, "v38_transformer_bpe_capstone_sim.py"),
]

ASSETS: Tuple[str, ...] = (
    os.path.join("models", "neuromod-coder-neurogenic", "weights_judan_10dan.npz"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_coder_judan.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_coder_judan_fp16.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_coder_judan_int8.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "bpe_tokenizer_v38.json"),
    os.path.join("models", "neuromod-coder-neurogenic", "transformer_v38_weights.npz"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_transformer_v38.onnx"),
    os.path.join("sandbox_env", "v38_transformer_bpe_report.json"),
    os.path.join("sandbox_env", "v38_transformer_hybrid_bench.json"),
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
        "release": "NeuroMod v38.0.0",
        "layer": "Pure-Python BPE Subword Tokenizer & Causal Multi-Head Transformer Core (Rungs 203–207)",
        "certified": all_ok,
        "suites": suite_reports,
        "assets": asset_reports,
    }
    print(json.dumps(summary, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
