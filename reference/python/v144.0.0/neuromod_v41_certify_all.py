#!/usr/bin/env python3
"""
NeuroMod v41.0.0 — Master Release Certifier (Rungs 218–222)
Verifies:
  - Rung 218: Incremental KV-Cache Causal Transformer Decoder (`kv_cached_transformer_decoder_sim.py`)
  - Rung 219: Lossless Speculative Decoding Engine (`speculative_decoding_engine_sim.py`)
  - Rung 220: Live Multi-Node HTTP Swarm Federation Mesh (`http_swarm_federation_mesh_sim.py`)
  - Rung 221: Integrated KV-Cache + Speculative + HTTP Mesh Bench (`v41_speculative_mesh_bench_sim.py`)
  - Rung 222: v41 Speculative Mesh Capstone (`v41_speculative_mesh_capstone_sim.py`)
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Tuple


SUITES: List[Tuple[int, str]] = [
    (218, "kv_cached_transformer_decoder_sim.py"),
    (219, "speculative_decoding_engine_sim.py"),
    (220, "http_swarm_federation_mesh_sim.py"),
    (221, "v41_speculative_mesh_bench_sim.py"),
    (222, "v41_speculative_mesh_capstone_sim.py"),
]

ASSETS: Tuple[str, ...] = (
    os.path.join("models", "neuromod-coder-neurogenic", "weights_judan_10dan.npz"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_coder_judan.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_coder_judan_fp16.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_coder_judan_int8.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "bpe_tokenizer_v38.json"),
    os.path.join("models", "neuromod-coder-neurogenic", "deep_transformer_v41_weights.npz"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_deep_transformer_v41.onnx"),
    os.path.join("models", "neuromod-coder-neurogenic", "neuromod_deep_transformer_v41_int8.onnx"),
    os.path.join("sandbox_env", "v41_speculative_mesh_report.json"),
    os.path.join("sandbox_env", "v41_speculative_mesh_bench.json"),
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
        "release": "NeuroMod v41.0.0",
        "layer": "Live KV-Cached Speculative Decoding & Cross-Node HTTP Swarm Federation (Rungs 218–222)",
        "certified": all_ok,
        "suites": suite_reports,
        "assets": asset_reports,
    }
    print(json.dumps(summary, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
