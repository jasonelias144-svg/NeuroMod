#!/usr/bin/env python3
"""
NeuroMod v26.0.0 — Local / Kaggle Weight Hydrator for Qwen2.5-Coder-0.5B-Instruct

Run this script on a Kaggle notebook (with Qwen2.5-Coder attached at
`/kaggle/input/qwen2.5-coder/transformers/0.5b-instruct/1`) or on any local
machine with internet access and `kagglehub` installed to copy/download the
official Qwen2.5-Coder-0.5B-Instruct weights into:

    models/qwen2.5-coder-0.5b-instruct/

and generate a SHA-256 `weights_manifest.json` so `qwen25_coder_command_module.py`
automatically boots with live weights.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from typing import Dict


KAGGLE_INPUT_DIR = "/kaggle/input/qwen2.5-coder/transformers/0.5b-instruct/1"
KAGGLEHUB_HANDLE = "qwen-lm/qwen2.5-coder/transformers/0.5b-instruct/1"
TARGET_DIR = os.path.join("models", "qwen2.5-coder-0.5b-instruct")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def hydrate() -> None:
    os.makedirs(TARGET_DIR, exist_ok=True)
    source_dir: str = ""

    if os.path.isdir(KAGGLE_INPUT_DIR):
        source_dir = KAGGLE_INPUT_DIR
        print(f"[hydrate] Found Kaggle input mount: {source_dir}")
    else:
        try:
            import kagglehub  # type: ignore
        except ImportError:
            print(
                "[hydrate] Neither Kaggle mount nor `kagglehub` found.\n"
                "Install `pip install kagglehub transformers torch` and re-run,\n"
                "or run inside a Kaggle notebook with qwen-lm/qwen2.5-coder attached.",
                file=sys.stderr,
            )
            raise SystemExit(1)
        print(f"[hydrate] Downloading {KAGGLEHUB_HANDLE} via kagglehub...")
        source_dir = kagglehub.model_download(KAGGLEHUB_HANDLE)

    manifest: Dict[str, Dict[str, object]] = {}
    for entry in sorted(os.listdir(source_dir)):
        src = os.path.join(source_dir, entry)
        dst = os.path.join(TARGET_DIR, entry)
        if os.path.isfile(src):
            shutil.copy2(src, dst)
            manifest[entry] = {
                "bytes": os.path.getsize(dst),
                "sha256": sha256_file(dst),
            }

    manifest_path = os.path.join(TARGET_DIR, "weights_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model": "Qwen2.5-Coder-0.5B-Instruct",
                "source": source_dir,
                "files": manifest,
            },
            f,
            indent=2,
        )
    print(f"[hydrate] Hydrated {len(manifest)} files into {TARGET_DIR} (manifest: {manifest_path})")


if __name__ == "__main__":
    hydrate()
