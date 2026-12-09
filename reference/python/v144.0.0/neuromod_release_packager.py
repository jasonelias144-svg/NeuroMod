#!/usr/bin/env python3
"""
NeuroMod Auto-Split Release Packager (<= 150 MB per package protocol)
=====================================================================
Packages a NeuroMod release (e.g. major=48) into either:
  - A single `NeuroMod-v48.0.0.zip` if total compressed size <= 150 MB, OR
  - Cleanly partitioned sub-packages `NeuroMod-v48.1.0.zip`, `NeuroMod-v48.2.0.zip`, ...
    each <= 150 MB, all extracting into the same `NeuroMod-v48.0.0/` directory so the user
    can assemble them with a single `unzip -o NeuroMod-v48.*.0.zip` command.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import zipfile
from typing import Any, Dict, List

EXCLUDE_DIRS = {"artifacts", "__pycache__", ".git", ".pytest_cache", "dist", "build", "user_uploaded_files"}
VER_PAT = re.compile(r"v(\d+)(?:_weights|_int8)?\.(?:npz|onnx)$")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def package_release(
    major_version: int,
    out_dir: str,
    max_part_mb: float = 145.0,
    include_historical_checkpoints: bool = False,
) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    max_bytes = int(max_part_mb * 1024 * 1024)
    root_folder = f"NeuroMod-v{major_version}.0.0"

    # Collect files sorted with code/DB/reports first, large model binaries last
    code_files: List[str] = []
    model_files: List[str] = []
    for root, dirs, files in os.walk("."):
        dirs[:] = sorted(d for d in dirs if d not in EXCLUDE_DIRS)
        for fn in sorted(files):
            if fn.endswith((".pyc", ".zip")):
                continue
            rel = os.path.relpath(os.path.join(root, fn), ".")
            if not include_historical_checkpoints and rel.startswith("models/neuromod-coder-neurogenic/"):
                if "lora_" not in fn and "bpe_" not in fn:
                    m = VER_PAT.search(fn)
                    if m and int(m.group(1)) < major_version:
                        continue
            if rel.startswith("models/"):
                model_files.append(rel)
            else:
                code_files.append(rel)

    all_files = code_files + model_files

    # Build parts respecting max_bytes compressed size
    parts: List[Dict[str, Any]] = []
    part_idx = 1
    cur_path = os.path.join(out_dir, f"NeuroMod-v{major_version}.{part_idx}.0.zip")
    zf = zipfile.ZipFile(cur_path, "w", compression=zipfile.ZIP_DEFLATED)
    cur_files = 0

    def finalize_part(path: str, z: zipfile.ZipFile, count: int, idx: int) -> Dict[str, Any]:
        z.close()
        sz = os.path.getsize(path)
        return {
            "part": idx,
            "filename": os.path.basename(path),
            "path": path,
            "file_count": count,
            "size_mb": round(sz / (1024 * 1024), 2),
            "sha256": sha256_file(path),
        }

    for rel in all_files:
        # Flush & check approximate compressed size before adding a large file
        fsize = os.path.getsize(rel)
        # Estimate compressed addition conservatively (weights compress ~0.92x)
        est_add = int(fsize * 0.95) if rel.endswith((".npz", ".onnx")) else int(fsize * 0.35)
        cur_written = zf.fp.tell() if zf.fp is not None else 0
        if cur_files > 0 and (cur_written + est_add) > max_bytes:
            parts.append(finalize_part(cur_path, zf, cur_files, part_idx))
            part_idx += 1
            cur_path = os.path.join(out_dir, f"NeuroMod-v{major_version}.{part_idx}.0.zip")
            zf = zipfile.ZipFile(cur_path, "w", compression=zipfile.ZIP_DEFLATED)
            cur_files = 0
        zf.write(rel, arcname=os.path.join(root_folder, rel))
        cur_files += 1

    if cur_files > 0:
        parts.append(finalize_part(cur_path, zf, cur_files, part_idx))
    else:
        zf.close()
        if os.path.exists(cur_path):
            os.remove(cur_path)

    # If it fit in 1 part, rename cleanly to NeuroMod-vXX.0.0.zip
    if len(parts) == 1:
        single_path = os.path.join(out_dir, f"NeuroMod-v{major_version}.0.0.zip")
        os.replace(parts[0]["path"], single_path)
        parts[0]["filename"] = os.path.basename(single_path)
        parts[0]["path"] = single_path

    return {
        "release": f"NeuroMod v{major_version}.0.0",
        "split_count": len(parts),
        "max_part_mb": max_part_mb,
        "parts": parts,
    }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--major", type=int, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--max-mb", type=float, default=145.0)
    ap.add_argument("--include-history", action="store_true")
    args = ap.parse_args()
    print(json.dumps(
        package_release(args.major, args.out_dir, args.max_mb, args.include_history),
        indent=2,
    ))
