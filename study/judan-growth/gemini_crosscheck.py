#!/usr/bin/env python3
"""Rebuild Judan's six rounds with Gemini's own reconstruction scripts, and compare.

Usage (from the repository root):
    python3 study/judan-growth/gemini_crosscheck.py OUT.json --parent PATH --work DIR --against judan_growth.json

Each round's reconstruct_judan_*.py (reference/python/judan/r0N/experiments/)
is run unchanged on Gemini's GoldenJubileeUnifiedTransformer
(reference/python/v144.0.0/), each round from the one before, writing about
700 MB per round into DIR (each is deleted once the next round is built). For
each round it records a SHA-256 over every array's name, dtype, shape and bytes,
as judan_growth.py does, after casting float arrays to float32 as Gemini's
load_weights does (every float array here is already float32). It compares them
with judan_growth.py's output, and exits nonzero if any round differs or there
is nothing to compare against.

CC0-1.0. Written by Claude (AI), technical lead, 2026-12-21.
"""
import glob
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "reference/python/v144.0.0"))  # Gemini's modules import each other by name


def arrays_digest(path):
    z = np.load(path, allow_pickle=False)
    h = hashlib.sha256()
    for k in sorted(z.files):
        a = np.ascontiguousarray(z[k].astype(np.float32) if z[k].dtype.kind == "f" else z[k])
        h.update(f"{k}|{a.dtype.str}|{a.shape}|".encode()); h.update(a.tobytes())
    return h.hexdigest()


def main(argv):
    args = dict(zip(argv[2::2], argv[3::2]))
    if len(argv) < 2 or not {"--parent", "--work", "--against"} <= set(args):
        print("usage: gemini_crosscheck.py OUT.json --parent PATH --work DIR --against judan_growth.json", file=sys.stderr)
        return 2
    out_path, parent, work = Path(argv[1]), Path(args["--parent"]), Path(args["--work"])
    work.mkdir(parents=True, exist_ok=True)
    prev, rows = parent, []
    for r in range(1, 7):
        (script,) = [q for q in glob.glob(str(ROOT / f"reference/python/judan/r0{r}/experiments/judan_developmental/reconstruct_judan_*.py"))
                     if "coder" not in q]
        spec = importlib.util.spec_from_file_location(f"reconstruct_r0{r}", script)
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        parts = sorted(glob.glob(str(ROOT / f"reference/python/judan/r0{r}/weights/judan_*_r0{r}_sparse_patch.npz.part*")))
        patch = work / f"r0{r}_patch.npz"
        patch.write_bytes(b"".join(Path(p).read_bytes() for p in parts))
        out = work / f"r0{r}_weights.npz"
        mod.reconstruct(str(prev), str(patch), str(out))
        rows.append({"round": r, "script": str(Path(script).relative_to(ROOT)), "arrays_sha256": arrays_digest(out)})
        print(rows[-1], flush=True)
        patch.unlink()
        if prev != parent:
            prev.unlink()
        prev = out
    prev.unlink()
    result = {"rounds": rows}
    mine = {x["round"]: x["counted"]["arrays_sha256"] for x in json.loads(Path(args["--against"]).read_text())["rounds"]}
    for x in rows:
        x["matches_judan_growth"] = x["arrays_sha256"] == mine.get(x["round"])
    ok = len(rows) == 6 and all(x["matches_judan_growth"] for x in rows)
    result["all_match"] = ok
    out_path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
