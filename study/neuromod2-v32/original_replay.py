"""Rebuild the original v32 capstone from v31 and compare all seven trained arrays."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def run(old, new):
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        for source in [old, new]:
            with ZipFile(source) as z:
                z.extractall(root)
        v31 = root / "NeuroMod-O3-v31.0.0"
        v32 = root / "NeuroMod-O3-v32.0.0"
        checkpoint = Path("models/neuromod-coder-neurogenic/weights_judan_10dan.npz")
        with np.load(v32 / checkpoint, allow_pickle=False) as z:
            expected = {k: z[k] for k in z.files}
        for sub in ("models/neuromod-coder-neurogenic", "db_network"):
            shutil.rmtree(v32 / sub)
            shutil.copytree(v31 / sub, v32 / sub)

        reports = []
        for _ in range(1):
            result = subprocess.check_output(
                [
                    sys.executable,
                    "v32_coding_studio_capstone_sim.py",
                    "--train",
                ],
                cwd=v32,
                text=True,
                env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
            )
            r = json.loads(result)
            del r["elapsed_seconds"], r["neural_weights_sha256"]
            r["step"] = json.loads(
                (v32 / checkpoint.parent / "model_config.json").read_text()
            )["step_count"]
            reports.append(r)
        with np.load(v32 / checkpoint, allow_pickle=False) as z:
            assert set(z.files) == set(expected)
            comparisons = {
                k: {
                    "exact": bool(np.array_equal(z[k], expected[k])),
                    "max_abs_difference": float(np.max(np.abs(z[k] - expected[k]))),
                }
                for k in z.files
            }
        return {
            "passes": reports,
            "array_comparison": comparisons,
            "original_array_digests": {
                k: hashlib.sha256(a.tobytes()).hexdigest() for k, a in expected.items()
            },
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("old", "new", "report"):
        p.add_argument(n, type=Path)
    a = p.parse_args()
    a.report.write_text(json.dumps(run(a.old, a.new), indent=2, sort_keys=True) + "\n")
