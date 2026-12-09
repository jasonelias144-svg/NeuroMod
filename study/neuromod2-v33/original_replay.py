"""Rebuild the original v33 capstone from v32 and compare all seven trained arrays."""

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
        v32 = root / "NeuroMod-O3-v32.0.0"
        v33 = root / "NeuroMod-O3-v33.0.0"
        checkpoint = Path("models/neuromod-coder-neurogenic/weights_judan_10dan.npz")
        expected_onnx = (
            v33 / checkpoint.parent / "neuromod_coder_judan.onnx"
        ).read_bytes()
        with np.load(v33 / checkpoint, allow_pickle=False) as z:
            expected = {k: z[k] for k in z.files}
        for sub in ("models/neuromod-coder-neurogenic", "db_network"):
            shutil.rmtree(v33 / sub)
            shutil.copytree(v32 / sub, v33 / sub)

        reports = []
        for _ in range(1):
            result = subprocess.check_output(
                [
                    sys.executable,
                    "v33_onnx_web_studio_capstone_sim.py",
                    "--train",
                ],
                cwd=v33,
                text=True,
                env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
            )
            r = json.loads(result)
            del r["elapsed_seconds"], r["master_bundle_sha256"]
            r["onnx_archive_exact"] = (
                v33 / checkpoint.parent / "neuromod_coder_judan.onnx"
            ).read_bytes() == expected_onnx
            r["step"] = json.loads(
                (v33 / checkpoint.parent / "model_config.json").read_text()
            )["step_count"]
            reports.append(r)
        with np.load(v33 / checkpoint, allow_pickle=False) as z:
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
