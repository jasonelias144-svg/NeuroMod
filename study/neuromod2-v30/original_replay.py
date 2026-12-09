"""Rebuild the original v30 capstone from v29 and compare all seven trained arrays."""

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
        v29 = root / "NeuroMod-O3-v29.0.0"
        v30 = root / "NeuroMod-O3-v30.0.0"
        checkpoint = Path("models/neuromod-coder-neurogenic/weights_judan_10dan.npz")
        with np.load(v30 / checkpoint, allow_pickle=False) as z:
            expected = {k: z[k] for k in z.files}
        for sub in ("models/neuromod-coder-neurogenic", "db_network"):
            shutil.rmtree(v30 / sub)
            shutil.copytree(v29 / sub, v30 / sub)
        shutil.rmtree(v30 / "neuromod_micro_pkg")
        reports = []
        for _ in range(3):
            result = subprocess.check_output(
                [sys.executable, "repo_engineering_capstone_sim.py", "--train"],
                cwd=v30,
                text=True,
                env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
            )
            r = json.loads(result)
            del r["elapsed_seconds"], r["neural_weights_sha256"]
            r["step"] = json.loads(
                (v30 / checkpoint.parent / "model_config.json").read_text()
            )["step_count"]
            reports.append(r)
        with np.load(v30 / checkpoint, allow_pickle=False) as z:
            assert set(z.files) == set(expected)
            comparisons = {
                k: {
                    "exact": bool(np.array_equal(z[k], expected[k])),
                    "max_abs_difference": float(np.max(np.abs(z[k] - expected[k]))),
                }
                for k in z.files
            }
        sys.path.insert(0, str(v30))
        from autonomous_repo_builder_sim import MICRO_PKG_FILES

        identities = {}
        for name, code in MICRO_PKG_FILES.items():
            raw = (v30 / "neuromod_micro_pkg" / name).read_bytes()
            assert raw == code.encode()
            identities[name] = hashlib.sha256(raw).hexdigest()
        return {
            "passes": reports,
            "array_comparison": comparisons,
            "original_array_digests": {
                k: hashlib.sha256(a.tobytes()).hexdigest() for k, a in expected.items()
            },
            "template_sources": identities,
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("old", "new", "report"):
        p.add_argument(n, type=Path)
    a = p.parse_args()
    a.report.write_text(json.dumps(run(a.old, a.new), indent=2, sort_keys=True) + "\n")
