"""Rebuild the original v31 capstone from v30 and compare all seven trained arrays."""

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
        v30 = root / "NeuroMod-O3-v30.0.0"
        v31 = root / "NeuroMod-O3-v31.0.0"
        checkpoint = Path("models/neuromod-coder-neurogenic/weights_judan_10dan.npz")
        with np.load(v31 / checkpoint, allow_pickle=False) as z:
            expected = {k: z[k] for k in z.files}
        for sub in ("models/neuromod-coder-neurogenic", "db_network"):
            shutil.rmtree(v31 / sub)
            shutil.copytree(v30 / sub, v31 / sub)
        shutil.rmtree(v31 / "polyglot_bridge")
        reports = []
        for _ in range(1):
            result = subprocess.check_output(
                [
                    sys.executable,
                    "v31_self_refactor_polyglot_capstone_sim.py",
                    "--train",
                ],
                cwd=v31,
                text=True,
                env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
            )
            r = json.loads(result)
            del r["elapsed_seconds"], r["neural_weights_sha256"]
            r["step"] = json.loads(
                (v31 / checkpoint.parent / "model_config.json").read_text()
            )["step_count"]
            reports.append(r)
        with np.load(v31 / checkpoint, allow_pickle=False) as z:
            assert set(z.files) == set(expected)
            comparisons = {
                k: {
                    "exact": bool(np.array_equal(z[k], expected[k])),
                    "max_abs_difference": float(np.max(np.abs(z[k] - expected[k]))),
                }
                for k in z.files
            }
        sys.path.insert(0, str(v31))
        from polyglot_bridge_synthesizer_sim import (
            BRIDGE_PY,
            CONTRACT_JS,
            SCHEMA_SQL,
            TEST_BRIDGE_PY,
        )

        identities = {}
        for name, code in {
            "schema.sql": SCHEMA_SQL,
            "contract.js": CONTRACT_JS,
            "bridge.py": BRIDGE_PY,
            "test_bridge.py": TEST_BRIDGE_PY,
        }.items():
            raw = (v31 / "polyglot_bridge" / name).read_bytes()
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
