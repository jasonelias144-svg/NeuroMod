"""Rebuild the original v28 capstone from v27 and compare all seven trained arrays."""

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
        v27 = root / "NeuroMod-O3-v27.0.0"
        v28 = root / "NeuroMod-O3-v28.0.0"
        checkpoint = Path("models/neuromod-coder-neurogenic/weights_judan_10dan.npz")
        with np.load(v28 / checkpoint, allow_pickle=False) as z:
            expected = {k: z[k] for k in z.files}
        for sub in ("models/neuromod-coder-neurogenic", "db_network"):
            shutil.rmtree(v28 / sub)
            shutil.copytree(v27 / sub, v28 / sub)
        result = subprocess.check_output(
            [sys.executable, "no_exec_blind_run_capstone_sim.py", "--run-experiment"],
            cwd=v28,
            text=True,
            env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
        )
        report = json.loads(result)
        del report["elapsed_seconds"]
        with np.load(v28 / checkpoint, allow_pickle=False) as z:
            assert set(z.files) == set(expected)
            for k in z.files:
                np.testing.assert_array_equal(z[k], expected[k])
        sys.path.insert(0, str(v28))
        from neuromod_self_proposal_sim import PROPOSED_RUNGS_SPEC

        identities = {}
        for n, name, title, code in PROPOSED_RUNGS_SPEC:
            raw = (v28 / "proposed_rungs" / name).read_bytes()
            assert raw == code.encode()
            identities[name] = hashlib.sha256(raw).hexdigest()
        return {
            "experiment": report,
            "reproduced_arrays": {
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
