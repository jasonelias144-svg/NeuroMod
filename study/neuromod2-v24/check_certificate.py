"""Independently verify the supplied archive and replay all five historical suites on a disposable copy."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

here = Path(__file__).resolve().parent
original = here.parents[1] / "packages/NeuroMod-v24.0.0.zip"
with tempfile.TemporaryDirectory() as tmp, ZipFile(original) as z:
    z.extractall(tmp)
    tree = Path(tmp) / original.stem
    expected = json.loads(next((tree / "dist").glob("*/benchmarks.json")).read_bytes())[
        "v24_0_0_certification"
    ]
    recorded = json.loads((here / "original-certificate.json").read_bytes())
    for path, rec in expected["genesis_assets"].items():
        content = (tree / path).read_bytes()
        assert (
            len(content) == rec["bytes"]
            and hashlib.sha256(content).hexdigest() == rec["sha256"]
        )
    fresh = json.loads(
        subprocess.check_output(
            [sys.executable, "neuromod_v24_certify_all.py"], cwd=tree
        )
    )
    assert recorded == expected == fresh and fresh["rungs_covered"] == list(
        range(134, 139)
    )
    gates = json.loads((here / "original-gates.json").read_bytes())
    for rung, rec in expected["suites"].items():
        assert (
            rec["passed"]
            and hashlib.sha256((tree / rec["script"]).read_bytes()).hexdigest()
            == rec["sha256"]
        )
        report = json.loads(
            subprocess.check_output(
                [sys.executable, rec["script"]], cwd=tree, stderr=subprocess.DEVNULL
            )
        )
        assert report == gates[rung]
print(
    "Five historical gate reports and bundled chronology match the frozen v24 certificate."
)
