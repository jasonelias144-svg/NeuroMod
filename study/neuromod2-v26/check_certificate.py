"""Reproduce both rungs, the exact release certificate and the original dry-run scorecard."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

here = Path(__file__).resolve().parent
archive = here.parents[1] / "packages/NeuroMod-v26.0.0.zip"
with TemporaryDirectory() as tmp, ZipFile(archive) as z:
    z.extractall(tmp)
    root = Path(tmp) / archive.stem
    expected = json.loads(next((root / "dist").glob("*/benchmarks.json")).read_bytes())[
        "v26_0_0_certification"
    ]

    def execute(script):
        return json.loads(
            subprocess.check_output(
                [sys.executable, script], cwd=root, stderr=subprocess.DEVNULL
            )
        )

    assert (
        execute("neuromod_v26_certify_all.py")
        == expected
        == json.loads((here / "cert.json").read_bytes())
    )
    assert all(
        hashlib.sha256((root / k).read_bytes()).hexdigest() == v["sha256"]
        for k, v in expected["assets"].items()
    )
    for rec in expected["suites"].values():
        assert (
            rec["passed"]
            and hashlib.sha256((root / rec["script"]).read_bytes()).hexdigest()
            == rec["sha256"]
        )
    assert execute("qwen25_coder_command_module.py") == json.loads(
        (here / "coder-report.json").read_bytes()
    )
print(
    "Both original suites and deterministic coding report match the supplied edition."
)
