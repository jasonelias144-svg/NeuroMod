"""Exercise three trusted multi-file changes through the package's ordinary import path."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from neuromod2.package_study import revise

PACKAGE = "hall"
BASE = {
    "__init__": "",
    "timing": "def pulse(n):\n    return n % 4\n",
    "score": "from .timing import pulse\ndef downbeat(n):\n    return pulse(n) == 0\n",
    "stage": "from . import score\ndef light(n):\n    return score.downbeat(n)\n",
}


def check(files):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / PACKAGE
        root.mkdir()
        for name, src in files.items():
            (root / (name + ".py")).write_text(src)
        # The consumer lives outside the package, as it would after installation.
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "from hall.stage import light; assert [light(i) for i in range(9)] == [True,False,False,False,True,False,False,False,True]",
            ],
            cwd=tmp,
            capture_output=True,
            check=False,
            text=True,
            timeout=10,
        )
        return result.returncode == 0


def run():
    assert check(BASE)
    edits = {
        "timing": BASE["timing"].replace("pulse", "beat"),
        "score": BASE["score"].replace("pulse", "beat"),
    }
    renamed = revise(BASE, edits, PACKAGE, check)
    broken = revise(
        renamed.files, {"timing": "def beat(n):\n    return n % 3\n"}, PACKAGE, check
    )
    cycle = revise(
        renamed.files,
        {"timing": "from . import stage\n" + edits["timing"]},
        PACKAGE,
        check,
    )
    assert renamed.accepted and renamed.affected == ("timing", "score", "stage")
    assert not broken.accepted and not cycle.accepted
    assert broken.files == cycle.files == renamed.files and check(broken.files)
    return [
        {"accepted": r.accepted, "reason": r.reason, "affected": r.affected}
        for r in (renamed, broken, cycle)
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.parse_args().report.write_text(json.dumps(run(), indent=2) + "\n")
