"""Build the complete offline ZIP with an exact pretrained v33 parent and v144 trained extension."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

from audit import PARENTS, sha

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREFIX = "NeuroMod2-v144.0.0/"
SMALL = (
    "README.md",
    "audit.py",
    "resident.sqlite",
    "course.py",
    "commons.py",
    "paired_workbench.py",
    "paired_workbench.mjs",
    "course.json",
    "commons.json",
    "architecture.json",
    "commons-receipts.jsonl",
    "original-inventory.json",
    "source-inventory.json",
    "validate.py",
    "blind.py",
    "blind-receipts.jsonl",
    "blind.json",
    "original-replay.json",
    "original-reported.json",
)


def build(parent, output):
    inputs = {n: HERE / n for n in SMALL}
    for n in ("NeuroMod2-v144.0.0.zip", "NeuroMod-v144.0.0-code-and-adapters.zip"):
        inputs[n] = ROOT / "packages" / n
    ledger = {}
    with parent.open("rb") as f:
        parent_hash = sha(f)
    if parent_hash not in PARENTS:
        raise ValueError("Unrecognized parent")

    def entry(name, compression):
        member = ZipInfo(PREFIX + name)
        member.external_attr = 0o100644 << 16
        member.compress_type = compression
        return member

    with ZipFile(output, "w") as z:
        for n, p in sorted(inputs.items()):
            data = p.read_bytes()
            ledger[n] = hashlib.sha256(data).hexdigest()
            z.writestr(entry(n, ZIP_DEFLATED), data, compresslevel=6)
        ledger["parent.zip"] = parent_hash
        with (
            z.open(entry("parent.zip", ZIP_STORED), "w", force_zip64=True) as dest,
            parent.open("rb") as f,
        ):
            shutil.copyfileobj(f, dest, length=4 * 1024**2)
        z.writestr(
            entry("manifest.json", ZIP_DEFLATED),
            json.dumps(ledger, sort_keys=True, indent=2) + "\n",
            compresslevel=6,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if a.output.exists():
        p.error("Destination already exists")
    build(a.parent, a.output)
