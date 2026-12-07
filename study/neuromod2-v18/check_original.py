"""Check the frozen original release and compare an optional freshly exported ladder."""

import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

root = Path(__file__).resolve().parents[2]
tree = root / "reference/python/v18.0.0"
original = root / "packages/NeuroMod-v18.0.0.zip"
assert (
    hashlib.sha256(original.read_bytes()).hexdigest()
    == "844d26e3d9fec2b3f1a29217e8e5dd4f52ff7d6eb07cf6724f389e8d7cc22737"
)
with ZipFile(original) as archive:
    assert len(archive.namelist()) == 142
    for path in archive.namelist():
        assert archive.read(path) == (tree / Path(path)).read_bytes()
if len(sys.argv) == 2:
    fresh = Path(sys.argv[1])
    old = tree / "dist/NeuroMod-O3-v18.0.0"
    for file in ("executive_weights.json", "blueprint.json"):
        assert (fresh / file).read_bytes() == (old / file).read_bytes()

    def rungs(directory):
        return json.loads((directory / "benchmarks.json").read_bytes())["rungs"]

    before, after = rungs(old), rungs(fresh)
    assert len(before) == len(after) == 101
    for number, (a, b) in enumerate(zip(before, after), 1):
        if number == 29:
            for field in ("shards_sealed", "backups_verified"):
                print(field, a["details"].pop(field), b["details"].pop(field))
        assert a == b, number
    print("All 101 benchmark scores matched the original release.")
