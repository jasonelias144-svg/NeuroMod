"""Check the frozen original release and compare an optional freshly exported ladder."""

import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

root = Path(__file__).resolve().parents[2]
tree = root / "reference/python/v12.0.0"
original = root / "packages/NeuroMod-v12.0.0.zip"
assert (
    hashlib.sha256(original.read_bytes()).hexdigest()
    == "bda7a9abe422eb22580d26e67f6652324704658e6efa8b536571d2644152c159"
)
with ZipFile(original) as archive:
    assert len(archive.namelist()) == 112
    for path in archive.namelist():
        assert (
            archive.read(path)
            == (tree / Path(path).relative_to(original.stem)).read_bytes()
        )
if len(sys.argv) == 2:
    fresh = Path(sys.argv[1])
    old = tree / "dist/NeuroMod-O3-v12.0.0"
    for file in ("executive_weights.json", "blueprint.json"):
        assert (fresh / file).read_bytes() == (old / file).read_bytes()

    def rungs(directory):
        return json.loads((directory / "benchmarks.json").read_bytes())["rungs"]

    before, after = rungs(old), rungs(fresh)
    assert len(before) == len(after) == 71
    for number, (a, b) in enumerate(zip(before, after), 1):
        if number == 29:
            for field in ("shards_sealed", "backups_verified"):
                print(field, a["details"].pop(field), b["details"].pop(field))
        assert a == b, number
    print("All 71 benchmark scores matched the original release.")
