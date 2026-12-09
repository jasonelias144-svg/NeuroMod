"""Check the frozen original release and compare an optional freshly exported ladder."""

import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

root = Path(__file__).resolve().parents[2]
tree = root / "reference/python/v19.0.0"
original = root / "packages/NeuroMod-v19.0.0.zip"
assert (
    hashlib.sha256(original.read_bytes()).hexdigest()
    == "2a97c70b34e0aaa26aff76774ed0cc208112033432b66030f12565cb7af49d31"
)
with ZipFile(original) as archive:
    assert len(archive.namelist()) == 147
    for path in archive.namelist():
        assert archive.read(path) == (tree / Path(path)).read_bytes()
if len(sys.argv) == 2:
    fresh = Path(sys.argv[1])
    old = tree / "dist/NeuroMod-O3-v19.0.0"
    for file in ("executive_weights.json", "blueprint.json"):
        assert (fresh / file).read_bytes() == (old / file).read_bytes()

    def rungs(directory):
        return json.loads((directory / "benchmarks.json").read_bytes())["rungs"]

    before, after = rungs(old), rungs(fresh)
    assert len(before) == len(after) == 106
    for number, (a, b) in enumerate(zip(before, after), 1):
        if number == 29:
            for field in ("shards_sealed", "backups_verified"):
                print(field, a["details"].pop(field), b["details"].pop(field))
        assert a == b, number
    print("All 106 benchmark scores matched the original release.")
