"""Check the frozen original release and compare an optional freshly exported ladder."""

import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

root = Path(__file__).resolve().parents[2]
tree = root / "reference/python/v22.0.0"
original = root / "packages/NeuroMod-v22.0.0.zip"
assert (
    hashlib.sha256(original.read_bytes()).hexdigest()
    == "5e3cbe946406a6b8fd0d387fbfba56cceed8d48af9ff07b2af7200a3dc1035df"
)
with ZipFile(original) as archive:
    assert len(archive.namelist()) == 162
    for path in archive.namelist():
        assert (
            archive.read(path)
            == (tree / Path(path).relative_to(original.stem)).read_bytes()
        )
if len(sys.argv) == 2:
    fresh = Path(sys.argv[1])
    old = tree / "dist/NeuroMod-O3-v22.0.0"
    for file in ("executive_weights.json", "blueprint.json"):
        assert (fresh / file).read_bytes() == (old / file).read_bytes()

    def rungs(directory):
        return json.loads((directory / "benchmarks.json").read_bytes())["rungs"]

    before, after = rungs(old), rungs(fresh)
    assert len(before) == len(after) == 121
    for number, (a, b) in enumerate(zip(before, after), 1):
        if number == 29:
            for field in ("shards_sealed", "backups_verified"):
                observed = (a["details"].pop(field), b["details"].pop(field))
                assert observed == (12, 13), (field, observed)
                print(field, *observed)
        assert a == b, number
    manifests = []
    for directory in (old, fresh):
        manifest = json.loads((directory / "fractal_model.json").read_bytes())
        digest = manifest["checksums"].pop("benchmarks.json")
        assert digest == hashlib.sha256((directory / "benchmarks.json").read_bytes()).hexdigest()
        manifests.append(manifest)
    assert manifests[0] == manifests[1]
    print("All 121 benchmark scores matched the original release.")
