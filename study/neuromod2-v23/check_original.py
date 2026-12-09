"""Check the frozen original release and compare an optional freshly exported ladder."""

import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

root = Path(__file__).resolve().parents[2]
tree = root / "reference/python/v23.0.0"
original = root / "packages/NeuroMod-v23.0.0.zip"
assert (
    hashlib.sha256(original.read_bytes()).hexdigest()
    == "6b5bfee4b95212bdec73e99dad19187f4388fcee2f411326a102ea3550afefd5"
)
with ZipFile(original) as archive:
    assert len(archive.namelist()) == 168
    for path in archive.namelist():
        assert (
            archive.read(path)
            == (tree / Path(path).relative_to(original.stem)).read_bytes()
        )
if len(sys.argv) == 2:
    fresh = Path(sys.argv[1])
    old = tree / "dist/NeuroMod-O3-v23.0.0"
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
        sums = manifest.pop("checksums")
        for name in ("blueprint.json", "executive_weights.json"):
            assert (
                sums[name]
                == hashlib.sha256((directory / name).read_bytes()).hexdigest()
            )
        if directory == fresh:
            assert all(
                checksum == hashlib.sha256((directory / name).read_bytes()).hexdigest()
                for name, checksum in sums.items()
            )
        manifests.append(
            (manifest.pop("version"), manifest.pop("suite_version"), manifest)
        )
    assert manifests[0][:2] == ("22.0.0", "NeuroModLadder-v22.0.0")
    assert manifests[1][:2] == ("23.0.0", "NeuroModLadder-v23.0.0")
    assert manifests[0][2] == manifests[1][2]
    print("All 121 benchmark scores and both executive exports matched.")
