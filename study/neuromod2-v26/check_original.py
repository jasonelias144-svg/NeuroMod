"""Check the frozen original release and compare an optional freshly exported ladder."""

import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

root = Path(__file__).resolve().parents[2]
tree = root / "reference/python/v26.0.0"
original = root / "packages/NeuroMod-v26.0.0.zip"
assert (
    hashlib.sha256(original.read_bytes()).hexdigest()
    == "9ddd6a7d8103d4ab73b017e2e158089fb13bb0292de3e8cde1381af10e930c7c"
)
with ZipFile(original) as archive:
    assert len(archive.namelist()) == 189
    for path in archive.namelist():
        assert (
            archive.read(path)
            == (tree / Path(path).relative_to(original.stem)).read_bytes()
        )
for filename in ("fractal_ummi_v2.py", "order1_substrate.py", "ummi_gateway.py"):
    assert (tree / filename).read_bytes() == (
        root / "reference/python/v1.0.0" / filename
    ).read_bytes()
if len(sys.argv) == 2:
    fresh = Path(sys.argv[1])
    old = tree / "dist/NeuroMod-O3-v26.0.0"
    for file in ("executive_weights.json",):
        assert (fresh / file).read_bytes() == (old / file).read_bytes()

    fresh_blueprint = (fresh / "blueprint.json").read_bytes()
    original_blueprint = json.loads((old / "blueprint.json").read_bytes())
    assert (
        hashlib.sha256(fresh_blueprint).hexdigest()
        == "b1aecd44a7277cb30e9f73caae38f551c7f5c7d3be2cd765105db77519ab268f"
    )
    assert (
        original_blueprint["apex_director"]["rung"]
        == original_blueprint["rungs_total"]
        == 145
    )
    assert "apex_director" not in json.loads(fresh_blueprint)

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
        for name in ("executive_weights.json",):
            assert (
                sums[name]
                == hashlib.sha256((directory / name).read_bytes()).hexdigest()
            )
        if directory == old:
            assert sums["blueprint.json"] == hashlib.sha256(fresh_blueprint).hexdigest()
        if directory == fresh:
            assert all(
                checksum == hashlib.sha256((directory / name).read_bytes()).hexdigest()
                for name, checksum in sums.items()
            )
        manifests.append(
            (manifest.pop("version"), manifest.pop("suite_version"), manifest)
        )
    assert manifests[0][:2] == ("22.0.0", "NeuroModLadder-v22.0.0")
    assert manifests[1][:2] == ("26.0.0", "NeuroModLadder-v26.0.0")
    assert manifests[0][2] == manifests[1][2]
    print(
        "All 121 benchmark scores and executive weights matched. The generic exporter omits the v26 apex blueprint."
    )
