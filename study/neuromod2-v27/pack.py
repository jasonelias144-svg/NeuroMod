"""Assemble the offline native edition from the two completed rounds, keeping both originals."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PACK = ROOT / "packages"
V26 = HERE.parent / "neuromod2-v26"
NAME = "NeuroMod2-v27.0.0-full"
PRIOR = PACK / "NeuroMod2-v26.0.0-full.zip"


def assemble(edition):
    paths = {
        p.name: p
        for p in (
            PACK / "NeuroMod-v27.0.0.zip",
            PACK / "NeuroMod2-v27.0.0.zip",
            edition / "model.sqlite",
            edition / "holdout.npy",
            HERE / "audit.py",
            HERE / "use_coder.py",
        )
    }
    paths["prior/" + PRIOR.name] = PRIOR
    for p in sorted((edition / "tiers").glob("*/*.db")):
        paths[p.relative_to(edition).as_posix()] = p
    for filename in (
        "train.py",
        "workshop.py",
        "circuit_probe.py",
        "legacy_tests.py",
        "workshop.json",
        "training.json",
        "circuits.json",
        "commons-receipts.jsonl",
        "certificate.json",
        "original-review.json",
        "architecture.json",
    ):
        paths["study/" + filename] = HERE / filename
    for filename in (
        "workbench_study.py",
        "workbench.mjs",
        "run_command.py",
        "live_coder.py",
    ):
        paths[filename] = V26 / filename
    paths["README.md"] = HERE / "README.md"
    content = {n: p.read_bytes() for n, p in paths.items()}
    with ZipFile(PRIOR) as z:
        content["load_models.py"] = z.read(PRIOR.stem + "/load_models.py")
    content["manifest.json"] = (
        json.dumps(
            {
                n: hashlib.sha256(data).hexdigest()
                for n, data in sorted(content.items())
            },
            sort_keys=True,
            indent=2,
        ).encode()
        + b"\n"
    )
    path = PACK / (NAME + ".zip")
    with ZipFile(path, "w") as z:
        for n, data in sorted(content.items()):
            member = ZipInfo(NAME + "/" + n)
            member.external_attr = 0o100644 << 16
            z.writestr(member, data, compress_type=ZIP_DEFLATED, compresslevel=6)
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("edition", type=Path)
    print(assemble(p.parse_args().edition))
