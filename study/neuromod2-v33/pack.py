"""Build an offline edition with explicit, inherited and newly trained weights."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PACK = ROOT / "packages"
NAME = "NeuroMod2-v33.0.0-full"


def pack(edition, parent):
    paths = {
        p.name: p
        for p in (
            PACK / "NeuroMod-v33.0.0.zip",
            PACK / "NeuroMod2-v33.0.0.zip",
            edition / "model.sqlite",
            edition / "holdout.npy",
            edition / "inherited.json",
            HERE / "audit.py",
            HERE / "use_coder.py",
            HERE / "README.md",
        )
    }
    paths["prior/NeuroMod-v32.0.0.zip"] = PACK / "NeuroMod-v32.0.0.zip"
    for p in sorted((edition / "exports").iterdir()):
        paths["exports/" + p.name] = p
    paths["study/paired_workbench.mjs"] = HERE / "paired_workbench.mjs"
    for p in sorted((edition / "tiers").glob("*/*.db")):
        paths[p.relative_to(edition).as_posix()] = p
    for p in HERE.iterdir():
        if p.name not in (
            "README.md",
            "pack.py",
            "audit.py",
            "use_coder.py",
            "check.sh",
            "source_zip.py",
            "release-verification.json",
            "core_delta.py",
            "delta_parts.py",
        ) and p.suffix in (".py", ".json", ".jsonl", ".md"):
            paths["study/" + p.name] = p
    for n in ("workbench_study.py", "workbench.mjs"):
        paths["study/" + n] = HERE.parent / "neuromod2-v26" / n
    for n in ("run_command.py", "live_coder.py", "qwen-files.json"):
        paths[n] = HERE.parent / "neuromod2-v26" / n

    manifest = {}
    dest = PACK / (NAME + ".zip")
    with ZipFile(dest, "w") as z:

        def put(n, b):
            ent = ZipInfo(NAME + "/" + n)
            ent.external_attr = 0o100644 << 16
            z.writestr(ent, b, compress_type=ZIP_DEFLATED, compresslevel=6)
            manifest[n] = hashlib.sha256(b).hexdigest()

        for n, p in sorted(paths.items()):
            put(n, p.read_bytes())
        with ZipFile(parent) as previous:
            put("load_models.py", previous.read(parent.stem + "/load_models.py"))
        put(
            "manifest.json",
            (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode(),
        )
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("edition", type=Path)
    parser.add_argument("parent", type=Path)
    args = parser.parse_args()
    print(pack(args.edition, args.parent))
