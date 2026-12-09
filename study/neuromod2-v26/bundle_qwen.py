"""Add exact Kaggle v1 weights to the portable native release for one offline download."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent


def bundle(core, weights, destination):
    if destination.exists():
        raise FileExistsError(destination)
    manifest = json.loads((HERE / "qwen-files.json").read_bytes())
    weight_root = core.stem + "/weights/Qwen2.5-Coder-0.5B-Instruct/"
    tmp = destination.with_suffix(".partial")
    try:
        with (
            ZipFile(core) as src,
            ZipFile(tmp, "x", compression=ZIP_DEFLATED, compresslevel=1) as out,
        ):
            for member in src.infolist():
                out.writestr(member, src.read(member))
            for name, record in sorted(manifest["files"].items()):
                member = ZipInfo(weight_root + name)
                member.compress_type = ZIP_DEFLATED
                member.external_attr = 0o100644 << 16
                h = hashlib.sha256()
                n = 0
                with (weights / name).open("rb") as inp, out.open(member, "w") as dest:
                    while chunk := inp.read(1 << 20):
                        dest.write(chunk)
                        h.update(chunk)
                        n += len(chunk)
                if (n, h.hexdigest()) != (record["bytes"], record["sha256"]):
                    raise ValueError("Unexpected model file " + name)
        tmp.rename(destination)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("core", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    bundle(args.core, args.weights, args.destination)
