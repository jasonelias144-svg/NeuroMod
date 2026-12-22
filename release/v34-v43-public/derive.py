#!/usr/bin/env python3
"""Build the public editions of NeuroMod v34 to v43 from Gemini's original packages.

Usage:
    python3 -I -B derive.py ORIGINALS_DIR OUT_DIR

ORIGINALS_DIR holds NeuroMod-v34.0.0.zip to NeuroMod-v43.0.0.zip, the originals
kept privately (their SHA-256 values are in originals.sha256). Each edition is
its original with two folders left out:

- user_uploaded_files/ (v34 to v40): files uploaded during the work, which are
  raw project-history records and a manuscript. Raw records reach the public
  only through their cleaned editions.
- skills/ui-component-custom-visualization/ (v34 to v43): the Gemini app's own
  visualization skill, which is Google's material, not the project's.

Every other member is copied with its name, timestamp and compression method,
and its bytes are checked equal to the original's. OUT_DIR gets the editions and
editions.json, which lists for each edition what was kept and what was left out
(path, size, SHA-256). The script exits nonzero if any check fails.

Nothing in the packages is run: they are read as ZIP archives only.

CC0-1.0. Written by Claude (AI), technical lead, 2026-12-22.
"""
import copy
import hashlib
import json
import sys
import zipfile
from pathlib import Path

LEAVE = ("user_uploaded_files/", "skills/ui-component-custom-visualization/")
VERSIONS = range(34, 44)


def left_out(name):
    return any(k in name for k in LEAVE)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv):
    if len(argv) != 3:
        print("usage: python3 -I -B derive.py ORIGINALS_DIR OUT_DIR", file=sys.stderr)
        return 2
    src, dst = Path(argv[1]), Path(argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    manifest = {"rule": "a member is left out if its path contains " + " or ".join(LEAVE), "editions": []}
    ok = True
    for v in VERSIONS:
        a, b = src / f"NeuroMod-v{v}.0.0.zip", dst / f"NeuroMod-v{v}.0.0-public.zip"
        zi, left, kept = zipfile.ZipFile(a), [], 0
        with zipfile.ZipFile(b, "w") as zo:
            for i in zi.infolist():
                if left_out(i.filename):
                    if not i.is_dir():
                        left.append({"path": i.filename, "bytes": i.file_size,
                                     "sha256": hashlib.sha256(zi.read(i)).hexdigest()})
                    continue
                # writestr changes the ZipInfo it is given, so give it a copy.
                zo.writestr(copy.copy(i), zi.read(i), compress_type=i.compress_type)
                kept += 1
        zi, zc = zipfile.ZipFile(a), zipfile.ZipFile(b)
        identical = all(zc.read(i.filename) == zi.read(i.filename) for i in zc.infolist())
        names_ok = sorted(zc.namelist()) == sorted(n for n in zi.namelist() if not left_out(n))
        no_weights_left_out = not any(x["path"].endswith((".npz", ".npy", ".onnx", ".db")) for x in left)
        e = {"version": v, "original": a.name, "original_sha256": sha256(a),
             "edition": b.name, "edition_bytes": b.stat().st_size, "edition_sha256": sha256(b),
             "members_kept": kept, "kept_members_identical": identical, "names_match": names_ok,
             "no_weights_or_databases_left_out": no_weights_left_out, "left_out": left}
        ok = ok and identical and names_ok and no_weights_left_out and zc.testzip() is None
        manifest["editions"].append(e)
        print(v, kept, len(left), e["edition_bytes"], identical and names_ok, e["edition_sha256"])
    json.dump(manifest, open(dst / "editions.json", "w"), indent=1)
    print("all checks pass" if ok else "a check failed")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
