"""Store the native release in Git as changed SQLite pages. The user download is already assembled."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

PAGE = 4096
DB = "model.sqlite"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def put(z, name, data):
    item = ZipInfo(name)
    item.external_attr = 0o100644 << 16
    z.writestr(item, data, compress_type=ZIP_DEFLATED, compresslevel=6)


def make(parent, core, delta):
    with ZipFile(parent) as a, ZipFile(core) as b, ZipFile(delta, "x") as out:
        old = a.read(parent.stem + "/" + DB)
        files = [name.split("/", 1)[1] for name in b.namelist()]
        new = b.read(core.stem + "/" + DB)
        if len(new) % PAGE or len(old) % PAGE:
            raise ValueError("Expected aligned SQLite pages")
        changed = [
            i
            for i in range(0, len(new), PAGE)
            if old[i : i + PAGE] != new[i : i + PAGE]
        ]
        put(out, "changed.pages", b"".join(new[i : i + PAGE] for i in changed))
        meta = {
            "prefix": core.stem,
            "files": files,
            "changed_offsets": changed,
            "length": len(new),
            "parent_sha256": sha(parent),
            "core_sha256": sha(core),
        }
        put(out, "index.json", json.dumps(meta, separators=(",", ":")).encode())
        for name in files:
            if name != DB:
                put(out, name, b.read(core.stem + "/" + name))


def restore(parent, delta, dest):
    temp = dest.with_name(dest.name + ".partial")
    if dest.exists() or temp.exists():
        raise FileExistsError(dest)
    with ZipFile(parent) as p, ZipFile(delta) as d:
        meta = json.loads(d.read("index.json"))
        if sha(parent) != meta["parent_sha256"]:
            raise ValueError("Parent digest differs")
        db = bytearray(p.read(parent.stem + "/" + DB))
        length = meta["length"]
        db[length:] = b""
        db.extend(bytes(length - len(db)))
        changes = d.read("changed.pages")
        positions = meta["changed_offsets"]
        if len(changes) != len(positions) * PAGE or positions != sorted(set(positions)):
            raise ValueError("Malformed page index")
        for j, i in enumerate(positions):
            if i % PAGE or not 0 <= i <= length - PAGE:
                raise ValueError("Unexpected page offset")
            db[i : i + PAGE] = changes[j * PAGE : (j + 1) * PAGE]
        try:
            with ZipFile(temp, "x") as z:
                for name in meta["files"]:
                    put(
                        z,
                        meta["prefix"] + "/" + name,
                        db if name == DB else d.read(name),
                    )
            if sha(temp) != meta["core_sha256"]:
                raise ValueError("Rebuilt native archive differs")
            temp.rename(dest)
        finally:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("make", "restore"))
    for name in ("parent", "input", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    (make if a.action == "make" else restore)(a.parent, a.input, a.output)
