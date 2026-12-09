"""Compare the cold and delivered SQLite states and tensors without extracting two large databases."""

import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from zipfile import ZipFile


def inventory(db):
    assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    entries = []
    for seed, role, data, sha in db.execute(
        "SELECT seed,role,data,sha256 FROM states ORDER BY seed,role"
    ):
        assert hashlib.sha256(data).hexdigest() == sha
        entries.append([seed, role, sha])
    blobs = []
    for sha, data in db.execute("SELECT sha,data FROM coder_tensors ORDER BY sha"):
        assert hashlib.sha256(data).hexdigest() == sha
        blobs.append([sha, len(data)])
    return {"states": entries, "blobs": blobs}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if a.source.suffix == ".zip":
        with ZipFile(a.source) as z, closing(sqlite3.connect(":memory:")) as db:
            name = a.source.stem + "/"
            manifest = json.loads(z.read(name + "manifest.json"))
            for rel, digest in manifest.items():
                with z.open(name + rel) as reader:
                    assert hashlib.file_digest(reader, "sha256").hexdigest() == digest
            db.deserialize(z.read(name + "model.sqlite"))
            result = inventory(db)
    else:
        with closing(
            sqlite3.connect(a.source.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            result = inventory(db)
    a.out.write_text(json.dumps(result, sort_keys=True) + "\n")
