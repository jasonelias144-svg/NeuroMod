"""Verify v14 state provenance offline, optionally against the actual v13 release."""

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
PRIOR_SHA = "cc34d9914d09cffedb2f00ab32bad524959ccc90956a71e0e1fa3b955a248400"
SOURCE_SHA = "c001f13424feacde80bbbdada9ee41794ac4c4e52a8fa6eaafd4e65796f12b99"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_db(path):
    return closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    )


def original_inventory(path):
    if sha(path.read_bytes()) != SOURCE_SHA:
        raise ValueError("Unexpected Gemini release")
    with ZipFile(path) as archive:
        members = [p for p in archive.namelist() if not p.endswith("/")]
        sqlite_members = []
        docs = {}
        for p in members:
            data = archive.read(p)
            if data.startswith(b"SQLite format 3\0"):
                sqlite_members.append(p)
            if "dist" in Path(p).parts and p.endswith(".json"):
                docs[Path(p).name] = data
    return len(members), sqlite_members, docs


def audit(folder, previous=None):
    inventory = json.loads((folder / "v13-state-hashes.json").read_bytes())
    prior = {(s, r): h for s, r, h in inventory}
    if len(prior) != 450 or len(inventory) != len(prior):
        raise ValueError("Incomplete v13 inventory")
    count, sqlite_members, original = original_inventory(
        folder / "NeuroMod-v14.0.0.zip"
    )
    with read_db(folder / "model.sqlite") as db:
        if db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise ValueError("SQLite integrity error")
        states = {}
        for s, r, b, h in db.execute("SELECT seed,role,data,sha256 FROM states"):
            if sha(b) != h:
                raise ValueError((s, r))
            states[s, r] = b
        sources = {
            (s, r): (v, kind)
            for s, r, v, kind in db.execute(
                "SELECT seed,role,first_release,origin FROM state_provenance"
            )
        }
        if sources.keys() != states.keys():
            raise ValueError("Unattributed state")
        for k, h in prior.items():
            if k not in states or sha(states[k]) != h or sources[k][0] >= 14:
                raise ValueError(("changed v13 state", k))
        for name, data in original.items():
            if db.execute(
                "SELECT data FROM documents WHERE name=?", (name,)
            ).fetchone() != (data,):
                raise ValueError(("changed original export", name))
        added = states.keys() - prior.keys()
        if any(sources[k][0] != 14 for k in added):
            raise ValueError("Unlabeled new state")
        hashes = {sha(states[k]) for k in added}
        report = {
            "gemini_members": count,
            "gemini_sqlite_files": sqlite_members,
            "gemini_json_exports_copied_verbatim": sorted(original),
            "inherited_state_rows": len(prior),
            "new_state_rows": len(added),
            "distinct_new_payload_hashes": len(hashes),
            "new_payload_hashes_in_v13": len(hashes.intersection(prior.values())),
            "new_payload_bytes": sum(len(states[k]) for k in added),
            "new_rows_per_role": {
                role: sum(k[1] == role for k in added)
                for role in sorted({r for _, r in added})
            },
            "direct_v13_byte_comparison": False,
        }
    if previous is not None:
        if sha(previous.read_bytes()) != PRIOR_SHA:
            raise ValueError("Unexpected v13 ZIP")
        with ZipFile(previous) as z, tempfile.TemporaryDirectory() as temp:
            dbpath = Path(temp) / "v13.sqlite"
            dbpath.write_bytes(z.read("NeuroMod2-v13.0.0-full/model.sqlite"))
            with read_db(dbpath) as db:
                earlier = {
                    (s, r): b
                    for s, r, b in db.execute("SELECT seed,role,data FROM states")
                }
            if earlier.keys() != prior.keys() or any(
                states[k] != b for k, b in earlier.items()
            ):
                raise ValueError("v13 byte comparison failed")
        report["direct_v13_byte_comparison"] = True
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=HERE)
    p.add_argument(
        "--previous", type=Path, help="Optional original NeuroMod2 v13 full ZIP"
    )
    a = p.parse_args()
    print(json.dumps(audit(a.folder, a.previous), sort_keys=True, indent=2))
