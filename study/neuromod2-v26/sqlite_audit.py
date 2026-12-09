"""Verify v26 state provenance offline, optionally against the actual v25 release."""

import argparse
import hashlib
import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
PRIOR_SHA = "a96f5c6748ba36a88621d04ca3af7fb1936eb691bcadc7acb77373b6ff4214a6"
SOURCE_SHA = "9ddd6a7d8103d4ab73b017e2e158089fb13bb0292de3e8cde1381af10e930c7c"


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
    inventory = json.loads((folder / "v25-state-hashes.json").read_bytes())
    prior = {(s, r): h for s, r, h in inventory}
    if len(prior) != 855 or len(inventory) != len(prior):
        raise ValueError("Incomplete v25 inventory")
    count, sqlite_members, original = original_inventory(
        folder / "NeuroMod-v26.0.0.zip"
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
            if k not in states or sha(states[k]) != h or sources[k][0] >= 26:
                raise ValueError(("changed v25 state", k))
        for name, data in original.items():
            if db.execute(
                "SELECT data FROM documents WHERE name=?", (name,)
            ).fetchone() != (data,):
                raise ValueError(("changed original export", name))
        added = states.keys() - prior.keys()
        if any(sources[k][0] != 26 for k in added):
            raise ValueError("Unlabeled new state")
        hashes = {sha(states[k]) for k in added}
        report = {
            "gemini_members": count,
            "gemini_sqlite_files": sqlite_members,
            "gemini_json_exports_copied_verbatim": sorted(original),
            "inherited_state_rows": len(prior),
            "new_state_rows": len(added),
            "distinct_new_payload_hashes": len(hashes),
            "new_payload_hashes_in_v25": len(hashes.intersection(prior.values())),
            "new_payload_bytes": sum(len(states[k]) for k in added),
            "new_rows_per_role": {
                role: sum(k[1] == role for k in added)
                for role in sorted({r for _, r in added})
            },
            "direct_v25_byte_comparison": False,
        }
    if previous is not None:
        if sha(previous.read_bytes()) != PRIOR_SHA:
            raise ValueError("Unexpected v25 ZIP")
        with ZipFile(previous) as z, tempfile.TemporaryDirectory() as temp:
            dbpath = Path(temp) / "v25.sqlite"
            dbpath.write_bytes(z.read("NeuroMod2-v25.0.0-full/model.sqlite"))
            with read_db(dbpath) as db:
                earlier = {
                    (s, r): b
                    for s, r, b in db.execute("SELECT seed,role,data FROM states")
                }
            if earlier.keys() != prior.keys() or any(
                states[k] != b for k, b in earlier.items()
            ):
                raise ValueError("v25 byte comparison failed")
        report["direct_v25_byte_comparison"] = True
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=HERE)
    p.add_argument(
        "--previous", type=Path, help="Optional original NeuroMod2 v25 full ZIP"
    )
    a = p.parse_args()
    print(json.dumps(audit(a.folder, a.previous), sort_keys=True, indent=2))
