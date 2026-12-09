"""Build only the full v19 archive, retaining every shipped v18 state byte for byte."""

import argparse
import hashlib
import json
import sqlite3
import sys
import tempfile
import zipfile
from contextlib import closing
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "releases"))
from full import PACKAGES, ROLES, SEEDS, build

PRIOR = "59dd4031b94b2f0490a4acfdc5412e5dd13728b0a5cb499432d50d4547d73951"


def inherited():
    prior = PACKAGES / "NeuroMod2-v18.0.0-full.zip"
    if hashlib.sha256(prior.read_bytes()).hexdigest() != PRIOR:
        raise ValueError("unexpected v18 release")
    stages = {role: i for i, roles in enumerate(ROLES[:18], start=1) for role in roles}
    with tempfile.TemporaryDirectory() as temp, zipfile.ZipFile(prior) as archive:
        sql = Path(temp) / "prior.sqlite"
        sql.write_bytes(archive.read(prior.stem + "/model.sqlite"))
        with closing(
            sqlite3.connect(sql.as_uri() + "?mode=ro&immutable=1", uri=True)
        ) as db:
            entries = db.execute(
                "SELECT seed,role,data,sha256 FROM states ORDER BY seed,role"
            )
            for seed, role, data, sha in entries:
                normalized = json.dumps(
                    json.loads(data),
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode()
                if normalized != data or hashlib.sha256(data).hexdigest() != sha:
                    raise ValueError(f"unreproducible inherited state {seed}/{role}")
                yield stages[role], seed, role, json.loads(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("states", type=Path, help="JSONL from bench.py --states")
    args = p.parse_args()
    new = [json.loads(line) for line in args.states.read_text().splitlines()]
    expected = {(19, seed, role) for seed in SEEDS for role in ROLES[18]}
    if len(new) != len(expected) or {tuple(row[:3]) for row in new} != expected:
        raise ValueError("incomplete v19 checkpoints")
    print(build(19, [*inherited(), *new]))


if __name__ == "__main__":
    main()
