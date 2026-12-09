"""Build only the full v12 archive, retaining every shipped v11 state byte for byte."""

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

PRIOR = "4b6d99fca0a106c5bf8569abfc350acb64e4b2dc10b655cb946bfe31d8b7741e"


def inherited():
    prior = PACKAGES / "NeuroMod2-v11.0.0-full.zip"
    if hashlib.sha256(prior.read_bytes()).hexdigest() != PRIOR:
        raise ValueError("unexpected v11 release")
    stages = {role: i for i, roles in enumerate(ROLES[:11], start=1) for role in roles}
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
    expected = {(12, seed, role) for seed in SEEDS for role in ROLES[11]}
    if len(new) != len(expected) or {tuple(row[:3]) for row in new} != expected:
        raise ValueError("incomplete v12 checkpoints")
    print(build(12, [*inherited(), *new]))


if __name__ == "__main__":
    main()
