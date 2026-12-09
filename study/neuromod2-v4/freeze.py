"""Build only the full v4 archive, retaining every shipped v3 state byte for byte."""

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

PRIOR = "3f98112b13c6dd16c6ad8e01fd359e2b1364ff015fb1826ef1e7367efb6fe256"


def inherited():
    prior = PACKAGES / "NeuroMod2-v3.0.0-full.zip"
    if hashlib.sha256(prior.read_bytes()).hexdigest() != PRIOR:
        raise ValueError("unexpected v3 release")
    stages = {role: i for i, roles in enumerate(ROLES[:3], start=1) for role in roles}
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
    expected = {(4, seed, role) for seed in SEEDS for role in ROLES[3]}
    if len(new) != len(expected) or {tuple(row[:3]) for row in new} != expected:
        raise ValueError("incomplete v4 checkpoints")
    print(build(4, [*inherited(), *new]))


if __name__ == "__main__":
    main()
