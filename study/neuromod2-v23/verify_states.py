"""Check the freshly trained v23 and prior v22 records against the released v23 database."""

import json
import sqlite3
import sys
import tempfile
import zipfile
from contextlib import closing
from pathlib import Path

from freeze import inherited, PACKAGES

current = [json.loads(x) for x in Path(sys.argv[1]).read_text().splitlines()]
expected = {(seed, role): data for _, seed, role, data in [*inherited(), *current]}
with tempfile.TemporaryDirectory() as temp:
    package = PACKAGES / "NeuroMod2-v23.0.0-full.zip"
    with zipfile.ZipFile(package) as z:
        sql = Path(z.extract(package.stem + "/model.sqlite", temp))
    with closing(
        sqlite3.connect(sql.as_uri() + "?immutable=1&mode=ro", uri=True)
    ) as db:
        actual = {
            (s, r): json.loads(data)
            for s, r, data in db.execute("SELECT seed,role,data FROM states")
        }
        assert expected == actual
print(f"{len(expected)} explicit records matched, including every inherited v22 state.")
