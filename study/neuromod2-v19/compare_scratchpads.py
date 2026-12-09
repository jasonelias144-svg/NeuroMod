"""Write the same native trial data to separate original and native runtime databases."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory

from neuromod2 import Memory


def compare(folder):
    original = folder / "NeuroMod-v19.0.0.zip"
    sys.path.insert(0, str(original))
    from sqlite_memory import SQLiteScratchpad

    with closing(
        sqlite3.connect(
            (folder / "model.sqlite").resolve().as_uri() + "?mode=ro&immutable=1",
            uri=True,
        )
    ) as release:
        rows = release.execute(
            "SELECT seed,data FROM states WHERE role='greeting.trials' ORDER BY seed"
        ).fetchall()
    with TemporaryDirectory() as tmp:
        a, b = (Path(tmp) / name for name in ("original.sqlite", "native.sqlite"))
        n = 0
        with closing(SQLiteScratchpad(str(a))) as original_memory, Memory(b) as native:
            for seed, blob in rows:
                for i, trial in enumerate(json.loads(blob)):
                    ref, key = f"greeting-{seed}", str(i)
                    original_memory.write(ref, key, trial)
                    native.put(ref, key, trial)
                    n += 1

        def read(path):
            with closing(
                sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
            ) as db:
                return db.execute(
                    "SELECT ref,key,CAST(value_json AS BLOB) FROM scratchpad ORDER BY ref,key"
                ).fetchall()

        left, right = read(a), read(b)
        if n != 720 or len(left) != n or left != right:
            raise ValueError("Scratchpad rows differ")
    return {
        "paired_trial_records": n,
        "identical_serialized_rows": len(left),
        "inputs": "same generated ordinary greeting decisions (diagnostic probes excluded) supplied to both writers",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path(__file__).resolve().parent)
    print(json.dumps(compare(parser.parse_args().folder)))
