"""Inspect one held-out measured pair and reclassify it from the stored threshold."""

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3


def replay(database, seed, pair):
    with closing(
        sqlite3.connect(database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:

        def get(role):
            raw, sha = db.execute(
                "SELECT data,sha256 FROM states WHERE seed=? AND role=?", (seed, role)
            ).fetchone()
            if hashlib.sha256(raw).hexdigest() != sha:
                raise ValueError("Changed SQLite state: " + role)
            return json.loads(raw)

        threshold = get("resonance.reader")["threshold"]
        trials = get("resonance.trials")
    if not 0 <= pair < len(trials):
        raise ValueError("Pair index outside stored trials")
    row = trials[pair]
    bands = dict(row["bands"])
    bands["center_mean"] = [
        (a + b) / 2 for a, b in zip(bands["center"], bands["repeat_center"])
    ]
    predictions = {
        name: [v > threshold for v in values] for name, values in bands.items()
    }
    if predictions != row["decisions"]:
        raise ValueError("Archived decisions differ from replay")
    return {
        "seed": seed,
        "pair": pair,
        "frequency_hz": row["setting"]["frequency"],
        "columns": ["quarter_wave", "half_wave"],
        "threshold": threshold,
        "amplitudes": bands,
        "predicted_half_wave": predictions,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--database", type=Path, default=Path(__file__).with_name("model.sqlite")
    )
    p.add_argument("--seed", type=int, choices=(7, 19, 36, 42, 99), default=7)
    p.add_argument("--pair", type=int, default=1)
    a = p.parse_args()
    print(json.dumps(replay(a.database, a.seed, a.pair), indent=2))
