"""Read a paired lantern trial and recalculate both predictions in standard Python."""

import argparse
import hashlib
import json
from contextlib import closing
from pathlib import Path
import sqlite3


def estimate(model, path):
    bits = [-1] * len(model["thresholds"])
    for x in path:
        for j, (up, down) in enumerate(model["thresholds"]):
            if x >= up - 1e-12:
                bits[j] = 1
            elif x <= down + 1e-12:
                bits[j] = -1
    x = path[-1]
    return {
        name: sum(a * b for a, b in zip(model[name], features))
        for name, features in [
            ("history", [1.0, x, *bits]),
            ("dial", [1.0, x, x * x, x**3]),
        ]
    }


def replay(database, seed, pair):
    with closing(
        sqlite3.connect(database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:

        def state(role):
            data, digest = db.execute(
                "SELECT data,sha256 FROM states WHERE seed=? AND role=?", (seed, role)
            ).fetchone()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(role)
            return json.loads(data)

        model = state("patterns.lantern")
        rows = state("patterns.trials")
        if not 0 <= pair < len(rows):
            raise ValueError("Pair index outside stored trials")
        trial = rows[pair]
    for branch in trial.values():
        for observation in branch.values():
            for name, value in estimate(model, observation["path"]).items():
                if abs(observation[name] - value) > 1e-12:
                    raise ValueError("Stored prediction disagrees with weights")
                observation[name] = value
    return trial


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--database", type=Path, default=Path(__file__).with_name("model.sqlite")
    )
    p.add_argument("--seed", type=int, choices=(7, 19, 36, 42, 99), default=7)
    p.add_argument("--pair", type=int, default=0)
    a = p.parse_args()
    print(json.dumps(replay(a.database, a.seed, a.pair), indent=2))
