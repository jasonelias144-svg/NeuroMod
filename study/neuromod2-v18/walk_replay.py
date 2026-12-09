"""Compare two routes with the frozen entry or adapted SQLite weights offline."""

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3


def predict(database, seed, trial, entry=False):
    with closing(
        sqlite3.connect(database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:

        def read(role):
            data, checksum = db.execute(
                "SELECT data,sha256 FROM states WHERE seed=? AND role=?", (seed, role)
            ).fetchone()
            if hashlib.sha256(data).hexdigest() != checksum:
                raise ValueError("Checkpoint checksum mismatch")
            return json.loads(data)

        w = read("plaza.entry" if entry else "errand.return")
        returns = [x for x in read("errand.walks") if x["phase"] == "return"]
    event = returns[trial]
    stop = event["stop"]
    options = event["options"]
    costs = [
        w[0] * (len(p) - 1) + w[1] * int(stop is not None and stop not in p)
        for p in options
    ]
    return dict(
        stop=stop,
        options=options,
        costs=costs,
        choice=costs.index(min(costs)),
        walked=event["arrivals"],
        weights=w,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--database", type=Path, default=Path(__file__).with_name("model.sqlite")
    )
    p.add_argument("--seed", type=int, choices=(7, 19, 36, 42, 99), default=7)
    p.add_argument("--trial", type=int, choices=range(96), metavar="0..95", default=0)
    p.add_argument("--entry", action="store_true")
    a = p.parse_args()
    print(json.dumps(predict(a.database, a.seed, a.trial, a.entry), indent=2))
