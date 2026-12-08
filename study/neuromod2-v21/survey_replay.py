"""Replay one held-out route using the complete SQLite weights and standard Python."""

import argparse
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path


def replay(database, seed, trial, stage):
    with closing(
        sqlite3.connect(database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:

        def read(role):
            return json.loads(
                db.execute(
                    "SELECT data FROM states WHERE seed=? AND role=?", (seed, role)
                ).fetchone()[0]
            )

        head = read(
            {
                "entry": "metric.entry",
                "paced": "survey.paced",
                "mapped": "survey.mapped",
            }[stage]
        )
        t = next(
            v
            for v in read("survey.trials")
            if v["key"] == f"{seed}/return/{trial}/{stage}"
        )

    def length(x, y):
        a, b, c = head["metric"]
        return math.sqrt(max(0, a * x * x + b * x * y + c * y * y))

    u, v = t["segments"]
    chord = length(u[0] + v[0], u[1] + v[1])
    via = length(*u) + length(*v)
    q = t["request"]
    travel = round(
        head["ms_per_metre"][head["forms"].index(q["form"])]
        * (chord + head["bend"] * (via - chord))
    )
    wait = max(0, q["beat"] - q["now"] - travel)
    if q["wait"] != wait:
        raise ValueError("Departures disagree")
    error = t["response"]["arrival"] - q["beat"]
    return {
        "from": q["from"],
        "to": q["to"],
        "form": q["form"],
        "predicted_travel_ms": travel,
        "wait_ms": wait,
        "error_ms": error,
        "on_time": abs(error) <= 150,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--database", type=Path, default=Path(__file__).with_name("model.sqlite")
    )
    p.add_argument("--seed", type=int, choices=(7, 19, 36, 42, 99), default=7)
    p.add_argument("--trial", type=int, choices=range(48), default=0)
    p.add_argument("--stage", choices=("entry", "paced", "mapped"), default="mapped")
    print(json.dumps(replay(**vars(p.parse_args()))))
