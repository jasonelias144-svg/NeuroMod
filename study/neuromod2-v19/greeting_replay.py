"""Replay a stored greeting with standard Python and the two SQLite thresholds."""

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

ROLES = {
    "entry": "presence.entry",
    "coarse": "greeting.coarse",
    "adapted": "greeting.return",
}


def replay(path, seed, trial, stage):
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:

        def read(k):
            data, checksum = db.execute(
                "SELECT data,sha256 FROM states WHERE seed=? AND role=?", (seed, k)
            ).fetchone()
            if hashlib.sha256(data).hexdigest() != checksum:
                raise ValueError("Invalid checkpoint")
            return json.loads(data)

        event = [t for t in read("greeting.trials") if t["phase"] == "return"][trial]
        time_min, radius = read(ROLES[stage])
    choice = (
        "quiet"
        if event["slack"] < time_min
        else ("chime" if event["distance"] <= radius else "wave")
    )
    return dict(
        stage=stage,
        weights=[time_min, radius],
        trial=trial,
        distance_m=event["distance"],
        time_left_ms=event["slack"],
        predicted=choice,
        recorded_at_stage=event[stage],
        executed=event["action"],
        world_preference=event["ideal"],
        rendered_peak=event["peak"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--database", type=Path, default=Path(__file__).with_name("model.sqlite")
    )
    p.add_argument("--seed", choices=(7, 19, 36, 42, 99), type=int, default=7)
    p.add_argument("--trial", choices=range(80), metavar="0..79", type=int, default=0)
    p.add_argument("--stage", choices=ROLES, default="adapted")
    a = p.parse_args()
    print(json.dumps(replay(a.database, a.seed, a.trial, a.stage), indent=2))
