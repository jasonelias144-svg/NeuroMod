"""Replay a recorded homeward departure from SQLite with standard Python."""

import argparse
import json
from pathlib import Path
import sqlite3
from contextlib import closing


def replay(database, seed, trial, stage):
    database = database.resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(database, uri=True)) as db:

        def load(role):
            return json.loads(
                db.execute(
                    "SELECT data FROM states WHERE seed=? AND role=?", (seed, role)
                ).fetchone()[0]
            )

        head = load(
            {
                "entry": "timing.entry",
                "warm": "rendezvous.warm",
                "reset": "rendezvous.warm",
                "consolidated": "rendezvous.consolidated",
            }[stage]
        )
        key = f"{seed}/return/{trial}/{stage}"
        trip = next(t for t in load("rendezvous.trials") if t["key"] == key)
    q, obs = trip["request"], trip["response"]
    index = head["contexts"].index(q["form"])
    delay = head["stable"][index] + (0 if stage == "reset" else head["fast"][index])
    predicted = max(
        0,
        round(sum(w * t for w, t in zip(head["clock"], (q["now"], q["beat"]))) - delay),
    )
    if predicted != q["wait"]:
        raise ValueError("Stored action differs from restored weights")
    return dict(
        form=q["form"],
        stage=stage,
        wait_ms=predicted,
        beat_ms=q["beat"],
        arrival_ms=obs["arrival"],
        error_ms=obs["arrival"] - q["beat"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--database", type=Path, default=Path(__file__).with_name("model.sqlite")
    )
    p.add_argument("--seed", choices=(7, 19, 36, 42, 99), type=int, default=7)
    p.add_argument("--trial", choices=range(48), type=int, default=0)
    p.add_argument(
        "--stage",
        choices=("entry", "warm", "reset", "consolidated"),
        default="consolidated",
    )
    print(json.dumps(replay(**vars(p.parse_args()))))
