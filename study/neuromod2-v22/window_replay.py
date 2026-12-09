"""Replay both residents' decisions from the shipped SQLite file using only the standard library."""

import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path


def replay(db, seed):
    def load(role):
        blob, h = db.execute(
            "SELECT data,sha256 FROM states WHERE seed=? AND role=?", (seed, role)
        ).fetchone()
        if hashlib.sha256(blob).hexdigest() != h:
            raise ValueError(role)
        return json.loads(blob)

    models = {"entry": load("buffer.entry"), "adapted": load("window.adapted")}
    correct = {"entry": 0, "adapted": 0}
    played = 0
    for t in load("window.trials"):
        if t["phase"] != "return":
            continue
        state = models[t["stage"]]
        ix = ("circle", "ensemble").index(t["room"])
        w0, w1 = state["base"]
        pace = w1 + state["room_adjustment"][ix]
        decision = max(
            (
                n
                for n in t["options"]
                if w0 * t["wait"] + pace * n <= t["window"] + 1e-8
            ),
            default=0,
        )
        reference = t["one_beat_reference"]
        seconds = reference["end"] - reference["wait"]
        best = max(
            (n for n in t["options"] if t["wait"] + seconds * n <= t["window"] + 1e-8),
            default=0,
        )
        if decision != t["beats"] or best != t["best"]:
            raise ValueError("Choice mismatch")
        if decision:
            ack = t["receipt"]
            if (
                ack["heard"] != decision
                or ack["status"] != 201
                or abs(ack["end"] - t["wait"] - seconds * decision) > 1e-8
            ):
                raise ValueError("Unconfirmed timing")
            played += 1
        elif t["receipt"] is not None:
            raise ValueError("Unexpected play")
        correct[t["stage"]] += int(decision == best)
    recorded = load("window.scores")["longest_fitting"]
    if any(recorded[k] != [n, 40] for k, n in correct.items()):
        raise ValueError("Scores")
    return {"seed": seed, "correct": correct, "confirmed_phrases": played}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--database", type=Path, default=Path(__file__).with_name("model.sqlite")
    )
    args = p.parse_args()
    with closing(
        sqlite3.connect(
            args.database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True
        )
    ) as db:
        for seed in (7, 19, 36, 42, 99):
            print(json.dumps(replay(db, seed)))
