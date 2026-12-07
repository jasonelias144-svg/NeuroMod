"""Choose the answering bar using frozen SQLite weights and standard Python."""

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3


def features(call, reply, instrument, width):
    a, b = ([(y - x) % 12 for x, y in zip(part, part[1:])] for part in (call, reply))
    denominator = max(1, len(a), len(b))
    unsigned = sum(min(x, 12 - x) == min(y, 12 - y) for x, y in zip(a, b)) / denominator
    directed = sum(x == y for x, y in zip(a, b)) / denominator
    return (
        [
            unsigned,
            directed * (instrument == "flute"),
            directed * (instrument == "pluck"),
        ]
    )[:width]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--database", type=Path, default=Path(__file__).with_name("model.sqlite")
    )
    p.add_argument("--seed", type=int, choices=(7, 19, 36, 42, 99), default=7)
    p.add_argument(
        "--trial", type=int, choices=range(144), default=143, metavar="0..143"
    )
    p.add_argument("--foundation", action="store_true")
    a = p.parse_args()
    with closing(
        sqlite3.connect(
            a.database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True
        )
    ) as db:

        def read(role):
            data, sha = db.execute(
                "SELECT data,sha256 FROM states WHERE seed=? AND role=?", (a.seed, role)
            ).fetchone()
            if hashlib.sha256(data).hexdigest() != sha:
                raise ValueError("Checkpoint differs")
            return json.loads(data)

        trial = read("commons.trials")[a.trial]
        weights = read("poetics.foundation" if a.foundation else "commons.reader")[
            "weights"
        ]
    opening = trial["call"]
    scores = [
        sum(
            w * x
            for w, x in zip(
                weights,
                features(opening["notes"], notes, opening["instrument"], len(weights)),
            )
        )
        for notes in trial["candidates"]
    ]
    print(
        json.dumps(
            {
                "phase": trial["phase"],
                "instrument": opening["instrument"],
                "opening": opening["score"],
                "posted_answer": trial["answer"]["score"],
                "posted_choice": trial["choice"],
                "predicted_choice": scores.index(max(scores)),
                "correct_when_posted": trial["correct"],
                "weights": weights,
            }
        )
    )


if __name__ == "__main__":
    main()
