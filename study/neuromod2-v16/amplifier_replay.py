"""Read explicit SQLite weights and predict a voltage using only standard Python."""

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3


def predict(state, x):
    bias, slope, *gains = state["coefficients"]
    if len(state["knots"]) != len(gains):
        raise ValueError("Malformed amplifier")
    return (
        bias
        + slope * x
        + sum(gain * max(0, x - knot) for knot, gain in zip(state["knots"], gains))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=(7, 19, 36, 42, 99), default=7)
    p.add_argument("--x", type=float, default=0.5)
    p.add_argument(
        "--database", type=Path, default=Path(__file__).with_name("model.sqlite")
    )
    a = p.parse_args()
    with closing(
        sqlite3.connect(
            a.database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True
        )
    ) as db:
        raw, checksum = db.execute(
            "SELECT data,sha256 FROM states WHERE role='systems.amplifier' AND seed=?",
            (a.seed,),
        ).fetchone()
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError("Weight checksum mismatch")
    state = json.loads(raw)
    print(
        json.dumps(
            {
                "input": a.x,
                "output": predict(state, a.x),
                "hidden_width": len(state["knots"]),
                "weights": state,
            }
        )
    )
