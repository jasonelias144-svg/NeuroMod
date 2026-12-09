"""Independently reconcile the SQLite observations, movement-engine receipts and decisions."""

import argparse
from collections import Counter
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3


def check(store, receipts, states):
    phases = Counter()
    outcomes = Counter()
    expected = {}
    for _, seed, k, payload in map(json.loads, states.read_text().splitlines()):
        if k == "greeting.trials":
            for trial in payload:
                expected[seed, trial["phase"], trial["trial"]] = trial
        if k == "greeting.probes":
            for i, probe in enumerate(payload):
                assert probe["distance"] == sum(probe["before_cm"]) // 2 / 100
                expected[seed, "probe", i] = probe
    with receipts.open() as f:
        header = json.loads(next(f))
        rows = [json.loads(line) for line in f]
    exported = {tuple(k): (q, r) for k, q, r in rows}
    with closing(
        sqlite3.connect(store.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        live = {
            (s, p, i): (json.loads(q), json.loads(r))
            for s, p, i, q, r in db.execute("SELECT * FROM greetings")
        }
    assert (
        live == exported and len(rows) == len(live) and live.keys() == expected.keys()
    )
    for key, (q, r) in live.items():
        t = expected[key]
        assert (
            math.hypot(r["x"], r["z"]) == t["distance"]
            and r["slack"] == q["slack"] == t["slack"]
        )
        assert (
            r["active"] == t["active"]
            and q["action"] == t["action"]
            and t["peak"] == r["peak"]
        )
        assert r["revision"] == (1 if q["action"] == "quiet" else 2)
        assert r["peak"] == (r["probePeak"] if q["action"] == "chime" else 0)
        assert r["gesture"] == (None if q["action"] == "quiet" else q["action"])
        ideal = "quiet" if not r["active"] else ("chime" if r["probePeak"] else "wave")
        assert ideal == t["ideal"]
        phases[key[1]] += 1
        if key[1] == "return":
            for stage in ("entry", "coarse", "adapted"):
                outcomes[stage] += int(t[stage] == ideal)
    assert phases["return"] == 400 and phases["practice"] == 320
    return dict(
        phases=phases,
        matched_turns=len(rows),
        return_correct=outcomes,
        source=header["pin"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("store", "receipts", "states"):
        p.add_argument(k, type=Path)
    print(json.dumps(check(**vars(p.parse_args())), sort_keys=True))
