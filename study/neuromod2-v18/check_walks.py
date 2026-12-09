"""Read back the separate live movement store and check it against each recorded choice."""

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3


def check(store, receipts, states):
    trials = {
        (seed, t["phase"], t["trial"]): t
        for _, seed, k, v in map(json.loads, states.read_text().splitlines())
        if k == "errand.walks"
        for t in v
    }
    with receipts.open() as fp:
        atlas = json.loads(next(fp))
        rows = [json.loads(line) for line in fp]
    edges = {frozenset(pair) for pair in atlas["edges"]}
    expected = {tuple(key): receipt for key, receipt in rows}
    with closing(
        sqlite3.connect(store.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        actual = {
            (s, p, i): json.loads(r)
            for s, p, i, r in db.execute("SELECT seed,phase,trial,response FROM walks")
        }
    assert (
        actual == expected
        and actual.keys() == trials.keys()
        and len(rows) == len(expected) == 960
    )
    totals = Counter()
    heldout = set()
    training = set()
    for key, r in actual.items():
        t = trials[key]
        path = r["arrivals"]
        assert path == t["options"][t["choice"]] == t["arrivals"]
        assert all(frozenset((a, b)) in edges for a, b in zip(path, path[1:]))
        assert r["revisions"] == list(range(1, len(path) + 1)) and r["elapsed_ms"] > 0
        assert (path[0] == "library" or path[-1] == "library") == (key[1] == "return")
        (heldout if key[1] == "return" else training).add(
            tuple(sorted([path[0], path[-1]]))
        )
        totals["walks"] += 1
        totals["completed_hops"] += len(path) - 1
    assert not training.intersection(heldout)
    return dict(
        totals,
        train_endpoint_pairs=len(training),
        held_out_endpoint_pairs=len(heldout),
        source=atlas["pin"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("store", "receipts", "states"):
        p.add_argument(n, type=Path)
    print(json.dumps(check(**vars(p.parse_args())), sort_keys=True))
