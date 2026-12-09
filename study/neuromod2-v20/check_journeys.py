"""Read back the separate store, reconcile all actions, and independently score each condition."""

from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys


def audit(dbpath, receipts, states):
    with closing(
        sqlite3.connect(dbpath.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        observed = {
            k: (json.loads(q), json.loads(r))
            for k, q, r in db.execute("SELECT * FROM journeys")
        }
    with receipts.open() as f:
        pin = json.loads(next(f))["pin"]
        rows = [json.loads(line) for line in f]
    assert len(rows) == len(observed) and {k: (q, r) for k, q, r in rows} == observed
    scores = defaultdict(Counter)
    counts = Counter()
    absolute = defaultdict(list)
    seen = set()
    for _, seed, role, payload in map(json.loads, states.read_text().splitlines()):
        if role == "rendezvous.trials":
            for trip in payload:
                k = trip["key"]
                assert k not in seen
                seen.add(k)
                q, r = observed[k]
                assert (q, r) == (trip["request"], trip["response"])
                assert (
                    r["revision"] == (2 if q["form"] == "on_site" else 3)
                    and r["signal"] == "chime"
                )
                assert r["at"] == ("library" if q["from"] == "center" else "center")
                counts[trip["phase"]] += 1
                if trip["phase"] == "return":
                    error = r["arrival"] - q["beat"]
                    scores[seed, trip["stage"]][q["form"]] += int(abs(error) <= 150)
                    if trip["stage"] == "consolidated":
                        absolute[q["form"]].append(abs(error))
        elif role == "rendezvous.scores":
            assert all(scores[seed, stage] == v for stage, v in payload.items())
    assert seen == observed.keys() and counts == {"practice": 50, "return": 960}
    return dict(
        pin=pin,
        actions=counts,
        matched_cases=240,
        successes={
            stage: sum(c.total() for (_, s), c in scores.items() if s == stage)
            for _, stage in scores
        },
        consolidated_max_absolute_error_ms={k: max(v) for k, v in absolute.items()},
    )


if __name__ == "__main__":
    print(json.dumps(audit(*map(Path, sys.argv[1:])), sort_keys=True))
