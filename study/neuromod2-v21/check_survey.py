"""Independently reconstruct the rotated map, replay the receipts and score every return."""

import json
import math
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path


def audit(store, receipts, states):
    with closing(
        sqlite3.connect(store.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        observations = {
            k: (json.loads(q), json.loads(r))
            for k, q, r in db.execute("SELECT * FROM journeys")
        }
    with receipts.open() as source:
        header = json.loads(next(source))
        ordered = [json.loads(line) for line in source]
    assert (
        len(ordered) == len(observations)
        and {k: (q, r) for k, q, r in ordered} == observations
    )
    paths = {(a, b): [complex(*u), complex(*v)] for a, b, u, v in header["edges"]}
    paths.update({(b, a): [-v, -u] for (a, b), (u, v) in list(paths.items())})
    scores = defaultdict(Counter)
    cases = {}
    worst = Counter()
    seen = set()
    phases = Counter()
    for _, seed, role, payload in map(json.loads, states.read_text().splitlines()):
        if role == "survey.trials":
            for t in payload:
                key = t["key"]
                assert key not in seen
                seen.add(key)
                q, r = observations[key]
                assert (q, r) == (t["request"], t["response"])
                assert (
                    r["at"] == q["to"]
                    and r["signal"] == "chime"
                    and r["revision"] == 3 + int(q["survey"] is not None)
                )
                legs = (
                    paths[q["from"], q["to"]]
                    if q["survey"] is None
                    else [-complex(*q["survey"]) / 2] * 2
                )
                rotation = complex(math.cos(t["angle"]), math.sin(t["angle"]))
                assert all(
                    abs(z * rotation - complex(*v)) < 1e-8
                    for z, v in zip(legs, t["segments"], strict=True)
                )
                phases[t["phase"]] += 1
                if t["phase"] == "return":
                    case = key.rsplit("/", 1)[0]
                    match = (
                        q["from"],
                        q["to"],
                        q["form"],
                        q["survey"],
                        q["now"],
                        q["beat"],
                        t["angle"],
                    )
                    assert cases.setdefault(case, match) == match
                    err = abs(r["arrival"] - q["beat"])
                    scores[seed, t["stage"]][q["form"]] += int(err <= 150)
                    if t["stage"] == "mapped":
                        worst[q["form"]] = max(worst[q["form"]], err)
        if role == "survey.scores":
            for stage, by_form in payload["on_time"].items():
                assert scores[seed, stage] == by_form
    assert (
        seen == observations.keys()
        and len(cases) == 240
        and phases == {"practice": 20, "return": 720}
    )
    return dict(
        pin=header["pin"],
        phases=phases,
        matched_cases=len(cases),
        mapped_max_absolute_ms=worst,
        on_time={
            k: sum(c.total() for (_, s), c in scores.items() if k == s)
            for k in ("entry", "paced", "mapped")
        },
    )


if __name__ == "__main__":
    print(json.dumps(audit(*map(Path, sys.argv[1:])), sort_keys=True))
