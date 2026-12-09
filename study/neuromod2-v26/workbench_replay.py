"""Independently verify the actual circuit tables, actions, fitted weights and receipts offline."""

import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

HERE = Path(__file__).resolve().parent
EMPTY = {"gates": 0, "outputs": [0, 0, 1, 1]}


def table(gates):
    result = []
    for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)):
        wires = {"A": a, "B": b, "0": 0, "1": 1}
        value = a
        for i, (op, x, *rest) in enumerate(gates, 1):
            left = wires[x]
            if op == "NOT":
                value = 1 - left
            else:
                right = wires[rest[0]]
                value = {"XOR": left ^ right, "AND": left & right, "OR": left | right}[
                    op
                ]
            wires["G" + str(i)] = value
        result.append(value)
    return {"gates": len(gates), "outputs": result}


def replay(folder):
    totals = Counter()
    with (
        closing(
            sqlite3.connect(
                (folder / "model.sqlite").as_uri() + "?mode=ro&immutable=1", uri=True
            )
        ) as db,
        (folder / "workbench-receipts.jsonl").open() as tape,
    ):

        def get(seed, role):
            data, digest = db.execute(
                "SELECT data,sha256 FROM states WHERE seed=? AND role=?", (seed, role)
            ).fetchone()
            assert hashlib.sha256(data).hexdigest() == digest
            return json.loads(data)

        assert json.loads(next(tape)) == {
            "pin": "b52df02f87ffb42d9ca84b15e22090d98b1ad819"
        }
        for seed in (7, 19, 36, 42, 99):
            entry = get(seed, "coder.entry")
            grown = get(seed, "bench.grown")
            assert entry["director"] == grown["director"] == get(seed, "exchange.grown")
            trials = get(seed, "bench.trials")
            prior_inputs = []
            counts = {}
            for stage in ("before", "demos", "after", "live"):
                correct = 0
                for i, r in enumerate(trials[stage]):
                    req, saw = json.loads(next(tape))
                    act, final = json.loads(next(tape))
                    assert (
                        req["id"] == act["id"] == r["id"]
                        and req["op"] == "trial"
                        and act["op"] == "decide"
                    )
                    if stage == "before":
                        prior_inputs.append([req["gates"], r["target"], r["budget"]])
                    elif stage == "after":
                        assert prior_inputs[i] == [
                            req["gates"],
                            r["target"],
                            r["budget"],
                        ]
                    assert table(req["gates"]) == saw == r["shadow"]
                    limits = (entry if stage in ("before", "demos") else grown)[
                        "checks"
                    ]["minimums"]
                    misses = sum(
                        x != y for x, y in zip(saw["outputs"], r["target"], strict=True)
                    )
                    spare = r["budget"] - saw["gates"]
                    keep = -misses >= limits["agreement"] and (
                        "spare" not in limits or spare >= limits["spare"]
                    )
                    assert r["expected"] == (misses == 0 and spare >= 0)
                    assert r["keep"] == act["keep"] == keep and final == r["final"] == (
                        saw if keep else EMPTY
                    )
                    assert r["path"] == (["order3", "order2", "order1"] if keep else [])
                    correct += r["expected"] == keep
                counts[stage] = correct
            observed = [
                (r["budget"] - r["shadow"]["gates"], r["expected"])
                for r in trials["demos"]
            ]

            def threshold(data):
                return (
                    max(x for x, ok in data if not ok) + min(x for x, ok in data if ok)
                ) / 2

            assert entry["checks"]["minimums"] == {
                "agreement": threshold(get(seed, "coder.lessons"))
            }
            assert grown["checks"]["minimums"] == {
                **entry["checks"]["minimums"],
                "spare": threshold(observed),
            }
            stats = get(seed, "bench.scores")
            assert all(stats[k] == counts[k] for k in ("before", "after"))
            assert stats["accepted"] == sum(r["keep"] for r in trials["after"])
            totals.update(
                {k: stats[k] for k in ("before", "after", "trials", "accepted")}
            )
        assert not tape.readline()
    return dict(totals)


if __name__ == "__main__":
    print(json.dumps(replay(HERE), sort_keys=True))
