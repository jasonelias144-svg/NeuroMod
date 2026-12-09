"""Verify both exchange policies directly from SQLite and the archived market receipts."""

import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS = (7, 19, 36, 42, 99)


def replay(folder):
    with (
        closing(
            sqlite3.connect(
                (folder / "model.sqlite").as_uri() + "?mode=ro&immutable=1", uri=True
            )
        ) as db,
        (folder / "exchange-receipts.jsonl").open() as tape,
    ):

        def load(seed, role):
            blob, expected = db.execute(
                "SELECT data,sha256 FROM states WHERE seed=? AND role=?", (seed, role)
            ).fetchone()
            assert hashlib.sha256(blob).hexdigest() == expected
            return json.loads(blob)

        def trial(model, purpose, trace=None):
            start, inventory = json.loads(next(tape))
            take, outcome = json.loads(next(tape))
            assert (
                start["id"] == take["id"]
                and start["op"] == "open"
                and take["op"] == "collect"
            )
            assert inventory == [
                {k: o[k] for k in ("key", "kind", "mode")} for o in start["offers"]
            ]
            seats = take["seats"]
            accepted = []
            for o in start["offers"]:
                features = {
                    "gain": 100 * int(o["kind"] == purpose),
                    "intact": 1,
                    "in_budget": 1,
                }
                limits = model["gate"]["minimums"]
                ok = all(
                    features[k] >= v
                    for k, v in limits.items()
                    if k not in model["gate"]["scopes"]
                )
                if ok and (
                    seats == 1
                    or not model["capacity"]
                    or model["capacity"].get(o["mode"], 0) >= seats
                ):
                    accepted.append(o)
            chosen = max(
                accepted, key=lambda o: o["merit"] * model["rank"], default=None
            )
            key = chosen["key"] if chosen else None
            assert take["key"] == key
            shelves = []
            for i in range(seats):
                shelf = []
                if chosen and chosen["mode"] == "copies":
                    shelf = [{"id": take["id"] + "-edition-" + str(i), "original": key}]
                elif chosen and i == 0:
                    shelf = [{"id": key, "original": None}]
                shelves.append(shelf)
            assert outcome["shelves"] == shelves
            deliveries = sum(bool(s) for s in shelves)
            if trace is not None:
                viable = [
                    o
                    for o in start["offers"]
                    if o["kind"] == purpose and (seats == 1 or o["mode"] == "copies")
                ]
                ideal = max(viable, key=lambda o: o["merit"])["key"] if viable else None
                assert trace == {
                    "id": take["id"],
                    "purpose": purpose,
                    "seats": seats,
                    "key": key,
                    "expected": ideal,
                    "received": deliveries,
                    "correct": key == ideal and deliveries == (seats if viable else 0),
                    "path": ["order3", "order2", "order1"] if chosen else [],
                }
            return start["offers"], deliveries

        assert json.loads(next(tape)) == {
            "pin": "b52df02f87ffb42d9ca84b15e22090d98b1ad819"
        }
        counts = Counter()
        for seed in SEEDS:
            entry = load(seed, "director.entry")
            grown = load(seed, "exchange.grown")
            assert entry["gate"] == grown["gate"] == load(seed, "yard.grown")
            pairs = load(seed, "director.lessons")
            assert (
                entry["rank"]
                == grown["rank"]
                == sum(x * y for x, y in pairs) / sum(x * x for x, _ in pairs)
            )
            traces = load(seed, "exchange.trials")
            pre = [trial(entry, row["purpose"], row)[0] for row in traces["before"]]
            demo = []
            for i in range(4):
                offer, delivered = trial(entry, "writing")
                demo.append([offer[0]["mode"], delivered])
            assert demo == traces["practice"]
            measured = {
                mode: sum(n for k, n in demo if k == mode)
                / sum(k == mode for k, _ in demo)
                for mode, _ in demo
            }
            assert not entry["capacity"] and grown["capacity"] == measured
            post = [trial(grown, row["purpose"], row)[0] for row in traces["after"]]
            assert pre == post
            stats = load(seed, "exchange.scores")
            after = traces["after"]
            assert stats["trials"] == len(after) == len(pre)
            for label in ("before", "after"):
                assert stats[label] == sum(t["correct"] for t in traces[label])
            assert stats["declined_after"] == sum(t["key"] is None for t in after)
            assert stats["fulfilled_after"] == sum(
                t["seats"] == t["received"] for t in after
            )
            assert stats["solo_after"] == sum(
                t["seats"] == 1 and t["correct"] for t in after
            )
            assert stats["retained"] == len(load(seed, "director.holdout"))
            counts.update({k: v for k, v in stats.items() if k != "seed"})
        assert not tape.readline()
        return dict(counts)


if __name__ == "__main__":
    print(json.dumps(replay(HERE), sort_keys=True))
