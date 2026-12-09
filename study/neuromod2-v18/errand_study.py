"""Practice and replay this edition's Wayfarer route choices with paired frozen controls."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from itertools import combinations
import json
from pathlib import Path
import random
import sqlite3
import subprocess
import tempfile

from neuromod2.errands import RouteCost

HERE = Path(__file__).resolve().parent
SEEDS = (7, 19, 36, 42, 99)
COST_OF_MISSED_STOP = 2.5
PIN = "b52df02f87ffb42d9ca84b15e22090d98b1ad819"
RECEIPTS = HERE / "walk-receipts.jsonl"


def menus(edges):
    neighbors = defaultdict(set)
    for a, b in edges:
        neighbors[a].add(b)
        neighbors[b].add(a)

    def paths(path, end):
        if path[-1] == end:
            yield path
            return
        for node in sorted(neighbors[path[-1]].difference(path)):
            yield from paths([*path, node], end)

    sets = {"practice": defaultdict(list), "return": defaultdict(list)}
    for a, b in combinations(sorted(neighbors), 2):
        pool = sets["return" if "library" in (a, b) else "practice"]
        options = list(paths([a], b))
        for short in options:
            for long in options:
                gap = len(long) - len(short)
                if gap not in (1, 2, 3):
                    continue
                for stop in sorted(set(long[1:-1]) - set(short)):
                    pool[gap].append((short, long, stop))
    return sets


def lesson_deck(pool, seed, rounds):
    rng = random.Random(seed)
    # Each pair supplies an ordinary trip and the same menu with an optional errand.
    deck = []
    for _ in range(rounds):
        for gap in (1, 2, 3):
            short, long, stop = rng.choice(pool[gap])
            options = [short, long]
            if rng.randrange(2):
                options = [p[::-1] for p in options]
            if rng.randrange(2):
                options.reverse()
            deck.extend([(options, None), (options, stop)])
    rng.shuffle(deck)
    return deck


def cost(route, stop):
    return (
        len(route)
        - 1
        + COST_OF_MISSED_STOP * int(stop is not None and stop not in route)
    )


class World:
    def __init__(self, root, receipts, store):
        self.worker = None
        self.file = None
        self.db = None
        if root:
            if not store or store.exists() or receipts.exists():
                raise ValueError(
                    "Live runs need fresh receipts and fresh SQLite storage"
                )
            self.worker = subprocess.Popen(
                ["node", str(HERE / "walk.mjs"), str(root)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            self.map = json.loads(self.worker.stdout.readline())
            self.file = receipts.open("x")
            self.file.write(json.dumps(self.map) + "\n")
            self.db = sqlite3.connect(store)
            self.db.execute(
                "CREATE TABLE walks(seed INTEGER,phase TEXT,trial INTEGER,response TEXT,PRIMARY KEY(seed,phase,trial))"
            )
        else:
            self.file = receipts.open()
            self.map = json.loads(self.file.readline())
        if self.map["pin"] != PIN:
            raise ValueError("Wrong world revision")

    def walk(self, key, route):
        if self.worker:
            self.worker.stdin.write(json.dumps({"route": route}) + "\n")
            self.worker.stdin.flush()
            walk = json.loads(self.worker.stdout.readline())
            with self.db:
                self.db.execute(
                    "INSERT INTO walks VALUES(?,?,?,?)", (*key, json.dumps(walk))
                )
            row = self.db.execute(
                "SELECT response FROM walks WHERE seed=? AND phase=? AND trial=?", key
            ).fetchone()
            assert json.loads(row[0]) == walk
            self.file.write(json.dumps([key, walk]) + "\n")
        else:
            saved, walk = json.loads(self.file.readline())
            if saved != list(key):
                raise ValueError("Receipt belongs to a different trial")
        if (
            walk["arrivals"] != route
            or walk["revisions"] != list(range(1, len(route) + 1))
            or walk["elapsed_ms"] <= 0
        ):
            raise ValueError("World traversal did not match the model choice")
        return walk

    def finish(self):
        if self.worker:
            self.worker.stdin.close()
            if self.worker.wait() != 0:
                raise RuntimeError("World adapter failed")
            self.db.close()
        elif self.file.readline():
            raise ValueError("Unconsumed movement receipts")
        self.file.close()


def persist(db, key, model):
    db.execute(
        "INSERT INTO checkpoints VALUES(?,?)", (key, json.dumps(model.snapshot()))
    )
    db.commit()
    return RouteCost(
        json.loads(
            db.execute("SELECT weights FROM checkpoints WHERE id=?", (key,)).fetchone()[
                0
            ]
        )
    )


def run(seed, source, world, db):
    entry = persist(db, str(seed) + "-entry", RouteCost(source))
    model = RouteCost(entry.snapshot())
    pools = menus(world.map["edges"])
    logs = []
    results = {}
    for phase, rounds in (("practice", 16), ("return", 16)):
        if phase == "return":
            model = persist(db, str(seed) + "-adapted", model)
        scores = defaultdict(Counter)
        for i, (options, stop) in enumerate(
            lesson_deck(
                pools[phase], seed + (18000 if phase == "return" else 0), rounds
            )
        ):
            selected = model.choose(options, stop)
            base = entry.choose(options, stop)
            receipt = world.walk((seed, phase, i), options[selected])
            observed = cost(receipt["arrivals"], stop)
            optimum = min(cost(p, stop) for p in options)
            gap = abs(len(options[0]) - len(options[1]))
            kind = f"stop_plus_{gap}" if stop else "direct"
            scores[kind].update(
                n=1,
                adapted=int(observed == optimum),
                entry=int(cost(options[base], stop) == optimum),
            )
            logs.append(
                dict(
                    phase=phase,
                    trial=i,
                    options=options,
                    stop=stop,
                    choice=selected,
                    entry=base,
                    observed=observed,
                    arrivals=receipt["arrivals"],
                    hops=len(receipt["arrivals"]) - 1,
                )
            )
            if phase == "practice":
                model.train_cost(
                    model.features(receipt["arrivals"], stop), observed, rate=0.4
                )
        results[phase] = dict(scores)
    return {
        "errand.return": model.snapshot(),
        "errand.walks": logs,
        "errand.results": results,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--world", type=Path)
    p.add_argument("--store", type=Path)
    p.add_argument("--receipts", type=Path, default=RECEIPTS)
    p.add_argument("--first", type=Path)
    p.add_argument("--database", type=Path, default=HERE / "model.sqlite")
    p.add_argument("--states", type=Path)
    args = p.parse_args()
    if args.first:
        entry = {
            s: v
            for _, s, k, v in map(json.loads, args.first.read_text().splitlines())
            if k == "plaza.entry"
        }
    else:
        with closing(
            sqlite3.connect(
                args.database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True
            )
        ) as db:
            entry = {
                s: json.loads(data)
                for s, data in db.execute(
                    "SELECT seed,data FROM states WHERE role='plaza.entry'"
                )
            }
    world = World(args.world, args.receipts, args.store)
    records = []
    with (
        tempfile.TemporaryDirectory() as temp,
        closing(sqlite3.connect(Path(temp) / "checkpoints.sqlite")) as db,
    ):
        db.execute("CREATE TABLE checkpoints(id TEXT PRIMARY KEY,weights TEXT)")
        for seed in SEEDS:
            states = run(seed, entry[seed], world, db)
            records.extend([18, seed, k, v] for k, v in states.items())
            print(
                json.dumps(
                    {
                        "seed": seed,
                        "entry": entry[seed],
                        "weights": states["errand.return"],
                        "results": states["errand.results"],
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    world.finish()
    if args.states:
        args.states.write_text("".join(json.dumps(row) + "\n" for row in records))


if __name__ == "__main__":
    main()
