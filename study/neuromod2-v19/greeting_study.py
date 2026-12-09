"""Compare entry, passive practice and active sound checks on one held-out Commons return."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, closing
import json
from pathlib import Path
import random
import sqlite3
import subprocess
import tempfile

from neuromod2.greeting import Greeting

HERE = Path(__file__).resolve().parent
SEEDS = (7, 19, 36, 42, 99)
PIN = "b52df02f87ffb42d9ca84b15e22090d98b1ad819"


def serialize(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)


class Mirror:
    def __init__(self, args, stack):
        self.worker = None
        if args.world:
            if args.store is None or args.store.exists() or args.receipts.exists():
                raise ValueError("Specify fresh store and receipt paths")
            worker = subprocess.Popen(
                ["node", str(HERE / "mirror.mjs"), str(args.world)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            self.worker = worker
            stack.callback(self.shutdown)
            self.header = json.loads(worker.stdout.readline())
            self.fp = stack.enter_context(args.receipts.open("x"))
            self.fp.write(serialize(self.header) + "\n")
            self.db = stack.enter_context(closing(sqlite3.connect(args.store)))
            self.db.execute(
                "CREATE TABLE greetings(seed INTEGER,phase TEXT,turn INTEGER,request TEXT,result TEXT,PRIMARY KEY(seed,phase,turn))"
            )
        else:
            self.fp = stack.enter_context(args.receipts.open())
            self.header = json.loads(next(self.fp))
        if self.header != {"pin": PIN, "presenceMs": 120000}:
            raise ValueError("Unexpected Wayfarer source or clock")

    def shutdown(self):
        self.worker.stdin.close()
        self.worker.wait()
        self.worker.stdout.close()

    def observe(self, key, q):
        if self.worker:
            self.worker.stdin.write(serialize(q) + "\n")
            self.worker.stdin.flush()
            observed = json.loads(self.worker.stdout.readline())
            with self.db:
                self.db.execute(
                    "INSERT INTO greetings VALUES(?,?,?,?,?)",
                    (*key, serialize(q), serialize(observed)),
                )
            self.fp.write(serialize([key, q, observed]) + "\n")
        else:
            saved_key, requested, observed = json.loads(next(self.fp))
            if saved_key != list(key) or q != requested:
                raise ValueError("Replay diverged at " + str(key))
        if [observed[k] for k in ("x", "z", "slack")] != [
            q[k] for k in ("x", "z", "slack")
        ]:
            raise ValueError("World disagrees about receiver")
        if (
            observed["gesture"]
            != ({"quiet": None, "chime": "chime", "wave": "wave"}[q["action"]])
        ):
            raise ValueError("Wrong world output")
        return observed

    def finish(self):
        if self.worker:
            self.worker.stdin.close()
            if self.worker.wait() != 0:
                raise ValueError("Mirror exited with an error")
        elif self.fp.readline():
            raise ValueError("Extra world receipts")


def store_model(db, key, model):
    db.execute(
        "INSERT INTO checkpoints VALUES(?,?)", (key, serialize(model.snapshot()))
    )
    db.commit()
    return Greeting(
        json.loads(
            db.execute("SELECT data FROM checkpoints WHERE name=?", (key,)).fetchone()[
                0
            ]
        )
    )


def visit(world, key, distance, slack, axis, sign, action):
    offset = sign * distance
    q = dict(
        x=offset if axis == "x" else 0,
        z=offset if axis == "z" else 0,
        slack=slack,
        action=action,
    )
    obs = world.observe(key, q)
    ideal = "quiet" if not obs["active"] else ("chime" if obs["probePeak"] else "wave")
    return dict(
        distance=distance,
        slack=slack,
        action=action,
        ideal=ideal,
        heard=bool(obs["peak"]),
        active=obs["active"],
        peak=obs["peak"],
    )


def run(seed, source, world, db):
    entry = store_model(db, f"{seed}-entry", Greeting(source))
    learner = Greeting(entry.snapshot())
    rng = random.Random(seed)
    distances = [
        4,
        8,
        12,
        15,
        rng.choice([17.2, 17.4, 17.5]),
        rng.choice([19.0, 19.3, 19.5]),
        24,
        32,
    ]
    training = [
        (d, s, side)
        for d in distances
        for s in (-250, 0, 2000, 10000)
        for side in (-1, 1)
    ]
    rng.shuffle(training)
    sounds = []
    records = []
    for i, (distance, slack, sign) in enumerate(training):
        trial = visit(
            world,
            (seed, "practice", i),
            distance,
            slack,
            "x",
            sign,
            learner.choose(slack, distance),
        )
        if trial["active"] and trial["action"] == "chime":
            sounds.append((distance, trial["heard"]))
        records.append(dict(phase="practice", trial=i, **trial))
    learner.fit_boundary(1, sounds)
    coarse = store_model(db, f"{seed}-coarse", learner)
    probes = []
    # The next position uses only outcomes of the learner's own previous chimes.
    while True:
        lo = round(100 * max(d for d, heard in sounds if heard))
        hi = round(100 * min(d for d, heard in sounds if not heard))
        if hi - lo <= 1:
            break
        distance = ((lo + hi) // 2) / 100
        trial = visit(
            world, (seed, "probe", len(probes)), distance, 2500, "x", 1, "chime"
        )
        sounds.append((distance, trial["heard"]))
        probes.append(dict(before_cm=[lo, hi], **trial))
    learner.fit_boundary(1, sounds)
    final = store_model(db, f"{seed}-return", learner)
    # Fresh axis, delays and positions. Distances on either side of the final cm test resolution.
    test = [
        (d, s, side)
        for d in (3.25, 12.75, 17.95, 18.0, 18.0025, 18.0075, 18.15, 18.4, 19.75, 28.5)
        for s in (-1, 0, 1, 3500)
        for side in (-1, 1)
    ]
    rng.shuffle(test)
    scores = defaultdict(Counter)
    for i, (distance, slack, sign) in enumerate(test):
        choices = {
            label: model.choose(slack, distance)
            for label, model in (
                ("entry", entry),
                ("coarse", coarse),
                ("adapted", final),
            )
        }
        trial = visit(
            world, (seed, "return", i), distance, slack, "z", sign, choices["adapted"]
        )
        ideal = trial["ideal"]
        scores[ideal]["n"] += 1
        for name, act in choices.items():
            scores[ideal][name] += int(act == ideal)
        records.append(dict(phase="return", trial=i, **choices, **trial))
    return {
        "greeting.coarse": coarse.snapshot(),
        "greeting.return": final.snapshot(),
        "greeting.trials": records,
        "greeting.probes": probes,
        "greeting.results": dict(scores),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--world", type=Path)
    p.add_argument("--store", type=Path)
    p.add_argument("--receipts", type=Path, default=HERE / "mirror-receipts.jsonl")
    p.add_argument("--database", type=Path, default=HERE / "model.sqlite")
    p.add_argument("--first", type=Path)
    p.add_argument("--states", type=Path)
    args = p.parse_args()
    if args.first:
        starts = {
            s: d
            for _, s, k, d in map(json.loads, args.first.read_text().splitlines())
            if k == "presence.entry"
        }
    else:
        with closing(
            sqlite3.connect(
                args.database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True
            )
        ) as db:
            starts = {
                s: json.loads(d)
                for s, d in db.execute(
                    "SELECT seed,data FROM states WHERE role='presence.entry'"
                )
            }
    rows = []
    with ExitStack() as stack:
        world = Mirror(args, stack)
        db = stack.enter_context(
            closing(
                sqlite3.connect(
                    Path(stack.enter_context(tempfile.TemporaryDirectory()))
                    / "checkpoints.sqlite"
                )
            )
        )
        db.execute("CREATE TABLE checkpoints(name TEXT PRIMARY KEY,data TEXT)")
        for seed in SEEDS:
            states = run(seed, starts[seed], world, db)
            rows.extend([19, seed, k, v] for k, v in states.items())
            print(
                serialize(
                    dict(
                        seed=seed,
                        entry=starts[seed],
                        coarse=states["greeting.coarse"],
                        adapted=states["greeting.return"],
                        probes=len(states["greeting.probes"]),
                        scores=states["greeting.results"],
                    )
                ),
                flush=True,
            )
        world.finish()
    if args.states:
        args.states.write_text("".join(serialize(x) + "\n" for x in rows))


if __name__ == "__main__":
    main()
