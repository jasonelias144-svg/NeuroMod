"""Teach the same clock reader two route delays. Compare four checkpoint conditions after a return."""

import argparse
from collections import Counter
from contextlib import ExitStack, closing
import json
from pathlib import Path
import random
import sqlite3
import subprocess
import tempfile
import torch
from neuromod2.rendezvous import Rendezvous, CONTEXTS

HERE = Path(__file__).resolve().parent
PIN = "b52df02f87ffb42d9ca84b15e22090d98b1ad819"
SEEDS = (7, 19, 36, 42, 99)
STAGES = ("entry", "warm", "reset", "consolidated")


def encode(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)


class Visit:
    def __init__(self, args, stack):
        self.worker = None
        if args.world:
            if not args.store or args.store.exists() or args.receipts.exists():
                raise ValueError("New world receipts and store required")
            worker = subprocess.Popen(
                ["node", str(HERE / "rendezvous.mjs"), str(args.world)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            self.worker = worker
            stack.callback(self.close)
            self.stream = stack.enter_context(args.receipts.open("x"))
            self.db = stack.enter_context(closing(sqlite3.connect(args.store)))
            self.db.execute(
                "CREATE TABLE journeys(id TEXT PRIMARY KEY, request TEXT, response TEXT)"
            )
            header = json.loads(worker.stdout.readline())
            print(encode(header), file=self.stream)
        else:
            self.stream = stack.enter_context(args.receipts.open())
            header = json.loads(next(self.stream))
        if header != {"pin": PIN}:
            raise ValueError("Unexpected Wayfarer build")

    def close(self):
        self.worker.stdin.close()
        self.worker.wait()
        self.worker.stdout.close()

    def turn(self, key, q):
        if self.worker:
            print(encode(q), file=self.worker.stdin, flush=True)
            response = json.loads(self.worker.stdout.readline())
            self.db.execute(
                "INSERT INTO journeys VALUES(?,?,?)", (key, encode(q), encode(response))
            )
            print(encode([key, q, response]), file=self.stream)
        else:
            k, request, response = json.loads(next(self.stream))
            if (k, request) != (key, q):
                raise ValueError("Divergence at " + key)
        destination = "library" if q["from"] == "center" else "center"
        elapsed = response["arrival"] - q["now"] - q["wait"]
        if (
            response["at"] != destination
            or response["signal"] != "chime"
            or not response["lower"] <= elapsed <= response["upper"]
        ):
            raise ValueError("Unconfirmed arrival at " + key)
        return response

    def finish(self):
        if self.worker:
            self.db.commit()
            self.worker.stdin.close()
            if self.worker.wait() != 0:
                raise ValueError("World worker failed")
        elif self.stream.readline():
            raise ValueError("Extra receipts")


def restored(db, key, model):
    db.execute("INSERT INTO checkpoints VALUES (?,?)", (key, encode(model.snapshot())))
    db.commit()
    state = db.execute("SELECT payload FROM checkpoints WHERE id=?", (key,)).fetchone()[
        0
    ]
    return Rendezvous(json.loads(state))


def run(seed, entry, world, db):
    rng = random.Random(seed)
    start = restored(db, f"{seed}-entry", Rendezvous(entry))
    learner = Rendezvous(start.snapshot())
    trials = []
    interval = {}

    def journey(phase, i, form, stage, model, origin, now, beat, poll):
        wait = model.wait(now, beat, form)
        key = f"{seed}/{phase}/{i}/{stage}"
        request = dict(form=form, now=now, beat=beat, wait=wait, pollOffset=poll)
        request["from"] = origin
        observed = world.turn(key, request)
        trials.append(
            dict(key=key, phase=phase, stage=stage, request=request, response=observed)
        )
        return observed

    # Five observation-grid offsets give distinct brackets even on a deterministic route.
    practice = [
        (form, poll) for form in ("walker", "cycle") for poll in range(0, 250, 50)
    ]
    rng.shuffle(practice)
    for i, (form, poll) in enumerate(practice):
        now = rng.randrange(1000, 9000)
        obs = journey(
            "practice",
            i,
            form,
            "learning",
            learner,
            "center",
            now,
            now + rng.randrange(40000, 60000),
            poll,
        )
        lower, upper, n = interval.get(form, (0, 90000, 0))
        lower, upper = max(lower, obs["lower"]), min(upper, obs["upper"])
        if lower >= upper:
            raise ValueError("Incompatible travel observations")
        interval[form] = (lower, upper, n + 1)
        learner.observe_duration(form, (lower + upper) / 2)
    warm = restored(db, f"{seed}-warm", learner)
    for form, (lower, upper, n) in interval.items():
        if n >= 3 and upper - lower <= 100:
            learner.consolidate(form)
    adapted = restored(db, f"{seed}-consolidated", learner)
    reset = Rendezvous(warm.snapshot())
    with torch.no_grad():
        for m in (adapted, reset):
            m.fast.zero_()
    models = dict(zip(STAGES, [start, warm, reset, adapted]))
    scores = {k: Counter() for k in STAGES}
    returns = list(CONTEXTS) * 12
    rng.shuffle(returns)
    for i, form in enumerate(returns):
        now = rng.randrange(90000, 120000)
        beat = now + rng.randrange(35000, 70000)
        poll = rng.randrange(250)
        for stage, m in models.items():
            obs = journey("return", i, form, stage, m, "library", now, beat, poll)
            scores[stage][form] += int(abs(obs["arrival"] - beat) <= 150)
    return {
        "rendezvous.warm": warm.snapshot(),
        "rendezvous.consolidated": adapted.snapshot(),
        "rendezvous.intervals": interval,
        "rendezvous.trials": trials,
        "rendezvous.scores": scores,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--world", type=Path)
    p.add_argument("--store", type=Path)
    p.add_argument("--receipts", type=Path, default=HERE / "rendezvous-receipts.jsonl")
    p.add_argument("--database", type=Path, default=HERE / "model.sqlite")
    p.add_argument("--first", type=Path)
    p.add_argument("--states", type=Path)
    args = p.parse_args()
    if args.first:
        starts = {
            s: d
            for _, s, k, d in map(json.loads, args.first.read_text().splitlines())
            if k == "timing.entry"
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
                    "SELECT seed,data FROM states WHERE role='timing.entry'"
                )
            }
    rows = []
    with ExitStack() as stack:
        visit = Visit(args, stack)
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        db = stack.enter_context(closing(sqlite3.connect(tmp / "checkpoints.sqlite")))
        db.execute("CREATE TABLE checkpoints(id TEXT PRIMARY KEY,payload TEXT)")
        for seed in SEEDS:
            states = run(seed, starts[seed], visit, db)
            rows.extend([20, seed, k, v] for k, v in states.items())
            print(
                encode(
                    dict(
                        seed=seed,
                        intervals=states["rendezvous.intervals"],
                        scores=states["rendezvous.scores"],
                    )
                )
            )
        visit.finish()
    if args.states:
        args.states.write_text("".join(encode(row) + "\n" for row in rows))


if __name__ == "__main__":
    main()
