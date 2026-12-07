"""Carry a learned metric through measured straight trips and one bend into unfamiliar paths."""

import argparse
from collections import Counter
import math
from contextlib import ExitStack, closing
import json
from pathlib import Path
import random
import sqlite3
import subprocess
import tempfile
import torch
from neuromod2.surveyor import Surveyor, FORMS

HERE = Path(__file__).resolve().parent
PIN = "b52df02f87ffb42d9ca84b15e22090d98b1ad819"
SEEDS = (7, 19, 36, 42, 99)
STAGES = ("entry", "paced", "mapped")


def encode(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)


class Visit:
    def __init__(self, args, stack):
        self.worker = None
        if args.world:
            if not args.store or args.store.exists() or args.receipts.exists():
                raise ValueError("New world receipts and store required")
            worker = subprocess.Popen(
                ["node", str(HERE / "survey.mjs"), str(args.world)],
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
        self.edges = header["edges"]
        if header["pin"] != PIN or len(self.edges) != 10:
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
        if (
            response["at"] != q["to"]
            or response["signal"] != "chime"
            or response["arrival"] <= q["now"] + q["wait"]
        ):
            raise ValueError("Unconfirmed doorway at " + key)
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
    return Surveyor(json.loads(state))


def geometry(edges, origin, destination, survey, angle):
    if survey is not None:
        legs = [[-s / 2 for s in survey]] * 2
    else:
        for a, b, u, v in edges:
            if (a, b) == (origin, destination):
                legs = [u, v]
                break
            if (b, a) == (origin, destination):
                legs = [[-v[0], -v[1]], [-u[0], -u[1]]]
                break
        else:
            raise ValueError("Missing public map edge")
    c, s = math.cos(angle), math.sin(angle)
    return [[round(c * x - s * y, 9), round(s * x + c * y, 9)] for x, y in legs]


def run(seed, entry, holdout, world, db):
    rng = random.Random(seed)
    start = restored(db, f"{seed}-entry", Surveyor(entry))
    model = Surveyor(start.snapshot())
    trials = []

    def journey(phase, index, stage, actor, form, a, b, survey, angle, now, beat):
        legs = geometry(world.edges, a, b, survey, angle)
        wait = max(0, beat - now - actor.duration(legs, form))
        key = f"{seed}/{phase}/{index}/{stage}"
        request = {
            "from": a,
            "to": b,
            "survey": survey,
            "form": form,
            "now": now,
            "beat": beat,
            "wait": wait,
        }
        response = world.turn(key, request)
        trials.append(
            dict(
                key=key,
                phase=phase,
                stage=stage,
                angle=angle,
                segments=legs,
                request=request,
                response=response,
            )
        )
        return legs, response["arrival"] - now - wait

    for i, form in enumerate(("walker", "cycle", "heron")):
        scale = rng.randrange(5, 10)
        legs, elapsed = journey(
            "practice",
            i,
            "pace",
            model,
            form,
            "field",
            "center",
            [3 * scale, 4 * scale],
            0,
            1000,
            61000,
        )
        model.calibrate_pace(legs, form, elapsed)
    paced = restored(db, f"{seed}-paced", model)
    legs, elapsed = journey(
        "practice",
        3,
        "bend",
        model,
        "walker",
        "center",
        "library",
        None,
        0,
        1000,
        61000,
    )
    model.calibrate_bend(legs, "walker", elapsed)
    mapped = restored(db, f"{seed}-mapped", model)
    actors = dict(zip(STAGES, [start, paced, mapped]))
    scores = {k: Counter() for k in STAGES}
    errors = {k: [] for k in STAGES}
    routes = [
        ("homes", "blockfields"),
        ("listening", "circle"),
        ("center", "listening"),
        ("homes", "library"),
        ("center", "circle"),
        ("field", "center"),
    ]
    cases = [(a, b, rev, f) for a, b in routes for rev in (False, True) for f in FORMS]
    rng.shuffle(cases)
    for i, (a, b, rev, form) in enumerate(cases):
        survey = None
        if a == "field":
            survey = [(-1 if rev else 1) * 21, 28]
        elif rev:
            a, b = b, a
        angle = rng.uniform(0.15, 6.0)
        now = rng.randrange(80000, 130000)
        beat = now + rng.randrange(55000, 70000)
        for stage, actor in actors.items():
            journey("return", i, stage, actor, form, a, b, survey, angle, now, beat)
            error = trials[-1]["response"]["arrival"] - beat
            errors[stage].append(abs(error))
            scores[stage][form] += int(abs(error) <= 150)
    retention = {}
    for stage, actor in actors.items():
        rows = torch.tensor([r[:2] for r in holdout], dtype=torch.float64)
        truth = torch.tensor([r[2] for r in holdout], dtype=torch.float64)
        retention[stage] = [
            int(((actor.squared(rows) - truth).abs() < 1e-9).sum()),
            len(holdout),
        ]
    return {
        "survey.paced": paced.snapshot(),
        "survey.mapped": mapped.snapshot(),
        "survey.trials": trials,
        "survey.scores": {
            "on_time": scores,
            "retention": retention,
            "max_abs_ms": {k: max(v) for k, v in errors.items()},
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--world", type=Path)
    p.add_argument("--store", type=Path)
    p.add_argument("--receipts", type=Path, default=HERE / "survey-receipts.jsonl")
    p.add_argument("--database", type=Path, default=HERE / "model.sqlite")
    p.add_argument("--first", type=Path)
    p.add_argument("--states", type=Path)
    args = p.parse_args()
    needed = ("metric.entry", "metric.holdout")
    if args.first:
        initial = {
            (s, k): d
            for _, s, k, d in map(json.loads, args.first.read_text().splitlines())
            if k in needed
        }
    else:
        with closing(
            sqlite3.connect(
                args.database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True
            )
        ) as db:
            initial = {
                (s, k): json.loads(d)
                for s, k, d in db.execute(
                    "SELECT seed,role,data FROM states WHERE role IN (?,?)", needed
                )
            }
    rows = []
    with ExitStack() as stack:
        world = Visit(args, stack)
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        db = stack.enter_context(closing(sqlite3.connect(tmp / "checkpoints.sqlite")))
        db.execute("CREATE TABLE checkpoints(id TEXT PRIMARY KEY,payload TEXT)")
        for seed in SEEDS:
            states = run(
                seed, initial[seed, needed[0]], initial[seed, needed[1]], world, db
            )
            rows.extend([21, seed, k, v] for k, v in states.items())
            print(encode({"seed": seed, **states["survey.scores"]}))
        world.finish()
    if args.states:
        args.states.write_text("".join(encode(row) + "\n" for row in rows))


if __name__ == "__main__":
    main()
