"""Transfer a frozen canary to two Wayfarer construction rooms and teach it headroom."""

import argparse
from contextlib import ExitStack, closing
import json
from pathlib import Path
import random
import sqlite3
import subprocess
from neuromod2.promotion import PromotionGate

HERE = Path(__file__).resolve().parent
SEEDS = (7, 19, 36, 42, 99)
WORLDS = ("mesa", "keys")
KINDS = ("clear", "low", "no_gain", "unlit", "over_budget")
PIN = "b52df02f87ffb42d9ca84b15e22090d98b1ad819"


class Yard:
    def __init__(self, stack, path, world):
        self.process = None
        if world:
            self.process = stack.enter_context(
                subprocess.Popen(
                    ["node", HERE / "bridgeyard.mjs", world],
                    text=True,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    bufsize=1,
                )
            )
            stack.callback(self.process.stdin.close)
            self.file = stack.enter_context(path.open("x"))
            header = json.loads(self.process.stdout.readline())
            print(json.dumps(header), file=self.file)
        else:
            self.file = stack.enter_context(path.open())
            header = json.loads(next(self.file))
        if header != {"pin": PIN}:
            raise ValueError("Unexpected runtime")

    def send(self, q):
        if self.process:
            print(json.dumps(q), file=self.process.stdin, flush=True)
            result = json.loads(self.process.stdout.readline())
            print(json.dumps([q, result]), file=self.file)
        else:
            req, result = json.loads(next(self.file))
            if req != q:
                raise ValueError("Decision diverged: " + q["id"])
        return result

    def finish(self):
        if self.process:
            self.process.stdin.close()
            if self.process.wait() != 0:
                raise ValueError("Unfinished world rehearsal")
        elif self.file.readline():
            raise ValueError("Extra world receipts")


def readings(observed):
    a, b = observed["before"], observed["preview"]
    return {
        "gain": 100 * (int(all(b["deck"])) - int(all(a["deck"]))),
        "intact": int(a["marker"] == b["marker"] == "lamp"),
        "in_budget": int(b["rev"] - a["rev"] <= 1),
        "headroom": min(b["space"]),
    }


def task_succeeds(observed):
    """A two-block visitor must cross five occupied deck cells with a lamp and one edit."""
    before, after = observed["before"], observed["preview"]
    return bool(
        not all(before["deck"])
        and all(mat and clear >= 2 for mat, clear in zip(after["deck"], after["space"]))
        and after["marker"] == "lamp"
        and after["rev"] == before["rev"] + 1
    )


def run(seed, first, yard, db):
    rng = random.Random(seed)

    def restore(name, state):
        with db:
            db.execute(
                "INSERT INTO seats VALUES(?,?,?)",
                (seed, name, json.dumps(state, sort_keys=True)),
            )
        return PromotionGate(
            json.loads(
                db.execute(
                    "SELECT state FROM seats WHERE seed=? AND stage=?", (seed, name)
                ).fetchone()[0]
            )
        )

    entry = restore("entry", first[seed, "canary.entry"])
    grown = PromotionGate(entry.snapshot())
    lessons = []
    trials = []

    def propose(i, stage, scene, model):
        key = f"{seed}/{i}/{stage}"
        observed = yard.send({"op": "try", "id": key, "scene": scene})
        data = readings(observed)
        yes = model.approve(data, context="construction")
        response = yard.send({"op": "decide", "id": key, "approve": yes})
        if response["live"] != observed["preview" if yes else "before"]:
            raise ValueError("Unverified world effect")
        want = task_succeeds(observed)
        trials.append(
            {
                "id": key,
                "stage": stage,
                "scene": scene,
                "evidence": data,
                "approved": yes,
                "useful": want,
                "observed_rev": response["live"]["rev"],
            }
        )
        return data, want

    for i, h in enumerate((0, 1, 2, 3)):
        scene = dict(
            x=1, z=2 + 3 * i, axis=0, kind="clear", height=h, roof=2, world="mesa"
        )
        data, feedback = propose(i, "practice", scene, entry)
        lessons.append([data["headroom"], feedback])
    grown.learn("headroom", lessons, scope="construction")
    grown = restore("grown", grown.snapshot())
    scores = {stage: {kind: [0, 0] for kind in KINDS} for stage in ("entry", "grown")}
    kinds = list(KINDS) * 8
    rng.shuffle(kinds)
    for i, kind in enumerate(kinds):
        scene = dict(
            x=rng.randrange(4, 17),
            z=rng.randrange(4, 17),
            axis=rng.randrange(2),
            kind=kind,
            height=rng.randrange(2) if kind == "low" else rng.randrange(2, 4),
            roof=rng.randrange(5),
            world=rng.choice(WORLDS),
        )
        for stage, model in (("entry", entry), ("grown", grown)):
            _, want = propose(i, stage, scene, model)
            stats = scores[stage][kind]
            stats[0] += int(trials[-1]["approved"] == want)
            stats[1] += 1
    # Replay the original software observations verbatim after restoring the larger checkpoint.
    held = first[seed, "canary.holdout"]
    retention = {
        k: sum(m.approve(c["observation"]) == c["approved"] for c in held)
        for k, m in (("entry", entry), ("grown", grown))
    }
    return {
        "yard.grown": grown.snapshot(),
        "yard.trials": trials,
        "yard.scores": {
            "cases": scores,
            "retention": retention,
            "legacy_cases": len(held),
            "lessons": lessons,
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--first", type=Path, required=True)
    p.add_argument("--states", type=Path, required=True)
    p.add_argument("--world", type=Path)
    p.add_argument("--receipts", type=Path, default=HERE / "yard-receipts.jsonl")
    args = p.parse_args()
    first = {
        (s, k): v for _, s, k, v in map(json.loads, args.first.read_text().splitlines())
    }
    with ExitStack() as stack:
        db = stack.enter_context(closing(sqlite3.connect(":memory:")))
        db.execute(
            "CREATE TABLE seats(seed INTEGER,stage TEXT,state TEXT,PRIMARY KEY(seed,stage))"
        )
        yard = Yard(stack, args.receipts, args.world)
        out = stack.enter_context(args.states.open("w"))
        for seed in SEEDS:
            roles = run(seed, first, yard, db)
            for k, v in roles.items():
                print(json.dumps([24, seed, k, v]), file=out)
            print(json.dumps({"seed": seed, **roles["yard.scores"]}, sort_keys=True))
        yard.finish()
