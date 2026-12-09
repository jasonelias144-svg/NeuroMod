"""Choose a phrase for a closing listening window. Replay the actual music-room receipts offline."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import random
import sqlite3
import subprocess
import tempfile
import torch
from neuromod2.listening_window import ListeningWindow, ROOMS

HERE = Path(__file__).resolve().parent
PIN = "b52df02f87ffb42d9ca84b15e22090d98b1ad819"
SEEDS = (7, 19, 36, 42, 99)


class Desk:
    def __init__(self, stack, world, receipts):
        self.pipe = None
        if world:
            self.pipe = stack.enter_context(
                subprocess.Popen(
                    ["node", HERE / "window.mjs", world],
                    text=True,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    bufsize=1,
                )
            )
            self.notes = stack.enter_context(receipts.open("x"))
            header = json.loads(self.pipe.stdout.readline())
            print(json.dumps(header), file=self.notes)
        else:
            self.notes = stack.enter_context(receipts.open())
            header = json.loads(next(self.notes))
        if header != {"pin": PIN}:
            raise ValueError("Wrong room revision")

    def call(self, room, now, beats):
        q = dict(room=room, now=now, beats=beats)
        if self.pipe:
            print(json.dumps(q), file=self.pipe.stdin, flush=True)
            value = json.loads(self.pipe.stdout.readline())
            print(json.dumps([q, value]), file=self.notes)
        else:
            request, value = json.loads(next(self.notes))
            if request != q:
                raise ValueError("World replay diverged")
        if beats is not None and (value["status"] != 201 or value["heard"] != beats):
            raise ValueError("Unconfirmed score")
        return value

    def finish(self):
        if self.pipe:
            self.pipe.stdin.close()
            if self.pipe.wait() != 0:
                raise ValueError("Music service failed")
        elif self.notes.readline():
            raise ValueError("Extra receipts")


def study(seed, entry, holdout, desk, db):
    def restored(label, model):
        key = f"{seed}/{label}"
        with db:
            db.execute(
                "insert into slots values (?,?)", (key, json.dumps(model.snapshot()))
            )
        return ListeningWindow(
            json.loads(
                db.execute("select state from slots where id=?", (key,)).fetchone()[0]
            )
        )

    original = restored("entry", ListeningWindow(entry))
    learned = ListeningWindow(original.snapshot())
    rng = random.Random(seed)
    trials = []
    for room in ROOMS:
        now = rng.randrange(150000)
        beats = rng.randint(2, 6)
        info = desk.call(room, now, beats)
        learned.tune_room(room, info["wait"], beats, info["end"])
        trials.append(
            dict(phase="lesson", room=room, now=now, beats=beats, receipt=info)
        )
    tuned = restored("adapted", learned)
    evaluation = {"entry": [], "adapted": []}
    for room in ROOMS:
        for _ in range(20):
            now = rng.randrange(180000, 500000)
            wait = desk.call(room, now, None)["wait"]
            # A one-beat reference measures the available tempo only for scoring the task.
            reference = desk.call(room, now, 1)
            sec = reference["end"] - wait
            options = sorted(rng.sample(range(1, 9), 4))
            window = wait + rng.uniform(1.1, 8.8)
            best = max(
                (i for i in options if wait + i * sec <= window + 1e-8), default=0
            )
            for stage, model in (("entry", original), ("adapted", tuned)):
                chosen = model.choose(room, wait, window, options)
                ack = desk.call(room, now, chosen) if chosen else None
                if ack is not None and abs(ack["end"] - wait - chosen * sec) > 1e-9:
                    raise ValueError("Rendered score duration mismatch")
                evaluation[stage].append(int(chosen == best))
                trials.append(
                    dict(
                        phase="return",
                        stage=stage,
                        room=room,
                        now=now,
                        wait=wait,
                        options=options,
                        window=window,
                        best=best,
                        beats=chosen,
                        receipt=ack,
                        one_beat_reference=reference,
                    )
                )
    x = torch.tensor(holdout, dtype=torch.float64)
    retention = {
        k: [int(((model(x[:, :2]) - x[:, 2]).abs() < 1e-9).sum()), len(x)]
        for k, model in (("entry", original), ("adapted", tuned))
    }
    return {
        "window.adapted": tuned.snapshot(),
        "window.trials": trials,
        "window.scores": {
            "longest_fitting": {k: [sum(v), len(v)] for k, v in evaluation.items()},
            "buffer_retention": retention,
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--first", required=True, type=Path)
    p.add_argument("--states", required=True, type=Path)
    p.add_argument("--world", type=Path)
    p.add_argument("--receipts", type=Path, default=HERE / "window-receipts.jsonl")
    args = p.parse_args()
    first = {
        (s, r): v for _, s, r, v in map(json.loads, args.first.read_text().splitlines())
    }
    with ExitStack() as stack:
        tmp = stack.enter_context(tempfile.TemporaryDirectory())
        db = sqlite3.connect(Path(tmp) / "world.sqlite")
        stack.callback(db.close)
        db.execute("create table slots(id text primary key,state text not null)")
        desk = Desk(stack, args.world, args.receipts)
        out = stack.enter_context(args.states.open("w"))
        for seed in SEEDS:
            result = study(
                seed,
                first[seed, "buffer.entry"],
                first[seed, "buffer.holdout"],
                desk,
                db,
            )
            for role, data in result.items():
                print(json.dumps([22, seed, role, data]), file=out)
            print(json.dumps({"seed": seed, **result["window.scores"]}, sort_keys=True))
        desk.finish()
