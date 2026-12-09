"""Learn an inversion from confirmed scores, freeze the ear, and answer in new keys."""

import argparse
from contextlib import ExitStack, closing
import json
import random
import sqlite3
import subprocess
from pathlib import Path
from neuromod2.counterpoint import MotifEar

HERE = Path(__file__).resolve().parent
PIN = "b52df02f87ffb42d9ca84b15e22090d98b1ad819"
SEEDS = (7, 19, 36, 42, 99)
VOICES = ("flute", "piano")
KINDS = ("subject", "inversion", "near", "crossed")


class Rehearsal:
    def __init__(self, stack, receipts, world):
        self.worker = None
        if world:
            self.worker = stack.enter_context(
                subprocess.Popen(
                    ["node", HERE / "ensemble.mjs", world],
                    text=True,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    bufsize=1,
                )
            )
            stack.callback(self.worker.stdin.close)
            self.file = stack.enter_context(receipts.open("x"))
            header = json.loads(self.worker.stdout.readline())
            print(json.dumps(header), file=self.file)
        else:
            self.file = stack.enter_context(receipts.open())
            header = json.loads(next(self.file))
        if header != {"pin": PIN}:
            raise ValueError("Unexpected world version")

    def turn(self, q):
        if self.worker:
            print(json.dumps(q), file=self.worker.stdin, flush=True)
            response = json.loads(self.worker.stdout.readline())
            print(json.dumps([q, response]), file=self.file)
        else:
            req, response = json.loads(next(self.file))
            if req != q:
                raise ValueError("Replay diverged at " + q["key"])
        return response

    def finish(self):
        if self.worker:
            self.worker.stdin.close()
            if self.worker.wait() != 0:
                raise ValueError("Music room failed")
        elif self.file.readline():
            raise ValueError("Extra world receipts")


def case(rng, kind, root=None):
    root = rng.randrange(47, 77) if root is None else root
    second = rng.randrange(46, 69)
    shapes = {
        "subject": [0, 2, 8, 7],
        "inversion": [0, -2, -8, -7],
        "near": [0, 2, 8, 6],
        "crossed": [0, 8, 3, 3],
    }
    lead = [root + d for d in shapes[kind]]
    counter = (
        [root + d for d in [2, 7, 4, 2]]
        if kind == "crossed"
        else [second + d for d in [0, 3, 4, 1]]
    )
    swap = kind != "crossed" and rng.randrange(2)
    return ([counter, lead] if swap else [lead, counter]), int(swap)


def study(seed, first, desk, db):
    rng = random.Random(seed)
    trials = []

    def checkpoint(key, state):
        with db:
            db.execute(
                "insert into checkpoints values (?,?)",
                (key, json.dumps(state, sort_keys=True)),
            )
        row = db.execute("select data from checkpoints where id=?", (key,)).fetchone()
        return MotifEar(json.loads(row[0]))

    entry = checkpoint(f"{seed}/entry", first[seed, "ear.entry"])
    grown = MotifEar(entry.snapshot())
    demos = []
    for i, root in enumerate([40, 85, 89]):
        lanes, voice = case(rng, "inversion", root)
        key = f"{seed}/practice/{i}"
        q = dict(
            op="listen", key=key, room="ensemble", now=1000 + i * 2500, lanes=lanes
        )
        received = desk.turn(q)
        observed = [p for v, p in received["frames"] if v == VOICES[voice]]
        if observed != lanes[voice]:
            raise ValueError("Demonstration diverged")
        answer = desk.turn(dict(op="answer", key=key, pitches=[]))
        demos.append(observed)
        trials.append(
            dict(
                key=key,
                lesson="inversion",
                voice=VOICES[voice],
                score=observed,
                receipt=answer,
            )
        )
    grown.learn("inversion", demos)
    grown = checkpoint(f"{seed}/grown", grown.snapshot())
    policies = (("entry", entry, True), ("grown", grown, True), ("mixed", grown, False))
    scores = {stage: {k: [0, 0] for k in KINDS} for stage, _, _ in policies}
    kinds = list(KINDS) * 12
    rng.shuffle(kinds)
    for i, kind in enumerate(kinds):
        lanes, voice = case(rng, kind)
        target = VOICES[voice] if kind in ("subject", "inversion") else None
        now = rng.randrange(50000, 90000)
        room = rng.choice(["circle", "ensemble"])
        for stage, model, separate in policies:
            key = f"{seed}/{i}/{stage}"
            obs = desk.turn(dict(op="listen", key=key, now=now, room=room, lanes=lanes))
            hit = next(model.listen(obs["frames"], separate=separate), None)
            pitches = [p + 5 for p in hit.pitches] if hit else []
            reply = desk.turn(dict(op="answer", key=key, pitches=pitches))
            if (
                reply["pitches"] != pitches
                or reply["voices"] != (3 if hit else 2)
                or reply["readback"] != 200
            ):
                raise ValueError("Reply mismatch")
            # Musical correctness checks the returned phrase. Pooled and separate ears use the same scoring rule.
            want = [p + 5 for p in lanes[voice]] if target else []
            correct = pitches == want and (not target or hit.name == kind)
            stats = scores[stage][kind]
            stats[0] += int(correct)
            stats[1] += 1
            trials.append(
                dict(
                    key=key,
                    stage=stage,
                    kind=kind,
                    target=target,
                    expected=want,
                    frames=obs["frames"],
                    heard=hit.name if hit else None,
                    heard_voice=hit.voice if hit else None,
                    reply=reply["pitches"],
                    room=room,
                    readback=reply["readback"],
                    voices=reply["voices"],
                )
            )
    held = first[seed, "ear.holdout"]
    retention = {
        name: [
            sum(
                [h.voice for h in model.listen(q["frames"])] == q["voices"]
                for q in held
            ),
            len(held),
        ]
        for name, model in [("entry", entry), ("grown", grown)]
    }
    return {
        "counterpoint.grown": grown.snapshot(),
        "counterpoint.trials": trials,
        "counterpoint.scores": {"by_condition": scores, "retention": retention},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--first", required=True, type=Path)
    p.add_argument("--states", required=True, type=Path)
    p.add_argument("--receipts", type=Path, default=HERE / "ensemble-receipts.jsonl")
    p.add_argument("--world", type=Path)
    args = p.parse_args()
    stages = {
        (s, r): v for _, s, r, v in map(json.loads, args.first.read_text().splitlines())
    }
    with ExitStack() as stack:
        db = stack.enter_context(closing(sqlite3.connect(":memory:")))
        db.execute("create table checkpoints(id text primary key,data text not null)")
        desk = Rehearsal(stack, args.receipts, args.world)
        with args.states.open("w") as out:
            for seed in SEEDS:
                roles = study(seed, stages, desk, db)
                for k, v in roles.items():
                    print(json.dumps([23, seed, k, v]), file=out)
                print(
                    json.dumps(
                        {"seed": seed, **roles["counterpoint.scores"]}, sort_keys=True
                    )
                )
        desk.finish()
