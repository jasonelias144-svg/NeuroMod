"""Train in isolated editions of Wayfarer's actual duet desk or replay its saved decisions."""

import argparse
from contextlib import contextmanager, closing
import itertools
import json
from pathlib import Path
import random
import sqlite3
import subprocess
import tempfile
import uuid

from neuromod2.duet import DuetReader

HERE = Path(__file__).resolve().parent
SEEDS = (7, 19, 36, 42, 99)
PIN = "b52df02f87ffb42d9ca84b15e22090d98b1ad819"
FILES = (
    "music/duets/service.mjs",
    "music/score.mjs",
    "homes/keys.mjs",
    "homes/living/model.mjs",
    "library/http.mjs",
)
PITCHES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


@contextmanager
def live_world(checkout, database):
    # Load only the pinned tracked source. Existing editions and resident storage never enter the rehearsal.
    with tempfile.TemporaryDirectory() as folder:
        for name in FILES:
            path = Path(folder) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(
                subprocess.check_output(
                    ["git", "-C", str(checkout), "show", PIN + ":" + name]
                )
            )
        with subprocess.Popen(
            ["node", str(HERE / "world.mjs"), folder, str(database)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as proc:

            def send(command):
                proc.stdin.write(json.dumps(command) + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError("Wayfarer stopped before returning a receipt")
                return json.loads(line)

            try:
                yield send
            finally:
                proc.stdin.close()
                if proc.wait() != 0:
                    raise RuntimeError("Wayfarer score desk failed")


def notation(notes):
    return " ".join(PITCHES[n % 12] + str(n // 12 - 1) for n in notes)


def walk(start, steps):
    return list(itertools.accumulate(steps, initial=start))


def lesson(seed, phase):
    # All three partitions use disjoint absolute shapes, even across seeds.
    pool = list(itertools.product(range(1, 6), repeat=3))
    random.Random(1761).shuffle(pool)
    picked = {"welcome": pool[:40], "rehearsal": pool[40:85], "return": pool[85:]}[
        phase
    ]
    rng = random.Random(seed * 100 + ("welcome", "rehearsal", "return").index(phase))
    count = {"welcome": 32, "rehearsal": 48, "return": 64}[phase]
    for i in range(count):
        motion = [step * rng.choice((-1, 1)) for step in rng.choice(picked)]
        base = rng.randint(56, 65) if phase != "return" else rng.randint(67, 74)
        start = base + rng.choice((-5, -3, 3, 5))
        call = walk(base, motion)
        same = walk(start, motion)
        instrument = ("flute", "pluck")[i % 2]
        if phase == "welcome":
            other = walk(start, [6, 6, 6])
        else:
            other = walk(start, [-v for v in motion])
        order = (i // 2) % 2
        candidates = [same, other] if not order else [other, same]
        yield call, candidates, instrument


def grade(phase, call, answer, instrument):
    a = [y - x for x, y in zip(call, call[1:])]
    b = [y - x for x, y in zip(answer, answer[1:])]
    if phase == "welcome":
        return list(map(abs, a)) == list(map(abs, b))
    return b == (a if instrument == "flute" else [-v for v in a])


def compact(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def save_reload(model, dbpath):
    with closing(sqlite3.connect(dbpath)) as db:
        db.execute("CREATE TABLE checkpoint (state TEXT NOT NULL)")
        db.execute("INSERT INTO checkpoint VALUES (?)", (compact(model.snapshot()),))
        db.commit()
    with closing(
        sqlite3.connect(dbpath.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        return DuetReader(
            json.loads(db.execute("SELECT state FROM checkpoint").fetchone()[0])
        )


def perform(seed, foundation, send, tmp):
    baseline = DuetReader(foundation)
    current = DuetReader(foundation)
    rows = []
    results = {}
    for phase in ("welcome", "rehearsal", "return"):
        if phase == "rehearsal":
            current = current.expand()
        if phase == "return":
            current = save_reload(current, tmp / f"return-{seed}.sqlite")
        edition = f"neuromod2-v17-{phase}-{seed}"
        send({"edition": edition, "op": "begin"})
        counts = {"answered": 0, "correct": 0, "frozen_correct": 0, "by_instrument": {}}
        for i, (call, candidates, instrument) in enumerate(lesson(seed, phase)):

            def ident(kind):
                return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{edition}/{i}/{kind}"))

            start = {
                "edition": edition,
                "op": "open",
                "id": ident("open"),
                "instrument": instrument,
                "score": notation(call),
            }
            receipt = send(start)
            observed = receipt["notes"]
            if observed != call:
                raise ValueError("Score parser disagrees with input")
            choice = current.choice(observed, candidates, receipt["instrument"])
            control = baseline.choice(observed, candidates, receipt["instrument"])
            end = {
                "edition": edition,
                "op": "answer",
                "id": ident("reply"),
                "opening": receipt["id"],
                "instrument": "piano",
                "score": notation(candidates[choice]),
            }
            response = send(end)
            if response["notes"] != candidates[choice]:
                raise ValueError("Read-back answer differs")
            success = grade(phase, observed, response["notes"], instrument)
            if phase == "rehearsal":
                current.learn_response(
                    observed, candidates, instrument, choice, success
                )
            counts["answered"] += 1
            counts["correct"] += int(success)
            counts["frozen_correct"] += int(
                grade(phase, observed, candidates[control], instrument)
            )
            counts["by_instrument"][instrument] = counts["by_instrument"].get(
                instrument, 0
            ) + int(success)
            rows.append(
                {
                    "phase": phase,
                    "call": receipt,
                    "candidates": candidates,
                    "choice": choice,
                    "answer": response,
                    "correct": success,
                    "frozen_choice": control,
                }
            )
        send({"edition": edition, "op": "close"})
        results[phase] = counts
    return results, {
        "commons.reader": current.snapshot(),
        "commons.trials": rows,
        "commons.results": results,
    }


def run(args):
    if args.first:
        foundations = {
            seed: data
            for _, seed, role, data in map(
                json.loads, args.first.read_text().splitlines()
            )
            if role == "poetics.foundation"
        }
    else:
        with closing(
            sqlite3.connect(
                args.database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True
            )
        ) as db:
            foundations = {
                s: json.loads(payload)
                for s, payload in db.execute(
                    "SELECT seed,data FROM states WHERE role='poetics.foundation'"
                )
            }
    if set(foundations) != set(SEEDS):
        raise ValueError("Complete round one before starting round two")
    live = args.world is not None
    events = (
        []
        if live
        else [json.loads(line) for line in args.receipts.read_text().splitlines()]
    )

    def training(sender, tmp):
        records = []
        pos = 0

        def send(q):
            nonlocal pos
            if live:
                answer = sender(q)
                events.append([q, answer])
            else:
                recorded, answer = events[pos]
                if recorded != q:
                    raise ValueError(f"Replay decision differs at request {pos}")
            pos += 1
            return answer

        for seed in SEEDS:
            scores, saved = perform(seed, foundations[seed], send, tmp)
            print(compact({"seed": seed, "results": scores}))
            records.extend([17, seed, k, v] for k, v in saved.items())
        if pos != len(events):
            raise ValueError("Unexpected extra receipts")
        args.states.write_text("".join(compact(r) + "\n" for r in records))

    with tempfile.TemporaryDirectory() as temp:
        if live:
            if not args.store or args.receipts.exists():
                raise ValueError("Supply a fresh --store and --receipts file")
            with live_world(args.world, args.store) as sender:
                training(sender, Path(temp))
            args.receipts.write_text("".join(compact(e) + "\n" for e in events))
        else:
            training(None, Path(temp))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--first", type=Path)
    p.add_argument("--database", type=Path, default=HERE / "model.sqlite")
    p.add_argument("--states", type=Path, required=True)
    p.add_argument(
        "--world",
        type=Path,
        help="Authorized checkout containing pinned Wayfarer source",
    )
    p.add_argument(
        "--store", type=Path, help="Fresh local database for actual world operations"
    )
    p.add_argument("--receipts", type=Path, default=HERE / "commons-receipts.jsonl")
    run(p.parse_args())
