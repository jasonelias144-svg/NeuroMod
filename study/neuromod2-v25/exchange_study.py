"""Learn sharing capacities from actual shelf transfers in a pinned Wayfarer exchange."""

import argparse
import json
import random
import subprocess
from contextlib import ExitStack
from pathlib import Path

from neuromod2.director import Director, Offer
from neuromod2.storage import Memory

HERE = Path(__file__).resolve().parent
SEEDS = (7, 19, 36, 42, 99)
PIN = "b52df02f87ffb42d9ca84b15e22090d98b1ad819"


class Exchange:
    def __init__(self, stack, path, world):
        self.worker = None
        if world:
            self.worker = stack.enter_context(
                subprocess.Popen(
                    ["node", HERE / "exchange.mjs", world],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                    bufsize=1,
                )
            )
            stack.callback(self.worker.stdin.close)
            self.file = stack.enter_context(path.open("x"))
            header = json.loads(self.worker.stdout.readline())
            print(json.dumps(header), file=self.file)
        else:
            self.file = stack.enter_context(path.open())
            header = json.loads(next(self.file))
        if header != {"pin": PIN}:
            raise ValueError("Wrong world revision")

    def call(self, req):
        if self.worker:
            print(json.dumps(req), file=self.worker.stdin, flush=True)
            response = json.loads(self.worker.stdout.readline())
            print(json.dumps([req, response], separators=(",", ":")), file=self.file)
        else:
            stored, response = json.loads(next(self.file))
            if stored != req:
                raise ValueError("Replayed request differs at " + req["id"])
        return response

    def finish(self):
        if self.worker:
            self.worker.stdin.close()
            if self.worker.wait() != 0:
                raise ValueError("World process failed")
        elif self.file.readline():
            raise ValueError("Unconsumed receipts")


def commission(market, model, office, tag, offers, purpose, seats):
    inventory = market.call({"op": "open", "id": tag, "offers": offers})
    scores = {o["key"]: o["merit"] for o in offers}
    candidates = [
        Offer(i["key"], i["kind"], scores[i["key"]], mode=i["mode"]) for i in inventory
    ]
    key, reply = model.choose(candidates, purpose, seats, office)
    outcome = market.call({"op": "collect", "id": tag, "key": key, "seats": seats})
    delivered = sum(
        any((book["original"] or book["id"]) == key for book in shelf)
        for shelf in outcome["shelves"]
    )
    suitable = [
        o
        for o in offers
        if o["kind"] == purpose and (seats == 1 or o["mode"] == "copies")
    ]
    expected = max(suitable, key=lambda o: o["merit"])["key"] if suitable else None
    return {
        "id": tag,
        "purpose": purpose,
        "seats": seats,
        "key": key,
        "expected": expected,
        "received": delivered,
        "correct": key == expected and delivered == (seats if suitable else 0),
        "path": list(reply.path),
    }


def heldout(seed):
    rng = random.Random(25000 + seed)
    kinds = ("writing", "weaving", "device")
    cases = []
    for repeat in range(6):
        for seats, modes in (
            (1, ("gift", "copies")),
            (1, ("copies", "gift")),
            (2, ("copies", "gift")),
            (2, ("gift", "copies")),
            (2, ("gift", "gift")),
        ):
            purpose, other = rng.sample(kinds, 2)
            offers = [
                {
                    "kind": kind,
                    "mode": mode,
                    "merit": merit,
                    "key": f"work-{rng.getrandbits(48):012x}",
                }
                for kind, mode, merit in (
                    (purpose, modes[0], rng.randrange(70, 90)),
                    (purpose, modes[1], rng.randrange(40, 65)),
                    (other, "copies", 99),
                )
            ]
            rng.shuffle(offers)
            cases.append((offers, purpose, seats))
    rng.shuffle(cases)
    return cases


def per_seed(seed, checkpoint, first_holds, market, memory):
    model = Director(**checkpoint)
    office = model.executive(memory)
    frozen = model.snapshot()
    cases = heldout(seed)

    def examine(stage):
        return [
            commission(market, model, office, f"s{seed}-{stage}-{i}", *case)
            for i, case in enumerate(cases)
        ]

    before = examine("before")
    practice = []
    for i, mode in enumerate(("copies", "gift", "gift", "copies")):
        tag = f"s{seed}-lesson-{i}"
        offer = {"key": tag + "-work", "kind": "writing", "mode": mode, "merit": 80}
        obs = commission(market, model, office, tag, [offer], "writing", 2)
        practice.append([mode, obs["received"]])
    model.learn_capacity(practice)
    after = examine("after")
    assert (
        model.snapshot()["gate"] == frozen["gate"]
        and model.snapshot()["rank"] == frozen["rank"]
    )
    # Re-run the actual historical candidate decks with the grown model and original feature adapter.
    try:
        from director_course import projection, teacher
    except ModuleNotFoundError as exc:
        if exc.name != "director_course":
            raise
        from bench import projection, teacher
    replayed = 0
    for tick, purpose, expected, route in first_holds:
        deck = teacher.build_tick_candidates(tick, purpose, random.Random(seed + tick))
        key, reply = model.choose(list(map(projection, deck)), purpose, 1, office)
        replayed += key == expected and list(reply.path) == route
    scores = {
        "seed": seed,
        "trials": len(cases),
        "before": sum(x["correct"] for x in before),
        "after": sum(x["correct"] for x in after),
        "solo_after": sum(x["correct"] for x in after if x["seats"] == 1),
        "fulfilled_after": sum(x["received"] == x["seats"] for x in after),
        "declined_after": sum(x["key"] is None for x in after),
        "retained": replayed,
    }
    assert scores["after"] == len(cases) and replayed == len(first_holds)
    return (
        model.snapshot(),
        {"practice": practice, "before": before, "after": after},
        scores,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--first", required=True, type=Path)
    p.add_argument("--states", required=True, type=Path)
    p.add_argument(
        "--world", type=Path, help="Record a fresh run in this Wayfarer checkout"
    )
    p.add_argument("--receipts", type=Path, default=HERE / "exchange-receipts.jsonl")
    args = p.parse_args()
    states = {
        (s, r): v for _, s, r, v in map(json.loads, args.first.read_text().splitlines())
    }
    with ExitStack() as stack, args.states.open("w") as out:
        market = Exchange(stack, args.receipts, args.world)
        for seed in SEEDS:
            with Memory(":memory:") as mem:
                final, trials, stats = per_seed(
                    seed,
                    states[seed, "director.entry"],
                    states[seed, "director.holdout"],
                    market,
                    mem,
                )
            for role, data in (
                ("exchange.grown", final),
                ("exchange.trials", trials),
                ("exchange.scores", stats),
            ):
                print(json.dumps([25, seed, role, data], sort_keys=True), file=out)
            print(json.dumps(stats, sort_keys=True))
        market.finish()


if __name__ == "__main__":
    main()
