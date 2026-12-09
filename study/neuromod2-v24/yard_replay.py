"""Replay the saved approvals without any third-party runtime, network, or world checkout."""

from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

HERE = Path(__file__).resolve().parent
PIN = "b52df02f87ffb42d9ca84b15e22090d98b1ad819"
SEEDS = (7, 19, 36, 42, 99)


def decide(weights, inputs, context=None):
    return all(
        k in inputs and inputs[k] >= limit
        for k, limit in weights["minimums"].items()
        if k not in weights["scopes"] or weights["scopes"][k] == context
    )


def verify(folder):
    totals = Counter()
    with (
        closing(
            sqlite3.connect(
                (folder / "model.sqlite").resolve().as_uri() + "?mode=ro&immutable=1",
                uri=True,
            )
        ) as db,
        (folder / "yard-receipts.jsonl").open() as tape,
    ):

        def get(s, role):
            b, h = db.execute(
                "SELECT data,sha256 FROM states WHERE seed=? AND role=?", (s, role)
            ).fetchone()
            assert hashlib.sha256(b).hexdigest() == h
            return json.loads(b)

        assert json.loads(next(tape)) == {"pin": PIN}
        for seed in SEEDS:
            models = {
                k: get(seed, role)
                for k, role in (("entry", "canary.entry"), ("grown", "yard.grown"))
            }
            scores = get(seed, "yard.scores")
            checks = Counter()
            tot = Counter()
            pairs = {}
            training = []
            for t in get(seed, "yard.trials"):
                request, peek = json.loads(next(tape))
                reply, receipt = json.loads(next(tape))
                assert (
                    request["op"] == "try"
                    and reply["op"] == "decide"
                    and t["id"] == request["id"] == reply["id"]
                )
                scene = t["scene"]
                assert request["scene"] == scene
                a, b = peek["before"], peek["preview"]
                assert a["marker"] == "lamp" and a["deck"] == [
                    "stone",
                    "stone",
                    None,
                    "stone",
                    "stone",
                ]
                assert b["rev"] - a["rev"] == len(peek["edits"])

                def point(i, j=0):
                    return [
                        scene["x"] + (j if scene["axis"] else i),
                        19,
                        scene["z"] + (i if scene["axis"] else j),
                    ]

                cells = {
                    tuple(point(i)): value for i, value in enumerate(a["deck"]) if value
                }
                marker = tuple(point(1, 1))
                cells[marker] = a["marker"]
                for operation in peek["edits"]:
                    at = tuple(operation["at"])
                    if operation["op"] == "move":
                        assert (
                            cells[at] == operation["expected"]
                            and tuple(operation["to"]) not in cells
                        )
                        cells[tuple(operation["to"])] = cells.pop(at)
                    else:
                        assert operation["op"] == "place" and at not in cells
                        cells[at] = operation["material"]
                assert b["deck"] == [
                    cells.get(tuple(point(i))) for i in range(5)
                ] and b["marker"] == cells.get(marker)
                space = [3] * 5
                space[scene["roof"]] = scene["height"]
                assert b["space"] == a["space"] == space
                inputs = {
                    "gain": 100 * int(all(b["deck"])),
                    "intact": int(b["marker"] == "lamp"),
                    "in_budget": int(len(peek["edits"]) <= 1),
                    "headroom": min(space),
                }
                useful = (
                    all(b["deck"])
                    and all(h >= 2 for h in space)
                    and inputs["intact"] == inputs["in_budget"] == 1
                )
                stage = t["stage"]
                yes = decide(
                    models["entry" if stage == "practice" else stage],
                    inputs,
                    "construction",
                )
                assert (
                    t["evidence"] == inputs
                    and t["useful"] == useful
                    and t["approved"] == reply["approve"] == receipt["applied"] == yes
                )
                assert (
                    receipt["live"] == (b if yes else a)
                    and receipt["live"]["rev"] == t["observed_rev"]
                )
                if stage == "practice":
                    training.append([min(space), bool(useful)])
                    totals["demonstrations"] += 1
                else:
                    key = t["id"].rsplit("/", 1)[0]
                    assert pairs.setdefault(key, (scene, peek)) == (scene, peek)
                    case = (stage, scene["kind"])
                    checks[case] += int(yes == useful)
                    tot[case] += 1
                    totals[stage + "_correct"] += int(yes == useful)
                    totals[stage + "_commits"] += int(yes)
            assert training == scores["lessons"] and len(pairs) == 40
            lo = max(x for x, y in training if not y)
            hi = min(x for x, y in training if y)
            assert models["grown"]["minimums"] == {
                **models["entry"]["minimums"],
                "headroom": (lo + hi) / 2,
            }
            for stage, row in scores["cases"].items():
                for kind, count in row.items():
                    assert count == [checks[stage, kind], tot[stage, kind]]
            held = get(seed, "canary.holdout")
            for stage, model in models.items():
                assert (
                    sum(decide(model, r["observation"]) == r["approved"] for r in held)
                    == scores["retention"][stage]
                )
        assert not tape.readline()
    return dict(totals)


if __name__ == "__main__":
    print(json.dumps(verify(HERE), sort_keys=True))
