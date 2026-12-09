"""Transfer the saved coding policy into Wayfarer's home circuit workshop."""

import argparse
import json
import random
import subprocess
from contextlib import ExitStack
from pathlib import Path

from neuromod2.circuit_coder import TASKS
from neuromod2.command import CommandPolicy, Evidence
from neuromod2.storage import Memory

HERE = Path(__file__).resolve().parent
PIN = "b52df02f87ffb42d9ca84b15e22090d98b1ad819"
TABLES = {"XOR": (0, 1, 1, 0), "AND": (0, 0, 0, 1), "OR": (0, 1, 1, 1)}
EMPTY = {"gates": 0, "outputs": [0, 0, 1, 1]}


class Bench:
    def __init__(self, stack, receipts, world):
        self.worker = None
        if world:
            self.worker = stack.enter_context(
                subprocess.Popen(
                    ["node", HERE / "workbench.mjs", world],
                    text=True,
                    bufsize=1,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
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
            raise ValueError("Unexpected Wayfarer revision")

    def call(self, request):
        if self.worker:
            print(json.dumps(request), file=self.worker.stdin, flush=True)
            response = json.loads(self.worker.stdout.readline())
            print(
                json.dumps([request, response], separators=(",", ":")), file=self.file
            )
        else:
            req, response = json.loads(next(self.file))
            if req != request:
                raise ValueError("Replayed request differs")
        return response

    def finish(self):
        if self.worker:
            self.worker.stdin.close()
            if self.worker.wait():
                raise ValueError("World exited early")
        elif self.file.readline():
            raise ValueError("Unexpected trailing receipts")


def circuit(primitive, count, swap):
    a, b = ("B", "A") if swap else ("A", "B")
    return [[primitive, a, b]] + [["XOR", "G" + str(n), "0"] for n in range(1, count)]


def exercise(world, model, office, tag, gates, target, budget):
    shadow = world.call({"op": "trial", "id": tag, "gates": gates})
    e = Evidence(True, tuple(shadow["outputs"]), tuple(target), shadow["gates"], budget)
    keep, path = model.dispatch(e, office, context="workbench")
    final = world.call({"op": "decide", "id": tag, "keep": keep})
    assert final == (shadow if keep else EMPTY)
    correct = e.outputs == e.targets and e.components <= budget
    return {
        "id": tag,
        "target": target,
        "budget": budget,
        "shadow": shadow,
        "keep": keep,
        "expected": correct,
        "path": path,
        "final": final,
    }


def cases(seed):
    rng = random.Random(seed + 26000)
    result = []
    for _ in range(8):
        for accurate, margin in (
            (True, 0),
            (True, 1),
            (True, -1),
            (False, 0),
            (False, -1),
        ):
            primitive, other = rng.sample(list(TABLES), 2)
            cost = rng.randint(2, 6)
            result.append(
                (
                    circuit(
                        primitive if accurate else other,
                        cost,
                        rng.choice((False, True)),
                    ),
                    TABLES[primitive],
                    cost + margin,
                )
            )
    rng.shuffle(result)
    return result


def readout_gates(proposal):
    # The workshop observes one output. Keep track of both original wire values.
    wires = ["A", "B"]
    gates = []
    for op, *pins in proposal:
        if op == "X":
            gates.append(["NOT", wires[pins[0]]])
        elif op == "CX":
            gates.append(["XOR", wires[pins[0]], wires[pins[1]]])
        else:
            raise ValueError("Expected a two-wire circuit")
        wires[pins[-1]] = "G" + str(len(gates))
    if wires[1] != "G" + str(len(gates)):
        gates.append(["XOR", wires[1], "0"])
    return gates


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--first", type=Path, required=True)
    p.add_argument("--states", type=Path, required=True)
    p.add_argument("--world", type=Path)
    p.add_argument("--receipts", type=Path, default=HERE / "workbench-receipts.jsonl")
    a = p.parse_args()
    prior = {
        (s, r): d for _, s, r, d in map(json.loads, a.first.read_text().splitlines())
    }
    ranked = json.loads((HERE / "qwen-ranked.json").read_bytes())
    with ExitStack() as stack, a.states.open("w") as out:
        world = Bench(stack, a.receipts, a.world)
        for seed in (7, 19, 36, 42, 99):
            with Memory(":memory:") as memory:
                model = CommandPolicy(**prior[seed, "coder.entry"])
                office = model.director.executive(memory)
                boards = cases(seed)

                def hold(stage):
                    return [
                        exercise(world, model, office, f"{seed}-{stage}-{i}", *board)
                        for i, board in enumerate(boards)
                    ]

                before = hold("before")
                demos = [
                    exercise(
                        world,
                        model,
                        office,
                        f"{seed}-practice-{i}",
                        circuit("XOR", cost, False),
                        TABLES["XOR"],
                        2,
                    )
                    for i, cost in enumerate((1, 2, 3, 4))
                ]
                model.learn_budget(
                    [(r["budget"] - r["shadow"]["gates"], r["expected"]) for r in demos]
                )
                after = hold("after")
                transferred = []
                for i, r in enumerate(ranked):
                    width, _, target = TASKS[r["task"]]
                    if width != 2:
                        continue
                    g = readout_gates(r["options"][r["choice"]])
                    targets = [
                        target(a, b)[1] for a, b in ((0, 0), (0, 1), (1, 0), (1, 1))
                    ]
                    transferred.append(
                        exercise(
                            world, model, office, f"{seed}-live-{i}", g, targets, 6
                        )
                    )
                # Replay the pre-Commons coding evidence with the restored policy after growth.
                restored = CommandPolicy(**model.snapshot())
                restored_office = restored.director.executive(memory)
                retained = 0
                for _, attempts in prior[seed, "coder.attempts"]:
                    for row in attempts:
                        n = row["misses"]
                        evidence = Evidence(
                            row["formed"], (0,) * n + (1,) * (3 - n), (1, 1, 1)
                        )
                        assert restored.dispatch(evidence, restored_office) == (
                            row["accepted"],
                            row["route"],
                        )
                    retained += 1
                stats = {
                    "seed": seed,
                    "trials": len(boards),
                    "before": sum(r["keep"] == r["expected"] for r in before),
                    "after": sum(r["keep"] == r["expected"] for r in after),
                    "accepted": sum(r["keep"] for r in after),
                    "retained_sort_tasks": retained,
                    "live_readouts_accepted": sum(r["keep"] for r in transferred),
                    "live_readouts": len(transferred),
                }
                assert stats["after"] == len(boards)
                for role, data in (
                    ("bench.grown", model.snapshot()),
                    (
                        "bench.trials",
                        {
                            "before": before,
                            "demos": demos,
                            "after": after,
                            "live": transferred,
                        },
                    ),
                    ("bench.scores", stats),
                ):
                    print(json.dumps([26, seed, role, data], sort_keys=True), file=out)
                print(json.dumps(stats, sort_keys=True))
        world.finish()


if __name__ == "__main__":
    main()
