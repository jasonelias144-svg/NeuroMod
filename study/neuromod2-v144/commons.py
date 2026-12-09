"""Try cached comparisons, request fresh switch readings and file evidence by reference."""

import argparse
import hashlib
import itertools
import json
import sqlite3
from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np
import torch
from course import dataset, dump, score, snapshot, teach
from neuromod2.origin import SEEDS, OriginResident, load_route, parent_database
from paired_workbench import Bench

TABLES = list(itertools.product((0, 1), repeat=4))
DESKS = ("gallery", "garden", "observatory")


def board(bits):
    gates = [["NOT", "A"], ["NOT", "B"]]
    terms = []
    for i, value in enumerate(bits):
        if value:
            gates.append(["AND", "A" if i & 2 else "G1", "B" if i & 1 else "G2"])
            terms.append("G" + str(len(gates)))
    if not terms:
        return [["XOR", "A", "A"]]
    out = terms[0]
    for term in terms[1:]:
        gates.append(["OR", out, term])
        out = "G" + str(len(gates))
    return gates


def open_pair(world, tag, current, request):
    assert world.call(
        {"op": "open", "id": tag, "left": board(current), "right": board(request)}
    ) == {"ready": True}


def close_pair(world, tag, n):
    assert world.call({"op": "close", "id": tag}) == {"paired_measurements": n}


def trial(world, m, seed, stage, index, table, uncertain, changes, rng, policy="model"):
    desk = DESKS[index % 3]
    order = m.base.probe_order(desk)
    tag = f"{seed}/{stage}/{index}"
    wanted = table
    # Establish source receipts by measuring both boards before any revisions.
    open_pair(world, tag + "-prior", table, wanted)
    prior = [
        world.call({"op": "probe", "id": tag + "-prior", "setting": i})
        for i in range(4)
    ]
    close_pair(world, tag + "-prior", 4)
    actual = [bit ^ (i in changes) for i, bit in enumerate(table)]
    open_pair(world, tag, actual, wanted)
    signals = [
        float(rng.uniform(0.02, 0.18) if i in uncertain else rng.uniform(0.88, 0.99))
        for i in range(4)
    ] + list(map(float, rng.uniform(0.86, 0.99, 4)))
    fast = float(m.trust(signals)) >= 0.5 if policy == "model" else policy == "reuse"
    measured = []
    readings = list(prior)
    if not fast:
        for i in order:
            if i in uncertain:
                readings[i] = world.call({"op": "probe", "id": tag, "setting": i})
                measured.append(i)
                if readings[i][0] != readings[i][1]:
                    break
    close_pair(world, tag, len(measured))
    verdict = all(a == b for a, b in readings)
    payload = {
        "task": tag,
        "desk": desk,
        "signals": [round(x, 7) for x in signals],
        "stale": list(uncertain),
        "route": "reuse" if fast else "measure",
        "queried": measured,
        "readings": readings,
        "verdict": verdict,
        "correct": verdict == (tuple(actual) == tuple(wanted)),
    }
    return payload, signals, int(not uncertain)


def cases(calibration):
    # Fresh held-out truth tables. Every status appears with both unchanged and changed circuitry where possible.
    tables = [TABLES[i] for i in ((3, 6) if calibration else (1, 5, 7, 10, 12, 14))]
    for t in tables:
        yield t, (), ()
        for bit in range(4):
            yield t, (bit,), ()
            yield t, (bit,), (bit,)
        for bits in ((0, 2), (1, 3)):
            yield t, bits, (bits[1],)


def run(world, db, parent):
    results = {}
    for seed in SEEDS:
        m = load_route(db, OriginResident.from_parent(parent, seed), seed, "course")
        held = dataset(seed + 9000)

        def evaluation(st, policy, m=m, seed=seed):
            rng = np.random.default_rng(1144 + seed)
            rows = []
            for i, (t, u, c) in enumerate(cases(False)):
                row, _, _ = trial(world, m, seed, st, i, t, u, c, rng, policy)
                rows.append(row)
                if st == "after":
                    payload = json.dumps(row, sort_keys=True, separators=(",", ":"))
                    ref = hashlib.sha256(payload.encode()).hexdigest()
                    db.execute(
                        "insert into board values(?,?,?,?)",
                        (ref, seed, row["task"], payload),
                    )
            return {
                "total": len(rows),
                "correct": sum(v["correct"] for v in rows),
                "fast": sum(v["route"] == "reuse" for v in rows),
                "fresh_switch_reads": sum(len(v["queried"]) for v in rows),
                "wrong_accepts": sum(v["verdict"] and not v["correct"] for v in rows),
            }

        result = {
            k: evaluation(k, policy)
            for k, policy in (
                ("always_reuse", "reuse"),
                ("always_check_stale", "measure"),
                ("before", "model"),
            )
        }
        x = []
        y = []
        rng = np.random.default_rng(2441 + seed)
        for i, (t, u, c) in enumerate(cases(True)):
            _, features, label = trial(
                world, m, seed, "teach", i, t, u, c, rng, "measure"
            )
            x.append(features)
            y.append(label)
        # Balance the two route labels. Rehearse original extremes to measure retention.
        balanced = [i for i, v in enumerate(y) for _ in range(10 if v else 1)]
        old_x, old_y = dataset(seed)
        teach(
            m,
            torch.cat(
                (torch.tensor([x[i] for i in balanced], dtype=torch.float32), old_x)
            ),
            torch.cat(
                (torch.tensor([y[i] for i in balanced], dtype=torch.float32), old_y)
            ),
            240,
            0.006,
        )
        result["after"] = evaluation("after", "model")
        result["original_retained"] = score(m, held)
        snapshot(db, seed, "commons", m)
        results[seed] = result
    world.finish()
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("parent", "database", "receipts", "report"):
        p.add_argument(k, type=Path)
    p.add_argument("--world", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    with (
        ExitStack() as stack,
        parent_database(a.parent) as parent,
        closing(sqlite3.connect(a.database)) as db,
        db,
    ):
        dump(a.report, run(Bench(stack, a.receipts, a.world), db, parent))
