"""A false freshness signal can fool a resident; independently measure the two circuits."""

import argparse
import sqlite3
from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np
import torch
from commons import TABLES, close_pair, open_pair, trial
from course import dump
from neuromod2.origin import SEEDS, OriginResident, load_route, parent_database
from paired_workbench import Bench


def run(parent, db, world):
    tally = {
        "cases": 0,
        "wrong_accepts": 0,
        "exhaustive_correct": 0,
        "exhaustive_reads": 0,
    }
    for seed in SEEDS:
        m = load_route(db, OriginResident.from_parent(parent, seed), seed, "commons")
        rng = np.random.default_rng(3000 + seed)
        for i, t in enumerate([TABLES[k] for k in (2, 4, 8, 9, 11, 13)]):
            changed = (seed + i) % 4
            row, _, _ = trial(world, m, seed, "unmarked", i, t, (), (changed,), rng)
            tag = f"{seed}/independent/{i}"
            current = tuple(v ^ (k == changed) for k, v in enumerate(t))
            open_pair(world, tag, current, t)
            readings = [
                world.call({"op": "probe", "id": tag, "setting": k}) for k in range(4)
            ]
            close_pair(world, tag, 4)
            tally["cases"] += 1
            tally["wrong_accepts"] += int(row["verdict"] and not row["correct"])
            tally["exhaustive_correct"] += int(any(a != b for a, b in readings))
            tally["exhaustive_reads"] += len(readings)
    world.finish()
    return tally


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "database", "receipts", "report"):
        p.add_argument(name, type=Path)
    p.add_argument("--world", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    with (
        parent_database(a.parent) as parent,
        closing(
            sqlite3.connect(a.database.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db,
        ExitStack() as stack,
    ):
        dump(a.report, run(parent, db, Bench(stack, a.receipts, a.world)))
