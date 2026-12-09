"""Rebuild the v144 confidence course and continue the five v33 residents."""

import argparse
import hashlib
import io
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from neuromod2.growing_coder import record, sqlite_tensors
from neuromod2.origin import (
    PARENT_DB_SHA256,
    PREFIX,
    SEEDS,
    OriginResident,
    parent_database,
)
from torch.nn.functional import binary_cross_entropy_with_logits


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def dataset(seed):
    # Same columns, order, ranges and generator as Gemini's _build_v144_dataset.
    rng = np.random.default_rng(seed + 1440)

    def block(lo, hi):
        return np.column_stack([rng.uniform(a, b, 24) for a, b in zip(lo, hi)]).astype(
            "float32"
        )

    yes = block([0.90, 0.90, 0.95, 0.95, 0.92, 0.95, 0.95, 0.95], [1.0] * 8)
    no = block(
        [0, 0, 0, 0, 0.10, 0, 0, 0], [0.45, 0.45, 0.45, 0.50, 0.50, 0.40, 0.40, 0.50]
    )
    return torch.from_numpy(np.concatenate((yes, no))), torch.tensor(
        [1.0] * 24 + [0.0] * 24
    )


def teach(model, x, y, steps, rate):
    opt = torch.optim.Adam(model.router.parameters(), lr=rate)
    for _ in range(steps):
        opt.zero_grad()
        loss = binary_cross_entropy_with_logits(model.router(x).squeeze(-1), y)
        loss.backward()
        opt.step()


def score(model, data):
    x, y = data
    return int(((model.trust(x) >= 0.5) == y.bool()).sum())


def snapshot(db, seed, phase, m):
    record(
        db,
        seed,
        "origin." + phase,
        {"parent_db": PARENT_DB_SHA256, "tensors": sqlite_tensors(db, m.router)},
    )


def code_metrics(m, hist):
    with torch.no_grad():
        logits = m.base.coder(hist[:, :6])
    return {
        "correct": int((logits.argmax(1) == hist[:, 6]).sum()),
        "total": len(hist),
        "logits_sha256": hashlib.sha256(logits.numpy().tobytes()).hexdigest(),
    }


def run(archive, dbpath, report):
    if dbpath.exists():
        raise FileExistsError(dbpath)
    with ZipFile(archive) as z:
        raw = z.read(PREFIX + "holdout.npy")
        assert (
            hashlib.sha256(raw).hexdigest()
            == "4b658e0830d613c0b7dd682fcd88d1eae66638c411c128058894d57c4768aaa0"
        )
        hist = torch.from_numpy(np.load(io.BytesIO(raw), allow_pickle=False))
    result = {}
    with parent_database(archive) as parent, closing(sqlite3.connect(dbpath)) as db, db:
        db.execute(
            "create table states(seed integer,role text,data blob,sha256 text,primary key(seed,role))"
        )
        db.execute(
            "create table board(ref text primary key,seed integer,task text,payload text,unique(seed,task))"
        )
        for seed in SEEDS:
            torch.manual_seed(seed)
            m = OriginResident.from_parent(parent, seed)
            eval_data = dataset(seed + 9000)
            before = score(m, eval_data)
            teach(m, *dataset(seed), 100, 0.008)
            result[seed] = {
                "entry": before,
                "trained": score(m, eval_data),
                "held_out": 48,
                "historical_code": code_metrics(m, hist),
                "switch_orders": {
                    d: m.base.probe_order(d)
                    for d in ("garden", "gallery", "observatory")
                },
            }
            snapshot(db, seed, "course", m)
    dump(report, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("parent", "database", "report"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    run(a.parent, a.database, a.report)
