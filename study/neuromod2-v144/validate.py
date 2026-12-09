"""Recheck original-course retention and the inherited coder before and after the Commons."""

import argparse
import io
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from course import code_metrics, dataset, score
from neuromod2.origin import PREFIX, SEEDS, OriginResident, load_route, parent_database


def validate(archive, database, scores, commons):
    with ZipFile(archive) as z:
        hist = torch.from_numpy(
            np.load(io.BytesIO(z.read(PREFIX + "holdout.npy")), allow_pickle=False)
        )
    with (
        parent_database(archive) as prior,
        closing(
            sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db,
    ):
        for seed in SEEDS:
            m = OriginResident.from_parent(prior, seed)
            assert sum(p.numel() for p in m.router.parameters()) == 833
            assert code_metrics(m, hist) == scores[str(seed)]["historical_code"]
            for phase in ("course", "commons"):
                load_route(db, m, seed, phase)
                assert code_metrics(m, hist) == scores[str(seed)]["historical_code"]
                expected = (
                    scores[str(seed)]["trained"]
                    if phase == "course"
                    else commons[str(seed)]["original_retained"]
                )
                assert score(m, dataset(seed + 9000)) == expected
                assert {
                    d: m.base.probe_order(d)
                    for d in ("gallery", "garden", "observatory")
                } == scores[str(seed)]["switch_orders"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("database", type=Path)
    p.add_argument("--reports", type=Path, default=Path(__file__).resolve().parent)
    a = p.parse_args()
    torch.set_num_threads(1)
    validate(
        a.parent,
        a.database,
        json.loads((a.reports / "course.json").read_text()),
        json.loads((a.reports / "commons.json").read_text()),
    )
