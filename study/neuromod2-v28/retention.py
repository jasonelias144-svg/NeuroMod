"""Measure both serialized checkpoints and count the actual graph and memory separately."""

import argparse
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
from neuromod2.growing_coder import state
from neuromod2.study_coder import load_study_coder
from train import SEEDS, dump, metrics


def inventory(root):
    path = root / "model.sqlite"
    holdout = torch.from_numpy(np.load(root / "holdout.npy", allow_pickle=False))
    report = {}
    with (
        closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db,
        torch.no_grad(),
    ):
        blobs, payload = db.execute(
            "select count(*),sum(length(data)) from coder_tensors"
        ).fetchone()
        for seed in SEEDS:
            first = load_study_coder(path, seed, after=False)
            last = load_study_coder(path, seed)
            drift = 0.0
            for b in holdout.split(128):
                drift = max(
                    drift,
                    float((first.coder(b[:, :6]) - last.coder(b[:, :6])).abs().max()),
                )
            assert drift == 0
            result = metrics(last.coder, holdout)
            assert result == state(db, seed, "textbook.course")["after"]["v27"]
            sizes = {k: v.numel() for k, v in last.named_parameters()}
            tiers = {}
            for p in sorted((root / "tiers" / str(seed)).glob("*.db")):
                with closing(
                    sqlite3.connect(p.resolve().as_uri() + "?mode=ro", uri=True)
                ) as tier:
                    tiers[p.stem] = tier.execute(
                        "select count(*) from knowledge_nodes"
                    ).fetchone()[0]
            report[seed] = {
                "tensors": sizes,
                "active_including_director": sum(sizes.values()) + 9,
                "tier_rows": tiers,
                "v27_holdout_after_commons": result,
                "maximum_logit_change_in_commons": drift,
            }
    return {
        "seeds": report,
        "original": {
            "width": [768, 832],
            "layers": [2, 2],
            "coder_params": [1919488, 2124416],
            "step": [340, 388],
            "tier_rows": [2924, 2976],
        },
        "native": {
            "active_per_seed": [1921804, report[7]["active_including_director"]],
            "dense_connections": [1818624, 2023424],
            "embedding": 98304,
            "states_all_seeds": [910, 930],
            "tensor_blobs_all_seeds": [45, blobs],
            "tensor_bytes_all_seeds": [38435900, payload],
            "inherited_buffers_per_seed": 1918,
            "inherited_frozen_scalars_by_seed": {
                "7": 16,
                "19": 16,
                "36": 16,
                "42": 20,
                "99": 20,
            },
            "tier_nodes_all_seeds": [
                460,
                sum(sum(x["tier_rows"].values()) for x in report.values()),
            ],
        },
        "optional_shared_frozen_qwen": 494032768,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("report", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    dump(a.report, inventory(a.directory))
