"""Measure both serialized checkpoints and count the actual graph and memory separately."""

import argparse
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
from neuromod2.bridge_coder import load_bridge_coder
from neuromod2.growing_coder import state
from neuromod2.studio_coder import load_studio
from round_one import SEEDS, dump, metrics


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
        nstates = db.execute("select count(*) from states").fetchone()[0]
        for seed in SEEDS:
            first = load_studio(path, seed, after=False)
            last = load_studio(path, seed)
            drift = 0.0
            for b in holdout.split(128):
                drift = max(
                    drift,
                    float((first.coder(b[:, :6]) - last.coder(b[:, :6])).abs().max()),
                )
            assert drift == 0
            result = metrics(last.coder, holdout)
            assert result == state(db, seed, "studio.course")["exit"]["historical"]
            sizes = {k: v.numel() for k, v in last.named_parameters()}
            tiers = {}
            for p in sorted((root / "tiers" / str(seed)).glob("*.db")):
                with closing(
                    sqlite3.connect(p.resolve().as_uri() + "?mode=ro", uri=True)
                ) as tier:
                    tiers[p.stem] = tier.execute(
                        "select count(*) from knowledge_nodes"
                    ).fetchone()[0]
            prior = load_bridge_coder(path, seed)
            unchanged = all(
                torch.equal(a, b)
                for a, b in zip(prior.repair.parameters(), last.repair.parameters())
            )
            assert unchanged and torch.equal(
                prior.polarity.weight, last.polarity.weight
            )
            assert all(
                torch.equal(a, b)
                for a, b in zip(
                    prior.release_gate.parameters(), last.release_gate.parameters()
                )
            )
            assert all(
                torch.equal(a, b)
                for a, b in zip(prior.decoders.parameters(), last.decoders.parameters())
            )
            cues = (
                "return left and right",
                "return left or right",
                "return left != right",
            )
            report[seed] = {
                "v29_repair_weights_retained": unchanged,
                "v31_desk_decoders_retained": True,
                "v30_release_weights_retained": True,
                "gate_predictions_before_after": [
                    [int(m.scores(c).argmax()) for c in cues] for m in (prior, last)
                ],
                "tensors": sizes,
                "active_including_director": sum(sizes.values()) + 9,
                "tier_rows": tiers,
                "v27_holdout_after_commons": result,
                "maximum_logit_change_in_commons": drift,
            }
    return {
        "seeds": report,
        "original": {
            "width": [1024, 1088],
            "layers": [2, 2],
            "coder_params": [2788352, 3026048],
            "step": [628, 676],
            "tier_rows": [3007, 3008],
        },
        "native": {
            "active_per_seed": [2791509, report[7]["active_including_director"]],
            "dense_connections": [
                2686976,
                sum(
                    report[7]["tensors"][k]
                    for k in (
                        "coder.input.weight",
                        "coder.residual.weight",
                        "coder.output.weight",
                    )
                ),
            ],
            "embedding": 98304,
            "states_all_seeds": [990, nstates],
            "tensor_blobs_all_seeds": [224, blobs],
            "tensor_bytes_all_seeds": [234842380, payload],
            "inherited_buffers_per_seed": 1918,
            "inherited_frozen_scalars_by_seed": {
                "7": 16,
                "19": 16,
                "36": 16,
                "42": 20,
                "99": 20,
            },
            "tier_nodes_all_seeds": [
                675,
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
