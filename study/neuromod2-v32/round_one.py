"""Continue the five v31 coders on the coding studio with four earlier retention tests."""

import argparse
import hashlib
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn.functional as F
from bridge_datasets import datasets as previous_datasets
from neuromod2.bridge_coder import load_bridge_coder
from neuromod2.growing_coder import record, sqlite_tensors, state
from neuromod2.studio_coder import StudioCoder
from train import SEEDS, dump, metrics, rows

PRIOR_SHA = "a9415abe206d734ecf09fdb89fa46cc2778b57bd919b1d2b7979f3dc8a9b6c75"
TRAIN = (
    "nl_coding_intent_router_sim.py",
    "live_session_orchestrator_sim.py",
    "v32_coding_studio_capstone_sim.py",
)
HELD = ("neuromod_coder_cli.py", "studio_telemetry_dashboard_sim.py")


def datasets(original, tokens, historical):
    previous = previous_datasets(original, tokens, historical)
    held = {
        "historical": historical,
        "v29": previous["v29"],
        "v30": previous["v30"],
        "v31": previous["withheld_bridge"],
    }
    protected = {tuple(row[:6]) for tensor in held.values() for row in tensor.tolist()}
    fresh = [
        row
        for row in rows([(original / n).read_text() for n in TRAIN], tokens)
        if row[:6] not in protected
    ]
    rng = np.random.default_rng(320)
    selected = [fresh[i] for i in rng.choice(len(fresh), 896, replace=False)]
    seen = {r[:6] for r in selected}
    blocked = seen | protected
    practice = [r for r in previous["training"].tolist() if tuple(r[:6]) not in blocked]
    selected.extend(
        tuple(practice[i]) for i in rng.choice(len(practice), 384, replace=False)
    )
    used = protected | {r[:6] for r in selected}
    test = [
        r
        for r in rows([(original / n).read_text() for n in HELD], tokens)
        if r[:6] not in used
    ]
    return {
        **held,
        "training": torch.tensor(selected),
        "withheld_studio": torch.tensor(test),
    }


def scores(model, course):
    return {k: metrics(model.coder, v) for k, v in course.items()}


def run(original, prior, directory):
    from sqlite_memory_network import KnowledgeRecord, SQLiteMemoryNetwork

    with prior.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != PRIOR_SHA:
            raise ValueError("Unexpected v31 parent")
    directory.mkdir(parents=True, exist_ok=False)
    with ZipFile(prior) as z:
        for item in z.namelist():
            rel = item.split("/", 1)[-1]
            if rel in ("model.sqlite", "holdout.npy") or rel.startswith("tiers/"):
                p = directory / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(z.read(item))
    dbpath = directory / "model.sqlite"
    with closing(sqlite3.connect(dbpath)) as db:
        dump(
            directory / "inherited.json",
            {
                "states": list(
                    db.execute("SELECT seed,role,sha256 FROM states ORDER BY seed,role")
                ),
                "tensors": list(
                    db.execute(
                        "SELECT sha,length(data) FROM coder_tensors ORDER BY sha"
                    )
                ),
            },
        )
    hist = torch.from_numpy(np.load(directory / "holdout.npy", allow_pickle=False))
    reports = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        previous = load_bridge_coder(dbpath, seed)
        course = datasets(original, previous.tokens, hist)
        with torch.no_grad():
            old = previous.coder(hist[:64, :6])
        model = StudioCoder.from_bridge(previous)
        drift = float((model.coder(hist[:64, :6]).detach() - old).abs().max())
        assert drift < 1e-4

        entry = scores(model, course)
        opt = torch.optim.AdamW(model.coder.parameters(), lr=0.00015)
        train = course["training"]
        for _ in range(2):
            for ix in torch.randperm(len(train)).split(128):
                b = train[ix]
                opt.zero_grad()
                F.cross_entropy(model.coder(b[:, :6]), b[:, 6]).backward()
                opt.step()
        result = {
            "seed": seed,
            "entry": entry,
            "exit": scores(model, course),
            "growth_logit_drift": drift,
            "steps": 20,
        }
        with closing(sqlite3.connect(dbpath)) as db, db:
            previous_exit = state(db, seed, "bridge.course")["exit"]
            for now, oldkey in (
                ("v29", "v29"),
                ("v30", "v30"),
                ("v31", "withheld_bridge"),
                ("historical", "historical"),
            ):
                assert entry[now]["correct"] == previous_exit[oldkey]["correct"]
                assert entry[now]["windows"] == previous_exit[oldkey]["windows"]
            record(
                db,
                seed,
                "studio.coder",
                {"width": 1088, "tensors": sqlite_tensors(db, model)},
            )
            record(db, seed, "studio.course", result)
        bank = SQLiteMemoryNetwork(str(directory / "tiers" / str(seed)))
        for name in TRAIN:
            bank.store(
                "order1",
                KnowledgeRecord(
                    "v32_module_" + name,
                    "repo_training_source",
                    name,
                    1.0,
                    12,
                    "order1",
                ),
            )
        reports.append(result)
    dump(
        directory / "course.json",
        {"training_files": TRAIN, "withheld_files": HELD, "seeds": reports},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "prior", "directory"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    sys.path.insert(0, str(a.original.resolve()))
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(a.original, a.prior, a.directory)
