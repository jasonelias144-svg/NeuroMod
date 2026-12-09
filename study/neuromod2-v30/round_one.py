"""Continue the five v29 coders on repository sources and reserve two whole modules."""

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
from neuromod2.growing_coder import record, sqlite_tensors, state
from neuromod2.repo_coder import RepoCoder
from neuromod2.runtime_coder import load_runtime_coder
from train import SEEDS, dump, metrics, rows

PRIOR_SHA = "b9c4e82168b820347c15dae5c2f0e338ae68cac3e5b141f8ee96c59b5d205d4d"
TRAIN = (
    "repo_dependency_graph_sim.py",
    "transactional_repo_patcher_sim.py",
    "multi_file_refactor_agent_sim.py",
    "neuromod_micro_pkg/kernel.py",
)
HELD = ("neuromod_micro_pkg/ledger.py", "neuromod_micro_pkg/test_micro_pkg.py")


def datasets(original, tokens, historical):
    from runtime_error_self_repair_sim import RUNTIME_CHALLENGES
    from sandbox_self_play_arena_sim import SELF_PLAY_TASKS

    held_ids = {"sp_02_rle_codec", "sp_06_trust_cascade"}
    prior_training = [c.repaired_code for c in RUNTIME_CHALLENGES] + [
        t.source_code for t in SELF_PLAY_TASKS if t.task_id not in held_ids
    ]
    historical_contexts = {tuple(r[:6]) for r in historical.tolist()}
    rehearsal = [
        r for r in rows(prior_training, tokens) if r[:6] not in historical_contexts
    ]
    excluded_v29 = historical_contexts | {r[:6] for r in rehearsal}
    v29 = [
        r
        for r in rows(
            [t.source_code for t in SELF_PLAY_TASKS if t.task_id in held_ids], tokens
        )
        if r[:6] not in excluded_v29
    ]
    protected = historical_contexts | {r[:6] for r in v29}
    repo = [
        r
        for r in rows([(original / n).read_text() for n in TRAIN], tokens)
        if r[:6] not in protected
    ]
    rng = np.random.default_rng(300)
    train = [repo[i] for i in rng.choice(len(repo), 1024, replace=False)]
    train.extend(rehearsal[i] for i in rng.choice(len(rehearsal), 256, replace=False))
    used = protected | {r[:6] for r in train}
    held = [
        r
        for r in rows([(original / n).read_text() for n in HELD], tokens)
        if r[:6] not in used
    ]
    return {
        "training": torch.tensor(train),
        "withheld_modules": torch.tensor(held),
        "v29": torch.tensor(v29),
        "historical": historical,
    }


def scores(model, course):
    return {k: metrics(model.coder, v) for k, v in course.items()}


def run(original, prior, directory):
    from sqlite_memory_network import KnowledgeRecord, SQLiteMemoryNetwork

    with prior.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != PRIOR_SHA:
            raise ValueError("Unexpected v29 parent")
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
        previous = load_runtime_coder(dbpath, seed)
        course = datasets(original, previous.tokens, hist)
        with torch.no_grad():
            old = previous.coder(hist[:64, :6])
        model = RepoCoder.from_runtime(previous)
        drift = float((model.coder(hist[:64, :6]).detach() - old).abs().max())
        assert drift < 1e-4

        entry = scores(model, course)
        opt = torch.optim.AdamW(model.coder.parameters(), lr=0.00018)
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
            previous_exit = state(db, seed, "runtime.course")["exit"]
            for now, oldkey in (
                ("v29", "two_withheld_programs"),
                ("historical", "historical"),
            ):
                assert entry[now]["correct"] == previous_exit[oldkey]["correct"]
                assert entry[now]["windows"] == previous_exit[oldkey]["windows"]
            record(
                db,
                seed,
                "repo.coder",
                {"width": 960, "tensors": sqlite_tensors(db, model)},
            )
            record(db, seed, "repo.course", result)
        bank = SQLiteMemoryNetwork(str(directory / "tiers" / str(seed)))
        for name in TRAIN:
            bank.store(
                "order1",
                KnowledgeRecord(
                    "v30_module_" + name,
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
