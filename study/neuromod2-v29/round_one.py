"""Rehearse trusted live coding lessons, continue saved v28 coders, and test separate programs."""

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
from neuromod2.runtime_coder import RuntimeCoder
from neuromod2.study_coder import load_study_coder

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "neuromod2-v28"))
from train import SEEDS, dump, metrics, rows

PRIOR_SHA = "3dc5b815cc2084900d5e0b4752a0b062e7055734f27beb6cef84d278659debdb"
HELD = ("sp_02_rle_codec", "sp_06_trust_cascade")
CUES = ("return left and right", "return left or right", "return left != right")


def course_inputs():
    from live_execution_sandbox import LiveExecutionSandbox
    from runtime_error_self_repair_sim import RUNTIME_CHALLENGES, parse_exception_type
    from sandbox_self_play_arena_sim import SELF_PLAY_TASKS

    bench = LiveExecutionSandbox()
    items = []
    training = []
    held = []
    for ch in RUNTIME_CHALLENGES:
        first = bench.execute_python(ch.draft_code, ch.test_harness)
        retry = bench.execute_python(ch.repaired_code, ch.test_harness)
        assert (
            first.executed
            and not first.passed
            and parse_exception_type(first.stderr) == ch.expected_error
            and retry.passed
        )
        items.append((ch.challenge_id, ch.expected_error))
        training.append(ch.repaired_code)
    for task in SELF_PLAY_TASKS:
        run = bench.execute_python(task.source_code, task.test_harness)
        assert run.executed and run.passed
        items.append((task.task_id, "passed"))
        (held if task.task_id in HELD else training).append(task.source_code)
    return items, training, held


def study(before, training, held, historical):
    t = before.tokens
    hist = {tuple(row[:6]) for row in historical.tolist()}
    train = torch.tensor([r for r in rows(training, t) if r[:6] not in hist])
    excluded = hist | {tuple(r[:6]) for r in train.tolist()}
    test = torch.tensor([r for r in rows(held, t) if r[:6] not in excluded])
    old = before.coder(historical[:64, :6]).detach()
    model = RuntimeCoder.from_study(before)
    drift = float((model.coder(historical[:64, :6]).detach() - old).abs().max())
    assert drift < 1e-4
    datasets = {
        "trained": train,
        "two_withheld_programs": test,
        "historical": historical,
    }

    def outcomes():
        return {name: metrics(model.coder, d) for name, d in datasets.items()}

    entry = outcomes()
    opt = torch.optim.AdamW(model.coder.parameters(), lr=0.00024)
    for _ in range(3):
        for idx in torch.randperm(len(train)).split(64):
            b = train[idx]
            opt.zero_grad()
            F.cross_entropy(model.coder(b[:, :6]), b[:, 6]).backward()
            opt.step()
    return model, {
        "entry": entry,
        "exit": outcomes(),
        "growth_logit_drift": drift,
        "steps": 3 * ((len(train) + 63) // 64),
        "previous_gates": [int(model.scores(c).detach().argmax()) for c in CUES],
    }


def run(prior, directory):
    from sqlite_memory_network import KnowledgeRecord, SQLiteMemoryNetwork

    if hashlib.sha256(prior.read_bytes()).hexdigest() != PRIOR_SHA:
        raise ValueError("Unexpected v28 parent")
    directory.mkdir(parents=True, exist_ok=False)
    with ZipFile(prior) as z:
        for item in z.namelist():
            rel = item.split("/", 1)[-1]
            if rel in ("model.sqlite", "holdout.npy") or rel.startswith("tiers/"):
                path = directory / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(z.read(item))
    dbpath = directory / "model.sqlite"
    with closing(sqlite3.connect(dbpath)) as db:
        inherited = {
            "states": list(
                db.execute("SELECT seed,role,sha256 FROM states ORDER BY seed,role")
            ),
            "tensors": list(
                db.execute("SELECT sha,length(data) FROM coder_tensors ORDER BY sha")
            ),
        }
    dump(directory / "inherited.json", inherited)
    historical = torch.from_numpy(
        np.load(directory / "holdout.npy", allow_pickle=False)
    )
    items, training, held = course_inputs()
    reports = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        previous = load_study_coder(dbpath, seed)
        model, result = study(previous, training, held, historical)
        result["seed"] = seed
        with closing(sqlite3.connect(dbpath)) as db, db:
            parent = state(db, seed, "textbook.course")
            assert result["entry"]["historical"] == parent["after"]["v27"]
            record(
                db,
                seed,
                "runtime.coder",
                {"width": 896, "tensors": sqlite_tensors(db, model)},
            )
            record(db, seed, "runtime.course", result)
        reports.append(result)
        bank = SQLiteMemoryNetwork(str(directory / "tiers" / str(seed)))
        for key, outcome in items:
            bank.store(
                "order1",
                KnowledgeRecord(
                    "v29_fixture_" + key,
                    "runtime_observation",
                    outcome,
                    1.0,
                    12,
                    "order1",
                ),
            )
    dump(
        directory / "course.json",
        {
            "seeds": reports,
            "trusted_fixtures": items,
            "held_from_gradient_updates": HELD,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "prior", "directory"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    sys.path.insert(0, str(a.original.resolve()))
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(a.prior, a.directory)
