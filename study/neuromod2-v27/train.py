"""Run the ten supplied katas and independently train the PyTorch coder across widths."""

import argparse
import hashlib
import json
import random
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn.functional as F
from neuromod2.command import CommandPolicy, Evidence
from neuromod2.growing_coder import (
    LEX,
    WIDTHS,
    GrowingCoder,
    record,
    sqlite_tensors,
    state,
)
from neuromod2.storage import Memory

SEEDS = (7, 19, 36, 42, 99)
SPECIALS = ["<PAD>", "<UNK>", "<BOS>", "<EOS>"]


def make_data(source, katas):
    paths = sorted(source.glob("*.py"))
    # Stable split by filename, including an explicit exclusion for the kata definition.
    testfiles = [
        p
        for p in paths
        if int(hashlib.sha256(p.name.encode()).hexdigest()[:8], 16) % 5 == 0
        and p.name != "judan_coder_dojo_sim.py"
    ]
    trainfiles = [p for p in paths if p not in testfiles]
    texts = [p.read_text() for p in trainfiles]
    count = Counter(t for text in texts for t in LEX.findall(text))
    vocabulary = SPECIALS + [t for t, _ in count.most_common(1020)]
    lookup = {t: i for i, t in enumerate(vocabulary)}

    def sample(documents, cap, seed, excluded=None):
        rows = set()
        rng = random.Random(seed)
        for text in documents:
            ids = [lookup.get(t, 1) for t in LEX.findall(text)]
            take = rng.sample(
                range(max(0, len(ids) - 6)), min(400, max(0, len(ids) - 6))
            )
            rows.update(tuple(ids[j : j + 7]) for j in take)
        if excluded:
            rows = {r for r in rows if r[:6] not in excluded}
        rows = sorted(rows)
        return torch.tensor(rng.sample(rows, min(len(rows), cap)))

    training = sample(texts, 4096, 271)
    lessons = [
        sample([k.source_code, k.created_utility_code], 256, k.dan_rank) for k in katas
    ]
    seen = {tuple(row[:6]) for data in [training, *lessons] for row in data.tolist()}
    test = sample([p.read_text() for p in testfiles], 1024, 272, seen)
    return vocabulary, training, lessons, test, [p.name for p in testfiles]


@torch.no_grad()
def metrics(model, data):
    scores = torch.cat([model(x[:, :6]) for x in data.split(128)])
    return {
        "loss": round(F.cross_entropy(scores, data[:, 6]).item(), 6),
        "correct": int((scores.argmax(1) == data[:, 6]).sum()),
        "windows": len(data),
    }


def original_parity(source):
    from neurogenic_coder_weights import NeurogenicCoderNet

    path = source / "models/neuromod-coder-neurogenic/weights_judan_10dan.npz"
    with np.load(path, allow_pickle=False) as z:
        model = GrowingCoder.from_numpy_release(z)
    original = NeurogenicCoderNet.load_checkpoint(str(path.parent))
    ids = np.random.default_rng(27).integers(0, 1024, (128, 6))
    with torch.no_grad():
        output = model(torch.tensor(ids)).numpy()
    reference = original.forward(ids)[0]
    np.testing.assert_allclose(output, reference, rtol=2e-5, atol=5e-5)
    return float(np.max(np.abs(reference - output)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "prior", "directory"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    source = args.original.resolve()
    sys.path.insert(0, str(source))
    from judan_coder_dojo_sim import (
        CODING_CURRICULUM,
        JudanCoderDojo,
        execute_kata_canary,
    )
    from sqlite_memory_network import SQLiteMemoryNetwork

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.directory.mkdir(parents=True, exist_ok=True)
    database = args.directory / "model.sqlite"
    if database.exists():
        raise FileExistsError(database)
    if (
        hashlib.sha256(args.prior.read_bytes()).hexdigest()
        != "607ecb8690a854c5d0e9d820fc3a8b8082dc8b546ab9c265aa89f58bda2a7f00"
    ):
        raise ValueError("Unrecognized v26 checkpoint")
    with ZipFile(args.prior) as z:
        database.write_bytes(z.read(args.prior.stem + "/model.sqlite"))
    vocab, train, lessons, test, testfiles = make_data(source, CODING_CURRICULUM)
    report = {
        "holdout_files": testfiles,
        "training_windows": len(train),
        "parity_max_abs": original_parity(source),
        "seeds": [],
    }
    np.save(args.directory / "holdout.npy", test.numpy(), allow_pickle=False)
    for seed in SEEDS:
        torch.manual_seed(seed)
        bank = SQLiteMemoryNetwork(str(args.directory / "tiers" / str(seed)))
        model = GrowingCoder(len(vocab))
        start = metrics(model, test)
        logs = []

        with closing(sqlite3.connect(database)) as lineage:
            parent = state(lineage, seed, "bench.grown")
        director = CommandPolicy(**parent)

        def promote(kata, width, *, model=model, logs=logs, director=director):
            # A wrong expected value supplies a negative control for every promotion.
            with Memory(":memory:") as memory:
                office = director.director.executive(memory)
                routes = []
                for exercise, expected in (
                    (kata, True),
                    (replace(kata, expected_result=object()), False),
                ):
                    passed, _ = execute_kata_canary(exercise)
                    admit, path = director.dispatch(
                        Evidence(True, (passed,), (True,)), office
                    )
                    if admit != expected:
                        raise ValueError(
                            "Director disagrees with the exercise verifier"
                        )
                    routes.append(path)
            previous = model(test[:32, :6]).detach()
            model.widen(width)
            drift = (previous - model(test[:32, :6])).abs().max().item()
            assert drift < 1e-4
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=0.003 if kata.dan_rank < 5 else 0.0015
            )
            training = torch.cat([train, lessons[kata.dan_rank - 1]])
            order = torch.randperm(len(training))
            for indices in order.split(128):
                batch = training[indices]
                optimizer.zero_grad()
                F.cross_entropy(model(batch[:, :6]), batch[:, 6]).backward()
                optimizer.step()
            logs.append(
                {
                    "dan": kata.dan_rank,
                    "director_routes": routes,
                    "width": width,
                    "steps": len(order.split(128)),
                    "params": sum(p.numel() for p in model.parameters()),
                    "widen_logit_drift": drift,
                }
            )
            return {}

        dojo = JudanCoderDojo(bank).run_progression(on_rank_up=promote)
        assert dojo["judan_certified"] and dojo["utilities_created"] == 10
        end = metrics(model, test)
        with sqlite3.connect(database) as db:
            parent = state(db, seed, "bench.grown")
            record(
                db,
                seed,
                "dojo.coder",
                {
                    "tensors": sqlite_tensors(db, model),
                    "hidden": WIDTHS[-1],
                    "vocabulary": vocab,
                    "director_parent_sha": hashlib.sha256(
                        json.dumps(
                            parent, sort_keys=True, separators=(",", ":")
                        ).encode()
                    ).hexdigest(),
                },
            )
            record(
                db,
                seed,
                "dojo.course",
                {"start": start, "end": end, "promotions": logs},
            )
        report["seeds"].append(
            {
                "seed": seed,
                "start": start,
                "end": end,
                "promotions": logs,
                "kata_passes": 10,
                "supplied_utilities": 10,
            }
        )
    (args.directory / "training.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
