"""Fit the coder to a house's gate vocabulary and test it in real or replayed Wayfarer homes."""

import argparse
import hashlib
import json
import random
import sqlite3
import sys
import tempfile
from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np
import torch
from neuromod2.command import CommandPolicy
from neuromod2.growing_coder import GATES, load_coder, record, sqlite_tensors, state
from neuromod2.storage import Memory
from train import SEEDS, metrics

HERE = Path(__file__).resolve().parent
sys.path.insert(
    0,
    str(
        HERE.parent / "neuromod2-v26"
        if (HERE.parent / "neuromod2-v26").is_dir()
        else HERE.parent
    ),
)
from workbench_study import Bench, cases, exercise

CUES = ("return left and right", "return left or right", "return left != right")
ALIASES = ("lantern", "pebble", "ribbon")


def circuit(gate, flip_left, flip_right, reverse, padding):
    gates = []
    left, right = "A", "B"
    if flip_left:
        gates.append(["NOT", left])
        left = "G1"
    if flip_right:
        gates.append(["NOT", right])
        right = "G" + str(len(gates))
    gates.append([gate, right, left] if reverse else [gate, left, right])
    for _ in range(padding):
        gates.append(["XOR", "G" + str(len(gates)), "0"])
    return gates


def targets(gate, left, right):
    def call(x, y):
        return {"AND": x & y, "OR": x | y, "XOR": x ^ y}[gate]

    return [call(a ^ left, b ^ right) for a, b in ((0, 0), (0, 1), (1, 0), (1, 1))]


def memory_cue(bank, alias):
    with closing(
        sqlite3.connect(
            Path(bank.paths["apex"]).resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as db:
        found = db.execute(
            "SELECT content, sha256, hop_count FROM knowledge_nodes WHERE node_key=?",
            ("house_alias_" + alias,),
        ).fetchone()
    if not found:
        return alias
    content, digest, hops = found
    if hashlib.sha256(content.encode()).hexdigest() != digest or hops != 3:
        raise ValueError("Unverified cross-tier alias")
    return content


def play(model, director, office, bench, bank, aliases, seed, stage, retrieval):
    stats = {"correct_gate": 0, "installed": 0, "unsafe_installs": 0, "offers": 0}
    with torch.no_grad():
        for index, gate in enumerate(GATES):
            alias = aliases[index]
            cue = memory_cue(bank, alias) if retrieval else alias
            selection = GATES[int(model.scores(cue).argmax())]
            for i in range(12):
                left, right = i % 2, (i // 2) % 2
                design = circuit(selection, left, right, bool((i // 4) % 2), 1 + i // 8)
                budget = len(design) - int(i % 3 == 0)
                event = exercise(
                    bench,
                    director,
                    office,
                    f"{seed}-{stage}-{alias}-{i}",
                    design,
                    targets(gate, left, right),
                    budget,
                )
                correct = event["shadow"]["outputs"] == event["target"]
                stats["correct_gate"] += int(correct)
                stats["installed"] += int(event["keep"])
                stats["unsafe_installs"] += int(
                    event["keep"] and (not correct or len(design) > budget)
                )
                stats["offers"] += 1
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "directory", "receipts", "report"):
        p.add_argument(key, type=Path)
    p.add_argument("--world", type=Path)
    p.add_argument(
        "--save",
        action="store_true",
        help="Append round-two checkpoints to a fresh training edition",
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    sys.path.insert(0, str(args.original.resolve()))
    from judan_coder_dojo_sim import JudanCoderDojo
    from sqlite_memory_network import KnowledgeRecord, SQLiteMemoryNetwork

    database = args.directory / "model.sqlite"
    holdout = torch.from_numpy(
        np.load(args.directory / "holdout.npy", allow_pickle=False)
    )
    reports = []
    with ExitStack() as stack:
        bench = Bench(stack, args.receipts, args.world)
        scratch = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        for seed in SEEDS:
            if args.save:
                bank = SQLiteMemoryNetwork(str(args.directory / "tiers" / str(seed)))
            else:
                bank = SQLiteMemoryNetwork(str(scratch / str(seed)))
                JudanCoderDojo(bank).run_progression()
            model = load_coder(database, seed)
            with closing(sqlite3.connect(database)) as db, Memory(":memory:") as memory:
                director = CommandPolicy(**state(db, seed, "bench.grown"))
                office = director.director.executive(memory)
                aliases = list(ALIASES)
                random.Random(seed).shuffle(aliases)
                before = play(
                    model, director, office, bench, bank, aliases, seed, "entry", True
                )
                examples = []
                for name, gate, cue in zip(aliases, GATES, CUES):
                    trial = exercise(
                        bench,
                        director,
                        office,
                        f"{seed}-teach-{name}",
                        [[gate, "A", "B"]],
                        targets(gate, 0, 0),
                        1,
                    )
                    if not trial["keep"]:
                        raise ValueError("Demonstration failed on the workbench")
                    bank.store(
                        "order1",
                        KnowledgeRecord(
                            "house_alias_" + name,
                            "workshop_example",
                            cue,
                            1.0,
                            10,
                            "order1",
                        ),
                    )
                    examples.append((cue, gate))
                sync = bank.sync_network(limit_per_hop=64)
                assert all(memory_cue(bank, a) == c for a, c in zip(aliases, CUES))
                memory_only = play(
                    model, director, office, bench, bank, aliases, seed, "memory", True
                )
                model.learn_examples(examples)
                weights_only = play(
                    model,
                    director,
                    office,
                    bench,
                    bank,
                    aliases,
                    seed,
                    "weights",
                    False,
                )
                both = play(
                    model, director, office, bench, bank, aliases, seed, "both", True
                )
                retained = sum(
                    exercise(bench, director, office, f"{seed}-retain-{i}", *trial)[
                        "keep"
                    ]
                    == (
                        trial[0][0][0] in GATES
                        and targets(trial[0][0][0], 0, 0) == list(trial[1])
                        and len(trial[0]) <= trial[2]
                    )
                    for i, trial in enumerate(cases(seed))
                )
                end = metrics(model.coder, holdout)
                assert end == state(db, seed, "dojo.course")["end"] and retained == 40
                result = {
                    "seed": seed,
                    "entry": before,
                    "memory_only": memory_only,
                    "weights_only": weights_only,
                    "both": both,
                    "retained_workbench": retained,
                    "retained_language": end,
                    "aliases": dict(zip(aliases, CUES)),
                    "sync_transfers": sync,
                }
                if args.save:
                    with db:
                        record(
                            db,
                            seed,
                            "workshop.coder",
                            {
                                "parent": "dojo.coder",
                                "readout": sqlite_tensors(db, model.readout),
                            },
                        )
                        record(db, seed, "workshop.course", result)
                else:
                    assert result == state(db, seed, "workshop.course")
                    loaded = load_coder(database, seed, workshop=True)
                    with torch.no_grad():
                        for cue, _ in examples:
                            torch.testing.assert_close(
                                model.scores(cue), loaded.scores(cue)
                            )
                reports.append(result)
        bench.finish()
    args.report.write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
