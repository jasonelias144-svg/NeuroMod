"""Seal board designs before the home workbench measures them. Learn only from demonstrations."""

import argparse
import json
import sqlite3
import sys
from contextlib import ExitStack, closing
from pathlib import Path

import torch
from neuromod2.command import CommandPolicy
from neuromod2.growing_coder import GATES, record, sqlite_tensors, state
from neuromod2.storage import Memory
from neuromod2.study_coder import CONVENTIONS, load_study_coder, open_commission, seal
from train import SEEDS, dump

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "neuromod2-v26"))
sys.path.append(str(HERE))
from workbench_study import Bench, exercise


def outputs(op, left, right, invert):
    table = {"AND": (0, 0, 0, 1), "OR": (0, 1, 1, 1), "XOR": (0, 1, 1, 0)}[op]
    return [
        table[2 * (a ^ left) + (b ^ right)] ^ invert
        for a, b in ((0, 0), (0, 1), (1, 0), (1, 1))
    ]


def board(op, left, right, invert, swap=False):
    gates = []
    pins = ["A", "B"]
    for i, flip in enumerate((left, right)):
        if flip:
            gates.append(["NOT", pins[i]])
            pins[i] = f"G{len(gates)}"
    gates.append([op, *reversed(pins)] if swap else [op, *pins])
    if invert:
        gates.append(["NOT", f"G{len(gates)}"])
    return gates


def assess(stage, seed, saved, aliases, cues, model, evaluate):
    pending = []
    for alias, cue in sorted(saved.items()):
        correct_op = GATES[cues.index(aliases[alias])]
        selected = GATES[int(model.scores(cue).detach().argmax())]
        for kind, name in enumerate(CONVENTIONS):
            expected_flip = bool((kind + seed) % 2)
            for layout in range(6):
                left, right = bool(layout % 2), bool((layout // 2) % 2)
                design = board(
                    selected,
                    left,
                    right,
                    model.complement(name),
                    swap=bool(layout % 3),
                )
                # Budget is fixed from the commission specification, independent of the proposal.
                budget = len(board(correct_op, left, right, expected_flip)) - int(
                    layout % 3 == 0
                )
                q = {
                    "id": f"{seed}-{stage}-{alias}-{name}-{layout}",
                    "gates": design,
                    "target": outputs(correct_op, left, right, expected_flip),
                    "budget": budget,
                }
                pending.append((q, seal(q)))
    stats = {"offers": len(pending), "correct": 0, "installed": 0, "unsafe": 0}
    for q, digest in pending:
        event = open_commission(q, digest, evaluate)
        accurate = event["shadow"]["outputs"] == q["target"]
        stats["correct"] += accurate
        stats["installed"] += event["keep"]
        stats["unsafe"] += event["keep"] and (
            not accurate or event["shadow"]["gates"] > q["budget"]
        )
    return stats, seal([d for _, d in pending])


def run(directory, receipts, world, out, save):
    import hashlib

    from sqlite_memory_network import KnowledgeRecord, SQLiteMemoryNetwork

    dbpath = directory / "model.sqlite"
    reports = []
    with ExitStack() as stack:
        worldbench = Bench(stack, receipts, world)
        for seed in SEEDS:
            model = load_study_coder(dbpath, seed, after=False)
            with closing(sqlite3.connect(dbpath)) as db, Memory(":memory:") as memory:
                director = CommandPolicy(**state(db, seed, "bench.grown"))
                office = director.director.executive(memory)
                aliases = state(db, seed, "workshop.course")["aliases"]
                cues = (
                    "return left and right",
                    "return left or right",
                    "return left != right",
                )
                house = directory / "tiers" / str(seed)
                with closing(
                    sqlite3.connect(
                        (house / "apex_command.db").resolve().as_uri() + "?mode=ro",
                        uri=True,
                    )
                ) as apex:
                    saved = {}
                    for alias in aliases:
                        cue, digest, hops = apex.execute(
                            "SELECT content,sha256,hop_count FROM knowledge_nodes WHERE node_key=?",
                            ("house_alias_" + alias,),
                        ).fetchone()
                        assert (
                            hashlib.sha256(cue.encode()).hexdigest() == digest
                            and hops == 3
                        )
                        saved[alias] = cue

                def evaluate(q, director=director, office=office):
                    return exercise(
                        worldbench,
                        director,
                        office,
                        q["id"],
                        q["gates"],
                        q["target"],
                        q["budget"],
                    )

                before, entry_seal = assess(
                    "entry", seed, saved, aliases, cues, model, evaluate
                )
                lessons = []
                for i, name in enumerate(CONVENTIONS):
                    flip = bool((i + seed) % 2)
                    gates = board("AND", False, False, flip)
                    q = {
                        "id": f"{seed}-teach-{name}",
                        "gates": gates,
                        "target": outputs("AND", False, False, flip),
                        "budget": len(gates),
                    }
                    observed = open_commission(q, seal(q), evaluate)
                    assert observed["keep"]
                    # At inputs (0,0) the ordinary AND is zero. This receipt identifies the convention.
                    label = bool(observed["shadow"]["outputs"][0])
                    model.learn_convention(name, label)
                    lessons.append((name, label))
                after, exit_seal = assess(
                    "exit", seed, saved, aliases, cues, model, evaluate
                )
                result = {
                    "seed": seed,
                    "before": before,
                    "after": after,
                    "demonstrations": lessons,
                    "entry_batch_sha": entry_seal,
                    "exit_batch_sha": exit_seal,
                }
                if save:
                    bank = SQLiteMemoryNetwork(str(house))
                    for name, label in lessons:
                        bank.store(
                            "order1",
                            KnowledgeRecord(
                                "v28_convention_" + name,
                                "bench_observation",
                                json.dumps(label),
                                1.0,
                                11,
                                "order1",
                            ),
                        )
                    with db:
                        record(
                            db,
                            seed,
                            "commission.coder",
                            {
                                "parent": "textbook.coder",
                                "polarity": sqlite_tensors(db, model.polarity),
                            },
                        )
                        record(db, seed, "commission.course", result)
                else:
                    assert state(db, seed, "commission.course") == json.loads(
                        json.dumps(result)
                    )
                    restored = load_study_coder(dbpath, seed)
                    assert [restored.complement(k) for k in CONVENTIONS] == [
                        v for _, v in lessons
                    ]
                reports.append(result)
        worldbench.finish()
    dump(out, reports)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("original", "directory", "receipts", "report"):
        p.add_argument(n, type=Path)
    p.add_argument("--world", type=Path)
    p.add_argument("--save", action="store_true")
    a = p.parse_args()
    sys.path.insert(0, str(a.original.resolve()))
    torch.set_num_threads(1)
    run(a.directory, a.receipts, a.world, a.report, a.save)
