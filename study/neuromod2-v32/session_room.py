"""A Wayfarer handoff desk receives confirmed, provisional and late circuit reports."""

import argparse
import itertools
import random
import sqlite3
import sys
import tempfile
from contextlib import ExitStack, closing
from pathlib import Path

import torch
from bench_circuits import DESKS, finish, observe, wiring
from neuromod2.coding_studio import initialize, recall, review
from neuromod2.growing_coder import record, sqlite_tensors, state
from neuromod2.studio_coder import load_studio
from round_one import SEEDS, dump
from workbench_study import Bench


def reading(bits):
    return "".join(map(str, bits))


def teach(world, model, seed, order):
    feedback = []
    for i, (match, publish, newer) in enumerate(itertools.product(range(2), repeat=3)):
        desk = DESKS[i % 3]
        tag = f"{seed}-feedback-{i}"
        table = [0, 0, 0, 1] if i % 2 else [0, 1, 1, 0]
        shadow, wire = observe(world, desk, order, tag, table)
        asked = table if match else [1 - b for b in table]
        measured = model.decode(desk, wire) == asked
        assert measured == bool(match)
        # The demonstration starts with revision 2 on file and offers 3 or 1.
        confirmed = bool(measured and publish and newer)
        finish(world, tag, shadow, confirmed)
        feedback.append([int(measured), publish, newer, int(confirmed)])
    model.teach_memory(feedback)
    return feedback


def trials(world, model, seed, stage, order, notes):
    rng = random.Random(seed + 3200)
    gold = {}
    v30 = {}
    rows = []
    with closing(sqlite3.connect(notes)) as db:
        initialize(db)
    for story in range(5):
        # Sample different truth tables, excluding both teaching tables.
        pool = [
            list(t)
            for t in itertools.product(range(2), repeat=4)
            if t not in ((0, 0, 0, 1), (0, 1, 1, 0), (0, 0, 0, 0), (1, 1, 1, 1))
        ]
        scripts = {desk: rng.sample(pool, 6) for desk in DESKS}
        beats = [
            ("confirmed", 2, True, True),
            ("mismatch", 4, False, True),
            ("draft", 5, True, False),
            ("late", 1, True, True),
            ("revision", 3, True, True),
            ("duplicate", 3, True, True),
        ]
        for j, (kind, offset, match, publish) in enumerate(beats):
            desks = list(DESKS)
            rng.shuffle(desks)
            for desk in desks:
                rev = story * 10 + offset
                table = scripts[desk][j]
                asked = table if match else [1 - b for b in table]
                tag = f"{seed}-{stage}-{story}-{desk}-{kind}"
                shadow, wire = observe(world, desk, order, tag, table)
                with closing(sqlite3.connect(notes)) as db:
                    result = review(
                        db,
                        model,
                        seed,
                        desk,
                        reading(wire),
                        reading(asked),
                        publish,
                        rev,
                    )
                assert result["decoded"] == reading(table)
                finish(world, tag, shadow, result["filed"])
                expected = (
                    match
                    and publish
                    and (desk not in gold or rev > gold[desk]["revision"])
                )
                proposed = {"bits": reading(table), "revision": rev}
                if expected:
                    gold[desk] = proposed
                # Apply the v30 gate to identical conditions without training it.
                old_keep = model.allows(result["matches"], publish)
                if old_keep:
                    v30[desk] = proposed
                # Reopen SQLite and query a desk; verify its independent memory.
                with closing(sqlite3.connect(notes)) as db:
                    seen = recall(db, seed, desk)
                rows.append(
                    {
                        "id": tag,
                        "desk": desk,
                        "kind": kind,
                        "revision": rev,
                        "received": reading(wire),
                        "observed": reading(table),
                        "filed": result["filed"],
                        "expected": expected,
                        "recalled": seen,
                        "wanted": gold.get(desk),
                        "v30_filed": old_keep,
                        "v30_recalled": v30.get(desk),
                    }
                )
    with closing(sqlite3.connect(notes)) as db:
        final = {d: recall(db, seed, d) for d in DESKS}
    return rows, final


def counts(rows):
    return {
        "offers": len(rows),
        "correct_filing": sum(r["filed"] == r["expected"] for r in rows),
        "correct_recall": sum(r["recalled"] == r["wanted"] for r in rows),
        "false_filings": sum(r["filed"] and not r["expected"] for r in rows),
        "missed_filings": sum(not r["filed"] and r["expected"] for r in rows),
        "v30_correct_filing": sum(r["v30_filed"] == r["expected"] for r in rows),
        "v30_correct_recall": sum(r["v30_recalled"] == r["wanted"] for r in rows),
    }


def study(a):
    from sqlite_memory_network import KnowledgeRecord, SQLiteMemoryNetwork

    reports = []
    choices = []
    path = a.directory / "model.sqlite"
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        world = Bench(stack, a.receipts, a.world)
        for seed in SEEDS:
            order = wiring(seed)
            model = load_studio(path, seed, after=False)
            before, _ = trials(
                world, model, seed, "entry", order, Path(tmp) / f"{seed}-entry.db"
            )
            feedback = teach(world, model, seed, order)
            after, final = trials(
                world, model, seed, "exit", order, Path(tmp) / f"{seed}-exit.db"
            )
            r = {
                "seed": seed,
                "before": counts(before),
                "after": counts(after),
                "last_filed": final,
                "feedback": feedback,
                "after_by_kind": {
                    k: counts([x for x in after if x["kind"] == k])
                    for k in sorted({x["kind"] for x in after})
                },
            }
            if a.save:
                with closing(sqlite3.connect(path)) as db, db:
                    record(
                        db,
                        seed,
                        "bench.memory",
                        {
                            "parent": "studio.coder",
                            "tensors": sqlite_tensors(db, model.memory_gate),
                        },
                    )
                    record(db, seed, "bench.memory.course", r)
                bank = SQLiteMemoryNetwork(str(a.directory / "tiers" / str(seed)))
                for desk, note in final.items():
                    bank.store(
                        "order1",
                        KnowledgeRecord(
                            f"v32_desk_{desk}",
                            "confirmed_commission",
                            f"{note['revision']}/{note['bits']}",
                            1.0,
                            12,
                            "order1",
                        ),
                    )
            else:
                saved = load_studio(path, seed)
                assert all(saved.remember(*x[:3]) == bool(x[3]) for x in feedback)
                with closing(sqlite3.connect(path)) as db:
                    assert state(db, seed, "bench.memory.course") == r
            reports.append(r)
            choices.extend(before + after)
        world.finish()
    dump(a.report, reports)
    dump(a.decisions, choices)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "directory", "receipts", "report", "decisions"):
        p.add_argument(name, type=Path)
    p.add_argument("--world", type=Path)
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    sys.path.insert(0, str(args.original.resolve()))
    torch.set_num_threads(1)
    study(args)
