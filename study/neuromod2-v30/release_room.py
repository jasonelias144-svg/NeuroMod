"""Rehearse opening a linked workshop installation in fresh, local Wayfarer homes."""

import argparse
import json
import sqlite3
import sys
from contextlib import ExitStack, closing
from pathlib import Path

import torch
from neuromod2.growing_coder import record, sqlite_tensors, state
from neuromod2.repo_coder import load_repo_coder
from round_one import SEEDS, dump
from workbench_study import EMPTY, TABLES, Bench, circuit

# A station can open only after all of its listed suppliers have opened.
LAYOUTS = {
    "chain": [(), (0,), (1,), (2,), ()],
    "fork": [(), (0,), (0,), (1,), (2,)],
    "diamond": [(), (0,), (0,), (1, 2), (3,)],
}


def trial(bench, name, op, faulty, swap, extra):
    gates = circuit(op, 1 + extra, swap)
    if faulty:
        gates.append(["NOT", f"G{len(gates)}"])
    observed = bench.call({"op": "trial", "id": name, "gates": gates})
    return observed, observed["outputs"] == list(TABLES[op])


def finish(bench, name, observation, keep):
    result = bench.call({"op": "decide", "id": name, "keep": bool(keep)})
    assert result == (observation if keep else EMPTY)


def demonstrate(bench, seed):
    examples = []
    for upstream_fault in (False, True):
        for local_fault in (False, True):
            readings = []
            for i, fault in enumerate((upstream_fault, local_fault)):
                name = f"{seed}-teach-{int(upstream_fault)}{int(local_fault)}-{i}"
                observed, passed = trial(bench, name, "XOR", fault, False, 0)
                finish(bench, name, observed, False)
                readings.append(passed)
            # Paired installations are labeled by the joint inspection of both tables.
            upstream, local = readings
            examples.append((local, upstream, all(readings)))
    return examples


def exercise(bench, model, seed, stage):
    choices = []
    for layout_index, (layout, parents) in enumerate(LAYOUTS.items()):
        for faults in ((), (0,), (1,), (2,), (3,), (4,), (1, 2)):
            required = []  # independent oracle: transitive set of stations required for each opening
            opened = []
            for i, deps in enumerate(parents):
                ancestry = {i}
                for dep in deps:
                    ancestry.update(required[dep])
                required.append(ancestry)
                op = ("OR", "AND")[(seed + i + layout_index) % 2]
                name = (
                    f"{seed}-{stage}-{layout}-{''.join(map(str, faults)) or 'ok'}-{i}"
                )
                observed, local = trial(
                    bench, name, op, i in faults, bool((seed + i) % 2), (i + seed) % 3
                )
                upstream = all(opened[d] for d in deps)
                keep = model.allows(local, upstream)
                finish(bench, name, observed, keep)
                opened.append(keep)
                expected = ancestry.isdisjoint(faults)
                choices.append(
                    {
                        "id": name,
                        "layout": layout,
                        "station": i,
                        "local": local,
                        "upstream": upstream,
                        "open": keep,
                        "expected": expected,
                    }
                )
    return choices


def counts(choices):
    return {
        "stations": len(choices),
        "correct": sum(r["open"] == r["expected"] for r in choices),
        "premature_openings": sum(r["open"] and not r["expected"] for r in choices),
        "unnecessary_closures": sum(not r["open"] and r["expected"] for r in choices),
        "valid_openings": sum(r["open"] and r["expected"] for r in choices),
    }


def study(a):
    from sqlite_memory_network import KnowledgeRecord, SQLiteMemoryNetwork

    dbpath = a.directory / "model.sqlite"
    results, decisions = [], []
    with ExitStack() as stack:
        bench = Bench(stack, a.receipts, a.world)
        for seed in SEEDS:
            model = load_repo_coder(dbpath, seed, after=False)
            before = exercise(bench, model, seed, "entry")
            examples = demonstrate(bench, seed)
            model.teach_release(examples)
            after = exercise(bench, model, seed, "exit")
            decisions.extend(before + after)
            result = {
                "seed": seed,
                "before": counts(before),
                "after": counts(after),
                "examples": examples,
            }
            results.append(result)
            if a.save:
                with closing(sqlite3.connect(dbpath)) as db, db:
                    record(
                        db,
                        seed,
                        "bench.release",
                        {
                            "parent": "repo.coder",
                            "tensors": sqlite_tensors(db, model.release_gate),
                        },
                    )
                    record(db, seed, "bench.release.course", result)
                bank = SQLiteMemoryNetwork(str(a.directory / "tiers" / str(seed)))
                for local, upstream, approved in examples:
                    bank.store(
                        "order1",
                        KnowledgeRecord(
                            f"v30_joint_{int(local)}{int(upstream)}",
                            "paired_inspection",
                            json.dumps(bool(approved)),
                            1.0,
                            12,
                            "order1",
                        ),
                    )
            else:
                saved = load_repo_coder(dbpath, seed)
                assert all(
                    saved.allows(x, y) == model.allows(x, y) for x, y, _ in examples
                )
                with closing(sqlite3.connect(dbpath)) as db:
                    assert state(db, seed, "bench.release.course") == json.loads(
                        json.dumps(result)
                    )
        bench.finish()
    dump(a.report, results)
    dump(a.decisions, decisions)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("original", "directory", "receipts", "report", "decisions"):
        p.add_argument(n, type=Path)
    p.add_argument("--world", type=Path)
    p.add_argument("--save", action="store_true")
    a = p.parse_args()
    sys.path.insert(0, str(a.original.resolve()))
    torch.set_num_threads(1)
    study(a)
