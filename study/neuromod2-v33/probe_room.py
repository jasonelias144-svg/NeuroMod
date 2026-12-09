"""Learn which switch pair to test first while preserving exhaustive equivalence decisions."""

import argparse
import itertools
import sqlite3
import sys
from contextlib import ExitStack, closing
from pathlib import Path

import torch
from bench_circuits import circuit
from neuromod2.bridge_coder import DESKS
from neuromod2.growing_coder import record, sqlite_tensors, state
from neuromod2.portable_coder import load_portable
from paired_workbench import Bench
from train import SEEDS, dump

TRAIN_TABLES = ((0, 0, 0, 1), (0, 1, 1, 0))
TEST_TABLES = [
    t
    for t in itertools.product(range(2), repeat=4)
    if t not in TRAIN_TABLES and len(set(t)) > 1
][:8]


def measure(world, tag, table, bad_bit, order):
    other = list(table)
    if bad_bit is not None:
        other[bad_bit] ^= 1
    right = circuit(other)
    # The two boards use different circuits even on equal truth tables.
    right.append(["XOR", f"G{len(right)}", "0"])
    assert world.call(
        {"op": "open", "id": tag, "left": circuit(table), "right": right}
    ) == {"ready": True}
    probes = []
    for bit in order:
        left, value = world.call({"op": "probe", "id": tag, "setting": bit})
        probes.append([bit, left, value])
        if left != value:
            break
    assert world.call({"op": "close", "id": tag}) == {
        "paired_measurements": len(probes)
    }
    mismatch = next((bit for bit, a, b in probes if a != b), None)
    assert mismatch == bad_bit
    assert mismatch is not None or len(probes) == 4
    return probes, mismatch


def preference(seed, d):
    return (seed + DESKS.index(d)) % 4


def teach(world, model, seed):
    labels = []
    for desk in DESKS:
        for j, offset in enumerate((0, 0, 0, 0, 0, 1, 1, 2)):
            bit = (preference(seed, desk) + offset) % 4
            _, observed = measure(
                world, f"{seed}-teach-{desk}-{j}", TRAIN_TABLES[j % 2], bit, range(4)
            )
            labels.append((desk, observed))
    model.teach_order(labels)
    return labels


def trials(world, model, seed, stage):
    cases = []
    for desk in DESKS:
        order = model.probe_order(desk)
        for shift in (0, 2):
            for j, table in enumerate(TEST_TABLES):
                # Signal frequencies match training in one population and rotate two settings in the other.
                bad = (preference(seed, desk) + shift + (0, 0, 0, 0, 0, 1, 1, 2)[j]) % 4
                for bit in (None, bad):
                    tag = f"{seed}-{stage}-{desk}-{shift}-{j}-{bit}"
                    probes, mismatch = measure(world, tag, table, bit, order)
                    cases.append(
                        {
                            "id": tag,
                            "desk": desk,
                            "shift": shift,
                            "expected_fault": bit,
                            "measurements": probes,
                            "found": mismatch,
                            "equivalent": mismatch is None,
                        }
                    )
    return cases


def summarize(cases):
    return {
        name: {
            "cases": len(rows),
            "equivalent": sum(r["equivalent"] for r in rows),
            "faults": sum(r["found"] is not None for r in rows),
            "paired_measurements": sum(len(r["measurements"]) for r in rows),
            "faults_exposed_in_two": sum(
                r["found"] is not None and len(r["measurements"]) <= 2 for r in rows
            ),
        }
        for shift, name in [(0, "familiar"), (2, "shifted")]
        for rows in [[r for r in cases if r["shift"] == shift]]
    }


def study(a):
    from sqlite_memory_network import KnowledgeRecord, SQLiteMemoryNetwork

    reports = []
    decisions = []
    with ExitStack() as stack:
        world = Bench(stack, a.receipts, a.world)
        path = a.directory / "model.sqlite"
        for seed in SEEDS:
            model = load_portable(path, seed, after=False)
            entry = trials(world, model, seed, "entry")
            teach(world, model, seed)
            after = trials(world, model, seed, "exit")
            orders = {d: model.probe_order(d) for d in DESKS}
            report = {
                "seed": seed,
                "before": summarize(entry),
                "after": summarize(after),
                "orders": orders,
            }
            if a.save:
                with closing(sqlite3.connect(path)) as db, db:
                    record(
                        db,
                        seed,
                        "bench.probes",
                        {
                            "parent": "portable.coder",
                            "tensors": sqlite_tensors(db, model.priority),
                        },
                    )
                    record(db, seed, "bench.probes.course", report)
                bank = SQLiteMemoryNetwork(str(a.directory / "tiers" / str(seed)))
                for desk, order in orders.items():
                    bank.store(
                        "order1",
                        KnowledgeRecord(
                            "v33_probes_" + desk,
                            "observed_probe_order",
                            str(order),
                            1.0,
                            12,
                            "order1",
                        ),
                    )
            else:
                stored = load_portable(path, seed)
                assert all(
                    stored.probe_order(d) == order for d, order in orders.items()
                )
                with closing(sqlite3.connect(path)) as db:
                    assert state(db, seed, "bench.probes.course") == report
            reports.append(report)
            decisions.extend(entry + after)
        world.finish()
    dump(a.report, reports)
    dump(a.decisions, decisions)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "directory", "receipts", "report", "decisions"):
        p.add_argument(name, type=Path)
    p.add_argument("--save", action="store_true")
    p.add_argument("--world", type=Path)
    a = p.parse_args()
    sys.path.insert(0, str(a.original.resolve()))
    torch.set_num_threads(1)
    study(a)
