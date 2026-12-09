"""Teach a resident to reconstruct switch readings from three local telemetry desks."""

import argparse
import itertools
import random
import sqlite3
import sys
from contextlib import ExitStack, closing
from pathlib import Path

import torch
from neuromod2.bridge_coder import DESKS, load_bridge_coder
from neuromod2.growing_coder import record, sqlite_tensors, state
from round_one import SEEDS, dump
from workbench_study import EMPTY, Bench

SWITCHES = list(itertools.product(range(2), repeat=2))
PROBES = [[a for a, b in SWITCHES], [b for a, b in SWITCHES]]


def wiring(seed):
    ordinary = tuple(range(4))
    others = list(itertools.permutations(ordinary))[1:]
    return dict(zip(DESKS, [ordinary, *random.Random(seed + 3100).sample(others, 2)]))


def circuit(table):
    """Emit a two-switch circuit from the sum of the requested minterms."""
    gates = [["NOT", "A"], ["NOT", "B"]]
    terms = []
    for bit, (a, b) in zip(table, SWITCHES):
        if bit:
            gates.append(["AND", "A" if a else "G1", "B" if b else "G2"])
            terms.append(f"G{len(gates)}")
    if not terms:
        return [["XOR", "A", "A"]]
    output = terms[0]
    for term in terms[1:]:
        gates.append(["OR", output, term])
        output = f"G{len(gates)}"
    return gates


def observe(world, desk, order, tag, table):
    shadow = world.call({"op": "trial", "id": tag, "gates": circuit(table)})
    if shadow["outputs"] != table:
        raise ValueError("Physical board disagrees with the requested fixture")
    wire = [shadow["outputs"][i] for i in order[desk]]
    return shadow, wire


def finish(world, tag, shadow, keep):
    result = world.call({"op": "decide", "id": tag, "keep": keep})
    if result != (shadow if keep else EMPTY):
        raise ValueError("Workbench did not acknowledge the decision")


def teach(world, model, seed, order):
    examples = {}
    for desk in DESKS:
        pairs = []
        for i, reference in enumerate(PROBES):
            tag = f"{seed}-{desk}-calibration-{i}"
            shadow, wire = observe(world, desk, order, tag, reference)
            finish(world, tag, shadow, False)
            pairs.append((wire, reference))
        assert not model.calibrate(desk, pairs[:1])
        assert model.calibrate(desk, pairs)
        examples[desk] = pairs
    return examples


def trials(world, model, seed, stage, order):
    rows = []
    for desk_index, desk in enumerate(DESKS):
        for number, values in enumerate(itertools.product(range(2), repeat=4)):
            table = list(values)
            if table in PROBES or len(set(table)) == 1:
                continue
            for variant in ("match", "flip", "rotate"):
                tag = f"{seed}-{stage}-{desk}-{number}-{variant}"
                wanted = table.copy()
                if variant == "flip":
                    bit = (seed + number + desk_index) % 4
                    wanted[bit] ^= 1
                elif variant == "rotate":
                    # Keep exactly the same number of lit readings and change their positions.
                    options = [table[k:] + table[:k] for k in (1, 2, 3)]
                    wanted = next(
                        candidate for candidate in options if candidate != table
                    )
                ready = (number + desk_index + seed) % 4 != 0
                shadow, wire = observe(world, desk, order, tag, table)
                decoded = model.decode(desk, wire)
                keep = model.allows(decoded == wanted, ready)
                finish(world, tag, shadow, keep)
                rows.append(
                    {
                        "id": tag,
                        "desk": desk,
                        "received": wire,
                        "decoded": decoded,
                        "observed": table,
                        "requested": wanted,
                        "request_type": variant,
                        "supplier_ready": ready,
                        "kept": keep,
                        "expected": (table == wanted and ready),
                    }
                )
    return rows


def counts(rows):
    return {
        "trials": len(rows),
        "decoded": sum(r["decoded"] == r["observed"] for r in rows),
        "correct": sum(r["kept"] == r["expected"] for r in rows),
        "missed": sum(not r["kept"] and r["expected"] for r in rows),
        "false_accept": sum(r["kept"] and not r["expected"] for r in rows),
    }


def study(a):
    from sqlite_memory_network import KnowledgeRecord, SQLiteMemoryNetwork

    results, choices = [], []
    path = a.directory / "model.sqlite"
    with ExitStack() as stack:
        world = Bench(stack, a.receipts, a.world)
        for seed in SEEDS:
            model = load_bridge_coder(path, seed, after=False)
            order = wiring(seed)
            before = trials(world, model, seed, "entry", order)
            examples = teach(world, model, seed, order)
            after = trials(world, model, seed, "exit", order)
            result = {
                "seed": seed,
                "before": counts(before),
                "after": counts(after),
                "by_desk": {
                    d: [
                        counts([r for r in rows if r["desk"] == d])
                        for rows in (before, after)
                    ]
                    for d in DESKS
                },
                "sender_order": {desk: list(ix) for desk, ix in order.items()},
            }
            if a.save:
                with closing(sqlite3.connect(path)) as db, db:
                    record(
                        db,
                        seed,
                        "bench.translation",
                        {
                            "parent": "bridge.coder",
                            "tensors": sqlite_tensors(db, model.decoders),
                        },
                    )
                    record(db, seed, "bench.translation.course", result)
                bank = SQLiteMemoryNetwork(str(a.directory / "tiers" / str(seed)))
                for desk, pairs in examples.items():
                    for i, (wire, target) in enumerate(pairs):
                        bank.store(
                            "order1",
                            KnowledgeRecord(
                                f"v31_probe_{desk}_{i}",
                                "desk_calibration",
                                "".join(map(str, wire))
                                + "/"
                                + "".join(map(str, target)),
                                1.0,
                                12,
                                "order1",
                            ),
                        )
            else:
                saved = load_bridge_coder(path, seed)
                assert all(
                    saved.decode(r["desk"], r["received"]) == r["decoded"]
                    for r in after
                )
                with closing(sqlite3.connect(path)) as db:
                    assert state(db, seed, "bench.translation.course") == result
            results.append(result)
            choices.extend(before + after)
        world.finish()
    dump(a.report, results)
    dump(a.decisions, choices)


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
