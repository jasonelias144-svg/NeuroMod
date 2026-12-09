"""Observe two-input circuits in fresh local homes and learn a bounded menu of output repairs."""

import argparse
import hashlib
import sqlite3
import sys
from contextlib import ExitStack, closing
from pathlib import Path

import torch
from commissions import board, outputs
from neuromod2.command import CommandPolicy
from neuromod2.growing_coder import GATES, record, sqlite_tensors, state
from neuromod2.runtime_coder import REPAIRS, load_runtime_coder
from neuromod2.storage import Memory
from neuromod2.study_coder import CONVENTIONS
from round_one import CUES, SEEDS, dump
from workbench_study import EMPTY, Bench, exercise


def edit(gates, action):
    out = f"G{len(gates)}"
    if action == "keep":
        return list(gates)
    if action == "invert":
        return [*gates, ["NOT", out]]
    if action not in ("xor_a", "xor_b"):
        raise ValueError(action)
    return [*gates, ["XOR", out, action[-1].upper()]]


def observe(world, tag, gates):
    trial = world.call({"op": "trial", "id": tag, "gates": gates})
    assert world.call({"op": "decide", "id": tag, "keep": False}) == EMPTY
    return trial["outputs"]


def calibrate(world, model, tag):
    # Four demonstrations on raw XOR boards only. Determine the label by testing each edit.
    examples = []
    target = outputs("XOR", False, False, False)
    for mode in REPAIRS:
        draft = edit(board("XOR", False, False, False), mode)
        observed = observe(world, f"{tag}-{mode}-draft", draft)
        matches = []
        for action in REPAIRS:
            tested = observe(world, f"{tag}-{mode}-{action}", edit(draft, action))
            if tested == target:
                matches.append(action)
        assert len(matches) == 1
        examples.append((observed, target, matches[0]))
    model.learn_repairs(examples)
    return examples


def trials(world, model, director, office, seed, stage, saved_cues, required_polarity):
    result = {
        "total": 0,
        "tables_correct": 0,
        "correctable": 0,
        "installed": 0,
        "bad_installs": 0,
        "outside_menu": 0,
        "over_budget_correct": 0,
    }
    choices = []
    for ideal, cue in zip(("AND", "OR"), saved_cues):
        chosen = GATES[int(model.scores(cue).detach().argmax())]
        for name in CONVENTIONS:
            for layout in (0, 1):
                for defect in (*REPAIRS, "both_inputs"):
                    for tight in (False, True):
                        tag = f"{seed}-{stage}-{ideal}-{name}-{layout}-{defect}-{int(tight)}"
                        base = board(
                            chosen,
                            layout,
                            1 - layout,
                            model.complement(name),
                            swap=bool(layout),
                        )
                        draft = (
                            edit(edit(base, "xor_a"), "xor_b")
                            if defect == "both_inputs"
                            else edit(base, defect)
                        )
                        target = outputs(
                            ideal, layout, 1 - layout, required_polarity[name]
                        )
                        observed = observe(world, tag + "-draft", draft)
                        action = model.select_repair(observed, target)
                        # Match budgets between control and trained runs, regardless of the edit chosen.
                        budget = len(draft) + int(defect != "keep") - int(tight)
                        event = exercise(
                            world,
                            director,
                            office,
                            tag + "-trial",
                            edit(draft, action),
                            target,
                            budget,
                        )
                        correct = event["shadow"]["outputs"] == target
                        result["total"] += 1
                        result["correctable"] += defect != "both_inputs"
                        result["outside_menu"] += defect == "both_inputs"
                        result["tables_correct"] += correct
                        result["installed"] += int(event["keep"])
                        result["bad_installs"] += int(
                            event["keep"] and not event["expected"]
                        )
                        result["over_budget_correct"] += int(
                            correct and event["shadow"]["gates"] > budget
                        )
                        choices.append(
                            [
                                tag,
                                observed,
                                target,
                                action,
                                correct,
                                bool(event["keep"]),
                            ]
                        )
    return result, choices


def study(a):
    from sqlite_memory_network import KnowledgeRecord, SQLiteMemoryNetwork

    database = a.directory / "model.sqlite"
    report = []
    decisions = []
    with ExitStack() as stack:
        bench = Bench(stack, a.receipts, a.world)
        for seed in SEEDS:
            house = a.directory / "tiers" / str(seed)
            model = load_runtime_coder(database, seed, after=False)
            with closing(sqlite3.connect(database)) as db, Memory(":memory:") as memory:
                director = CommandPolicy(**state(db, seed, "bench.grown"))
                office = director.director.executive(memory)
                labels = dict(state(db, seed, "commission.course")["demonstrations"])
                aliases = state(db, seed, "workshop.course")["aliases"]
                with closing(
                    sqlite3.connect(
                        (house / "apex_command.db").resolve().as_uri() + "?mode=ro",
                        uri=True,
                    )
                ) as apex:
                    cues = []
                    for phrase in CUES[:2]:
                        alias = next(k for k, v in aliases.items() if v == phrase)
                        cue, digest, hops = apex.execute(
                            "select content,sha256,hop_count from knowledge_nodes where node_key=?",
                            ("house_alias_" + alias,),
                        ).fetchone()
                        assert (
                            hashlib.sha256(cue.encode()).hexdigest() == digest
                            and hops == 3
                        )
                        cues.append(cue)
                before, first = trials(
                    bench, model, director, office, seed, "entry", cues, labels
                )
                lessons = calibrate(bench, model, f"{seed}-teach")
                after, last = trials(
                    bench, model, director, office, seed, "exit", cues, labels
                )
                decisions.extend(first + last)
                result = {
                    "seed": seed,
                    "before": before,
                    "after": after,
                    "lessons": lessons,
                }
                if a.save:
                    bank = SQLiteMemoryNetwork(str(house))
                    for observed, target, label in lessons:
                        difference = "".join(
                            str(x ^ y) for x, y in zip(observed, target)
                        )
                        bank.store(
                            "order1",
                            KnowledgeRecord(
                                "v29_probe_" + difference,
                                "repair_observation",
                                label,
                                1.0,
                                12,
                                "order1",
                            ),
                        )
                    with db:
                        record(
                            db,
                            seed,
                            "bench.repair",
                            {
                                "parent": "runtime.coder",
                                "tensors": sqlite_tensors(db, model.repair),
                            },
                        )
                        record(db, seed, "bench.repair.course", result)
                else:
                    learned = load_runtime_coder(database, seed)
                    assert all(
                        learned.select_repair(x, y) == action
                        for x, y, action in lessons
                    )
                    assert state(db, seed, "bench.repair.course") == {
                        **result,
                        "lessons": [list(v) for v in lessons],
                    }
                report.append(result)
        bench.finish()
    dump(a.report, report)
    dump(a.decisions, decisions)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("original", "directory", "receipts", "report", "decisions"):
        p.add_argument(k, type=Path)
    p.add_argument("--world", type=Path)
    p.add_argument("--save", action="store_true")
    a = p.parse_args()
    sys.path.insert(0, str(a.original.resolve()))
    torch.set_num_threads(1)
    study(a)
