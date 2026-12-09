"""Rebuild the practical poetics course and save the pre-Commons listener."""

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

from neuromod2.discovery import LessonBank
from neuromod2.duet import foundation
from neuromod2.poetics import telos, listener, spiral, polyphony

HERE = Path(__file__).resolve().parent
manifest = HERE / "manifest.json"
if manifest.exists():
    version = json.loads(manifest.read_bytes())["version"]
    archive = HERE / f"NeuroMod-v{version}.zip"
    sys.path[:0] = [str(archive / archive.stem), str(archive)]
else:
    sys.path.insert(0, str(HERE.parents[1] / "reference/python/v17.0.0"))


from aristotle_cybernetics_telos_sim import (
    AristotleCyberneticsArena,
    MeanNoTragedyBaseline,
)
from listener_dual_grammar_sim import (
    ListenerDualGrammarArena,
    PitchOnlyNoHallidayBaseline,
)
from poetic_spiral_provenance_sim import PoeticSpiralArena, FlatBriefTrustHashBaseline
from polyphony_multiverse_passport_sim import (
    PolyphonyMultiverseArena,
    TrustSigStaticHomeBaseline,
)
from practical_poetics_multiverse_capstone import (
    PracticalPoeticsMultiverseArena,
    NeuroModPracticalPoeticsEngine,
    CollapsedTelosListenerBaseline,
    evaluate_practical_poetics_capstone_on_seed,
)

SEEDS = (7, 19, 36, 42, 99)
PHASES = (
    ("TELOS", AristotleCyberneticsArena, telos, MeanNoTragedyBaseline().evaluate),
    (
        "LISTENER",
        ListenerDualGrammarArena,
        listener,
        PitchOnlyNoHallidayBaseline().evaluate,
    ),
    ("SPIRAL", PoeticSpiralArena, spiral, FlatBriefTrustHashBaseline().evaluate),
    (
        "POLYPHONY",
        PolyphonyMultiverseArena,
        polyphony,
        TrustSigStaticHomeBaseline().evaluate,
    ),
)


def accuracy(arena_type, decide, start, size, ledger, phase):
    arena = arena_type(seed=start, n_queries=size)
    by_kind = {}
    while not arena.done:
        query = arena.get_query()
        kind = query.qtype
        prediction = decide(query)
        ok = arena.step(prediction)
        counter = by_kind.setdefault(kind, [0, 0])
        counter[0] += int(ok)
        counter[1] += 1
        if ledger is not None:
            ledger.observe(
                1.0 if not ok else 0.5,
                [phase, start, query.tick, kind, prediction, ok],
            )
    return by_kind


def combine(total, sample):
    for k, pair in sample.items():
        cell = total.setdefault(k, [0, 0])
        cell[0] += pair[0]
        cell[1] += pair[1]


def practice(seed):
    examples = []
    arena = ListenerDualGrammarArena(seed=17000 + seed, n_queries=512)
    while not arena.done:
        q = arena.get_query()
        prediction = listener(q)
        if q.qtype == "LISTENER_INVARIANCE":
            examples.append(
                (q.train_pitches, q.test_pitches, prediction[-1] != "NOVEL_SURPRISE")
            )
        arena.step(prediction)
    return examples


def run(seed, frozen=None):
    examples = practice(seed)
    checkpoint = foundation(examples).snapshot()
    if frozen is not None and frozen != checkpoint:
        raise ValueError("Foundation checkpoint differs")
    saved = {"poetics.foundation": checkpoint, "poetics.practice": examples}
    results, ledgers = {}, {}
    solvers = {name: decide for name, _, decide, _ in PHASES}
    for name, arena, decide, control in PHASES:
        ledger = LessonBank()
        arms = {"native": {}, "control": {}}
        for ep in range(8):
            start = seed * 100 + ep
            combine(arms["native"], accuracy(arena, decide, start, 64, ledger, name))
            combine(arms["control"], accuracy(arena, control, start, 64, None, name))
        results[name] = arms
        ledgers[name] = ledger.snapshot()
    across = LessonBank()
    combined = {name: [0, 0] for name in solvers}
    for ep in range(8):
        start = seed * 100 + ep
        arena = PracticalPoeticsMultiverseArena(start)
        while not arena.done:
            q = arena.get_step()
            prediction = solvers[q.phase](q.payload)
            ok = arena.step(prediction)
            combined[q.phase][0] += int(ok)
            combined[q.phase][1] += 1
            across.observe(
                0.5 if ok else 1.0,
                [q.phase, start, q.tick, q.payload.qtype, prediction, ok],
            )
    original = evaluate_practical_poetics_capstone_on_seed(
        NeuroModPracticalPoeticsEngine(), seed
    )
    control = evaluate_practical_poetics_capstone_on_seed(
        CollapsedTelosListenerBaseline(), seed
    )
    results["combined"] = {
        "native_phases": combined,
        "original": original["capstone_score"],
        "control": control["capstone_score"],
    }
    saved["poetics.ledgers"] = {**ledgers, "capstone": across.snapshot()}
    saved["poetics.combined"] = results["combined"]
    return results, saved


def restore(path, seed):
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        raw, sha = db.execute(
            "SELECT data,sha256 FROM states WHERE seed=? AND role='poetics.foundation'",
            (seed,),
        ).fetchone()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("foundation checkpoint mismatch")
    return json.loads(raw)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--states", type=Path)
    p.add_argument("--default", type=Path)
    p.add_argument("--database", type=Path, default=HERE / "model.sqlite")
    p.add_argument("--replay", type=int, choices=SEEDS)
    args = p.parse_args()
    if args.replay and (args.default or args.states):
        p.error("export states only during a training run")
    records = []
    for seed in [args.replay] if args.replay else SEEDS:
        results, states = run(
            seed, restore(args.database, seed) if args.replay else None
        )
        for name, result in results.items():
            print(
                json.dumps(
                    {"seed": seed, "rung": name, "result": result},
                    sort_keys=True,
                    allow_nan=False,
                ),
                flush=True,
            )
        if args.default and seed == 7:
            args.default.write_text(
                json.dumps(states["poetics.foundation"], indent=2, sort_keys=True)
                + "\n"
            )
        records.extend([17, seed, role, data] for role, data in states.items())
    if args.states:
        args.states.write_text(
            "".join(
                json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"
                for row in records
            )
        )
