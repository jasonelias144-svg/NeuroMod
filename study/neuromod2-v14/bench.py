"""Score four pattern arenas and test how dial history changes a simulated lantern."""

import argparse
from math import sqrt
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
from neuromod2.discovery import LessonBank
from neuromod2.patterns import quotient, dimension, sparse, hysteresis
from neuromod2.lantern import LanternReader, THRESHOLDS

HERE = Path(__file__).resolve().parent
manifest = HERE / "manifest.json"
if manifest.exists():
    upstream = HERE / f"NeuroMod-v{json.loads(manifest.read_bytes())['version']}.zip"
    sys.path.append(str(upstream))  # Flat historical releases are importable at the ZIP root.
    sys.path.insert(0, str(upstream / upstream.stem))
else:
    sys.path.insert(0, str(HERE.parents[1] / "reference/python/v14.0.0"))

from joint_sufficiency_lumpability_sim import (
    JointSufficiencyLumpabilityArena,
    InstantTaskOnlyBaseline,
)
from robust_dimension_fano_sim import RobustDimensionFanoArena, NaiveLog2PRBaseline
from sparse_capacity_metaplasticity_sim import (
    SparseCapacityMetaplasticityArena,
    DenseSGDNoMESUBaseline,
)
from preisach_hysteresis_raft_sim import (
    PreisachHysteresisRaftArena,
    MemorylessInstantBaseline,
)
from patterns_brain_hysteresis_capstone import (
    NeuroModPatternsCapstoneEngine,
    NoDimNoHystBaseline,
    evaluate_patterns_capstone_on_seed,
)

SEEDS = (7, 19, 36, 42, 99)
PHASES = (
    (
        "quotient",
        JointSufficiencyLumpabilityArena,
        quotient,
        InstantTaskOnlyBaseline().evaluate,
    ),
    ("dimension", RobustDimensionFanoArena, dimension, NaiveLog2PRBaseline().evaluate),
    (
        "sparse",
        SparseCapacityMetaplasticityArena,
        sparse,
        DenseSGDNoMESUBaseline().evaluate,
    ),
    (
        "hysteresis",
        PreisachHysteresisRaftArena,
        hysteresis,
        MemorylessInstantBaseline().evaluate,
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


def brightness(path, amplitudes):
    # The independent instrument oracle searches backwards for its last crossing.
    on = []
    for upper, lower in THRESHOLDS:
        last = next((v for v in reversed(path) if v >= upper or v <= lower), -1.0)
        on.append(last >= upper)
    return 0.12 + 0.08 * path[-1] + sum(w for lit, w in zip(on, amplitudes) if lit)


def experiment(seed, frozen):
    # Independent local RNGs for the instrument, calibration, and evaluation.
    hardware = np.random.default_rng(14000 + seed)
    amplitudes = hardware.dirichlet(np.full(len(THRESHOLDS), 2.0)) * 0.72
    calibration = np.random.default_rng(24000 + seed)
    rows = []
    for _ in range(512):
        path = [
            -1.0,
            *calibration.uniform(-1.0, 1.0, int(calibration.integers(2, 10))).tolist(),
        ]
        reading = brightness(path, amplitudes) + float(calibration.normal(0, 0.012))
        rows.append({"path": path, "measured": reading})
    head = LanternReader.fit(rows) if frozen is None else LanternReader(frozen)
    rng = np.random.default_rng(54000 + seed)
    trials = []
    sums = {
        group: {policy: 0.0 for policy in ("history", "dial")}
        for group in ("as_left", "after_reset")
    }
    for pair in range(128):
        terminal = float(rng.uniform(-0.18, 0.14))
        low = float(rng.uniform(-1, -0.25))
        high = float(rng.uniform(0.18, 1))
        fork = {}
        for branch, path in [
            ("low", [-1.0, low, terminal]),
            ("high", [-1.0, high, terminal]),
        ]:
            fork[branch] = {}
            for group, trace in [
                ("as_left", path),
                ("after_reset", [*path, -1.0, terminal]),
            ]:
                truth = brightness(trace, amplitudes)
                pred = {
                    policy: head.predict(trace, history=policy == "history")
                    for policy in ("history", "dial")
                }
                for policy, value in pred.items():
                    sums[group][policy] += (value - truth) ** 2
                fork[branch][group] = {"path": trace, "brightness": truth, **pred}
        trials.append(fork)
    return {
        "pairs": len(trials),
        "rmse": {
            g: {p: sqrt(v / (2 * len(trials))) for p, v in a.items()}
            for g, a in sums.items()
        },
    }, {
        "patterns.lantern": head.snapshot(),
        "patterns.calibration": {
            "instrument_amplitudes": amplitudes.tolist(),
            "readings": rows,
        },
        "patterns.trials": trials,
    }


def run(seed, frozen=None):
    scores, saved = experiment(seed, frozen)
    results, ledgers = {}, {}
    across = LessonBank()
    combined = {}
    for phase, (name, arena, decide, control) in enumerate(PHASES, start=1):
        ledger = LessonBank()
        arms = {"native": {}, "control": {}}
        for ep in range(9):
            start = seed * 100 + ep
            combine(arms["native"], accuracy(arena, decide, start, 64, ledger, name))
            combine(arms["control"], accuracy(arena, control, start, 64, None, name))
        results[name] = arms
        ledgers[name] = ledger.snapshot()
        totals = {}
        for ep in range(8):
            # Same episode and phase seeds as the original four-stage capstone.
            start = (seed * 100 + ep) * 17 + phase
            combine(totals, accuracy(arena, decide, start, 16, across, name))
        combined[name] = [
            sum(x[0] for x in totals.values()),
            sum(x[1] for x in totals.values()),
        ]
    original = evaluate_patterns_capstone_on_seed(
        NeuroModPatternsCapstoneEngine(), seed
    )
    control = evaluate_patterns_capstone_on_seed(NoDimNoHystBaseline(), seed)
    results["combined"] = {
        "native_phases": combined,
        "original": original["capstone_score"],
        "control": control["capstone_score"],
    }
    results["hysteresis"]["lantern"] = scores
    saved["patterns.ledgers"] = {**ledgers, "capstone": across.snapshot()}
    saved["patterns.combined"] = results["combined"]
    return results, saved


def restore(path, seed):
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        raw, sha = db.execute(
            "SELECT data,sha256 FROM states WHERE seed=? AND role='patterns.lantern'",
            (seed,),
        ).fetchone()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("lantern checkpoint mismatch")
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
                json.dumps(states["patterns.lantern"], indent=2, sort_keys=True) + "\n"
            )
        records.extend([14, seed, role, data] for role, data in states.items())
    if args.states:
        args.states.write_text(
            "".join(
                json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"
                for row in records
            )
        )
