"""Reproduce four dynamics arenas and compare matched simulated rehearsal rooms."""

import argparse
from collections import Counter
from contextlib import closing
import hashlib
from math import isinf
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
from neuromod2.discovery import LessonBank
from neuromod2.dynamics import dynamics, capture, lattice, scaling, FeedbackHead

HERE = Path(__file__).resolve().parent
manifest = HERE / "manifest.json"
if manifest.exists():
    upstream = HERE / f"NeuroMod-v{json.loads(manifest.read_bytes())['version']}.zip"
    sys.path.append(str(upstream))  # Flat historical releases are importable at the ZIP root.
    sys.path.insert(0, str(upstream / upstream.stem))
else:
    sys.path.insert(0, str(HERE.parents[1] / "reference/python/v12.0.0"))

from delayed_feedback_phase_sim import (
    DelayedFeedbackPhaseArena,
    SignRadialCollapseBaseline,
)
from capture_point_handover_sim import CapturePointHandoverArena, LinearDriftBaseline
from lattice_quantum_fuzzy_sim import LatticeQuantumFuzzyArena, LocalMarginalBaseline
from variational_scaling_balance_sim import (
    VariationalScalingArena,
    ExponentOnlyBaseline,
)
from opposites_dynamics_capstone import (
    NeuroModOppositesV12Agent,
    SignLinearLocalExpBaseline,
    evaluate_opposites_v12_on_seed,
)

SEEDS = (7, 19, 36, 42, 99)
PHASES = (
    (
        "dynamics",
        DelayedFeedbackPhaseArena,
        dynamics,
        SignRadialCollapseBaseline().evaluate,
    ),
    ("capture", CapturePointHandoverArena, capture, LinearDriftBaseline().evaluate),
    ("lattice", LatticeQuantumFuzzyArena, lattice, LocalMarginalBaseline().evaluate),
    ("scaling", VariationalScalingArena, scaling, ExponentOnlyBaseline().evaluate),
)


def accuracy(arena_type, decide, start, size, ledger, phase):
    arena = arena_type(seed=start, n_queries=size)
    by_kind = {}
    while not arena.done:
        query = arena.get_query()
        kind = query.kind
        prediction = decide(query)
        ok = arena.step(prediction)
        counter = by_kind.setdefault(kind, [0, 0])
        counter[0] += int(ok)
        counter[1] += 1
        if ledger is not None:
            if isinstance(prediction, tuple):
                prediction = [
                    "+infinity" if isinstance(v, float) and isinf(v) else v
                    for v in prediction
                ]
            ledger.observe(
                1.0 if not ok else 0.5,
                [phase, start, query.query_idx, kind, prediction, ok],
            )
    return by_kind


def combine(total, sample):
    for k, pair in sample.items():
        cell = total.setdefault(k, [0, 0])
        cell[0] += pair[0]
        cell[1] += pair[1]


def calibration(seed):
    rng = np.random.default_rng(12000 + seed)
    sets = []
    for lag in (0, 1):
        rows = []
        for _ in range(128):
            prev, now = rng.uniform(-1, 1, size=2)
            gain = rng.uniform(0.2, 1.4)
            after = now - gain * (prev if lag else now) + rng.normal(0, 0.015)
            rows.append([float(prev), float(now), float(gain), float(after)])
        sets.append(rows)
    return sets


def beat_series(initial, lag, gain, beats):
    errors = [initial, initial]
    for _ in range(beats):
        errors.append(errors[-1] - gain * errors[-1 - lag])
    return errors


def settling(path):
    # Include every later beat when declaring that the correction has settled.
    return next(
        (i for i in range(1, len(path)) if max(map(abs, path[i:])) <= 0.02), None
    )


def rehearsal(seed, model):
    rng = np.random.default_rng(61200 + seed)
    totals = {}
    records = []
    for pair in range(64):
        initial = float(rng.uniform(0.4, 1.2) * rng.choice([-1, 1]))
        offset = float(rng.uniform(0.45, 1.05) * rng.choice([-1, 1]))
        jitter = rng.normal(0, 1, 6)
        for lag in (0, 1):
            probe = beat_series(initial, lag, 0.5, 4)
            paths = {
                name: beat_series(offset, lag, g, 20)[1:]
                for name, g in (("brisk", 1.25), ("gentle", 0.30))
            }
            decisions = {}
            for name, noise in (("quiet", 0.01), ("noisy", 0.15)):
                history = (probe + noise * jitter).tolist()
                policies = {
                    "adjacent": model.choose(history, 0.5),
                    "phrase": model.choose(history, 0.5, whole_phrase=True),
                }
                decisions[name] = {"history": history, **policies}
                for policy in ("adjacent", "phrase", "brisk", "gentle"):
                    arm = (
                        ("gentle" if policies[policy]["regime"] else "brisk")
                        if policy in policies
                        else policy
                    )
                    trace = paths[arm]
                    key = f"{name}/{('prompt', 'late')[lag]}/{policy}"
                    tally = totals.setdefault(key, Counter())
                    time = settling(trace)
                    tally.update(
                        rooms=1,
                        settled=int(time is not None),
                        beats_with_timeout=time if time is not None else 21,
                    )
                    if policy in policies:
                        tally.update(lag_correct=int(policies[policy]["regime"] == lag))
            records.append(
                {
                    "pair": pair,
                    "lag": lag,
                    "probe_gain": 0.5,
                    "offset": offset,
                    "probe": probe,
                    "paths": paths,
                    "decisions": decisions,
                }
            )
    return totals, records


def run(seed, frozen=None):
    saved = {}
    if frozen is None:
        data = calibration(seed)
        model = FeedbackHead.fit(data)
        saved["dynamics.calibration"] = data
    else:
        model = FeedbackHead(frozen)
    saved["dynamics.feedback"] = model.snapshot()
    results, ledgers = {}, {}
    across = LessonBank()
    combined = {}
    for phase, (name, arena, decide, control) in enumerate(PHASES, start=1):
        ledger = LessonBank()
        arms = {"native": {}, "control": {}}
        for ep in range(8):
            start = seed * 100 + ep
            combine(arms["native"], accuracy(arena, decide, start, 48, ledger, name))
            combine(arms["control"], accuracy(arena, control, start, 48, None, name))
        results[name] = arms
        ledgers[name] = ledger.snapshot()
        totals = {}
        for ep in range(8):
            # Same episode and phase seeds as the original four-stage capstone.
            start = (seed * 50 + ep) * 100 + phase
            combine(totals, accuracy(arena, decide, start, 16, across, name))
        combined[name] = [
            sum(x[0] for x in totals.values()),
            sum(x[1] for x in totals.values()),
        ]
    original = evaluate_opposites_v12_on_seed(NeuroModOppositesV12Agent(), seed)
    control = evaluate_opposites_v12_on_seed(SignLinearLocalExpBaseline(), seed)
    results["combined"] = {
        "native_phases": combined,
        "original": original["capstone_score"],
        "control": control["capstone_score"],
    }
    results["dynamics"]["rehearsal"], saved["dynamics.rehearsals"] = rehearsal(
        seed, model
    )
    saved.update(
        {
            "dynamics.ledgers": {**ledgers, "capstone": across.snapshot()},
            "dynamics.combined": results["combined"],
        }
    )
    return results, saved


def restore(path, seed):
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        raw, sha = db.execute(
            "SELECT data,sha256 FROM states WHERE seed=? AND role='dynamics.feedback'",
            (seed,),
        ).fetchone()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("feedback checkpoint mismatch")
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
                json.dumps(states["dynamics.feedback"], indent=2, sort_keys=True) + "\n"
            )
        records.extend([12, seed, role, data] for role, data in states.items())
    if args.states:
        args.states.write_text(
            "".join(
                json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"
                for row in records
            )
        )
