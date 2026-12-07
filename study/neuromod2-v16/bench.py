"""Rebuild four systems arenas and test when a learned amplifier should grow."""

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
from neuromod2.discovery import LessonBank
from neuromod2.amplifier import Amplifier, fit
from neuromod2.systems import circuit, spiking, selfmod, chem_bach

HERE = Path(__file__).resolve().parent
manifest = HERE / "manifest.json"
if manifest.exists():
    upstream = HERE / f"NeuroMod-v{json.loads(manifest.read_bytes())['version']}.zip"
    sys.path.append(str(upstream))  # Flat historical releases are importable at the ZIP root.
    sys.path.insert(0, str(upstream / upstream.stem))
else:
    sys.path.insert(0, str(HERE.parents[1] / "reference/python/v16.0.0"))

from mna_circuit_newton_sim import MNACircuitArena, LinearIdealDiodeBaseline
from spiking_gated_metalearn_sim import SpikingMetaArena, RateNoPlasticityBaseline
from sacred_selfmod_kelly_sim import SacredSelfModArena, ShadowOnlyNoSacredBaseline
from chemical_ecology_bach_sim import ChemBachArena, HighGrowthJustTuningBaseline
from compositional_systems_capstone import (
    CompositionalSystemsArena,
    NeuroModCompositionalStack,
    SelfModBachCollapsedStack,
    evaluate_capstone_on_seed,
)

SEEDS = (7, 19, 36, 42, 99)
PHASES = (
    ("P1_CIRCUIT", MNACircuitArena, circuit, LinearIdealDiodeBaseline().evaluate),
    ("P2_SPIKING", SpikingMetaArena, spiking, RateNoPlasticityBaseline().evaluate),
    ("P3_SELFMOD", SacredSelfModArena, selfmod, ShadowOnlyNoSacredBaseline().evaluate),
    ("P4_CHEM_BACH", ChemBachArena, chem_bach, HighGrowthJustTuningBaseline().evaluate),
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


def campaign(seed, frozen=None):
    plant = np.random.default_rng(16000 + seed)
    lo = float(plant.choice([0.2, 0.3, 0.4]))
    hi = float(plant.choice([0.6, 0.7, 0.8]))
    slope = float(plant.uniform(0.9, 1.6))
    offset = float(plant.uniform(-0.3, 0.3))

    def generate(stream, count, noise):
        rng = np.random.default_rng(stream + seed)
        x = rng.random(count)
        perturb = rng.normal(0, noise, count)
        return x, {
            name: (offset + slope * values + perturb)
            for name, values in (("linear", x), ("clipped", np.clip(x, lo, hi)))
        }

    samples = {}
    for name, stream, count in (("train", 21000, 120), ("validation", 31000, 96)):
        x, targets = generate(stream, count, 0.002)
        samples[name] = {
            kind: np.column_stack([x, y]).round(12).tolist()
            for kind, y in targets.items()
        }
    x, targets = generate(61000, 128, 0)
    states, traces, scores = {}, {}, {}
    trials = [{"x": float(t)} for t in x]
    for kind, expected in targets.items():
        fitted, trace = fit(samples["train"][kind], samples["validation"][kind])
        if frozen is not None and kind == "clipped":
            if frozen != fitted.snapshot():
                raise ValueError("Stored and refitted amplifier differ")
            fitted = Amplifier(frozen)
        states[kind], traces[kind] = fitted.snapshot(), trace
        predictions = fitted(x).detach().numpy()
        base = Amplifier(trace[0]["candidate"])(x).detach().numpy()
        scores[kind] = {
            "architecture": fitted.architecture(),
            "held_out_rmse": round(
                float(np.mean((predictions - expected) ** 2) ** 0.5), 9
            ),
            "affine_rmse": round(float(np.mean((base - expected) ** 2) ** 0.5), 9),
        }
        for row, truth, guess in zip(trials, expected, predictions):
            row[kind] = {
                "target": round(float(truth), 10),
                "prediction": round(float(guess), 10),
            }
    return scores, {
        "systems.amplifier": states["clipped"],
        "systems.calibration": samples,
        "systems.trials": trials,
        "systems.growth": {
            "fitted_linear_control": states["linear"],
            "traces": traces,
            "plant": {"lo": lo, "hi": hi, "slope": slope, "offset": offset},
        },
    }


def run(seed, frozen=None):
    growth, saved = campaign(seed, frozen)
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
        arena = CompositionalSystemsArena(start)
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
    original = evaluate_capstone_on_seed(NeuroModCompositionalStack(), seed)
    control = evaluate_capstone_on_seed(SelfModBachCollapsedStack(), seed)
    results["combined"] = {
        "native_phases": combined,
        "original": original["capstone_score"],
        "control": control["capstone_score"],
    }
    results["P1_CIRCUIT"]["amplifier"] = growth
    saved["systems.ledgers"] = {**ledgers, "capstone": across.snapshot()}
    saved["systems.combined"] = results["combined"]
    return results, saved


def restore(path, seed):
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        raw, sha = db.execute(
            "SELECT data,sha256 FROM states WHERE seed=? AND role='systems.amplifier'",
            (seed,),
        ).fetchone()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("amplifier checkpoint mismatch")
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
                json.dumps(states["systems.amplifier"], indent=2, sort_keys=True) + "\n"
            )
        records.extend([16, seed, role, data] for role, data in states.items())
    if args.states:
        args.states.write_text(
            "".join(
                json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"
                for row in records
            )
        )
