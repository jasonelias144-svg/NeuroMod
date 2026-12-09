"""Rebuild the resonant-pattern arenas and test where to listen to a standing wave."""

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
from neuromod2.discovery import LessonBank
from neuromod2.resonance import resonance, calculus, topology, analog
from neuromod2.resonator import ResonatorReader, measure, waveform, SAMPLES

HERE = Path(__file__).resolve().parent
manifest = HERE / "manifest.json"
if manifest.exists():
    upstream = HERE / f"NeuroMod-v{json.loads(manifest.read_bytes())['version']}.zip"
    sys.path.append(str(upstream))  # Flat historical releases are importable at the ZIP root.
    sys.path.insert(0, str(upstream / upstream.stem))
else:
    sys.path.insert(0, str(HERE.parents[1] / "reference/python/v15.0.0"))

from coupled_mode_standing_wave_sim import (
    CoupledModeStandingWaveArena,
    HalfWaveLinearBaseline,
)
from typed_pattern_calculus_sim import TypedPatternCalculusArena, UntypedNoDistBaseline
from supersolid_galois_topology_sim import (
    SupersolidGaloisTopologyArena,
    PeriodicUncoupledBaseline,
)
from optical_analog_learning_sim import (
    OpticalAnalogLearningArena,
    SingleThresholdLinearBaseline,
)
from resonant_pattern_stack_capstone import (
    ResonantPatternStackArena,
    NeuroModV15CapstoneAgent,
    NoTopologyOrAnalogBaseline,
    evaluate_v15_capstone_on_seed,
)

SEEDS = (7, 19, 36, 42, 99)
PHASES = (
    (
        "RESONANCE",
        CoupledModeStandingWaveArena,
        resonance,
        HalfWaveLinearBaseline().evaluate,
    ),
    ("PPL_CALC", TypedPatternCalculusArena, calculus, UntypedNoDistBaseline().evaluate),
    (
        "TOPOLOGY",
        SupersolidGaloisTopologyArena,
        topology,
        PeriodicUncoupledBaseline().evaluate,
    ),
    (
        "ANALOG_HW",
        OpticalAnalogLearningArena,
        analog,
        SingleThresholdLinearBaseline().evaluate,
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


def setting(rng):
    return {
        "frequency": int(4 * rng.integers(28, 101)),
        "drive": [
            float(rng.uniform(lo, hi))
            for lo, hi in ((0.4, 0.85), (0.025, 0.48), (0.04, 0.25))
        ],
        "phase": rng.uniform(-np.pi, np.pi, 3).tolist(),
    }


def observations(config, position, noise_seed, even=True):
    # Noise and the shared odd modes match exactly within a boundary pair.
    rng = np.random.default_rng(noise_seed)
    noise = rng.normal(0, 0.85, SAMPLES)
    return [
        measure(waveform(config, half, position, even) + noise, config["frequency"])
        for half in (False, True)
    ]


def campaign(seed, frozen=None):
    training = np.random.default_rng(15000 + seed)
    calibration = []
    labeled = []
    for _ in range(160):
        config = setting(training)
        noise_seed = int(training.integers(2**31))
        band = observations(config, 0.25, noise_seed)
        calibration.append({"setting": config, "noise_seed": noise_seed, "bands": band})
        labeled.extend(
            {"amplitude": amplitude, "half_wave": half}
            for half, amplitude in zip((False, True), band)
        )
    model = ResonatorReader.fit(labeled) if frozen is None else ResonatorReader(frozen)
    test = np.random.default_rng(55000 + seed)
    trials = []
    scores = Counter()
    for _ in range(128):
        config = setting(test)
        first, second = map(int, test.integers(2**31, size=2))
        bands = {
            "center": observations(config, 0.5, first),
            "repeat_center": observations(config, 0.5, second),
            "moved": observations(config, 0.25, second),
            "odd_only_moved": observations(config, 0.25, second, False),
        }
        # Repeat the recording at the center and average its amplitude with the first.
        readings = {
            **bands,
            "center_mean": [
                (a + b) / 2 for a, b in zip(bands["center"], bands["repeat_center"])
            ],
        }
        decisions = {k: [model.predict(v) for v in row] for k, row in readings.items()}
        for name, (short, long) in decisions.items():
            scores[name] += int(not short) + int(long)
        trials.append(
            {
                "setting": config,
                "noise_seeds": [first, second],
                "bands": bands,
                "decisions": decisions,
            }
        )
    return {"pairs": len(trials), "correct": dict(scores)}, {
        "resonance.reader": model.snapshot(),
        "resonance.calibration": calibration,
        "resonance.trials": trials,
    }


def run(seed, frozen=None):
    hearing, saved = campaign(seed, frozen)
    results, ledgers = {}, {}
    solvers = {name: decide for name, _, decide, _ in PHASES}
    for name, arena, decide, control in PHASES:
        ledger = LessonBank()
        arms = {"native": {}, "control": {}}
        for ep in range(9):
            start = seed * 100 + ep
            combine(arms["native"], accuracy(arena, decide, start, 64, ledger, name))
            combine(arms["control"], accuracy(arena, control, start, 64, None, name))
        results[name] = arms
        ledgers[name] = ledger.snapshot()
    across = LessonBank()
    combined = {name: [0, 0] for name in solvers}
    for ep in range(8):
        start = seed * 100 + ep
        arena = ResonantPatternStackArena(start)
        while not arena.done:
            q = arena.get_query()
            prediction = solvers[q.phase](q.payload)
            ok = arena.step(prediction)
            combined[q.phase][0] += int(ok)
            combined[q.phase][1] += 1
            across.observe(
                0.5 if ok else 1.0,
                [q.phase, start, q.tick, q.payload.qtype, prediction, ok],
            )
    original = evaluate_v15_capstone_on_seed(NeuroModV15CapstoneAgent(), seed)
    control = evaluate_v15_capstone_on_seed(NoTopologyOrAnalogBaseline(), seed)
    results["combined"] = {
        "native_phases": combined,
        "original": original["capstone_score"],
        "control": control["capstone_score"],
    }
    results["RESONANCE"]["listening"] = hearing
    saved["resonance.ledgers"] = {**ledgers, "capstone": across.snapshot()}
    saved["resonance.combined"] = results["combined"]
    return results, saved


def restore(path, seed):
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        raw, sha = db.execute(
            "SELECT data,sha256 FROM states WHERE seed=? AND role='resonance.reader'",
            (seed,),
        ).fetchone()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("resonator checkpoint mismatch")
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
                json.dumps(states["resonance.reader"], indent=2, sort_keys=True) + "\n"
            )
        records.extend([15, seed, role, data] for role, data in states.items())
    if args.states:
        args.states.write_text(
            "".join(
                json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"
                for row in records
            )
        )
