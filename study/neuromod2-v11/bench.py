"""Replay the original four arenas and test whether two doors form a continuous route."""

import argparse
from collections import Counter
from contextlib import closing
import hashlib
from itertools import combinations, product
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
from neuromod2.discovery import LessonBank
from neuromod2.opposites import (
    BridgeHead,
    FAMILIES,
    WORDS,
    classify,
    fiber_answer,
    joint_answer,
    orbit_answer,
    partition,
)

HERE = Path(__file__).resolve().parent
manifest = HERE / "manifest.json"
if manifest.exists():
    upstream = HERE / f"NeuroMod-v{json.loads(manifest.read_bytes())['version']}.zip"
    sys.path.append(str(upstream))  # Flat historical releases are importable at the ZIP root.
    sys.path.insert(0, str(upstream / upstream.stem))
else:
    sys.path.insert(0, str(HERE.parents[1] / "reference/python/v11.0.0"))

from opposites_four_region_sim import RelationalAtlasArena, UnknownAsFalseClassifier
from hexagram_orbit_involution_sim import HexagramGroupArena, InvolutionCollapseEngine
from joint_frustration_parity_sim import (
    JointFrustrationArena,
    PairwiseProjectionBaseline,
)
from coarse_fiber_lifting_sim import CoarseFiberArena, ExistentialQuotientBaseline
from opposites_foundations_capstone import (
    NeuroModOppositesFoundationsAgent,
    StaticProjectionBaseline,
    evaluate_foundations_on_seed,
)

SEEDS = (7, 19, 36, 42, 99)
PHASES = (
    ("regions", RelationalAtlasArena, classify, UnknownAsFalseClassifier().classify),
    ("orbits", HexagramGroupArena, orbit_answer, InvolutionCollapseEngine().answer),
    ("joints", JointFrustrationArena, joint_answer, PairwiseProjectionBaseline().solve),
    ("paths", CoarseFiberArena, fiber_answer, ExistentialQuotientBaseline().evaluate),
)


def accuracy(arena_type, decide, start, size, ledger, phase):
    arena = arena_type(seed=start, n_queries=size)
    by_kind = {}
    while not arena.done:
        query = arena.get_query()
        kind = getattr(query, "kind", None) or query.query_kind
        prediction = decide(query)
        ok = arena.step(prediction)
        counter = by_kind.setdefault(kind, [0, 0])
        counter[0] += int(ok)
        counter[1] += 1
        if ledger is not None:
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


def census():
    memberships = {
        name: {w: i for i, group in enumerate(partition(name)) for w in group}
        for name in FAMILIES
    }
    rot, flip, _ = memberships.values()
    disagreed = sum(
        (rot[a] == rot[b]) != (flip[a] == flip[b]) for a, b in combinations(WORDS, 2)
    )
    cube = list(product((0, 1), repeat=3))
    indistinguishable = Counter()
    for mask in range(1 << len(cube)):
        rows = [row for i, row in enumerate(cube) if mask & (1 << i)]
        key = tuple(
            tuple(sorted({(r[i], r[j]) for r in rows}))
            for i, j in combinations(range(3), 2)
        )
        indistinguishable[key] += 1
    return {
        "orbit_counts": {
            name: len(set(table.values())) for name, table in memberships.items()
        },
        "disagreeing_unordered_pairs": disagreed,
        "distinct_pairs_tested": 2016,
        "ternary_relations": 256,
        "projection_signatures": len(indistinguishable),
        "relations_with_ambiguous_projections": sum(
            v for v in indistinguishable.values() if v > 1
        ),
        "largest_projection_class": max(indistinguishable.values()),
    }


def walk(ports):
    # Traverse a concrete directed graph. The public room name B hides its fine vertices.
    doors = {"A": [i for i, pair in enumerate(ports) if pair[0]]}
    doors.update({i: ["C"] if pair[1] else [] for i, pair in enumerate(ports)})
    return any("C" in doors[middle] for middle in doors["A"])


def trials(seed, model):
    rng = np.random.default_rng(seed)
    samples = []
    for i in range(128):
        width = int(rng.integers(2, 9))
        source, exit_port = map(int, rng.choice(width, size=2, replace=False))
        for dest in (source, exit_port):
            ports = [[int(k == source), int(k == dest)] for k in range(width)]
            score = model(ports).item()
            samples.append(
                {
                    "pair": i,
                    "ports": ports,
                    "witness": walk(ports),
                    "probability": score,
                    "predicted": score >= 0.5,
                }
            )
    return {
        "worlds": len(samples),
        "pairs": len(samples) // 2,
        "native_correct": sum(row["predicted"] == row["witness"] for row in samples),
        "coarse_only_correct": sum(row["witness"] for row in samples),
    }, samples


def run(seed, frozen=None):
    saved = {}
    if frozen is None:
        rng = np.random.default_rng(seed + 11000)
        calibration = []
        for a, b in rng.integers(2, size=(96, 2)).tolist():
            calibration.append([a, b, int(walk([[a, b]]))])
        model = BridgeHead.fit(calibration)
        saved["opposites.calibration"] = calibration
    else:
        model = BridgeHead(frozen)
    saved["opposites.bridge"] = model.snapshot()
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
    original = evaluate_foundations_on_seed(NeuroModOppositesFoundationsAgent(), seed)
    control = evaluate_foundations_on_seed(StaticProjectionBaseline(), seed)
    results["combined"] = {
        "native_phases": combined,
        "original": original["capstone_score"],
        "control": control["capstone_score"],
    }
    results["paths"]["two_doors"], saved["opposites.routes"] = trials(seed, model)
    facts = census()
    results["orbits"]["pair_census"] = {
        k: facts[k]
        for k in (
            "orbit_counts",
            "disagreeing_unordered_pairs",
            "distinct_pairs_tested",
        )
    }
    results["joints"]["projection_census"] = {
        k: v for k, v in facts.items() if k not in results["orbits"]["pair_census"]
    }
    saved.update(
        {
            "opposites.census": facts,
            "opposites.ledgers": {**ledgers, "capstone": across.snapshot()},
            "opposites.combined": results["combined"],
        }
    )
    return results, saved


def restore(path, seed):
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        raw, sha = db.execute(
            "SELECT data,sha256 FROM states WHERE seed=? AND role='opposites.bridge'",
            (seed,),
        ).fetchone()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("bridge checkpoint mismatch")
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
                json.dumps(states["opposites.bridge"], indent=2, sort_keys=True) + "\n"
            )
        records.extend([11, seed, role, data] for role, data in states.items())
    if args.states:
        args.states.write_text(
            "".join(
                json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"
                for row in records
            )
        )
