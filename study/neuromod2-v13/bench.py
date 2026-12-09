"""Reproduce four synthesis arenas and identify synth wiring from actual waveforms."""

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
from neuromod2.synthesis import arts, repair, composition, inquiry
from neuromod2.patch import PatchReader, SAMPLES, measure, render

HERE = Path(__file__).resolve().parent
manifest = HERE / "manifest.json"
if manifest.exists():
    upstream = HERE / f"NeuroMod-v{json.loads(manifest.read_bytes())['version']}.zip"
    sys.path.append(str(upstream))  # Flat historical releases are importable at the ZIP root.
    sys.path.insert(0, str(upstream / upstream.stem))
else:
    sys.path.insert(0, str(HERE.parents[1] / "reference/python/v13.0.0"))

from musical_kinematic_noncomm_sim import (
    MusicalKinematicNonCommArena,
    StaticConsonanceChromaticBaseline,
)
from constrained_repair_incentive_sim import (
    ConstrainedRepairIncentiveArena,
    AddOneShotBaseline,
)
from typed_composition_contrast_sim import (
    TypedCompositionContrastArena,
    InjectivityAndNonemptyBaseline,
)
from cross_domain_transfer_revision_sim import (
    CrossDomainTransferRevisionArena,
    BlindTransferSurfaceBaseline,
)
from opposites_synthesis_capstone import (
    NeuroModOppositesV13Agent,
    StaticAddInjectBlindBaseline,
    evaluate_opposites_v13_on_seed,
)

SEEDS = (7, 19, 36, 42, 99)
PHASES = (
    (
        "music",
        MusicalKinematicNonCommArena,
        arts,
        StaticConsonanceChromaticBaseline().evaluate,
    ),
    ("repair", ConstrainedRepairIncentiveArena, repair, AddOneShotBaseline().evaluate),
    (
        "composition",
        TypedCompositionContrastArena,
        composition,
        InjectivityAndNonemptyBaseline().evaluate,
    ),
    (
        "inquiry",
        CrossDomainTransferRevisionArena,
        inquiry,
        BlindTransferSurfaceBaseline().evaluate,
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


def patch_pairs(seed, n, bypass=False):
    rng = np.random.default_rng(seed)
    records = []
    for pair in range(n):
        carrier = 4 * int(rng.integers(70, 211))
        cutoff = None if bypass else float(carrier * rng.uniform(0.45, 1.8))
        narrow = 4 * int(rng.integers(1, int(carrier * 0.18 / 4) + 1))
        wide = 4 * round(0.65 * carrier / 4)
        noise_seed = int(rng.integers(0, 2**31))
        noise = np.random.default_rng(noise_seed).normal(0, 0.75, (2, SAMPLES))
        for after in (False, True):
            row = {
                "pair": pair,
                "carrier": carrier,
                "cutoff": cutoff,
                "narrow_hz": narrow,
                "wide_hz": wide,
                "noise_seed": noise_seed,
                "after": after,
            }
            for i, (name, freq) in enumerate((("narrow", narrow), ("wide", wide))):
                audio = render(carrier, freq, cutoff, after) + noise[i]
                row[name] = measure(audio, carrier, freq)
            records.append(row)
    return records


def trials(model, rows):
    counts = Counter()
    for row in rows:
        result = model.listen(row["narrow"], lambda: row["wide"])
        label = row["after"]
        counts.update(
            patches=1,
            first_correct=int((result["first_score"] >= 0.5) == label),
            adaptive_correct=int(result["after"] == label),
            second_notes=int(result["asked"]),
            always_wide_correct=int((model.score(row["wide"], 1) >= 0.5) == label),
        )
        row["decision"] = result
    return dict(counts)


def run(seed, frozen=None):
    saved = {}
    if frozen is None:
        training = patch_pairs(13000 + seed, 128)
        validation = patch_pairs(23000 + seed, 64)
        model = PatchReader.fit(training, validation)
        saved["synthesis.calibration"] = {
            "training": training,
            "validation": validation,
        }
    else:
        model = PatchReader(frozen)
    saved["synthesis.patch"] = model.snapshot()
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
    original = evaluate_opposites_v13_on_seed(NeuroModOppositesV13Agent(), seed)
    control = evaluate_opposites_v13_on_seed(StaticAddInjectBlindBaseline(), seed)
    results["combined"] = {
        "native_phases": combined,
        "original": original["capstone_score"],
        "control": control["capstone_score"],
    }
    patch_study = {}
    saved["synthesis.patches"] = {}
    for name, rows in (
        ("filtered", patch_pairs(53000 + seed, 128)),
        ("bypass", patch_pairs(63000 + seed, 16, True)),
    ):
        patch_study[name] = trials(model, rows)
        saved["synthesis.patches"][name] = rows
    results["music"]["patch_study"] = patch_study
    saved.update(
        {
            "synthesis.ledgers": {**ledgers, "capstone": across.snapshot()},
            "synthesis.combined": results["combined"],
        }
    )
    return results, saved


def restore(path, seed):
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        raw, sha = db.execute(
            "SELECT data,sha256 FROM states WHERE seed=? AND role='synthesis.patch'",
            (seed,),
        ).fetchone()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("synth checkpoint mismatch")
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
                json.dumps(states["synthesis.patch"], indent=2, sort_keys=True) + "\n"
            )
        records.extend([13, seed, role, data] for role, data in states.items())
    if args.states:
        args.states.write_text(
            "".join(
                json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"
                for row in records
            )
        )
