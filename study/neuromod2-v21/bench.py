"""Reconstruct four quantum exercise families and fit a metric on verified rotated vectors."""

import argparse
import json
from pathlib import Path
import sys
import math
from neuromod2 import quantum_rules as rules
from neuromod2.surveyor import Surveyor

HERE = Path(__file__).resolve().parent
manifest = HERE / "manifest.json"
if manifest.exists():
    version = json.loads(manifest.read_bytes())["version"]
    archive = HERE / f"NeuroMod-v{version}.zip"
    sys.path[:0] = [str(archive / archive.stem), str(archive)]
else:
    sys.path.insert(0, str(HERE.parents[1] / "reference/python/v21.0.0"))

import invsqrt_minimax_phase_sim as phase
import gf_tower_bilinear_sim as field
import dqi_bm_block_schur_sim as decode
import chemistry_gauge_qis_sim as chem
import quantum_compilation_capstone as cap

SEEDS = (7, 19, 36, 42, 99)
ARENAS = (
    (phase.InvSqrtPhaseArena, rules.invsqrt),
    (field.GFTowerBilinearArena, rules.tower),
    (decode.DQIDecodingArena, rules.decoder),
    (chem.ChemQISArena, rules.chemistry),
)


def metric_examples(seed):
    arena = chem.ChemQISArena(seed=seed, n_queries=512)
    samples = []
    while not arena.done:
        q = arena.get_query()
        verdict = rules.chemistry(q)
        if not arena.step(verdict):
            raise ValueError("Chemistry disagreement")
        if verdict == "SOS_GAUGE_VERIFIED":
            x, y = q.omega_pair
            c, s = math.cos(q.rot_theta), math.sin(q.rot_theta)
            samples.append([c * x - s * y, s * x + c * y, q.claimed_rot_w_sq_sum])
    return samples


def study(seed):
    scores = {}
    for name, (arena_type, solve) in zip(
        cap.QuantumCompilationCapstoneArena.PHASE_NAMES, ARENAS
    ):
        score = 0
        for ep in range(8):
            arena = arena_type(seed=100 * seed + ep, n_queries=64)
            while not arena.done:
                score += arena.step(solve(arena.get_query()))
        scores[name] = [score, 512]
    match = 0
    for ep in range(8):
        arena = cap.QuantumCompilationCapstoneArena(100 * seed + ep)
        while not arena.done:
            q = arena.get_query()
            match += arena.step(ARENAS[q.phase][1](q.payload))
    scores["capstone"] = [match, 512]
    scores["naive_capstone"] = [
        round(
            512
            * cap.evaluate_quantum_capstone_on_seed(cap.NaiveCapstoneBaseline(), seed)[
                "overall_acc"
            ]
        ),
        512,
    ]
    samples = metric_examples(30000 + seed)
    holdout = metric_examples(40000 + seed)
    model = Surveyor()
    model.fit_metric(samples)
    return {
        "metric.entry": model.snapshot(),
        "metric.samples": samples,
        "metric.holdout": holdout,
        "metric.bench": scores,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--states", type=Path)
    args = p.parse_args()
    states = []
    for seed in SEEDS:
        result = study(seed)
        print(
            json.dumps(
                {
                    "seed": seed,
                    "scores": result["metric.bench"],
                    "calibration_examples": len(result["metric.samples"]),
                },
                sort_keys=True,
            )
        )
        states.extend([21, seed, k, v] for k, v in result.items())
    if args.states:
        args.states.write_text("".join(json.dumps(row) + "\n" for row in states))
