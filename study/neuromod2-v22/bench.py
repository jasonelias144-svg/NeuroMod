"""Exercise all four independent native policies and train a head on verified buffer measurements."""

import argparse
import json
import sys
from pathlib import Path

from neuromod2 import coordination
from neuromod2.listening_window import ListeningWindow

HERE = Path(__file__).resolve().parent
archive = HERE / "NeuroMod-v22.0.0.zip"
sys.path.insert(
    0,
    str(archive / archive.stem)
    if archive.exists()
    else str(HERE.parents[1] / "reference/python/v22.0.0"),
)
import certified_cleanup_openworlds_sim as shops
import coordination_churn_polyphony_sim as churn
import finite_capacity_routing_sim as routing
import open_quantum_coordination_capstone as cap
import polymatroid_delay_control_sim as delay

SEEDS = (7, 19, 36, 42, 99)
ARENAS = (
    (churn.CoordChurnPolyphonyArena, coordination.churn),
    (routing.FiniteCapRoutingArena, coordination.routing),
    (delay.PolymatroidDelayArena, coordination.delay),
    (shops.CleanupOpenWorldsArena, coordination.cleanup),
)


def samples(seed):
    arena = shops.CleanupOpenWorldsArena(seed=seed, n_queries=512)
    rows = []
    while not arena.done:
        q = arena.get_query()
        verdict = coordination.cleanup(q)
        if not arena.step(verdict):
            raise ValueError((q, verdict))
        if verdict == "QEC_ADAPTIVE_VERIFIED":
            rows.append([q.backlog_b, q.lam * q.latency_l, q.claimed_h_min])
    return rows


def study(seed):
    scores = {}
    for label, (kind, solve) in zip(
        cap.OpenQuantumCoordinationCapstoneArena.PHASE_NAMES, ARENAS, strict=True
    ):
        score = 0
        for ep in range(8):
            arena = kind(seed=100 * seed + ep, n_queries=64)
            while not arena.done:
                score += arena.step(solve(arena.get_query()))
        scores[label] = [score, 512]
    ncorrect = 0
    baseline = 0
    for ep in range(8):
        arena = cap.OpenQuantumCoordinationCapstoneArena(100 * seed + ep)
        control = cap.OpenQuantumCoordinationCapstoneArena(100 * seed + ep)
        dummy = cap.V22NaiveCapstoneHeuristic()
        while not arena.done:
            q = arena.get_query()
            ncorrect += arena.step(ARENAS[q.phase][1](q.payload))
            baseline += control.step(dummy.evaluate(control.get_query()))
    scores.update(capstone=[ncorrect, 512], naive_capstone=[baseline, 512])
    examples = samples(30000 + seed)
    holdout = samples(40000 + seed)
    model = ListeningWindow()
    model.fit_buffer(examples)
    return {
        "buffer.entry": model.snapshot(),
        "buffer.examples": examples,
        "buffer.holdout": holdout,
        "buffer.bench": scores,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=Path, required=True)
    args = parser.parse_args()
    with args.states.open("w") as output:
        for seed in SEEDS:
            stages = study(seed)
            for role, value in stages.items():
                print(json.dumps([22, seed, role, value]), file=output)
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        scores=stages["buffer.bench"],
                        examples=len(stages["buffer.examples"]),
                    ),
                    sort_keys=True,
                )
            )
