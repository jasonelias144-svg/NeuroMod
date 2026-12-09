"""Score independent rules on Gemini arenas and fit a clock from verified delay examples."""

import argparse
import json
from pathlib import Path
import sys
from neuromod2 import consolidation_rules as rules
from neuromod2.rendezvous import Rendezvous

HERE = Path(__file__).resolve().parent
manifest = HERE / "manifest.json"
if manifest.exists():
    version = json.loads(manifest.read_bytes())["version"]
    archive = HERE / f"NeuroMod-v{version}.zip"
    sys.path[:0] = [str(archive / archive.stem), str(archive)]
else:
    sys.path.insert(0, str(HERE.parents[1] / "reference/python/v20.0.0"))

import sealed_p2p_doors_sim as doors
import consent_handoff_library_sim as consent
import inquiry_worlds_pattern_sim as inquiry
import bicameral_trinet_consolidation_sim as trinet
import trinet_multiverse_capstone as cap

SEEDS = (7, 19, 36, 42, 99)
ARENAS = (
    (doors.SealedP2PDoorsArena, rules.doors),
    (consent.ConsentLibraryArena, rules.consent),
    (inquiry.InquiryPatternArena, rules.inquiry),
    (trinet.TriNetConsolidationArena, rules.trinet),
)


def study(seed):
    scores = {}
    for name, (arena_type, solve) in zip(
        cap.TriNetMultiverseCapstoneArena.PHASE_NAMES, ARENAS
    ):
        score = 0
        for ep in range(8):
            arena = arena_type(seed=100 * seed + ep, n_queries=64)
            while not arena.done:
                score += arena.step(solve(arena.get_query()))
        scores[name] = [score, 512]
    match = 0
    for ep in range(8):
        arena = cap.TriNetMultiverseCapstoneArena(100 * seed + ep)
        while not arena.done:
            q = arena.get_query()
            match += arena.step(ARENAS[q.phase][1](q.payload))
    scores["capstone"] = [match, 512]
    scores["naive_capstone"] = [
        round(
            512
            * cap.evaluate_v20_capstone_on_seed(cap.NaiveV20CapstoneHeuristic(), seed)[
                "overall_acc"
            ]
        ),
        512,
    ]
    arena = trinet.TriNetConsolidationArena(seed=30000 + seed, n_queries=512)
    samples = []
    while not arena.done:
        q = arena.get_query()
        verdict = rules.trinet(q)
        if not arena.step(verdict):
            raise ValueError("TriNet disagreement")
        if verdict == "DELAY_LINE_VERIFIED":
            samples.append([q.t_left, q.t_right, q.claimed_coincidence_lag])
    model = Rendezvous()
    model.learn_clock(samples)
    return {
        "timing.entry": model.snapshot(),
        "timing.samples": samples,
        "timing.bench": scores,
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
                    "scores": result["timing.bench"],
                    "calibration_examples": len(result["timing.samples"]),
                },
                sort_keys=True,
            )
        )
        states.extend([20, seed, k, v] for k, v in result.items())
    if args.states:
        args.states.write_text("".join(json.dumps(row) + "\n" for row in states))
