"""Native reconstruction and time-boundary calibration on Gemini's presence questions."""

import argparse
import json
from pathlib import Path
import sys
from neuromod2 import multiverse_rules as rules
from neuromod2.greeting import Greeting

HERE = Path(__file__).resolve().parent
manifest = HERE / "manifest.json"
if manifest.exists():
    version = json.loads(manifest.read_bytes())["version"]
    archive = HERE / f"NeuroMod-v{version}.zip"
    sys.path[:0] = [str(archive / archive.stem), str(archive)]
else:
    sys.path.insert(0, str(HERE.parents[1] / "reference/python/v19.0.0"))

import world_hierarchy_governance_sim as hierarchy
import portable_individual_lifecycle_sim as individual
import coupled_adapter_scheduler_sim as coupled
import curator_commons_homeroom_sim as curator
import open_worlds_multiverse_capstone as cap

SEEDS = (7, 19, 36, 42, 99)
PHASES = {
    "WORLD_HIER": (hierarchy.WorldHierarchyGovernanceArena, rules.hierarchy),
    "COUPLED_DRR": (coupled.CoupledAdapterSchedulerArena, rules.coupled),
    "INDIVIDUAL": (individual.PortableIndividualLifecycleArena, rules.individual),
    "COMMONS_HR": (curator.CuratorCommonsHomeRoomArena, rules.curator),
}


def study(seed):
    results = {}
    for name, (arena_type, solver) in PHASES.items():
        correct = 0
        for i in range(6):
            arena = arena_type(seed=seed * 100 + i, n_queries=64)
            while not arena.done:
                correct += arena.step(solver(arena.get_query()))
        results[name] = [correct, 384]
    combined = 0
    for i in range(6):
        arena = cap.OpenWorldsMultiverseCapstoneArena(seed=seed * 100 + i)
        while not arena.done:
            q = arena.get_step()
            combined += arena.step(PHASES[q.phase][1](q.payload))
    results["combined"] = [combined, 384]
    results["combined_control"] = cap.evaluate_open_worlds_capstone_on_seed(
        cap.NaiveOpenWorldsSuite(), seed
    )["overall_acc"]
    tutor = curator.CuratorCommonsHomeRoomArena(seed=19000 + seed, n_queries=512)
    samples = []
    while not tutor.done:
        q = tutor.get_query()
        verdict = rules.curator(q)
        if (
            q.qtype == "HOMEROOM_PRESENCE"
            and (not q.personal or q.owner_did == q.writer_did)
            and q.home_ref_valid
        ):
            label = curator.evaluate_homeroom_presence(
                q.owner_did,
                q.writer_did,
                q.personal,
                q.home_ref_valid,
                q.issued_tick,
                q.ttl_ticks,
                q.current_tick,
            )[0]
            samples.append([q.issued_tick + q.ttl_ticks - q.current_tick, label])
        if not tutor.step(verdict):
            raise ValueError("Curator reconstruction disagrees")
    model = Greeting()
    model.fit_boundary(0, samples)
    if not all((model.choose(t, 0) != "quiet") == y for t, y in samples):
        raise ValueError("Temporal calibration failed")
    return {
        "presence.entry": model.snapshot(),
        "presence.calibration": samples,
        "presence.bench": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--states", type=Path)
    args = p.parse_args()
    records = []
    for seed in SEEDS:
        states = study(seed)
        records.extend([19, seed, k, v] for k, v in states.items())
        print(
            json.dumps(
                {
                    "seed": seed,
                    "bench": states["presence.bench"],
                    "examples": len(states["presence.calibration"]),
                },
                sort_keys=True,
            )
        )
    if args.states:
        args.states.write_text("".join(json.dumps(row) + "\n" for row in records))
