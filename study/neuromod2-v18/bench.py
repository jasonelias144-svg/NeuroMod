"""Rebuild rungs 97–101 and train the shared route head on Gemini's reachable-door examples."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys

from neuromod2 import plazas
from neuromod2.errands import RouteCost

HERE = Path(__file__).resolve().parent
manifest = HERE / "manifest.json"
if manifest.exists():
    version = json.loads(manifest.read_bytes())["version"]
    archive = HERE / f"NeuroMod-v{version}.zip"
    sys.path[:0] = [str(archive / archive.stem), str(archive)]
else:
    sys.path.insert(0, str(HERE.parents[1] / "reference/python/v18.0.0"))

import growing_canvas_governance_sim as canvas
import plot_hosted_subworlds_sim as sub
import bilateral_door_handshake_sim as door
import federated_plaza_routing_sim as route
import sovereign_multiverse_capstone as cap

SEEDS = (7, 19, 36, 42, 99)
PHASES = {
    "CANVAS_GOV": (canvas.GrowingCanvasGovernanceArena, plazas.canvas),
    "SUBWORLDS": (sub.PlotHostedSubworldsArena, plazas.hosting),
    "HANDSHAKE": (
        door.BilateralDoorHandshakeArena,
        partial(
            plazas.handshake,
            host_key=door._HOST_SECRET,
            guest_key=door._SUBWORLD_SECRET,
        ),
    ),
    "PLAZA_RT": (route.FederatedPlazaRoutingArena, plazas.plaza),
}


def study(seed):
    results = {}
    for phase, (arena_type, resolve) in PHASES.items():
        count = total = 0
        for ep in range(8):
            arena = arena_type(seed=seed * 100 + ep)
            while not arena.done:
                count += arena.step(resolve(arena.get_query()))
                total += 1
        results[phase] = [count, total]
    count = 0
    for ep in range(8):
        arena = cap.SovereignMultiverseCapstoneArena(seed=seed * 100 + ep)
        while not arena.done:
            q = arena.get_step()
            count += arena.step(PHASES[q.phase][1](q.payload))
    results["combined"] = [count, 512]
    results["combined_control"] = cap.evaluate_capstone_on_seed(
        cap.FullyCollapsedMultiverseBaseline(), seed
    )["overall_acc"]
    head = RouteCost()
    arena = route.FederatedPlazaRoutingArena(seed=18000 + seed, n_queries=512)
    samples = []
    while not arena.done:
        q = arena.get_query()
        verdict = plazas.plaza(q)
        if q.qtype == "FEDERATED_ROUTE_RESOLVE":
            oracle = route.resolve_federated_route(
                q.graph_edges, q.start_world, q.target_world, q.max_hops
            )
            if oracle != "ROUTE_UNREACHABLE":
                observed = int(oracle.split(":")[1])
                hops = plazas.reachable_hops(q)
                head.train_cost([hops, 0], observed, rate=0.25)
                samples.append([hops, observed])
        if not arena.step(verdict):
            raise ValueError("Route reconstruction disagrees with the arena")
    return {
        "plaza.entry": head.snapshot(),
        "plaza.calibration": samples,
        "plaza.bench": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--states", type=Path)
    args = p.parse_args()
    records = []
    for seed in SEEDS:
        states = study(seed)
        records.extend([18, seed, k, v] for k, v in states.items())
        print(
            json.dumps(
                {
                    "seed": seed,
                    "native": states["plaza.bench"],
                    "route_examples": len(states["plaza.calibration"]),
                },
                sort_keys=True,
            )
        )
    if args.states:
        args.states.write_text("".join(json.dumps(x) + "\n" for x in records))
