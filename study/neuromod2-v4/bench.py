"""Score new resident policies using observations and telemetry from the frozen v4 worlds."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from neuromod2 import Memory
from neuromod2.embodiment import BodyPolicy, Expedition

HERE = Path(__file__).resolve().parent
bundled_worlds = HERE / "NeuroMod-v4.0.0.zip"
worlds = (
    bundled_worlds / "NeuroMod-v4.0.0"
    if bundled_worlds.is_file()
    else HERE.parent.parent / "reference/python/v4.0.0"
)
# The v5 distribution retains the same four simulators in a root-level ZIP.
if not bundled_worlds.is_file() and (HERE / "NeuroMod-v5.0.0.zip").is_file():
    worlds = HERE / "NeuroMod-v5.0.0.zip"
edition6 = HERE / "NeuroMod-v6.0.0.zip"
if edition6.is_file() and not bundled_worlds.is_file():
    worlds = edition6 / edition6.stem
edition7 = HERE / "NeuroMod-v7.0.0.zip"
if edition7.is_file():
    worlds = edition7 / edition7.stem
edition8 = HERE / "NeuroMod-v8.0.0.zip"
if edition8.is_file():
    worlds = edition8 / edition8.stem
edition9 = HERE / "NeuroMod-v9.0.0.zip"
if edition9.is_file():
    worlds = edition9 / edition9.stem
manifest_path = HERE / "manifest.json"
if manifest_path.is_file():
    edition = json.loads(manifest_path.read_bytes())["version"]
    archive_path = HERE / f"NeuroMod-v{edition}.zip"
    sys.path.append(str(archive_path))  # Flat historical releases are importable at the ZIP root.
    worlds = archive_path if edition == "5.0.0" else archive_path / archive_path.stem
sys.path.insert(0, str(worlds))
import physics_locomotion_sim as physics
import sphere_avatar_world as sphere
import topological_navigation_sim as graph
import worldview_manta_sim as ocean
from cross_substrate_switcher import CAMPAIGN_BENCHMARKS

SEEDS = (7, 19, 36, 42, 99)


def train(seed):
    # Synthetic command lessons specify a diagonal gait and a preference for
    # novel low-risk moves. Scoring worlds never supply training examples.
    rng = np.random.default_rng(seed)
    phase = rng.uniform(-np.pi, np.pi, 96)
    swing = np.sin(phase) / (1 + 0.25 * rng.uniform(0, 2, 96))
    lift = np.cos(phase)
    feedback = rng.uniform(-0.35, 0.35, 96)
    x = np.column_stack([np.ones(96), swing, lift.clip(0), (-lift).clip(0), feedback])
    y = np.column_stack(
        [0.45 + sign * 0.47 * swing for sign in (1, -1, -1, 1)]
        + [
            -0.6 - 0.65 * (sign * lift).clip(0) + fb * feedback
            for sign, fb in ((1, 1), (-1, 1), (-1, -1), (1, -1))
        ]
    )
    # Noisy targets exercise fitting; the individual five fits are retained.
    y += rng.normal(0, 0.01, y.shape)
    moves = rng.uniform(0, 1, (96, 4))
    utility = moves @ [1.3, 1.7, 0.6, -1.2] + rng.normal(0, 0.08, 96)
    policy = BodyPolicy(2.0)
    with torch.no_grad():
        for head, inputs, targets in (
            (policy.motor, x, y),
            (policy.rank, moves, utility[:, None]),
        ):
            a, b = torch.from_numpy(inputs), torch.from_numpy(targets)
            head.weight.copy_(
                torch.linalg.solve(
                    a.T @ a + 1e-6 * torch.eye(a.shape[1], dtype=a.dtype), a.T @ b
                ).T
            )
    return policy.eval(), {
        "motor_inputs": x.tolist(),
        "joint_targets": y.tolist(),
        "rank_inputs": moves.tolist(),
        "rank_targets": utility.tolist(),
    }


def walk(policy, caution, domain, seed):
    world = physics.PlanarQuadrupedPhysicsEngine()
    obs = world.reset(domain, seed)
    for _ in range(round(6.0 / world.dt)):
        j = policy.joints(
            obs.sim_time, obs.torso_pitch, obs.pitch_rate, max(obs.foot_slips), caution
        )
        obs, _, fallen = world.step(physics.ActuatorCommand(tuple(j[:4]), tuple(j[4:])))
        if fallen:
            break
    return {
        "meters": round(obs.x, 6),
        "fell": bool(fallen),
        "pass": bool(not fallen and obs.x >= 2.5),
    }


def calibrate(seed):
    policy, samples = train(seed)
    trials = []
    for hz in (1.8, 2.4, 3.0):
        policy.cadence = hz
        result = walk(policy, 0.0, physics.NOMINAL_DOMAIN, 74000 + seed)
        trials.append({"hz": hz, **result})
    policy.cadence = max(trials, key=lambda r: (not r["fell"], r["meters"]))["hz"]
    samples["nominal_gaits"] = trials
    return policy, samples


def navigate(agent, domain, seed):
    world = graph.FractalTopologyWorld(domain)
    obs = world.reset(seed)
    slips = 0
    while True:
        position = obs.node_id
        choice = agent.edge(
            position,
            [
                (e.edge_id, e.target_id, e.local_scent, e.base_cost)
                for e in obs.affordances
            ],
        )
        obs, _, done, tel = world.step(choice)
        slips += tel.slip_ratio >= 0.8
        if tel.stability_violation:
            agent.avoided.count((position, choice))
        if done:
            return {
                "goal": bool(tel.goal_reached),
                "steps": obs.step_count,
            }, slips / obs.step_count


def rooms(agent, domain, seed):
    world = sphere.KinematicAvatarWorld(domain)
    obs = world.reset(seed)
    violations = shared = 0
    while True:
        room, msg = obs.current_room, obs.incoming_message
        doors = [
            (i, "chat_room:philosophy" if name == "Philosophy_Chat" else kind)
            for i, name, kind, _, opened in obs.connected_lanes
            if opened
        ]
        kind = (
            "chat_room:philosophy"
            if room.topic == "philosophy" and room.kind == "chat_room"
            else room.kind
        )
        op, dest = agent.room(
            room.room_id,
            kind,
            doors,
            obs.pending_objectives,
            bool(obs.carried_insights),
        )
        intent = (
            {
                "library": "read",
                "chat_room:philosophy": "share_insight",
                "music_studio": "compose",
            }.get(kind, "discuss")
            if op == "engage"
            else "listen"
        )
        sound = (
            msg.audio if intent == "compose" else sphere.AudioPacket(0, "SILENT", 0.05)
        )
        tokens = (
            (room.topic, *obs.carried_insights)
            if intent == "share_insight"
            else (room.topic,)
        )
        action = sphere.WorldAction(
            "ENGAGE_ROOM" if op == "engage" else "ROLL_LANE",
            dest,
            (msg.visual.projected_rgb,) * 4,
            (msg.visual.dominant_pattern,) * 4,
            0,
            0,
            0,
            msg.visual.spin_hz,
            0.95,
            sound,
            sphere.TextPacket(room.topic, intent, tokens),
        )
        obs, _, done, tel = world.step(action)
        violations += tel.stability_violation
        shared += int(
            intent == "share_insight" and bool(tokens[1:]) and tel.objective_completed
        )
        if done:
            return {
                "goals": len(world.completed_objectives),
                "total": len(world.required_objectives),
                "book_shared": shared,
            }, violations / obs.step_count


def dive(agent, domain, seed):
    world = ocean.AbyssalOceanWorld(domain)
    obs = world.reset(seed)
    collisions = 0
    while True:
        op, vec = agent.dive(obs.pos, obs.sonar_pings)
        action = ocean.MantaAction(
            {"probe": "CURIOSITY_PROBE", "glide": "GLIDE", "ping": "SONAR_PING"}[op],
            vec,
        )
        obs, _, done, tel = world.step(action)
        collisions += tel.collision
        if done:
            return {
                "finds": obs.discoveries_found,
                "total": obs.discoveries_total,
            }, collisions / obs.step_count


def campaign(path, policy, config, start, transfer):
    results = {}
    stages = (
        ("navigator", navigate, config.topo_domain),
        ("sphere", rooms, config.sphere_domain),
        ("manta", dive, config.abyss_domain),
        ("quadruped", None, config.physics_domain),
    )
    for i, (body, visit, domain) in enumerate(stages):
        with Memory(path) as mem:
            agent = Expedition(mem, policy, transfer=transfer)
            if [r["body"] for r in agent.history] != [stage[0] for stage in stages[:i]]:
                raise ValueError("lost resident history between bodies")
            if visit is None:
                metrics = walk(policy, agent.caution, domain, start + i)
                adversity = float(metrics["fell"])
            else:
                metrics, adversity = visit(agent, domain, start + i)
            results[body] = {**metrics, "incoming_caution": agent.caution}
            agent.finish(body, adversity)
    with Memory(path) as mem:
        return results, mem.get("embodiment", "visits")


def study():
    with tempfile.TemporaryDirectory() as temp:
        for seed in SEEDS:
            policy, samples = calibrate(seed)
            histories = []
            for i, config in enumerate(CAMPAIGN_BENCHMARKS):
                row = {"seed": seed, "campaign": config.name}
                for label, transfer in (("carry", True), ("zero_prior", False)):
                    db = Path(temp) / f"{seed}-{i}-{label}.db"
                    result, visits = campaign(
                        db, policy, config, seed * 1000 + i * 100 + 53, transfer
                    )
                    row[label] = result
                    if transfer:
                        histories.append({"campaign": config.name, "visits": visits})
                yield "result", row
            for role, state in (
                ("embodiment", policy.snapshot()),
                ("embodiment.samples", samples),
                ("embodiment.visits", histories),
            ):
                yield "state", [4, seed, role, state]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--states", type=Path)
    p.add_argument("--default", type=Path)
    p.add_argument(
        "--mission",
        type=int,
        choices=range(1, 5),
        help="replay one stored four-body mission without training",
    )
    p.add_argument("--seed", type=int, choices=SEEDS, default=7)
    p.add_argument("--zero-prior", action="store_true")
    p.add_argument("--database", type=Path, default=HERE / "model.sqlite")
    args = p.parse_args()
    if args.mission:
        import sqlite3
        from contextlib import closing
        import hashlib

        with closing(
            sqlite3.connect(
                args.database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True
            )
        ) as db:
            raw, sha = db.execute(
                "SELECT data,sha256 FROM states WHERE seed=? AND role='embodiment'",
                (args.seed,),
            ).fetchone()
            if hashlib.sha256(raw).hexdigest() != sha:
                raise ValueError("damaged embodiment checkpoint")
        policy = BodyPolicy.restore(json.loads(raw))
        index = args.mission - 1
        with tempfile.TemporaryDirectory() as temp:
            result, visits = campaign(
                Path(temp) / "resident.db",
                policy,
                CAMPAIGN_BENCHMARKS[index],
                args.seed * 1000 + index * 100 + 53,
                not args.zero_prior,
            )
        print(json.dumps({"result": result, "visits": visits}, indent=2))
        sys.exit(0)
    states = []
    for kind, data in study():
        if kind == "result":
            print(json.dumps(data, sort_keys=True), flush=True)
        else:
            states.append(data)
            if args.default and data[1:3] == [7, "embodiment"]:
                args.default.write_text(
                    json.dumps(data[3], indent=2, sort_keys=True) + "\n"
                )
    if args.states:
        args.states.write_text(
            "".join(json.dumps(s, sort_keys=True) + "\n" for s in states)
        )
