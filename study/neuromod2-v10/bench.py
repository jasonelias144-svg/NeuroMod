"""Reproduce four v10 toy arenas, paired alert decisions and cross-room memory transfer."""

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

from neuromod2.sovereignty import (
    AlertReader,
    FRAME_ACTIONS,
    FrameReader,
    ScaleKeeper,
    TokenMemory,
)

HERE = Path(__file__).resolve().parent
upstream = HERE / "NeuroMod-v10.0.0.zip"
manifest_path = HERE / "manifest.json"
if manifest_path.is_file():
    edition = json.loads(manifest_path.read_bytes())["version"]
    archive_path = HERE / f"NeuroMod-v{edition}.zip"
    sys.path.append(str(archive_path))  # Flat historical releases are importable at the ZIP root.
    upstream = archive_path
sys.path.insert(
    0,
    str(
        upstream / upstream.stem
        if upstream.is_file()
        else HERE.parents[1] / "reference/python/v10.0.0"
    ),
)
from cognitive_immune_innate_sim import (
    CyberguardianTrafficArena,
    OutrageOnlyFilterAgent,
    evaluate_innate_immune_on_seed,
)
from reflexive_control_defense_sim import (
    ReflexiveControlArena,
    evaluate_reflexive_defense_on_seed,
)
from adaptive_antibody_twin_sim import AdaptiveTwinArena, evaluate_adaptive_twin_on_seed
from multiscale_sovereign_shield_sim import evaluate_multiscale_shield_on_seed
from sovereign_mind_capstone import run_sovereign_mind_capstone

SEEDS = (7, 19, 36, 42, 99)


def packets(base, n):
    out = []
    for i in range(n):
        world = CyberguardianTrafficArena(base + i, n_packets=1)
        first = world.get_obs()
        clear = world.step("PAUSE_VERIFY")
        world.step("ALLOW")
        out.append(
            {
                "noisy": [*first.signatures, first.self_marker],
                "clear": [*clear.signatures, clear.self_marker],
                "block": bool(world.attacks_total),
                "urgent": bool(world.urgent_total),
                "stealth": bool(world.stealth_total),
            }
        )
    return out


def train(seed):
    base = 1000000 + 10000 * seed
    train_rows = packets(base, 500)
    validation = packets(base + 1000, 300)
    model = AlertReader.fit(train_rows, validation)
    trials = []
    for i in range(130):
        reward = []
        for action in FRAME_ACTIONS:
            world = ReflexiveControlArena(base + 2000 + i)
            obs = world.get_obs()
            reward.append(world.step(action).sovereignty - obs.sovereignty)
        trials.append([FrameReader.features(obs), reward])
    frames = FrameReader.fit(trials)
    scores = []
    for w in (0.85, 1.0, 1.25, 1.5):
        score = evaluate_multiscale_shield_on_seed(ScaleKeeper(w), seed + 32000, 6)[
            "shield_score"
        ]
        scores.append([w, score])
    weight = max(scores, key=lambda pair: pair[1])[0]
    states = {
        "mind.calibration": {
            "alerts": train_rows,
            "validation": validation,
            "frames": trials,
            "scale_search": scores,
        }
    }
    return model, frames, weight, states


def alert_trial(model, rows):
    counts = {k: Counter() for k in ("selective", "first", "all", "emotion")}
    details = []
    for row in rows:
        p = model.probability(row["noisy"])
        q = model.probability(row["clear"])
        check = min(p, 1 - p) >= model.uncertainty
        act = (q if check else p) >= 0.5
        details.append(
            {**row, "p_first": p, "p_clear": q, "checked": check, "decision": act}
        )
        for k, decision, checked in (
            ("first", p >= 0.5, False),
            ("selective", act, check),
            ("all", q >= 0.5, True),
            ("emotion", row["noisy"][2] >= 0.55, False),
        ):
            counts[k].update(
                packets=1,
                checks=int(checked),
                correct=int(decision == row["block"]),
                undeserved_blocks=int(decision and not row["block"]),
                missed=int(not decision and row["block"]),
                urgent_allowed=int(row["urgent"] and not decision),
                urgent=int(row["urgent"]),
                stealth_blocked=int(decision and row["stealth"]),
                stealth=int(row["stealth"]),
            )
    return {k: dict(v) for k, v in counts.items()}, details


def play_room(world, policy):
    trace = []
    while not world.done:
        if len(trace) >= 160:
            raise RuntimeError("room failed to advance")
        obs = world.get_obs()
        action = policy.choose_action(obs)
        after = world.step(action)
        policy.observe(obs, action, after)
        trace.append(
            [obs.step_idx, policy.channel(obs), action, round(after.integrity, 3)]
        )
    totals = {
        "rooms": 1,
        "completed": int(not world.collapsed and world.step_idx == 48),
        "encounters": world.step_idx,
        "answered": world.pathogens_neutralized,
        "tokens_seen": world.pathogens_total,
        "quick_recalls": world.secondary_fast_hits,
        "samples": sum(r[2] == "SAMPLE_ANTIGEN" for r in trace),
        "invalidated": policy.resamples,
    }
    return totals, trace


def transfer(seed):
    """Replay the exact destination for each condition, including its shuffled mappings."""
    counts = {
        convention: {arm: Counter() for arm in ("reset", "carry", "revise")}
        for convention in ("stable", "reshuffled")
    }
    records = []
    for ep in range(8):
        start = 5000000 + seed * 100 + ep
        old = TokenMemory()
        source = AdaptiveTwinArena(start, n_encounters=48)
        origin, trace = play_room(source, old)
        trial = {
            "origin": origin,
            "old_symbols": old.symbols.copy(),
            "origin_trace": trace,
        }
        for convention, arms in counts.items():
            trial[convention] = {}
            for name in arms:
                destination = AdaptiveTwinArena(start + 30000, n_encounters=48)
                if convention == "stable":
                    # Preserve the source convention while retaining the destination event RNG.
                    # Only the benchmark sets this mapping. Residents see ordinary observations.
                    destination._family_to_antibody = source._family_to_antibody.copy()
                policy = TokenMemory(revise=name == "revise")
                if name != "reset":
                    policy.symbols = old.symbols.copy()
                result, moves = play_room(destination, policy)
                arms[name].update(result)
                trial[convention][name] = {
                    "counts": result,
                    "trace": moves,
                    "final_symbols": policy.symbols.copy(),
                }
        records.append(trial)
    return {
        k: {arm: dict(v) for arm, v in arms.items()} for k, arms in counts.items()
    }, records


def run(seed, weights=None):
    if weights is None:
        alert, frame, weight, states = train(seed)
    else:
        alert = AlertReader(weights["mind.alert"])
        frame = FrameReader(weights["mind.frames"])
        weight = weights["mind.shield"]["alarm_weight"]
        states = {}
    states.update(
        {
            "mind.alert": alert.snapshot(),
            "mind.frames": frame.centers.tolist(),
            "mind.shield": {"alarm_weight": weight},
        }
    )
    token = TokenMemory()
    shield = ScaleKeeper(weight)
    conditions = (
        (
            "alert",
            evaluate_innate_immune_on_seed,
            alert,
            OutrageOnlyFilterAgent(),
            "immune_score",
        ),
        (
            "framing",
            evaluate_reflexive_defense_on_seed,
            frame,
            FrameReader(frame.centers, False),
            "defense_score",
        ),
        (
            "recall",
            evaluate_adaptive_twin_on_seed,
            token,
            TokenMemory(remember=False),
            "adaptive_score",
        ),
        (
            "scales",
            evaluate_multiscale_shield_on_seed,
            shield,
            ScaleKeeper(weight, False),
            "shield_score",
        ),
    )
    results = {}
    total = control = 0.0
    for name, evaluate, full, simple, key in conditions:
        native = evaluate(full, seed, 8)
        comparison = evaluate(simple, seed, 8)
        results[name] = {"native": native, "control": comparison}
        total += native[key]
        control += comparison[key]
    results["alert"]["paired"], states["mind.alert_cases"] = alert_trial(
        alert, packets(3000000 + 10000 * seed, 400)
    )
    results["recall"]["transfer"], states["mind.transfers"] = transfer(seed)
    original = run_sovereign_mind_capstone(seeds=[seed], n_episodes=8)["summary"][
        "NeuroModSovereignV10"
    ]
    results["combined"] = {
        "native": total / 4,
        "control": control / 4,
        "original": original["capstone_score"],
        "original_phases": {k: v for k, v in original.items() if k.startswith("p")},
    }
    states["mind.ledgers"] = {
        "alerts": alert.memory.snapshot(),
        "frames": frame.memory.snapshot(),
        "scales": shield.memory.snapshot(),
        "final_episode_symbols": token.symbols,
    }
    states["mind.combined"] = results["combined"]
    return results, states


def restore(path, seed):
    weights = {}
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        for role in ("mind.alert", "mind.frames", "mind.shield"):
            raw, sha = db.execute(
                "SELECT data,sha256 FROM states WHERE seed=? AND role=?", (seed, role)
            ).fetchone()
            if hashlib.sha256(raw).hexdigest() != sha:
                raise ValueError(f"invalid checksum for {role}")
            weights[role] = json.loads(raw)
    return weights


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
                json.dumps(states["mind.alert"], indent=2, sort_keys=True) + "\n"
            )
        records.extend([10, seed, role, data] for role, data in states.items())
    if args.states:
        args.states.write_text(
            "".join(
                json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"
                for row in records
            )
        )
