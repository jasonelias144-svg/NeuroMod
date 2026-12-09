"""Five reproducible strategy studies in the supplied v8 game environments."""

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import sqlite3
import sys
from neuromod2.discovery import LessonBank
from neuromod2.stewardship import (
    PEACE_MOVES,
    FieldCare,
    PeacePolicy,
    ReleaseHead,
    Rhythm,
    Steward,
    peace_view,
)

HERE = Path(__file__).resolve().parent
archive = HERE / "NeuroMod-v8.0.0.zip"
if (HERE / "NeuroMod-v9.0.0.zip").is_file():
    archive = HERE / "NeuroMod-v9.0.0.zip"
manifest_path = HERE / "manifest.json"
if manifest_path.is_file():
    edition = json.loads(manifest_path.read_bytes())["version"]
    archive_path = HERE / f"NeuroMod-v{edition}.zip"
    sys.path.append(str(archive_path))  # Flat historical releases are importable at the ZIP root.
    archive = archive_path
sys.path.insert(
    0,
    str(
        archive / archive.stem
        if archive.is_file()
        else HERE.parents[1] / "reference/python/v8.0.0"
    ),
)
from peace_transformation_sim import ConflictTransformationArena
from antipattern_rhythm_sim import PolyrhythmicAdversaryArena
from shih_reconfiguration_sim import UnequalFieldArena
from completion_release_sim import TransitionContinuityArena
from peace_strategist_capstone import (
    CoupledStrategistSuite,
    make_neuromod_v8_suite,
    run_coupled_episode,
)

SEEDS = (7, 19, 36, 42, 99)


def values(s):
    return [s.system_stability, s.steward_capability, s.steward_means]


def shock_test(seed, initial):
    arena = TransitionContinuityArena(seed)
    s = arena.state
    s.system_stability, s.steward_capability, s.steward_means = initial
    # Give identical authority; let the world score unassisted operation.
    arena.step("RELEASE_ROLE")
    for _ in range(10):
        arena.step("RELEASE_ROLE")
    return bool(s.clean_completion and s.shocks_survived == 3)


def examples(seed, n):
    rng = random.Random(seed)
    for i in range(n):
        initial = [rng.uniform(36, 98), rng.uniform(52, 99), rng.uniform(52, 99)]
        yield [initial, shock_test(seed + i + 1, initial)]


def peace_calibration(seed):
    records = []

    def fields(s):
        return [
            s.defender_health,
            s.defender_capacity,
            s.attack_means,
            s.will_to_conflict,
            s.person_dignity,
        ]

    for i in range(200):
        for action in PEACE_MOVES:
            world = ConflictTransformationArena(seed + i, horizon=1)
            world.state.defender_capacity = 52 if i % 2 else 72
            obs = peace_view(world.state)
            start = fields(world.state)
            end = fields(world.step(action))
            records.append([obs, action, [b - a for a, b in zip(start, end)]])
    return records


def peace_bench(seed, table, memory):
    outputs = {}
    paths = {}
    for mode in ("adaptive", "hold"):
        policy = PeacePolicy(table, mode == "hold")
        counts = Counter()
        paths[mode] = []
        for e in range(12):
            world = ConflictTransformationArena(seed * 100 + e)
            s = world.state
            moves = []
            while s.step < world.horizon and not s.defeated and not s.peace_achieved:
                move = policy.choose_move(s)
                moves.append(move)
                before = s.will_to_conflict
                world.step(move)
                if mode == "adaptive":
                    memory.observe(
                        abs(s.will_to_conflict - before),
                        {
                            "episode": e,
                            "turn": s.step,
                            "move": move,
                            "peace": s.peace_achieved,
                        },
                    )
            counts.update(
                episodes=1,
                peace=int(s.peace_achieved),
                defeated=int(s.defeated),
                turns=len(moves),
            )
            paths[mode].append({"moves": moves, "outcome": asdict(s)})
        outputs[mode] = counts
    return outputs, paths


def rhythm_bench(seed, memory):
    totals = {}
    traces = {}
    for name, var, honor in (
        ("variable", True, True),
        ("fixed_peak", False, True),
        ("no_cues", True, False),
    ):
        counts = Counter()
        traces[name] = []
        for e in range(8):
            world = PolyrhythmicAdversaryArena(seed * 100 + e)
            policy = Rhythm(var, honor)
            choices = []
            for _ in range(world.horizon):
                beat = policy.choose_action(world.obs)
                choices.append(beat)
                due = world.obs.ally_due
                _, predicted = world.step(beat)
                if name == "variable":
                    memory.observe(
                        2 if due or predicted else 1,
                        {
                            "episode": e,
                            "turn": world.step_idx,
                            "beat": beat,
                            "cue": due,
                            "predicted": predicted,
                        },
                    )
            s = world.stats
            counts.update(
                owed=s.ally_due_count,
                kept=s.ally_honored_count,
                open_beats=s.tactical_steps,
                unpredicted=s.evaded_steps,
                rests=s.stillness_used,
                earned=s.yield_earned,
                available=s.max_yield_possible,
            )
            traces[name].append({"beats": choices, "stats": asdict(s)})
        totals[name] = {k: round(v, 6) for k, v in counts.items()}
    return totals, traces


def field_bench(seed, memory):
    outputs = {}
    logs = {}
    for name in ("inspect", "wait"):
        counts = Counter()
        logs[name] = []
        for e in range(10):
            arena = UnequalFieldArena(seed * 100 + e)
            care = FieldCare(name == "inspect")
            visits = []
            for _ in range(arena.horizon):
                obs = arena.get_obs()
                if obs.reconfigured or obs.collapsed:
                    break
                decision = care.choose_action(obs)
                visits.append(decision)
                after = arena.step(decision)
                if name == "inspect":
                    memory.observe(
                        1 + abs(after.field_stability - obs.field_stability),
                        {
                            "episode": e,
                            "turn": after.step,
                            "choice": decision,
                            "shared_health": after.shared_function_health,
                        },
                    )
            counts.update(
                episodes=1,
                restored=int(arena.reconfigured),
                shared_hits=arena.collateral_hits,
                inspections=arena.probes_used,
                collapsed=int(arena.collapsed),
            )
            logs[name].append(
                {
                    "decisions": visits,
                    "stable": arena.field_stability,
                    "shared_health": arena.shared_function_health,
                }
            )
        outputs[name] = counts
    return outputs, logs


def handoffs(seed, head, memory):
    counts = {}
    logs = {}
    for name in ("equipped", "withdraw_means", "title_only"):
        totals = Counter()
        logs[name] = []
        for e in range(12):
            arena = TransitionContinuityArena(seed * 100 + e)
            steward = Steward(head, name != "title_only")
            s = arena.state
            actions = []
            handoff = None
            for _ in range(arena.horizon):
                if s.collapsed or s.clean_completion:
                    break
                move = steward.choose_action(s)
                if move == "RELEASE_ROLE" and not s.released:
                    handoff = {"turn": s.step, "before": values(s)}
                    if name == "withdraw_means":
                        # Paired manipulation at the exact same turn as the equipped arm.
                        s.steward_means = 18.0
                    handoff["received"] = values(s)
                actions.append(move)
                previous_shocks = s.shocks_total
                arena.step(move)
                if name == "equipped":
                    memory.observe(
                        3
                        if s.shocks_total > previous_shocks or s.clean_completion
                        else 1,
                        {
                            "episode": e,
                            "turn": s.step,
                            "action": move,
                            "shocks_survived": s.shocks_survived,
                        },
                    )
            totals.update(
                episodes=1,
                released=int(s.released),
                clean=int(s.clean_completion),
                all_shocks=int(s.shocks_survived == 3),
                shocks_survived=s.shocks_survived,
                shocks_encountered=s.shocks_total,
                collapsed=int(s.collapsed),
            )
            logs[name].append(
                {"actions": actions, "release": handoff, "outcome": asdict(s)}
            )
        counts[name] = totals
    for equip, withdraw in zip(logs["equipped"], logs["withdraw_means"], strict=True):
        assert (
            equip["release"]
            and equip["release"]["before"] == withdraw["release"]["before"]
        )
        idx = equip["release"]["turn"]
        assert (
            idx == withdraw["release"]["turn"]
            and equip["actions"][: idx + 1] == withdraw["actions"][: idx + 1]
        )
    return counts, logs


def integrated(seed, table, head):
    scores = {}
    records = {}
    for name in ("full", "hold", "fixed_peak", "wait", "title_only", "historical"):
        if name == "historical":
            suite = make_neuromod_v8_suite()
        else:
            suite = CoupledStrategistSuite(
                name,
                PeacePolicy(table, name == "hold"),
                Rhythm(name != "fixed_peak"),
                FieldCare(name != "wait"),
                Steward(head, name != "title_only"),
            )
        episodes = [run_coupled_episode(suite, seed * 100 + i, i) for i in range(16)]
        scores[name] = {
            k: round(sum(e[k] for e in episodes) / len(episodes), 6)
            for k in episodes[0]
        }
        records[name] = {
            "episodes": episodes,
            "working_ledger": [asdict(x) for x in suite.ledger.entries],
            "pruned": suite.ledger.pruned_count,
        }
    return scores, records


def run(seed, loaded):
    states = {}
    if loaded is None:
        trials = peace_calibration(12000000 + seed * 1000)
        train = list(examples(20000000 + seed * 1000, 640))
        table = PeacePolicy.fit(trials).table
        head = ReleaseHead.fit(train)
        states["strategy.calibration"] = {"peace": trials, "release": train}
    else:
        table, checkpoint = loaded
        head = ReleaseHead(checkpoint)
    banks = {phase: LessonBank() for phase in ("peace", "rhythm", "field", "release")}
    results = {}
    results["peace"], states["peace.sessions"] = peace_bench(
        seed, table, banks["peace"]
    )
    results["rhythm"], states["rhythm.sessions"] = rhythm_bench(seed, banks["rhythm"])
    results["field"], states["field.sessions"] = field_bench(seed, banks["field"])
    release, states["release.sessions"] = handoffs(seed, head, banks["release"])
    states["strategy.memory"] = {k: v.snapshot() for k, v in banks.items()}
    audit = Counter()
    probes = []
    for initial, truth in examples(30000000 + seed * 1000, 128):
        probability = head.probability(initial)
        ready = probability >= head.threshold
        audit.update(
            probes=1,
            correct=int(ready == truth),
            false_release=int(ready and not truth),
            false_delay=int(not ready and truth),
            successes=int(truth),
        )
        probes.append(
            {
                "values": initial,
                "observed": truth,
                "probability": probability,
                "ready": ready,
            }
        )
    results["release"] = {**release, "readiness": audit}
    results["capstone"], states["strategy.missions"] = integrated(seed, table, head)
    states.update(
        {"release": head.snapshot(), "peace.table": table, "release.probes": probes}
    )
    return results, states


def restore(database, seed):
    with closing(
        sqlite3.connect(database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        outputs = []
        for name in ("peace.table", "release"):
            raw, checksum = db.execute(
                "SELECT data,sha256 FROM states WHERE role=? AND seed=?", (name, seed)
            ).fetchone()
            if hashlib.sha256(raw).hexdigest() != checksum:
                raise ValueError("invalid stored checksum")
            outputs.append(json.loads(raw))
        return outputs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", type=int, choices=SEEDS)
    p.add_argument("--database", type=Path, default=HERE / "model.sqlite")
    p.add_argument("--states", type=Path)
    p.add_argument("--default", type=Path)
    args = p.parse_args()
    if args.replay and (args.states or args.default):
        p.error("use a full training run to export new checkpoints")
    data = []
    for seed in [args.replay] if args.replay else SEEDS:
        outcomes, states = run(
            seed, restore(args.database, seed) if args.replay else None
        )
        for name, result in outcomes.items():
            print(
                json.dumps(
                    {"seed": seed, "rung": name, "result": result}, sort_keys=True
                ),
                flush=True,
            )
        if args.states:
            data.extend([8, seed, k, v] for k, v in states.items())
        if args.default and seed == 7:
            args.default.write_text(
                json.dumps(states["release"], indent=2, sort_keys=True) + "\n"
            )
    if args.states:
        args.states.write_text(
            "".join(
                json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n"
                for r in data
            )
        )
