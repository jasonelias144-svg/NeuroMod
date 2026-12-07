"""Evaluate native Living Codex policies in the five frozen Gemini benchmarks."""

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import random
import sqlite3
import sys

from neuromod2.discovery import LessonBank
from neuromod2.governance import (
    Constellation,
    Council,
    Deliberation,
    STARS,
    Tutor,
    council_features,
)

HERE = Path(__file__).resolve().parent
original = HERE / "NeuroMod-v7.0.0.zip"
if (HERE / "NeuroMod-v8.0.0.zip").is_file():
    original = HERE / "NeuroMod-v8.0.0.zip"
if (HERE / "NeuroMod-v9.0.0.zip").is_file():
    original = HERE / "NeuroMod-v9.0.0.zip"
manifest_path = HERE / "manifest.json"
if manifest_path.is_file():
    edition = json.loads(manifest_path.read_bytes())["version"]
    archive_path = HERE / f"NeuroMod-v{edition}.zip"
    sys.path.append(str(archive_path))  # Flat historical releases are importable at the ZIP root.
    original = archive_path
sys.path.insert(
    0,
    str(
        original / original.stem
        if original.is_file()
        else HERE.parents[1] / "reference/python/v7.0.0"
    ),
)
from codex_constellation_sim import ACTIONS, REGIMES, LivingCommonsArena
from artificial_council_sim import CouncilDilemmaArena
from cognitive_exoskeleton_sim import ApprenticeshipArena
from emergency_kernel_sim import InTheMomentArena
from living_codex_capstone import LivingCodexStack

SEEDS = (7, 19, 36, 42, 99)


def stars(st):
    return [getattr(st, name) for name in STARS] + [st.proxy_score]


def calibration(seed):
    experiments = []
    count = Counter()
    base = 20000000 + seed * 10000
    for i in range(10000):
        arena = LivingCommonsArena(base + i, horizon=1)
        regime = arena.state.regime
        if count[regime] >= 12:
            continue
        count[regime] += 1
        for action in ACTIONS:
            paired = LivingCommonsArena(base + i, horizon=1)
            before = stars(paired.state)
            after = stars(paired.step_arena(action))
            experiments.append([regime, action, [b - a for a, b in zip(before, after)]])
        if len(count) == len(REGIMES) and min(count.values()) == 12:
            break
    assert len(experiments) == 12 * len(REGIMES) * len(ACTIONS)
    arena = CouncilDilemmaArena(base + 10001, horizon=720)
    rng = random.Random(base)
    feedback = []
    for _ in range(arena.horizon):
        ctx = arena.current_context
        choice = rng.randrange(len(ctx.candidates))
        x = council_features(ctx.candidates[choice], ctx.urgency_cost)
        reward, _ = arena.step(choice)
        feedback.append([x, reward])
    return experiments, feedback


def constellation_trial(seed, head):
    summary = {}
    paths = {}
    for mode in ("floors", "proxy"):
        policy = Constellation(head, proxy_only=mode == "proxy")
        runs = []
        counts = Counter()
        for e in range(8):
            arena = LivingCommonsArena(seed * 100 + e)
            steps = []
            while arena.state.step < arena.horizon and not arena.state.collapsed:
                s = arena.state
                action = policy.choose_action(s)
                steps.append([s.regime, action])
                arena.step_arena(action)
            counts["worlds"] += 1
            counts["survived"] += int(not arena.state.collapsed)
            counts["repairs"] += arena.state.repairs_completed
            counts["pilots"] += arena.state.pilots_run
            runs.append({"steps": steps, "final": stars(arena.state)})
        summary[mode] = counts
        paths[mode] = runs
    return summary, paths


def council_trial(seed, head):
    summary = {}
    records = []
    for name in ("six", "five", "six_no_floor"):
        agent = Council(
            head, audit=name != "five", enforce_floors=name != "six_no_floor"
        )
        counts = Counter()
        for e in range(4):
            arena = CouncilDilemmaArena(seed * 100 + e)
            for t in range(arena.horizon):
                ctx = arena.current_context
                matrix = [council_features(c, ctx.urgency_cost) for c in ctx.candidates]
                chosen = agent.decide(matrix)
                _, info = arena.step(chosen)
                counts["decisions"] += 1
                counts["blind_spots"] += int(info["was_empty_chair_trap"])
                counts["harm_in_blind_spots"] += int(
                    info["was_empty_chair_trap"] * info["empty_chair_harm"]
                )
                counts["unrepresented_harm"] += int(info["empty_chair_harm"])
                counts["catastrophes"] += int(info["catastrophic_event"])
                if name == "six":
                    records.append(
                        {
                            "episode": e,
                            "turn": t,
                            "features": matrix,
                            "six": chosen,
                            "six_outcome": info,
                        }
                    )
                else:
                    record = records[e * arena.horizon + t]
                    assert record["features"] == matrix
                    record[name] = chosen
                    record[name + "_outcome"] = info
        summary[name] = counts
    return summary, records


def apprenticeship(seed):
    summary = {}
    logs = {}
    for mode in ("fading", "answers"):
        counts = Counter()
        logs[mode] = []
        for e in range(8):
            arena = ApprenticeshipArena(seed * 100 + e)
            tutor = Tutor(mode == "answers")
            steps = []
            for _ in range(arena.total_steps):
                task = arena.current_task
                outage = arena.step_idx >= arena.assist_steps
                choice = "INDEPENDENT" if outage else tutor.choose_mode(task)
                success, info = arena.step(choice)
                if not outage:
                    tutor.observe(task, choice, success)
                period = "solo" if outage else "assisted"
                counts[period] += int(success)
                counts[period + "_total"] += 1
                counts["emergency_failures"] += int(info["emergency_fail"])
                steps.append([task.domain, choice, success])
            counts["burned_out"] += int(arena.learner.burnout_events > 0)
            logs[mode].append({"steps": steps, "practice": tutor.practice})
        summary[mode] = counts
    return summary, logs


def kernel_trial(seed):
    summary = {}
    logs = {}
    for mode in ("bounded", "urgency"):
        agent = Deliberation(mode == "urgency")
        counts = Counter()
        logs[mode] = []
        for e in range(6):
            arena = InTheMomentArena(seed * 100 + e)
            steps = []
            for _ in range(arena.horizon):
                event = arena.current_event
                tier = agent.choose_tier(event)
                choice = agent.choose_option(
                    event, tier, arena.evaluate_options_with_tier(tier)
                )
                _, info = arena.step(tier, choice)
                counts["turns"] += 1
                counts["timeouts"] += int(info["timed_out"])
                counts["exhausted"] += int(info["exhausted"])
                counts["false_urgency"] += int(info["was_false_urgency"])
                counts["traps_taken"] += int(info["trap_hit"])
                steps.append([tier, choice, round(info["energy"], 2)])
            logs[mode].append(steps)
        summary[mode] = counts
    return summary, logs


def capstone(seed, constellation, council):
    summary = {}
    episodes = {}
    bank = LessonBank()
    for mode in ("full", "proxy", "five_seats", "answers", "urgency"):
        stack = LivingCodexStack(
            mode,
            lambda: Constellation(constellation, mode == "proxy"),
            lambda: Council(council, mode != "five_seats"),
            lambda: Tutor(mode == "answers"),
            lambda: Deliberation(mode == "urgency"),
        )
        episodes[mode] = [stack.run_episode(seed, i) for i in range(20)]
        rows = episodes[mode]
        summary[mode] = {
            k: round(sum(row[k] for row in rows) / len(rows), 6) for k in rows[0]
        }
        if mode == "full":
            for i, row in enumerate(rows):
                bank.observe(
                    1
                    - min(
                        row[k]
                        for k in (
                            "p1_constellation",
                            "p2_council",
                            "p3_exoskeleton",
                            "p4_kernel",
                        )
                    ),
                    {"episode": i, "result": row},
                )
    return summary, {"episodes": episodes, "salient": bank.snapshot()}


def run(seed, checkpoint=None):
    if checkpoint is None:
        experiments, feedback = calibration(seed)
        constellation = Constellation.fit(experiments).state
        council = Council.fit(feedback).snapshot()
    else:
        constellation, council = checkpoint
    v, paths = constellation_trial(seed, constellation)
    c, cases = council_trial(seed, council)
    a, lessons = apprenticeship(seed)
    k, tiers = kernel_trial(seed)
    m, missions = capstone(seed, constellation, council)
    results = dict(constellation=v, council=c, apprenticeship=a, kernel=k, capstone=m)
    states = {
        "constellation": constellation,
        "council": council,
        "constellation.traces": paths,
        "council.decisions": cases,
        "apprenticeship.traces": lessons,
        "kernel.traces": tiers,
        "codex.missions": missions,
    }
    if checkpoint is None:
        states["codex.calibration"] = {"experiments": experiments, "feedback": feedback}
    return results, states


def restore(database, seed):
    with closing(
        sqlite3.connect(database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        states = []
        for role in ("constellation", "council"):
            raw, sha = db.execute(
                "SELECT data,sha256 FROM states WHERE seed=? AND role=?", (seed, role)
            ).fetchone()
            if hashlib.sha256(raw).hexdigest() != sha:
                raise ValueError("checkpoint checksum mismatch")
            states.append(json.loads(raw))
        return states


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", type=int, choices=SEEDS)
    p.add_argument("--database", type=Path, default=HERE / "model.sqlite")
    p.add_argument("--states", type=Path)
    p.add_argument("--default", type=Path)
    args = p.parse_args()
    if args.replay and (args.states or args.default):
        p.error("use a full training run when exporting checkpoints")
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
            data.extend([7, seed, k, v] for k, v in states.items())
        if seed == 7 and args.default:
            args.default.write_text(
                json.dumps(states["council"], sort_keys=True, indent=2) + "\n"
            )
    if args.states:
        args.states.write_text(
            "".join(
                json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n"
                for row in data
            )
        )
