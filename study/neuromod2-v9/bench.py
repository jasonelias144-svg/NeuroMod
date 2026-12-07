"""Compare the four v9 policies in the original games and on identical observation tapes."""

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

from neuromod2.formless import (
    CameraModel,
    CaseReader,
    FORMS,
    Geometry,
    Mastery,
    Threshold,
    motion,
)
from neuromod2.discovery import LessonBank

HERE = Path(__file__).resolve().parent
upstream = HERE / "NeuroMod-v9.0.0.zip"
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
        else HERE.parents[1] / "reference/python/v9.0.0"
    ),
)
from threshold_pause_sim import evaluate_threshold_on_seed
from geometric_grammar_sim import (
    GeometricFieldArena,
    PureLineForceAgent,
    evaluate_geometry_on_seed,
)
from seven_field_revision_sim import (
    SevenFieldDecisionArena,
    InferenceJumperAgent,
    evaluate_seven_field_on_seed,
)
from dan_mastery_spiral_sim import DanMasterySpiralArena, evaluate_dan_mastery_on_seed
from formless_way_capstone import build_v9_capstone_bundles

SEEDS = (7, 19, 36, 42, 99)


def tapes(base, episodes):
    rows = []
    for ep in range(episodes):
        world = SevenFieldDecisionArena(base + ep)
        while not world.done:
            first = world.get_obs()
            world.step(("OBSERVE", -1))
            measured = world.step(("OBSERVE", -1))
            result = world.step(("EXECUTE", 0)).last_consequence
            rows.append(
                {
                    "episode": ep,
                    "case": first.case_idx,
                    "situation": first.situation,
                    "story": first.inference_cues,
                    "readings": measured.camera_observations,
                    "truth": result[2],
                    "delay_cost": world.delay_cost,
                }
            )
    return rows


def calibrate(seed):
    base = 1000000 + 3000 * seed
    trials = []
    for i in range(100):
        for form in FORMS:
            arena = GeometricFieldArena(base + i)
            obs = arena.get_obs()
            after = arena.step(motion(form, obs))
            trials.append([Geometry.cues(obs), form, after.integrity - obs.integrity])
    return {"geometry": trials, "cases": tapes(base + 500, 12)}


def argmax(values):
    return max(range(len(values)), key=values.__getitem__)


def compare_tapes(head, cases):
    """Give every policy exactly the same ordered cases and potential camera readings."""
    results = {}
    details = []
    for name in ("adaptive", "no_revision", "story", "one", "two"):
        reader = CaseReader(head, revision=name != "no_revision")
        counts = Counter()
        for item in cases:
            if item["case"] == 0:
                reader.reset_episode()
            situation = item["situation"]
            story = item["story"]
            frames = item["readings"]
            prior = list(reader.prior(situation))
            if name == "story":
                used = 0
                choice = argmax(story)
            else:
                first = head.posterior(story, frames[:1], prior)
                used = (
                    1 if name == "one" or (name != "two" and max(first) >= 0.90) else 2
                )
                final = head.posterior(story, frames[:used], prior)
                choice = argmax(final)
            correct = choice == item["truth"]
            reward = (1 - used * item["delay_cost"]) * correct
            counts.update(
                cases=1,
                correct=int(correct),
                reads=used,
                second=int(used == 2),
                reward=reward,
            )
            if name == "adaptive":
                details.append(
                    {
                        **item,
                        "prior": prior,
                        "before": argmax(story),
                        "choice": choice,
                        "reads": used,
                        "posterior": final,
                        "reward": reward,
                    }
                )
            reader.learn(situation, choice, item["truth"], reward)
        counts["reward"] = round(counts["reward"], 6)
        results[name] = dict(counts)
    return results, details


def mastery_probe(seed):
    stats = Counter()
    traces = []
    for ep in range(8):
        world = DanMasterySpiralArena(seed * 100 + ep)
        policy = Mastery()
        start = world.get_obs()
        actions = []
        for _ in range(world.horizon):
            before = world.get_obs()
            if before.collapsed:
                break
            action = policy.choose_action(before)
            after = world.step(action)
            actions.append([action, after.dan_rank, after.mastery_depth])
        stats.update(
            episodes=1,
            start_rank_two=int(start.dan_rank == 2),
            rank_ten=int(after.dan_rank == 10),
            depth_100=int(after.mastery_depth == 100),
            reversed=world.reversals_completed,
            events=world.vicious_events,
        )
        traces.append(actions)
    return dict(stats), traces


def run(seed, weights=None):
    states = {}
    if weights is None:
        calibration = calibrate(seed)
        head = CameraModel.fit(calibration["cases"])
        geo = Geometry.fit(calibration["geometry"])
        states["way.calibration"] = calibration
    else:
        head = CameraModel(weights["way.evidence"])
        geo = Geometry(weights["way.geometry"])
    states.update(
        {"way.evidence": head.snapshot(), "way.geometry": geo.centers.tolist()}
    )
    threshold = Threshold()
    case_reader = CaseReader(head)
    mastery = Mastery()
    results = {}
    evaluators = (
        (
            "threshold",
            evaluate_threshold_on_seed,
            threshold,
            Threshold(False),
            "threshold_score",
        ),
        (
            "geometry",
            evaluate_geometry_on_seed,
            geo,
            PureLineForceAgent(),
            "geometry_score",
        ),
        (
            "revision",
            evaluate_seven_field_on_seed,
            case_reader,
            InferenceJumperAgent(),
            "seven_field_score",
        ),
        (
            "mastery",
            evaluate_dan_mastery_on_seed,
            mastery,
            Mastery(False),
            "mastery_score",
        ),
    )
    digest = LessonBank()
    phase_scores = []
    controls = []
    for name, evaluate, policy, control, key in evaluators:
        native = evaluate(policy, seed, 8)
        baseline = evaluate(control, seed, 8)
        results[name] = {"native": native, "control": baseline}
        states["way." + name + "_memory"] = policy.memory.snapshot()
        phase_scores.append(native[key])
        controls.append(baseline[key])
        digest.observe(
            1 - native[key],
            {"phase": name, "native": native[key], "control": baseline[key]},
        )
    independent = tapes(2000000 + 3000 * seed, 8)
    paired, decisions = compare_tapes(head, independent)
    results["revision"]["matched_cases"] = paired
    states["way.cases"] = decisions
    checked, traces = mastery_probe(seed)
    results["mastery"]["rank_audit"] = checked
    states["way.ranks"] = traces
    hist = build_v9_capstone_bundles()[0].evaluate_seed(seed, 8)
    results["combined"] = {
        "native": sum(phase_scores) / 4,
        "controls": sum(controls) / 4,
        "original": hist["unified_score"],
        "original_phases": {k: v for k, v in hist.items() if k.startswith("p")},
    }
    states["way.capstone"] = {
        "digest": digest.snapshot(),
        "scores": results["combined"],
    }
    return results, states


def restore(path, seed):
    weights = {}
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        for role in ("way.geometry", "way.evidence"):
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
                json.dumps(states["way.evidence"], indent=2, sort_keys=True) + "\n"
            )
        records.extend([9, seed, role, data] for role, data in states.items())
    if args.states:
        args.states.write_text(
            "".join(
                json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"
                for row in records
            )
        )
