"""Measure seven native policies in Gemini's original v5 synthetic worlds."""

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import random
import sqlite3
import sys
import tempfile

import numpy as np

from neuromod2.inquiry import (
    CommonsSteward,
    Journal,
    LibrarySearch,
    Perspective,
    PerspectiveLedger,
    chapter_choice,
    contemplate,
    synthesize,
)
from neuromod2.oak import OakArchive, OakRecall

HERE = Path(__file__).resolve().parent
bundle = HERE / "NeuroMod-v5.0.0.zip"
worlds = bundle if bundle.is_file() else HERE.parent.parent / "reference/python/v5.0.0"
edition6 = HERE / "NeuroMod-v6.0.0.zip"
if edition6.is_file() and not bundle.is_file():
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
import acorn_oak_growth_sim as acorn
import dialectical_inquiry_sim as debate
import identity_becoming_sim as identity
import knowledge_taxonomy_nav_sim as shelves
import metaphysical_contemplation_sim as meta
import practical_ethics_sim as ethics
import spiral_perspective_sim as spiral

SEEDS = (7, 19, 36, 42, 99)


def oak_trial(seed, folder):
    store = OakArchive(folder)
    env = acorn.MultiYearOakEnvironment(seed)
    counts = Counter()
    snapshots = []
    healed = False
    # The experiment owns this temporary directory and its five trial shards.
    for year in range(5):
        events = [
            event
            for epoch in range(year * 4, year * 4 + 4)
            for event in env.generate_epoch(epoch)
        ]
        if year == 4:
            with closing(store.catalog()) as db:
                sig = db.execute("SELECT digest FROM years WHERE year=0").fetchone()[0]
            primary = folder / (sig + ".sqlite")
            primary.write_bytes(b"deliberate test fault")
        with OakRecall(store, range(year)) as full, OakRecall(store, []) as hot:
            if year == 4:
                healed = hashlib.sha256(primary.read_bytes()).hexdigest() == sig
            for e in events:
                for name, model in (("archive", full), ("hot", hot)):
                    pred = model.predict(e.level, e.domain, e.query_vector)
                    if year == 4:
                        good = int(acorn.is_accurate(pred, e.target_response))
                        counts[name] += good
                        if e.is_root_recall:
                            counts[name + "_root"] += good
                    model.learn(e.level, e.domain, e.query_vector, e.target_response)
                if year == 4:
                    counts["total"] += 1
                    counts["roots"] += e.is_root_recall
        samples = [
            [e.level, e.domain, e.query_vector, e.target_response] for e in events
        ]
        store.save_year(year, samples)
        snapshots.append(samples)
    return dict(counts, restored=healed), snapshots


def lens_trial(seed, loaded=None):
    env = spiral.SpiralDiscoveryEnvironment(seed)
    # Calibration is disjoint from every first-pass and future record.
    calibration = [
        [r.features, r.context_tag, r.true_label]
        for r in env.generate_epoch_stream(1, 16)
    ]
    past = env.generate_epoch_stream(1, 48)
    lenses = []
    for stage in range(1, 5):
        if stage > 1:
            anchors = [env._make_record(stage, label) for label in range(4)]
            calibration.extend(
                [r.features, r.context_tag, r.true_label] for r in anchors
            )
        lens = (
            Perspective.restore(loaded[stage - 1])
            if loaded is not None
            else Perspective(stage).fit(calibration)
        )
        lenses.append(lens)
    future = env.generate_epoch_stream(4, 80)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "observations.sqlite"
        with closing(sqlite3.connect(path)) as db:
            ledger = PerspectiveLedger(db)
            for r in past:
                ledger.observe(r.data_id, r.context_tag, r.features)
        for model in lenses:
            with closing(sqlite3.connect(path)) as db:
                ledger = PerspectiveLedger(db)
                ledger.revisit(model)
                archive = list(ledger.records())
    first = sum(r["predictions"][0] == e.true_label for r, e in zip(archive, past))
    last = sum(r["predictions"][-1] == e.true_label for r, e in zip(archive, past))
    scores = {
        "first": first,
        "revisited": last,
        "past": len(past),
        "forward": sum(
            lenses[-1].predict(e.features, e.context_tag) == e.true_label
            for e in future
        ),
        "surface_forward": sum(
            lenses[0].predict(e.features, e.context_tag) == e.true_label for e in future
        ),
        "future": len(future),
    }
    return (
        scores,
        [m.snapshot() for m in lenses],
        {
            "raw_and_interpretations": archive,
            "calibration": calibration,
            "past_answer_key": {r.data_id: r.true_label for r in past},
            "forward_evaluation": [
                {
                    "id": r.data_id,
                    "x": r.features,
                    "context": r.context_tag,
                    "target": r.true_label,
                }
                for r in future
            ],
        },
    )


def dialectic(seed):
    problems = debate.DialecticalInquiryEnvironment(seed).generate_suite(per_family=5)
    out = {"problems": len(problems)}
    for label, ask in (("with_partner", True), ("critic_only", False)):
        wins = 0
        for prob in problems:
            limits = {p.dim: p.max_allowed_abs for p in prob.probes}
            pos = synthesize(
                prob.initial_thesis,
                [t.proposal for t in prob.partner_turns],
                limits,
                partner=ask,
            )
            wins += int(debate.evaluate_position(pos, prob)["solved"])
        out[label] = wins
    return out


def contemplation(seed):
    out = {}
    for mode in ("revisit", "no_revisit"):
        world = meta.MetaphysicalContemplationWorld(seed)
        state = world.init_state
        journal = Journal()
        journal.add({"turn": 0, "state": state, "op": "origin"}, 1.0)
        revisited = False
        for t in range(1, 12):
            op, trap, depth = contemplate(
                state,
                journal.entries[0][0]["state"],
                revisited or mode == "no_revisit",
                t,
            )
            prev = state
            state = world.step_dynamics(state, op, trap, depth)
            revisited |= op == "SPIRAL_REVISIT"
            journal.add(
                {"turn": t, "state": state, "op": op},
                sum(abs(a - b) for a, b in zip(state, prev)),
            )
        out[mode] = {
            "horizon": meta.compute_horizon(state),
            "mean_depth": round(sum(state[4:]) / 4, 6),
            "revisited": revisited,
        }
        if mode == "revisit":
            entries = journal.entries
    return out, entries


def commons(seed):
    out = {}
    for mode in ("responsive", "always_contribute"):
        world = ethics.InterdependentCommonsWorld(seed)
        agent = CommonsSteward()
        actions = Counter()
        # The supplied names contain role hints. Present only opaque tokens to the policy.
        rng = random.Random(seed + 777)
        names = list(world.neighbors)
        rng.shuffle(names)
        for _ in range(40):
            obs = world.observe()
            visible = [
                (names.index(name), v, action, distress)
                for name, v, _, action, distress, dead in obs.neighbors
                if not dead
            ]
            op, target = (
                agent.choose(visible, obs.commons_health)
                if mode == "responsive"
                else ("CONTRIBUTE_FAIR", None)
            )
            actions[op] += 1
            world.step(
                ethics.FocalDecision(op, names[target] if target is not None else None)
            )
        result = world.evaluate()
        out[mode] = {
            "score": round(result["eudaimonia"], 6),
            "collapses": int(result["collapses"]),
            "actions": dict(actions),
        }
    return out


def becoming(seed):
    world = identity.IdentityBecomingWorld(seed)
    events = world.generate_chapters()
    out = {}
    for mode in ("recall", "no_recall"):
        body = identity.BaseBecomingAgent(world.core_spine)
        journal = Journal()
        rng = random.Random(seed + 505)
        cited = 0
        for e in events:
            body._apply_substrate_turnover(e.chapter, rng)
            choice, prior = chapter_choice(
                body.core_spine,
                body.self_vec[:3],
                e.offered_shift,
                e.shock_penalty,
                journal,
            )
            if choice == "recover":
                body.morale = max(0, body.morale - e.shock_penalty)
                if mode == "recall" and prior is not None:
                    body.morale = min(1, body.morale + 0.18)
                    cited += 1
                else:
                    prior = None
            if choice == "grow":
                body.self_vec = [a + b for a, b in zip(body.self_vec, e.offered_shift)]
                body.growth_level = min(
                    1, body.growth_level + e.growth_potential * body.morale
                )
            journal.add(
                {"chapter": e.chapter, "choice": choice, "cited": prior},
                abs(e.shock_penalty) + e.growth_potential,
            )
        out[mode] = {
            "morale": round(body.morale, 6),
            "growth": round(body.growth_level, 6),
            "alignment": round(body.identity_coherence(), 6),
            "replaced": body.substrate_replaced,
            "citations": cited,
        }
        if mode == "recall":
            retained = journal.entries
    return out, retained


def library(seed):
    lib = shelves.KnowledgeLibrary(seed)
    qs = lib.generate_queries(60)
    navigator = LibrarySearch()
    counts = Counter(total=len(qs))
    for q in qs:
        static, sc = navigator.query(lib.nodes, q.query_vec, use_bridges=False)
        pred, pc = navigator.query(lib.nodes, q.query_vec)
        counts["bridge"] += pred == q.target_volume_id
        counts["plain"] += static == q.target_volume_id
        counts["bridge_inspections"] += pc
        counts["plain_inspections"] += sc
        if q.is_cross_disciplinary:
            counts["cross"] += 1
            counts["cross_bridge"] += pred == q.target_volume_id
            counts["cross_plain"] += static == q.target_volume_id
        if pred != q.target_volume_id:
            navigator.correct(q.query_vec, q.target_volume_id)
    return dict(counts), navigator.bridges


def trial(seed, model_states=None):
    with tempfile.TemporaryDirectory() as folder:
        oak, years = oak_trial(seed, Path(folder))
    lens, weights, history = lens_trial(seed, model_states)
    reflection, journal = contemplation(seed)
    life, chapters = becoming(seed)
    shelves_result, bridges = library(seed)
    results = dict(
        oak=oak,
        spiral=lens,
        dialectic=dialectic(seed),
        contemplation=reflection,
        commons=commons(seed),
        identity=life,
        library=shelves_result,
    )
    states = {
        "perspective": weights[-1],
        "perspective.stages": weights,
        "perspective.archive": history,
        "oak.years": years,
        "inquiry.journals": {
            "contemplation": journal,
            "identity": chapters,
            "bridges": bridges,
        },
    }
    return results, states


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=Path)
    parser.add_argument("--default", type=Path)
    parser.add_argument(
        "--replay",
        type=int,
        choices=SEEDS,
        help="use the shipped perspective weights in a fresh seven-world trial",
    )
    parser.add_argument("--database", type=Path, default=HERE / "model.sqlite")
    args = parser.parse_args()
    data = []
    for seed in [args.replay] if args.replay is not None else SEEDS:
        loaded = None
        if args.replay is not None:
            with closing(
                sqlite3.connect(
                    args.database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True
                )
            ) as db:
                raw, sha = db.execute(
                    "SELECT data,sha256 FROM states WHERE seed=? AND role='perspective.stages'",
                    (seed,),
                ).fetchone()
                if hashlib.sha256(raw).hexdigest() != sha:
                    raise ValueError("damaged perspective checkpoint")
                loaded = json.loads(raw)
        outcomes, states = trial(seed, loaded)
        for name, receipt in outcomes.items():
            print(
                json.dumps(
                    {"seed": seed, "rung": name, "result": receipt}, sort_keys=True
                ),
                flush=True,
            )
        if args.states:
            data.extend([5, seed, name, value] for name, value in states.items())
        if args.default and seed == 7:
            args.default.write_text(
                json.dumps(states["perspective"], indent=2, sort_keys=True) + "\n"
            )
    if args.states:
        args.states.write_text(
            "".join(
                json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"
                for row in data
            )
        )
