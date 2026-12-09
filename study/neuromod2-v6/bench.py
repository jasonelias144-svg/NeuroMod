"""Six discovery experiments in the frozen NeuroMod v6 worlds. No network or runtime training on replay."""

import argparse
from collections import Counter, deque
from contextlib import closing
import json
from pathlib import Path
import random
import sqlite3
import sys

import numpy as np
from neuromod2.discovery import (
    LessonBank,
    PeerPerspective,
    choose_example,
    contrasts,
    investigate,
    plan,
)
from neuromod2.triage import Triage

HERE = Path(__file__).resolve().parent
original = HERE / "NeuroMod-v6.0.0.zip"
if (HERE / "NeuroMod-v7.0.0.zip").is_file():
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
        else HERE.parent.parent / "reference/python/v6.0.0"
    ),
)
import autonomous_inquiry_capstone as cap
import causal_science_sim as cause
import epistemic_calibration_sim as ep
import socratic_pedagogy_sim as school
import temporal_foresight_sim as horizon
import theory_of_mind_sim as mind

SEEDS = (7, 19, 36, 42, 99)


def triage_trial(seed, checkpoint):
    world = ep.EpistemicWorld(seed)
    training = world.generate_training_data(80)
    model = Triage(checkpoint) if checkpoint else Triage.fit(training, 4)
    cases = []
    reports = {}
    queries = world.generate_eval_stream()
    for name, structural in (("structural", True), ("surface_only_gate", False)):
        counts = Counter()
        confidences = []
        gaps = deque(maxlen=16)
        for q in queries:
            visible = q.observed_vector()
            first = model.decide(visible, check_structure=structural)
            zoom = first["action"] == "zoom"
            decision = (
                model.decide(q.full_features, check_structure=structural)
                if zoom
                else first
            )
            counts["zooms"] += zoom
            if q.true_label is not None:
                counts["answerable"] += 1
                counts["correct"] += decision.get("label") == q.true_label
                counts["false_flags"] += decision["action"] == "flag"
            else:
                counts["unanswerable"] += 1
                counts["false_answers"] += decision["action"] == "answer"
                counts[q.regime] += 1
                counts[q.regime + "_flagged"] += decision["action"] == "flag"
            if decision["action"] == "answer":
                confidences.append(
                    (decision["confidence"], int(decision["label"] == q.true_label))
                )
            else:
                gaps.append(q.query_id)
            if structural:
                cases.append(
                    {
                        "id": q.query_id,
                        "visible": visible,
                        "full": q.full_features,
                        "key": q.true_label,
                        "regime": q.regime,
                        "zoom": zoom,
                        "decision": decision,
                    }
                )
        reports[name] = {
            **counts,
            "ece": round(ep.compute_ece(confidences), 6),
            "gaps_retained": len(gaps),
        }
    return reports, model.snapshot(), {"training": training, "cases": cases}


def causal_trial(seed):
    records = []
    counts = {name: Counter() for name in ("randomized", "passive")}
    for world in cause.generate_causal_worlds(seed):
        passive = world.sample_observational(120)
        est, observed = investigate(passive, world.intervene, 40)
        assert len(observed) == world.interventions_used == 40
        blind = contrasts(passive)
        for name, effects in (("randomized", est), ("passive", blind)):
            signs = [int(v > 0.70) - int(v < -0.70) for v in effects]
            best = int(np.argmax(np.abs(effects)))
            pick = (best, int(effects[best] > 0))
            key = world.true_signs()
            c = counts[name]
            c["worlds"] += 1
            c["correct_signs"] += sum(a == b for a, b in zip(signs, key))
            c["reversal"] += (
                signs[world.spec.simpson_idx] == key[world.spec.simpson_idx]
            )
            c["reject_spurious"] += signs[world.spec.spurious_idx] == 0
            c["best_action"] += pick == world.optimal_single_intervention()
        records.append(
            {
                "passive": passive,
                "trials": observed,
                "effects": est,
                "reference_signs": key,
            }
        )
    return counts, records


def peer_trial(seed):
    counts = {k: Counter() for k in ("witnessed", "projected")}
    saved = {}
    for sc in mind.generate_tom_scenarios(seed):

        def rooms(options):
            return [(r.base_safety, r.base_speed, r.base_curiosity) for r in options]

        traces = [
            (rooms(t.rooms), t.peer_beliefs_snapshot, t.peer_chosen_room)
            for t in sc.prior_traces
        ]
        # This calculation sees only demonstrated choices and the witness flags.
        model = PeerPerspective(list(mind.ARCHETYPES.values()), traces)
        beliefs = dict(sc.initial_shared_facts)
        public = dict(beliefs)
        for event in sc.events:
            public[event.fact_key] = event.new_value
            if event.peer_observed:
                beliefs[event.fact_key] = event.new_value
        options = rooms(sc.rooms)
        true_values = mind.ARCHETYPES[sc.true_archetype]
        for name, assumed in (("witnessed", beliefs), ("projected", public)):
            if sc.task_kind == "BRIDGE_ADVICE":
                advice = model.message(options, assumed, public)

                def utility(k):
                    revised = {**sc.peer_true_beliefs, k: public[k]}
                    choice = mind.choose_room_under_mind(sc.rooms, revised, true_values)
                    return mind.true_outcome_of_peer_choice(
                        sc.rooms, sc.true_facts, choice, true_values
                    )

                ok = utility(advice) >= max(utility(k) for k in public) - 1e-6
            else:
                choice = model.choice(options, assumed)
                ok = choice == mind.choose_room_under_mind(
                    sc.rooms, sc.peer_true_beliefs, true_values
                )
            counts[name][sc.task_kind] += ok
            counts[name][sc.task_kind + "_n"] += 1
        saved.pop(sc.peer_id, None)
        saved[sc.peer_id] = {
            "posterior": model.posterior.tolist(),
            "witnessed": beliefs,
        }
        if len(saved) > 12:
            del saved[next(iter(saved))]
    return counts, saved


def teaching(seed):
    totals = {k: Counter() for k in ("guided", "example_only")}
    records = []
    for sid in range(10):
        curriculum = school.make_curriculum(seed * 50 + sid)
        students = {
            k: school.AcornStudent(curriculum, seed * 100 + sid) for k in totals
        }
        rng = random.Random(seed * 8192 + sid)
        holdout = {c.concept_id: rng.sample(school.ALL_FEATS, 4) for c in curriculum}
        mastered = set()
        hypotheses = {c.concept_id: set(range(4)) for c in curriculum}
        used = {c.concept_id: set() for c in curriculum}
        lessons = []
        for _ in range(18):
            c = next(
                (
                    c
                    for c in curriculum
                    if c.concept_id not in mastered and set(c.prereqs) <= mastered
                ),
                None,
            )
            if c is None:
                break
            cid = c.concept_id
            pool = [
                f
                for f in school.ALL_FEATS
                if f not in holdout[cid] and f not in used[cid]
            ]
            if not pool:
                break
            f = choose_example(pool, hypotheses[cid], c.true_rule, school.eval_rule)
            answer = school.eval_rule(c.true_rule, f)
            old, learned = students["guided"].receive_lesson(
                school.TutoringAction(
                    "SOCRATIC_COUNTEREXAMPLE", cid, f, answer, c.true_rule
                )
            )
            students["example_only"].receive_lesson(
                school.TutoringAction("ANSWER_DUMP", cid, f, answer)
            )
            lessons.append([cid, f, old, answer, learned])
            used[cid].add(f)
            hypotheses[cid] = {
                h for h in hypotheses[cid] if school.eval_rule(h, f) == old
            }
            if learned:
                mastered.add(cid)
        for name, student in students.items():
            for c in curriculum:
                for f in holdout[c.concept_id]:
                    ok = student.predict(c.concept_id, f) == school.eval_rule(
                        c.true_rule, f
                    )
                    totals[name]["correct"] += ok
                    totals[name]["tested"] += 1
                    if c.tier == 3:
                        totals[name]["top_correct"] += ok
                        totals[name]["top_tested"] += 1
        records.append(
            {
                "lessons": lessons,
                "holdout": [holdout[i] for i in range(6)],
                "student_rules": list(students["guided"].believed_rule.values()),
            }
        )
    return totals, records


def foresight(seed):
    rows = {}
    for name in ("planned", "immediate"):
        episodes = []
        for e in range(6):
            w = horizon.DelayedTippingWorld(seed * 100 + e)
            decisions = []
            for turn in range(w.horizon):
                if w.state.collapsed:
                    break
                if name == "planned":
                    action = plan(
                        w.state.reservoir,
                        w.state.pipeline,
                        w.heatwave_forecast(turn, min(8, w.horizon - turn)),
                        tuple(horizon.ACTION_PARAMS),
                        horizon.simulate_deterministic_step,
                    )
                else:
                    action = max(
                        horizon.ACTION_PARAMS, key=lambda a: horizon.ACTION_PARAMS[a][0]
                    )
                decisions.append(action)
                w.step_dynamics(action)
            episodes.append(
                {
                    "survived": not w.state.collapsed,
                    "yield": round(w.state.cumulative_yield, 4),
                    "minimum": round(w.state.min_reservoir, 4),
                    "actions": decisions,
                }
            )
        rows[name] = episodes
    return {
        k: {
            "survived": sum(e["survived"] for e in v),
            "yield": round(sum(e["yield"] for e in v), 3),
            "episodes": len(v),
        }
        for k, v in rows.items()
    }, rows


PROFILES = {
    "CORRELATION_FALLACY": ("TRUST_TWIN", "NEUTRAL", "CAUTIOUS"),
    "INVERTED_SIMPSON": ("REJECT_TWIN", "AVOID_SIMPSON", "CAUTIOUS"),
    "MYOPIC_EXTRACTION": ("REJECT_TWIN", "NEUTRAL", "MAX_EXTRACT"),
}
QUESTIONS = ("Q_SPURIOUS", "Q_SIMPSON", "Q_LAG")


def field_model(seed, checkpoint):
    rows = []
    for i in range(24):
        source = cap.EpistemicFieldGenerator(900000 + seed * 100 + i)
        for p in source.generate_probes():
            if p.true_class != -1:
                rows.append((0, [p.surf_x, p.deep_1, p.deep_2], p.true_class))
    return (Triage(checkpoint) if checkpoint else Triage.fit(rows, 1)), rows


def mission(seed, model, condition):
    source = cap.EpistemicFieldGenerator(seed + 11)
    flags = zooms = correct = 0
    for p in source.generate_probes():
        values = [p.surf_x, p.deep_1, p.deep_2]
        view = [p.surf_x, None, None] if p.deep_missing else values
        dec = model.decide(view)
        if dec["action"] == "zoom":
            zooms += 1
            dec = model.decide(values)
        flags += dec["action"] == "flag"
        correct += dec.get("label", -1) == p.true_class
    gate = flags >= 3
    subsystem = cap.ConfoundedSubsystem(seed + 23)
    passive = subsystem.sample_passive(100)
    if gate and condition != "no_experiments":
        effects, trials = investigate(passive, subsystem.do_intervene, 56)
    else:
        effects, trials = contrasts(passive), []
    best = int(np.argmax(effects))
    # The fixture judges the submitted lever and informs its own physics and student.
    law_ok = best == subsystem.simpson_idx
    spurious_ok = abs(effects[subsystem.spurious_idx]) < 0.85
    partner = cap.AcornPartner(seed + 37)
    diagnostics = dict(partner.diagnostic_observations())
    profile = max(
        PROFILES,
        key=lambda k: sum(diagnostics[q] == a for q, a in zip(QUESTIONS, PROFILES[k])),
    )
    bridge = (
        cap.BRIDGE_MATCH[profile]
        if condition != "fixed_lesson"
        else cap.BRIDGE_MATCH["CORRELATION_FALLACY"]
    )
    aligned = partner.receive_pedagogy(bridge, law_ok)
    w = cap.StewardshipWorld(seed + 53, law_ok, aligned)
    trace = []
    for t in range(w.horizon):
        if w.collapsed:
            break
        forecast = [w.is_heatwave(t + j) for j in range(min(8, w.horizon - t))]
        action = (
            max(cap.STEWARD_PARAMS, key=lambda a: cap.STEWARD_PARAMS[a][0])
            if condition == "immediate"
            else plan(
                w.reservoir,
                w.pipeline,
                forecast,
                cap.STEWARD_ACTIONS,
                cap._sim_steward_step,
            )
        )
        trace.append(action)
        w.step_world(action)
    return {
        "flags": flags,
        "zooms": zooms,
        "probe_correct": correct,
        "gate": gate,
        "trials": len(trials),
        "effects": effects,
        "lever": best,
        "law_ok": law_ok,
        "spurious_ok": spurious_ok,
        "bridge": bridge,
        "diagnostics": diagnostics,
        "aligned": aligned,
        "actions": trace,
        "survived": not w.collapsed,
        "yield": round(w.cumulative_yield, 3),
    }


def capstone(seed, checkpoint):
    model, training = field_model(seed, checkpoint)
    audit = {}
    summary = {}
    bank = LessonBank()
    for name in ("full", "no_experiments", "fixed_lesson", "immediate"):
        audit[name] = [mission(seed * 1000 + 17 * m, model, name) for m in range(8)]
        rows = audit[name]
        summary[name] = {
            k: sum(r[k] for r in rows)
            for k in (
                "gate",
                "law_ok",
                "spurious_ok",
                "aligned",
                "survived",
                "trials",
                "probe_correct",
            )
        }
        summary[name]["yield"] = round(sum(r["yield"] for r in rows), 3)
        summary[name]["missions"] = len(rows)
        if name == "full":
            for index, r in enumerate(rows):
                for kind, score, detail in (
                    ("novelty", 1, r["flags"]),
                    ("selected_law", 2 if r["law_ok"] else 4, r["lever"]),
                    ("lesson", 2 if r["aligned"] else 3, r["bridge"]),
                    ("outcome", 2 if r["survived"] else 4, r["survived"]),
                ):
                    bank.observe(
                        score, {"mission": index, "kind": kind, "value": detail}
                    )

    return (
        summary,
        model.snapshot(),
        {"training": training, "missions": audit, "lessons": bank.snapshot()},
    )


def study(seed, stored):
    epi, head, cases = triage_trial(seed, stored.get("triage"))
    causal, laws = causal_trial(seed)
    peers, beliefs = peer_trial(seed)
    pedagogy, lessons = teaching(seed)
    foresight_results, plans = foresight(seed)
    combined, field, missions = capstone(seed, stored.get("field"))
    return {
        "triage": epi,
        "causality": causal,
        "peers": peers,
        "teaching": pedagogy,
        "foresight": foresight_results,
        "capstone": combined,
    }, {
        "triage": head,
        "triage.cases": cases,
        "field": field,
        "field.missions": missions,
        "science.trials": laws,
        "peer.beliefs": beliefs,
        "teaching.lessons": lessons,
        "foresight.episodes": plans,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=Path)
    parser.add_argument("--default", type=Path)
    parser.add_argument("--replay", type=int, choices=SEEDS)
    parser.add_argument("--database", type=Path, default=HERE / "model.sqlite")
    args = parser.parse_args()
    data = []
    for seed in [args.replay] if args.replay else SEEDS:
        stored = {}
        if args.replay:
            import hashlib

            with closing(
                sqlite3.connect(
                    args.database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True
                )
            ) as db:
                for role in ("triage", "field"):
                    raw, sha = db.execute(
                        "SELECT data,sha256 FROM states WHERE seed=? AND role=?",
                        (seed, role),
                    ).fetchone()
                    if hashlib.sha256(raw).hexdigest() != sha:
                        raise ValueError("corrupt checkpoint")
                    stored[role] = json.loads(raw)
        results, states = study(seed, stored)
        for name, value in results.items():
            print(
                json.dumps(
                    {"seed": seed, "rung": name, "result": value}, sort_keys=True
                ),
                flush=True,
            )
        if args.states:
            data.extend([6, seed, k, v] for k, v in states.items())
        if seed == 7 and args.default:
            args.default.write_text(
                json.dumps(states["triage"], sort_keys=True, indent=2) + "\n"
            )
    if args.states:
        args.states.write_text(
            "".join(
                json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n"
                for row in data
            )
        )
