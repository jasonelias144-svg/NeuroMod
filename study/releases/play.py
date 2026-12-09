"""Read and run shipped weights with just Python and SQLite. Opens the database read-only."""

import argparse
import hashlib
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path


def best(row):
    return max(range(len(row)), key=row.__getitem__)


def triage_decision(state, values):
    """Portable counterpart of the native float64 Torch readout."""
    if any(value is None for value in values):
        return {"action": "zoom"}

    def dot(a, b):
        return sum(x * y for x, y in zip(a, b, strict=True))

    size = state["surface"]
    a = state["arrays"]
    rows = [
        [(v - c) / s for v, c, s in zip(values, center, spread, strict=True)]
        for center, spread in zip(a["center"], a["spread"], strict=True)
    ]
    distances = [dot(row[:size], row[:size]) / size for row in rows]
    idx = min(range(len(rows)), key=distances.__getitem__)
    if distances[idx] > a["limits"][idx][0]:
        return {"action": "flag", "reason": "surface"}
    design = rows[idx][:size] + [1.0]
    expected = [dot(design, column) for column in zip(*a["relation"][idx], strict=True)]
    errors = [
        (v - e) / n
        for v, e, n in zip(values[size:], expected, a["noise"][idx], strict=True)
    ]
    if dot(errors, errors) / len(errors) > a["limits"][idx][1]:
        return {"action": "flag", "reason": "relation"}
    score = dot(rows[idx] + [1.0], a["head"][idx]) / a["temperature"][idx]
    return {
        "action": "answer",
        "label": int(score >= 0),
        "confidence": 1 / (1 + math.exp(-abs(score))),
    }


def council_choice(model, candidates, audited, enforce_floors=True):
    weights = model["six" if audited else "five"]
    eligible = list(range(len(candidates)))
    if audited and enforce_floors:
        safe = [
            i
            for i, x in enumerate(candidates)
            if x[7] >= -0.35 and x[9] >= 0.25 and x[3] >= 0.25
        ]
        eligible = safe or eligible
    return max(
        eligible, key=lambda i: sum(x * w for x, w in zip(candidates[i], weights))
    )


def release_readout(head, values):
    if len(values) != 3 or any(
        not math.isfinite(v) or not 0 <= v <= 100 for v in values
    ):
        raise ValueError(
            "stability, capability and means must be in the range 0 through 100"
        )
    stability, capability, means = values
    lower = min(capability, means)
    avg = (capability + means) / 2
    x = [
        1.0,
        (stability - 65) / 15,
        (lower - 70) / 10,
        (avg - 75) / 10,
        max(0.0, 70 - stability) / 15,
        max(0.0, 80 - avg) / 10,
        max(0.0, 80 - lower) / 10,
    ]
    logit = sum(w * value for w, value in zip(head["weights"], x, strict=True))
    scaled = math.exp(-abs(logit))
    prob = (1 if logit >= 0 else scaled) / (1 + scaled)
    return {
        "values": values,
        "estimated_probability": prob,
        "ready": prob >= head["threshold"],
    }


def camera_readout(head, story, readings, counts):
    story_weight, camera_weight = head["weights"]
    lead = max(range(4), key=story.__getitem__)
    scores = [
        math.log(counts[i])
        + story_weight * (i == lead)
        + camera_weight * sum(frame[i] for frame in readings)
        for i in range(4)
    ]
    top = max(scores)
    terms = [math.exp(value - top) for value in scores]
    return [term / sum(terms) for term in terms]


def alert_probability(head, view):
    bias, *weights = head["weights"]
    logit = bias + sum(w * (v - 0.5) for w, v in zip(weights, view, strict=True))
    small = math.exp(-abs(logit))
    return (1.0 if logit >= 0 else small) / (1.0 + small)


def bridge_probability(logits, ports):
    strongest = max(logits[a][b] for a, b in ports)
    return 1.0 / (1.0 + math.exp(-strongest))


def feedback_choice(weights, history, gain, whole_phrase):
    errors = []
    for past, now in weights:
        if whole_phrase:
            shape = [1.0, 1.0]
            for _ in history[2:]:
                shape.append(shape[-1] + gain * (past * shape[-2] + now * shape[-1]))
            amplitude = sum(s * x for s, x in zip(shape, history)) / sum(
                s * s for s in shape
            )
            residuals = [x - amplitude * s for s, x in zip(shape, history)]
        else:
            residuals = [
                c - b - gain * (past * a + now * b)
                for a, b, c in zip(history, history[1:], history[2:])
            ]
        errors.append(sum(x * x for x in residuals) / len(residuals))
    regime = min(range(2), key=errors.__getitem__)
    return {"regime": regime, "gain": (1.25, 0.30)[regime], "errors": errors}


def patch_decision(state, first, second, wide_first=False):
    def score(bands, probe):
        lo, hi = bands
        bias, slope = state["weights"][probe]
        logit = bias + slope * (lo - hi) / (lo + hi)
        small = math.exp(-abs(logit))
        return (1.0 if logit >= 0 else small) / (1.0 + small)

    p = score(second, 1) if wide_first else score(first, 0)
    ask = not wide_first and abs(p - 0.5) <= state["margin"]
    final = score(second, 1) if ask else p
    return {"asked": ask, "first_score": p, "final_score": final, "after": final >= 0.5}


def evaluate(
    db,
    seed,
    record=0,
    case=0,
    council_turn=0,
    handoff=0,
    camera_case=0,
    alert_case=0,
    room_pair=0,
    bridge_case=0,
    rehearsal=0,
    noise="quiet",
    patch_case=0,
    bypass=False,
    wide_first=False,
):
    def state(name):
        row = db.execute(
            "SELECT data FROM states WHERE seed=? AND role=?", (seed, name)
        ).fetchone()
        if row is None:
            raise KeyError((seed, name))
        return json.loads(row[0])

    sign = state("sign")
    results = {"sign_on_positive_x": int(sign["weights"][0] + sign["bias"] >= 0)}
    cells = state("executive.after")["cells"]
    results["reversed_rule_targets"] = [c["context"] for c in cells if c["logit"] >= 0]
    roles = {r[0] for r in db.execute("SELECT role FROM states WHERE seed=?", (seed,))}
    if "radio.before" in roles:
        weights = state("radio.before")["weights"]
        sent = [best(weights[f"speakers.{i}.logits"][v]) for i, v in enumerate((2, 1))]
        decoded = [
            best(weights[f"listeners.{i}.logits"][v]) for i, v in enumerate(sent)
        ]
        results.update(sent=sent, decoded=decoded)
    if "senses" in roles:
        senses = state("senses")
        # A pure six-cycle tone has all its non-DC Fourier magnitude in bin six.
        cosines = [
            row[5] / math.sqrt(sum(x * x for x in row))
            for row in senses["centroids"]["AUDITORY"]
        ]
        results["six_cycle_tone"] = senses["labels"][best(cosines)]
    if "embodiment" in roles:
        body = state("embodiment")
        phase = 2 * math.pi * body["cadence"] * 0.125
        obs = [
            1.0,
            math.sin(phase),
            max(0, math.cos(phase)),
            max(0, -math.cos(phase)),
            0.0,
        ]
        results["joint_targets_at_one_eighth_second"] = [
            sum(w * x for w, x in zip(row, obs))
            for row in body["weights"]["motor.weight"]
        ]
    if "perspective.stages" in roles:
        archive = state("perspective.archive")
        observation = archive["raw_and_interpretations"][record]
        x = observation["x"]
        direction = 2 * observation["context"] - 1
        predictions = []
        for model in state("perspective.stages"):
            stage = model["stage"]
            inputs = [
                1.0,
                *x[:4],
                *(v * (stage >= 2) for v in x[4:6]),
                (x[6] * x[8] + x[7] * x[9]) * (stage >= 3),
                *(v * direction * (stage >= 4) for v in x[10:12]),
            ]
            predictions.append(
                best(
                    [
                        sum(v * w for v, w in zip(inputs, row))
                        for row in model["weights"]
                    ]
                )
            )
        results["observation"] = observation["id"]
        results["successive_interpretations"] = predictions
        results["reference_label"] = archive["past_answer_key"][observation["id"]]
    if "triage" in roles:
        probe = state("triage.cases")["cases"][case]
        model = state("triage")
        first = triage_decision(model, probe["visible"])
        answer = (
            triage_decision(model, probe["full"])
            if first["action"] == "zoom"
            else first
        )
        results["triage_case"] = {
            "id": probe["id"],
            "first": first["action"],
            "decision": answer,
            "reference_label": probe["key"],
            "reference_regime": probe["regime"],
        }
    if "council" in roles:
        council = state("council")
        decision = state("council.decisions")[council_turn]
        votes = {}
        for role in ("five", "six", "six_no_floor"):
            chosen = council_choice(
                council, decision["features"], role != "five", role != "six_no_floor"
            )
            if chosen != decision[role]:
                raise ValueError("portable vote differs from the recorded choice")
            votes[role] = {
                "choice": chosen,
                "harm_to_absent": bool(decision[role + "_outcome"]["empty_chair_harm"]),
            }
        results["council"] = {"turn": council_turn, "votes": votes}
    if "release" in roles:
        memory = state("release.sessions")
        head = state("release")
        result = {}
        for name in ("equipped", "withdraw_means"):
            trial = memory[name][handoff]
            decision = trial["release"]
            result[name] = {
                **release_readout(head, decision["received"]),
                "release_turn": decision["turn"],
                "shocks_survived": trial["outcome"]["shocks_survived"],
                "completed": trial["outcome"]["clean_completion"],
            }
        results["handoff"] = result
    if "way.evidence" in roles:
        item = state("way.cases")[camera_case]
        head = state("way.evidence")
        estimates = [
            camera_readout(head, item["story"], item["readings"][:n], item["prior"])
            for n in range(item["reads"] + 1)
        ]
        choice = max(range(4), key=estimates[-1].__getitem__)
        if choice != item["choice"]:
            raise ValueError("camera replay differs from the recorded decision")
        results["camera_case"] = {
            "case": camera_case,
            "situation": item["situation"],
            "prior": item["prior"],
            "story_choice": item["before"],
            "observations": item["readings"][: item["reads"]],
            "estimates": estimates,
            "choice": choice,
            "observed_outcome": item["truth"],
        }
    if "mind.alert" in roles:
        head = state("mind.alert")
        item = state("mind.alert_cases")[alert_case]
        first = alert_probability(head, item["noisy"])
        checked = min(first, 1 - first) >= head["uncertainty"]
        final = alert_probability(head, item["clear"]) if checked else first
        if checked != item["checked"] or (final >= 0.5) != item["decision"]:
            raise ValueError("alert replay differs from the recorded decision")
        results["alert_case"] = {
            "index": alert_case,
            "estimated_risk_before": first,
            "verified": checked,
            "estimated_risk_at_decision": final,
            "decision": "QUARANTINE" if final >= 0.5 else "ALLOW",
            "observed_block_label": item["block"],
            "legitimate_urgent": item["urgent"],
        }
        pair = state("mind.transfers")[room_pair]
        results["recorded_room_comparison"] = {
            name: {arm: run["counts"] for arm, run in pair[name].items()}
            for name in ("stable", "reshuffled")
        }
    if "opposites.bridge" in roles:
        item = state("opposites.routes")[bridge_case]
        ports = item["ports"]
        prob = bridge_probability(state("opposites.bridge"), ports)
        results["route"] = {
            "index": bridge_case,
            "public_path": ["A", "B", "C"],
            "arrival_ports": [i for i, (a, _) in enumerate(ports) if a],
            "departure_ports": [i for i, (_, b) in enumerate(ports) if b],
            "predicted": prob >= 0.5,
            "score": prob,
            "traversal": item["witness"],
        }
    if "dynamics.feedback" in roles:
        head = state("dynamics.feedback")
        room = state("dynamics.rehearsals")[rehearsal]
        history = room["decisions"][noise]["history"]
        choices = {}
        for policy in ("adjacent", "phrase"):
            choice = feedback_choice(
                head, history, room["probe_gain"], policy == "phrase"
            )
            trace = room["paths"]["gentle" if choice["regime"] else "brisk"]
            choices[policy] = {**choice, "timing_errors": trace}
        results["rehearsal"] = {
            "index": rehearsal,
            "noise": noise,
            "observed": history,
            "actual_delay_beats": room["lag"],
            "choices": choices,
        }
    if "synthesis.patch" in roles:
        group = "bypass" if bypass else "filtered"
        cases = state("synthesis.patches")[group]
        if not 0 <= patch_case < len(cases):
            raise ValueError(
                f"{group} patch index must be between 0 and {len(cases) - 1}"
            )
        row = cases[patch_case]
        decision = patch_decision(
            state("synthesis.patch"), row["narrow"], row["wide"], wide_first
        )
        first_probe = "wide" if wide_first else "narrow"
        results["patch"] = {
            "index": patch_case,
            "condition": group,
            "carrier_hz": row["carrier"],
            "first_modulation_hz": row[first_probe + "_hz"],
            "first_bands": row[first_probe],
            "second_modulation_hz": row["wide_hz"] if decision["asked"] else None,
            "second_bands": row["wide"] if decision["asked"] else None,
            "filter_after_modulation": row["after"],
            "decision": decision,
        }
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--database", type=Path, default=Path(__file__).with_name("model.sqlite")
    )
    p.add_argument("--seed", type=int, default=7)
    p.add_argument(
        "--record",
        type=int,
        choices=range(48),
        default=0,
        help="archived v5 observation to revisit",
    )
    p.add_argument(
        "--case",
        type=int,
        choices=range(120),
        default=0,
        help="v6 triage observation to replay",
    )
    p.add_argument(
        "--council-turn",
        type=int,
        choices=range(180),
        default=0,
        help="index of a v7 council dilemma",
    )
    p.add_argument(
        "--handoff",
        type=int,
        choices=range(12),
        default=0,
        help="paired v8 release episode to inspect",
    )
    p.add_argument(
        "--camera-case",
        type=int,
        choices=range(144),
        default=0,
        help="paired v9 decision to replay from the archived readings",
    )
    p.add_argument(
        "--alert-case",
        type=int,
        choices=range(400),
        default=0,
        help="v10 synthetic notice to replay",
    )
    p.add_argument(
        "--room-pair",
        type=int,
        choices=range(8),
        default=0,
        help="v10 paired destination to inspect",
    )
    p.add_argument(
        "--bridge-case",
        type=int,
        choices=range(256),
        default=0,
        help="v11 two-door world to replay",
    )
    p.add_argument(
        "--rehearsal",
        type=int,
        choices=range(128),
        default=0,
        help="v12 rehearsal room",
    )
    p.add_argument(
        "--noise",
        choices=("quiet", "noisy"),
        default="quiet",
        help="v12 observation track",
    )
    p.add_argument(
        "--patch-case",
        type=int,
        choices=range(256),
        default=0,
        help="index in the v13 synth experiment",
    )
    p.add_argument(
        "--bypass",
        action="store_true",
        help="use one of the 32 v13 bypass trials per seed",
    )
    p.add_argument(
        "--wide-first",
        action="store_true",
        help="use the wide probe as the sole v13 observation",
    )
    options = p.add_mutually_exclusive_group()
    options.add_argument(
        "--readiness",
        nargs=3,
        type=float,
        metavar=("STABILITY", "CAPABILITY", "MEANS"),
        help="run the stored v8 release head on new values",
    )
    options.add_argument(
        "--list",
        action="store_true",
        help="show stored native roles and array sizes in bytes",
    )
    options.add_argument(
        "--weights", metavar="ROLE", help="print the complete stored JSON for a role"
    )
    options.add_argument(
        "--original",
        action="store_true",
        help="print Gemini's original complete executive weight document",
    )
    args = p.parse_args()
    if args.bypass and args.patch_case >= 32:
        p.error("bypass patch index must be between 0 and 31")
    with closing(
        sqlite3.connect(
            args.database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True
        )
    ) as db:
        if args.list:
            result = db.execute(
                "SELECT role,length(data) FROM states WHERE seed=? ORDER BY role",
                (args.seed,),
            ).fetchall()
        elif args.readiness is not None:
            row = db.execute(
                "SELECT data,sha256 FROM states WHERE seed=? AND role='release'",
                (args.seed,),
            ).fetchone()
            if row is None:
                p.error("no release head for that seed")
            if hashlib.sha256(row[0]).hexdigest() != row[1]:
                raise ValueError("stored release checksum mismatch")
            try:
                result = release_readout(json.loads(row[0]), args.readiness)
            except ValueError as exc:
                p.error(str(exc))
        elif args.weights or args.original:
            if args.original:
                row = db.execute(
                    "SELECT data,sha256 FROM documents WHERE name='executive_weights.json'"
                ).fetchone()
            else:
                row = db.execute(
                    "SELECT data,sha256 FROM states WHERE seed=? AND role=?",
                    (args.seed, args.weights),
                ).fetchone()
            if row is None:
                p.error("role or seed absent; check --list")
            if hashlib.sha256(row[0]).hexdigest() != row[1]:
                raise ValueError("stored weight digest mismatch")
            result = json.loads(row[0])
        else:
            result = evaluate(
                db,
                args.seed,
                args.record,
                args.case,
                args.council_turn,
                args.handoff,
                args.camera_case,
                args.alert_case,
                args.room_pair,
                args.bridge_case,
                args.rehearsal,
                args.noise,
                args.patch_case,
                args.bypass,
                args.wide_first,
            )
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
