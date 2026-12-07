"""Compare six independently implemented v3 responsibilities on the archived fixtures."""

import argparse
import itertools
import json
import random
import sys
from pathlib import Path

import torch
from neuromod2.craft import Form, VerseEditor, line_text
from neuromod2.designs import DesignDesk, proposals
from neuromod2.horizon import HorizonPlanner, Step
from neuromod2.practice import Practice
from neuromod2.senses import SensorBank
from neuromod2.studio import Studio

from neuromod2 import Memory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reference/python/v3.0.0"))
import expansion_contraction_sandbox as invention
import hierarchical_action_planner as horizon
import output_action_cortices as motor
import theory_practice_dialectic as poetry
from sensory_cortices import EVENTS, MODALITIES, MultimodalStimulusGenerator


def train_senses(seed, *, samples=None):
    gen = MultimodalStimulusGenerator(seed)
    bank = SensorBank(EVENTS)
    vocabulary = set()
    for _ in range(12):
        for channel, event in itertools.product(MODALITIES, EVENTS):
            raw = gen.sample_by_modality(channel, event)
            if samples is not None:
                samples.append(
                    [channel, event, raw.hex() if isinstance(raw, bytes) else raw]
                )
            bank.study(raw, event)
            if isinstance(raw, str):
                vocabulary.update(raw.split())
    return bank, sorted(vocabulary)


def perception(seed):
    bank, _ = train_senses(seed)
    gen = MultimodalStimulusGenerator(seed + 739)
    rng = random.Random(seed)
    hits = {m: 0 for m in MODALITIES}
    fusion = first = 0
    for _ in range(8):
        for m, e in itertools.product(MODALITIES, EVENTS):
            hits[m] += bank.read(gen.sample_by_modality(m, e)).label == e
            channels = rng.sample(MODALITIES, 3)
            packets = [
                gen.sample_by_modality(c, e, jammed=i > 0)
                for i, c in enumerate(channels)
            ]
            rng.shuffle(packets)
            fusion += bank.fuse(packets) == e
            first += bank.read(packets[0]).label == e
    return {"per_channel_of_32": hits, "fused_of_160": fusion, "first_of_160": first}


def actuation(seed, *, snapshot=None):
    bank, vocab = train_senses(seed)
    observer, _ = motor._train_sensory_cortex(seed + 501)
    gen = MultimodalStimulusGenerator(seed + 739)
    rng = random.Random(seed)
    tools = [
        motor.VisualMotorCortex(),
        motor.AuditoryMotorCortex(),
        motor.TextualExpressionCortex(vocab),
        motor.NumericalActuatorCortex(),
        motor.GeneralSynthesisCortex(),
    ]
    channels = [
        motor.ActuatorChannelState(),
        motor.ActuatorChannelState(-1, 3.5, 7, -1, 96),
    ]
    phases = []
    with Memory(":memory:") as mem:
        studio = Studio(mem)
        for channel in channels:
            hits = frozen = abstain = 0
            per = {}
            for i, tool in enumerate(tools):
                matches = 0
                for e in EVENTS:
                    source = gen.sample_by_modality(MODALITIES[(i + 1) % 5], e)
                    intent = bank.read(source).label

                    def make(p, tool=tool, channel=channel):
                        return tool.synthesize(p, channel)

                    old = studio.setting(tool.modality, intent)
                    if old is not None:
                        frozen += observer.predict_single(make(old))[0] == e

                    def listen(raw):
                        reading = bank.read(raw)
                        return reading.label if reading.confidence >= 0.10 else None

                    result = studio.perform(
                        tool.modality,
                        intent,
                        (tool.random_params(rng) for _ in range(96)),
                        make,
                        listen,
                        budget=96,
                    )
                    abstain += not result.accepted
                    matches += (
                        result.accepted
                        and observer.predict_single(result.observed)[0] == e
                    )
                hits += matches
                per[tool.modality] = matches
            if snapshot is not None:
                snapshot.append(
                    [
                        list(row[:2]) + [json.loads(row[2])]
                        for row in mem.db.execute(
                            "SELECT instrument,intent,command FROM n3_settings ORDER BY instrument,intent"
                        )
                    ]
                )
            phases.append(
                {
                    "external_hits_of_20": hits,
                    "by_output": per,
                    "abstain": abstain,
                    "old_setting_hits": frozen,
                }
            )
    return {"clean": phases[0], "detuned": phases[1]}


def practice(seed, *, snapshot=None):
    needs = {m: () for m in MODALITIES}
    needs.update({"noise": (), "translate": MODALITIES, "detuned": ("translate",)})
    course = Practice(needs)
    bank = SensorBank(EVENTS)
    gen = MultimodalStimulusGenerator(seed)
    controls = list(EVENTS)
    with Memory(":memory:") as mem:
        studio = Studio(mem)
        for _ in range(80):
            name = course.choose()
            if name is None:
                break
            sensory = created = 0
            for e in EVENTS:
                src = name if name in MODALITIES else "AUDITORY"
                dst = src if name in MODALITIES else "VISUAL"

                def raw(chan, ev, name=name):
                    return (
                        gen.sample_by_modality(chan, ev)
                        if name != "noise"
                        else bytes([0] * 24)
                    )

                bank.study(raw(src, e), e)
                reading = bank.read(raw(src, e)).label
                sensory += reading == e
                shift = int(name == "detuned")

                def emit(command, raw=raw, dst=dst, shift=shift):
                    return raw(dst, controls[(command + shift) % 4])

                # The independent judge knows which physical output each command produced.
                outcome = studio.perform(
                    dst,
                    e,
                    range(4),
                    emit,
                    lambda sample: bank.read(sample).label,
                    budget=5,
                )
                created += bool(
                    outcome.accepted
                    and name != "noise"
                    and controls[(outcome.command + shift) % 4] == e
                )
            course.record(name, sensory / 4, created / 4)
        if snapshot is not None:
            snapshot["practice.senses"] = bank.export()
            snapshot["practice.course"] = {
                "chronicle": list(course.chronicle),
                "progress": {
                    k: {
                        "trials": p.trials,
                        "trend": list(p.trend),
                        "completed": p.completed,
                        "stalled": p.stalled,
                    }
                    for k, p in course.progress.items()
                },
            }
            snapshot["practice.settings"] = [
                (m, e, json.loads(p))
                for m, e, p in mem.db.execute(
                    "SELECT instrument,intent,command FROM n3_settings ORDER BY instrument,intent"
                )
            ]
    return {
        "completed": [k for k, p in course.progress.items() if p.completed],
        "stalled": [k for k, p in course.progress.items() if p.stalled],
        "visits": {k: p.trials for k, p in course.progress.items()},
    }


def craft(seed):
    examples = {s for group in poetry.EXEMPLAR_ANTHOLOGY.values() for s in group}
    editor = VerseEditor(poetry.POETIC_LEXICON, examples, seed)
    scores = []
    for ch in poetry.TheoryPracticeDialecticAgent(
        seed=seed
    ).design_escalating_curriculum():
        form = Form(ch.theme, ch.syllable_targets, ch.rhyme_scheme, ch.acrostic or "")
        draft = editor.draft(form)
        revised = editor.revise(form, draft)
        before = poetry.evaluate_poem(draft, ch, examples)
        after = poetry.evaluate_poem(revised, ch, examples) if revised else None
        scores.append(
            {
                "form": ch.name,
                "draft": before.passed,
                "final": bool(after and after.passed),
                "lines": [line_text(line) for line in revised] if revised else [],
            }
        )
    return scores


def designs(seed):
    briefs = [*invention.PRIMARY_TASKS, *invention.LATENT_SIDE_TASKS]
    tasks = {b.name: b for b in briefs}
    parts = {p.name: p for p in invention.PARTS_CATALOG}
    slots = [[p.name for p in group] for group in invention.PARTS_BY_SLOT.values()]

    def judge(task, idea):
        obj = invention.IdeaBlueprint(*(parts[k] for k in idea))
        ok, score, _ = invention.judge_idea(obj, tasks[task])
        return score if ok else None

    with Memory(":memory:") as mem:
        desk = DesignDesk(mem)
        chosen, n = desk.search(
            briefs[0].name,
            proposals(slots, seed),
            judge,
            side_briefs=list(tasks)[1:],
            budget=400,
        )
        return {
            "tried": n,
            "selected": sorted(chosen),
            "abstained": sorted(tasks.keys() - chosen.keys()),
            "audited": all(judge(k, desk.recall(k)) is not None for k in chosen),
        }


def plan(seed):
    def run(with_memory):
        world = horizon.DynamicHorizonWorld(seed)

        def native(op):
            return Step(op.name, op.requires, op.produces)

        planner = HorizonPlanner(
            horizon.GRAND_GOALS,
            [
                native(op)
                for op in horizon.WORLD_OPERATORS
                if not op.discovered_via_memory
            ],
        )
        trace = []
        for _ in range(50):
            goal, chain = planner.choose(world.facts)
            if not chain:
                break
            action = chain[0]
            if action == "REVIEW_MEMORY":
                names = (
                    {"HARVEST_METEOR_GLASS", "ANNEAL_ALT_OPTICS"}
                    if goal == horizon.GRAND_GOALS[0]
                    else {"DRILL_GEOTHERMAL_VENT", "CONVERT_THERMAL_POWER"}
                )
                known = (
                    [native(op) for op in horizon.WORLD_OPERATORS if op.name in names]
                    if with_memory
                    else []
                )
                planner.record(goal, action, True, recalled=known)
                success = True
            else:
                success, _ = world.execute_external(action)
                planner.record(goal, action, success)
            trace.append([goal, action, success])
        return sum(g in world.facts for g in horizon.GRAND_GOALS), trace

    goals, trace = run(True)
    return {"goals": goals, "without_recall": run(False)[0], "trace": trace}


PROBES = (perception, actuation, practice, craft, designs, plan)
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 19, 36, 42, 99])
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.export:
        args.export.write_text(
            json.dumps(train_senses(7)[0].export(), sort_keys=True, indent=2) + "\n"
        )
    else:
        for seed in args.seeds:
            for fn in PROBES:
                print(
                    json.dumps(
                        {"seed": seed, "probe": fn.__name__, "result": fn(seed)},
                        sort_keys=True,
                    ),
                    flush=True,
                )
