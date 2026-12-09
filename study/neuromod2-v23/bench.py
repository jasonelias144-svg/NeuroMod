"""Exercise the shipped developmental gates and independently train a causal motif detector."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import sys
from unittest.mock import patch

from neuromod2.counterpoint import MotifEar
from neuromod2 import developmental_math as math_core

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "NeuroMod-v23.0.0.zip"
sys.path.insert(
    0,
    str(ARCHIVE / ARCHIVE.stem)
    if ARCHIVE.exists()
    else str(HERE.parents[1] / "reference/python/v23.0.0"),
)
import neuromod_v23_rungs_119_120_125_131_132 as music
import neuromod_v23_rungs_126_133 as memory
import neuromod_v23_rungs_112_115 as growth
import neuromod_v23_rungs_116_118 as specialists
import neuromod_v23_rungs_121_124 as planning

SEEDS = (7, 19, 36, 42, 99)


def first_examples():
    frames = []
    source = music.detect_tritone_fugue_subjects

    def observe(items, segregate_voices=True):
        if segregate_voices:
            frames.extend([[fr.voice, fr.midi_pitch] for fr in items])
        return source(items, segregate_voices)

    with patch.object(music, "detect_tritone_fugue_subjects", observe):
        original = music.verify_rung_119()
    if not original["passed"] or len(frames) != 24:
        raise ValueError("Unexpected historical fugue fixture")
    notes = [p for v, p in frames if v == "soprano"]
    return frames, [notes[i : i + 4] for i in range(0, len(notes), 4)]


def study(seed):
    frames, examples = first_examples()
    ear = MotifEar()
    ear.learn("subject", examples)

    def detect(frames, segregate_voices=True):
        return len(
            list(
                ear.listen(
                    ((fr.voice, fr.midi_pitch) for fr in frames),
                    separate=segregate_voices,
                )
            )
        )

    with patch.object(music, "detect_tritone_fugue_subjects", detect):
        motif = music.verify_rung_119()
    with patch.multiple(
        memory,
        BennaFusiSynapse=math_core.CascadeSynapse,
        homeostatic_regulate=math_core.regulate,
        mat_mul=math_core.multiply,
        mat_vec=math_core.multiply,
        mat_inv=math_core.inverse,
    ):
        synapse = memory.verify_rung_126()
        adapter = memory.verify_rung_127()
    with patch.object(growth, "two_part_mdl", math_core.description_bits):
        critic = growth.verify_rung_115()
    with patch.object(specialists, "SharedTrunk", math_core.FeatureTrunk):
        trunk = specialists.verify_rung_116()
    with patch.multiple(
        planning,
        calibrated_judge_score=math_core.unit_score,
        diagnose_pipeline_failure=math_core.diagnosis,
    ):
        diagnoses = planning.verify_rung_123()
    counts = defaultdict(lambda: [0] * 4)
    counts_noise = defaultdict(lambda: [0] * 4)
    rng = random.Random(seed)
    holdout = []
    for i in range(48):
        root = rng.randrange(39, 78)
        distractor = rng.randrange(52, 83)
        signal = [root, root + 2, root + 8, root + (7 if i % 2 else 6)]
        other = [distractor, distractor - 4, distractor - 2, distractor - 1]
        lanes = [signal, other]
        rng.shuffle(lanes)
        held = [[str(j), n] for pair in zip(*lanes) for j, n in enumerate(pair)]
        want = [str(lanes.index(signal))] if i % 2 else []
        if [h.voice for h in ear.listen(held)] != want:
            raise ValueError("Historical contour fixture")
        holdout.append({"frames": held, "voices": want})
    for i in range(800):
        a = rng.randrange(4)
        counts[a][a] += 1
        counts_noise[a][rng.randrange(4)] += 1
    scores = {
        "rung115": critic,
        "rung116": trunk,
        "rung123": diagnoses,
        "rung119": motif,
        "rung126": synapse,
        "rung127": adapter,
        "heldout": [48, 48],
        "matched_action_bits": round(
            math_core.information([counts[i] for i in range(4)]), 5
        ),
        "independent_action_bits": round(
            math_core.information([counts_noise[i] for i in range(4)]), 5
        ),
    }
    if not all(
        scores[k]["passed"]
        for k in ("rung115", "rung116", "rung119", "rung123", "rung126", "rung127")
    ):
        raise ValueError(scores)
    return {
        "ear.entry": ear.snapshot(),
        "ear.examples": examples,
        "ear.holdout": holdout,
        "ear.probes": scores,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--states", type=Path, required=True)
    args = p.parse_args()
    with args.states.open("w") as out:
        for seed in SEEDS:
            roles = study(seed)
            for k, v in roles.items():
                print(json.dumps([23, seed, k, v]), file=out)
            print(json.dumps({"seed": seed, **roles["ear.probes"]}, sort_keys=True))
