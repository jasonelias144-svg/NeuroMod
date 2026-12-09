"""Capture declared release weights and synthetic calibration data, before distribution."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from neuromod2.sequence import AdaptiveTable, CueAttention

from neuromod2 import BinaryNeuron

ROOT = Path(__file__).resolve().parents[2]


def module(name, script):
    sys.path.insert(0, str(script.parent))
    spec = importlib.util.spec_from_file_location(name, script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def freeze():
    one = module("stage1", ROOT / "study/neuromod2-v1/bench.py")
    two = module("stage2", ROOT / "study/neuromod2-v2/radio_trial.py")
    three = module("stage3", ROOT / "study/neuromod2-v3/bench.py")
    torch.set_num_threads(1)
    for seed in (7, 19, 36, 42, 99):
        # Same sign learner and sampling rule as the v1 train CLI.
        rows = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0]).uniform(
            -1, 1, (64, 3)
        )
        rows[:, 0] = np.where(rows[:, 0] >= 0, 1, -1)
        neuron = BinaryNeuron()
        for row in rows:
            neuron.learn(row, int(row[0] > 0))
        yield 1, seed, "sign", {k: v.tolist() for k, v in neuron.state_dict().items()}
        yield 1, seed, "sign.samples", rows.tolist()
        for name, env in [
            ("cue", one.POMDPTMazeEnv),
            ("decoy", one.DistractorTMazeEnv),
        ]:
            m = CueAttention(32)
            training = one.cue_episodes(env(seed=seed), seed, 120)
            m.fit_returns(*training)
            yield 1, seed, name, {k: v.tolist() for k, v in m.state_dict().items()}
            yield 1, seed, name + ".samples", [v.tolist() for v in training]
        motors = {}
        one.cart(seed, snapshot=motors)
        yield 1, seed, "balance", motors
        for nested in (False, True):
            m = AdaptiveTable()
            one.ax_run(m, seed, False, 80, training=True, nested=nested)
            yield 1, seed, "executive.before" if nested else "flat_control", m.export()
            if nested:
                one.ax_run(m, seed + 100, True, 100, training=True)
                yield 1, seed, "executive.after", m.export()
        data = {}
        two.radio(seed, snapshot=data)
        yield 2, seed, "radio.before", data["before"]
        yield 2, seed, "radio.after", data["after"]
        yield 2, seed, "radio.permutation", data["channel_after"]
        samples = []
        bank, vocabulary = three.train_senses(seed, samples=samples)
        yield 3, seed, "senses", bank.export()
        yield 3, seed, "senses.samples", samples
        settings = []
        three.actuation(seed, snapshot=settings)
        yield 3, seed, "studio.vocabulary", vocabulary
        from neuromod2.studio import tone

        checked = {}
        for command in range(1, 16):
            reading = bank.read(tone(command))
            if reading.confidence > 0.2:
                checked.setdefault(reading.label, command)
        yield 3, seed, "studio.tone", checked
        progress = {}
        three.practice(seed, snapshot=progress)
        for role, data in progress.items():
            yield 3, seed, role, data
        yield 3, seed, "studio.clean", settings[0]
        yield 3, seed, "studio.detuned", settings[1]


if __name__ == "__main__":
    for level, seed, role, data in freeze():
        print(
            json.dumps(
                [level, seed, role, data], separators=(",", ":"), allow_nan=False
            ),
            flush=True,
        )
