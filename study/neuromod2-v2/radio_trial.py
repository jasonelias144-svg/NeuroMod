"""Only the scorer sees the meaning and the receiver's answer together."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from neuromod2.radio import RadioPair

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reference/python/v2.0.0"))
from emergent_communication import JointSignalCoordinationWorld


def train(pair, world, seed, *, reawaken=False):
    def batches():
        for _ in range(160):
            batch = []
            for _ in range(96):
                task = world.sample_train_task()
                batch.append((task.category, task.mode))
            yield batch

    pair.practice(batches(), world.transmit, seed=seed, reawaken=reawaken)


def score(pair, world, pairs, noisy, repeats):
    return sum(
        pair.hear(world.transmit(pair.send(task), noisy=noisy)) == task
        for _ in range(repeats)
        for task in pairs
    )


def radio(seed, export=None, *, snapshot=None):
    torch.set_num_threads(1)
    world = JointSignalCoordinationWorld(seed)
    pair = RadioPair(seed)
    train(pair, world, seed)
    clean = score(pair, world, world.holdout_pairs, False, 1)
    noisy = score(pair, world, world.holdout_pairs, True, 100)
    seen = score(pair, world, world.train_pairs, False, 1)
    # No symbol mapping from the channel is passed into either network.
    world.scramble_channel()
    shock = score(pair, world, world.holdout_pairs, False, 1)
    observed = score(pair, world, world.train_pairs, True, 20)
    frozen = RadioPair.restore(pair.export())
    train(pair, world, seed + 1, reawaken=observed < 90)
    recovery = score(pair, world, world.holdout_pairs, False, 1)
    # Matched noise streams for all three controls, independent of training.
    replay_state = world.rng.getstate()
    recovered_noisy = score(pair, world, world.holdout_pairs, True, 100)
    world.rng.setstate(replay_state)
    frozen_noisy = score(frozen, world, world.holdout_pairs, True, 100)
    world.rng.setstate(replay_state)
    rng = np.random.default_rng(seed)
    blind = sum(
        (int(rng.integers(4)), int(rng.integers(2))) == task
        for _ in range(100)
        for task in world.holdout_pairs
    )
    misses = []
    for meaning in world.holdout_pairs:
        sent = pair.send(meaning)
        decoded = pair.hear(world.transmit(sent, noisy=False))
        if decoded != meaning:
            misses.append({"intended": meaning, "sent": sent, "decoded": decoded})
    if snapshot is not None:
        snapshot.update({"before": frozen.export(), "after": pair.export()})
        snapshot["channel_after"] = [
            world.transmit((i, i), noisy=False)[0] for i in range(6)
        ]
    if export:
        export.write_text(json.dumps(frozen.export(), sort_keys=True, indent=2) + "\n")
    return {
        "seen_of_6": seen,
        "clean_of_2": clean,
        "noisy_of_200": noisy,
        "shock_of_2": shock,
        "recalibrated": observed < 90,
        "recovered_of_2": recovery,
        "clean_misses_after_shift": misses,
        "recovered_noisy_of_200": recovered_noisy,
        "frozen_noisy_of_200": frozen_noisy,
        "blind_of_200": blind,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--export", type=Path)
    args = p.parse_args()
    print(radio(args.seed, args.export))
