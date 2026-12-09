"""Use or retune a local two-party radio and persist its vocabulary with the resident."""

import argparse

import numpy as np
import torch

from .radio import RadioPair
from .storage import Memory


def dialect(value):
    if sorted(value) != list("012345"):
        raise argparse.ArgumentTypeError("expected one permutation of 012345")
    return tuple(map(int, value))


def add_commands(sub):
    signal = sub.add_parser(
        "signal", help="send a two-part meaning through a learned radio"
    )
    signal.add_argument("category", type=int, choices=range(4))
    signal.add_argument("mode", type=int, choices=range(2))
    signal.add_argument("--database")
    tune = sub.add_parser(
        "tune", help="adapt the local radio to a channel and store the convention"
    )
    tune.add_argument("database")
    tune.add_argument("--seed", type=int, default=7)
    for cmd in (signal, tune):
        cmd.add_argument("--dialect", type=dialect, default=dialect("012345"))


def run(args):
    torch.set_num_threads(1)
    with Memory(args.database or ":memory:") as memory:
        pair = RadioPair.from_memory(memory)

        def channel(message):
            return tuple(args.dialect[t] for t in message)

        if args.action == "signal":
            meaning = (args.category, args.mode)
            sent = pair.send(meaning)
            received = channel(sent)
            decoded = pair.hear(received)
            return {
                "meaning": meaning,
                "sent": sent,
                "received": received,
                "decoded": decoded,
                "understood": decoded == meaning,
            }
        withheld = {(2, 1), (3, 0)}
        training = [
            (c, m) for c in range(4) for m in range(2) if (c, m) not in withheld
        ]
        task_rng, noise_rng = [
            np.random.default_rng(s) for s in np.random.SeedSequence(args.seed).spawn(2)
        ]

        def noisy(message):
            return tuple(
                int(noise_rng.integers(6)) if noise_rng.random() < 0.06 else t
                for t in channel(message)
            )

        def batches():
            for _ in range(160):
                yield [training[i] for i in task_rng.integers(len(training), size=96)]

        seen = sum(pair.hear(channel(pair.send(t))) == t for t in training)
        pair.practice(batches(), noisy, seed=args.seed, reawaken=seen < 5)
        correct = sum(pair.hear(channel(pair.send(t))) == t for t in withheld)
        memory.put("radio", "pair", pair.export())
        return {
            "training_pairs": len(training),
            "held_out_correct": correct,
            "held_out_total": len(withheld),
        }
