import argparse
import json
from importlib.resources import files
from pathlib import Path

import numpy as np

from . import BinaryNeuron, Memory, __version__
from . import radio_cli
from .sequence import AdaptiveTable, ContextMemory


def main(argv=None):
    parser = argparse.ArgumentParser(prog="neuromod2")
    parser.add_argument(
        "--version", action="version", version=f"NeuroMod2 {__version__}"
    )
    sub = parser.add_subparsers(dest="action", required=True)
    train = sub.add_parser(
        "train", help="train and evaluate the four-parameter sign learner"
    )
    train.add_argument("database")
    train.add_argument("--seed", type=int, default=7)
    pred = sub.add_parser("predict")
    pred.add_argument("database")
    pred.add_argument("observation", nargs=3, type=float)
    recall = sub.add_parser("recall")
    recall.add_argument("database")
    recall.add_argument("query")
    sequence = sub.add_parser(
        "sequence", help="play symbols through the trained reversed-rule executive"
    )
    sequence.add_argument("symbols", nargs="+", choices=list("12ABCXYZ"))
    sequence.add_argument("--checkpoint", type=Path)
    from . import studio_cli

    studio_cli.commands(sub)
    radio_cli.add_commands(sub)
    args = parser.parse_args(argv)
    if args.action == "instrument":
        print(json.dumps(studio_cli.play(args)))
        return
    if args.action in ("signal", "tune"):
        print(json.dumps(radio_cli.run(args)))
        return
    if args.action == "sequence":
        source = args.checkpoint or files("neuromod2").joinpath("executive.json")
        executive = AdaptiveTable.restore(
            json.loads(source.read_text(encoding="utf-8"))
        )
        memory = ContextMemory(("12", "ABC"))
        print(
            json.dumps(
                [executive.predict(memory.observe(symbol)) for symbol in args.symbols]
            )
        )
        return
    with Memory(args.database) as memory:
        if args.action == "train":
            try:
                model = memory.load("sign")
            except KeyError:
                model = BinaryNeuron()
            train_seed, test_seed = np.random.SeedSequence(args.seed).spawn(2)

            def observations(seed, count):
                samples = np.random.default_rng(seed).uniform(-1, 1, (count, 3))
                samples[:, 0] = np.where(samples[:, 0] >= 0, 1, -1)
                return samples

            for x in observations(train_seed, 64):
                model.learn(x, int(x[0] > 0))
            held_out = observations(test_seed, 32)
            correct = sum(model.predict(x) == int(x[0] > 0) for x in held_out)
            result = {
                "seed": args.seed,
                "correct": int(correct),
                "total": len(held_out),
            }
            memory.save("sign", model)
            memory.remember(
                "sign training evaluation", result, verified=correct == len(held_out)
            )
        elif args.action == "predict":
            result = memory.load("sign").predict(args.observation)
        else:
            result = memory.recall(args.query)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
