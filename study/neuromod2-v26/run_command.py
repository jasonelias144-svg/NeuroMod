"""Use the active NeuroMod director and frozen Qwen weights on a reversible circuit task."""

import argparse
import json
from pathlib import Path

import torch
from live_coder import prompt
from neuromod2.circuit_coder import TASKS, LocalQwen, circuit_menu, quantum_evidence
from neuromod2.storage import Memory

HERE = Path(__file__).resolve().parent


def main():
    from load_models import load

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--weights", type=Path, default=HERE / "weights/Qwen2.5-Coder-0.5B-Instruct"
    )
    p.add_argument("--database", type=Path, default=HERE / "model.sqlite")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--task", choices=TASKS, default="swap")
    p.add_argument("--mode", choices=("generate", "select"), default="generate")
    args = p.parse_args()
    torch.set_num_threads(2)
    coder = LocalQwen(args.weights)
    policy = load("bench.grown", args.seed, args.database)
    with Memory(":memory:") as memory:
        executive = policy.director.executive(memory)
        question = prompt(args.task)
        for attempt in range(1, 3):
            if args.mode == "generate":
                response = coder.propose(question)
            else:
                choices = circuit_menu(args.task)
                # Rotate so that the candidate presentation doesn't always start with a solution.
                k = args.seed % len(choices)
                choices = choices[k:] + choices[:k]
                menu = "\n".join(
                    s + " = " + json.dumps(v) for s, v in zip("ABC", choices)
                )
                scores = coder.rank_choices(
                    TASKS[args.task][1] + "\n" + menu + "\nAnswer A, B or C.", "ABC"
                )
                response = json.dumps(choices[max(range(3), key=scores.__getitem__)])
            e = quantum_evidence(args.task, response)
            accepted, route = policy.dispatch(e, executive, context="reversible")
            print(
                json.dumps(
                    {
                        "attempt": attempt,
                        "response": response,
                        "well_formed": e.well_formed,
                        "basis_inputs": len(e.targets),
                        "accepted": accepted,
                        "route": route,
                    }
                )
            )
            if accepted or args.mode == "select":
                break
            reason = (
                "The output did not parse as a circuit."
                if not e.well_formed
                else "The output failed the full truth table."
            )
            question = (
                prompt(args.task)
                + " "
                + reason
                + " Previous answer: "
                + response
                + " Revise it."
            )


if __name__ == "__main__":
    main()
