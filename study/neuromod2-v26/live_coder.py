"""Generate bounded circuit proposals with local Qwen and retain both attempts."""

import argparse
import json
from pathlib import Path

import torch
from neuromod2.circuit_coder import TASKS, LocalQwen, quantum_evidence

REVISION = "qwen-lm/qwen2.5-coder/transformers/0.5b-instruct/1"


def prompt(name):
    width, job, _ = TASKS[name]
    return (
        f"Use {width} wires numbered from 0. Gates apply left to right. "
        'Gate syntax: ["X",target], ["CX",control,target], ["CCX",control1,control2,target]. '
        'For example, a circuit flipping wire 0 is [["X",0]]. '
        + job
        + " Return only the JSON list of gates."
    )


def generate(weights):
    import transformers

    torch.set_num_threads(2)
    backend = LocalQwen(weights)
    records = []
    for name in TASKS:
        attempts = []
        question = prompt(name)
        for _ in range(2):
            answer = backend.propose(question)
            e = quantum_evidence(name, answer)
            good = e.well_formed and e.outputs == e.targets
            attempts.append(
                {
                    "prompt": question,
                    "response": answer,
                    "formed": e.well_formed,
                    "passed": good,
                    "matches": sum(x == y for x, y in zip(e.outputs, e.targets)),
                    "cases": len(e.targets),
                }
            )
            if good:
                break
            reason = (
                "The output did not parse as a circuit."
                if not e.well_formed
                else "The output failed the full truth table."
            )
            question = (
                prompt(name)
                + " "
                + reason
                + " Previous answer: "
                + answer
                + " Revise it."
            )
        records.append({"name": name, "attempts": attempts})
    return {
        "revision": REVISION,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "parameters": sum(p.numel() for p in backend.model.parameters()),
        "layers": backend.model.config.num_hidden_layers,
        "width": backend.model.config.hidden_size,
        "tuned_parameters": 0,
        "dtype": str(backend.model.dtype),
        "tasks": records,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("receipt", type=Path)
    args = p.parse_args()
    receipt = generate(args.weights)
    with args.receipt.open("x") as f:
        print(json.dumps(receipt, indent=2), file=f)
    for row in receipt["tasks"]:
        print(row["name"], [a["passed"] for a in row["attempts"]])
