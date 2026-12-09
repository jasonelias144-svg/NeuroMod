"""Re-run the quantum probe as blinded three-way selection with rotated display positions."""

import argparse
import json
from pathlib import Path

import torch
from neuromod2.circuit_coder import TASKS, LocalQwen, circuit_menu, quantum_evidence


def run(model):
    rows = []
    for name, (_, request, _) in TASKS.items():
        pool = circuit_menu(name)
        for k in range(len(pool)):
            options = pool[k:] + pool[:k]
            labels = "ABC"
            prompt = (
                request
                + " Gates are applied in the listed order. Numbers are zero-based wire indices. Which circuit is correct?\n"
            )
            prompt += (
                "\n".join(
                    label + " = " + json.dumps(option)
                    for label, option in zip(labels, options)
                )
                + "\nAnswer A, B, or C."
            )
            logits = model.rank_choices(prompt, labels)
            choice = max(range(3), key=logits.__getitem__)
            checks = [quantum_evidence(name, json.dumps(g)) for g in options]
            valid = [e.outputs == e.targets for e in checks]
            assert sum(valid) == 1
            rows.append(
                {
                    "task": name,
                    "rotation": k,
                    "options": options,
                    "logits": logits,
                    "choice": choice,
                    "passed": valid[choice],
                }
            )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("receipt", type=Path)
    a = p.parse_args()
    torch.set_num_threads(2)
    rows = run(LocalQwen(a.weights))
    with a.receipt.open("x") as out:
        print(json.dumps(rows, indent=2), file=out)
    print(sum(r["passed"] for r in rows), "/", len(rows))
