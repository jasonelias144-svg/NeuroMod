"""Rank the original six circuit menus by the native coder's mean next-token log probability."""

import argparse
import json
from pathlib import Path

import torch
from neuromod2.circuit_coder import TASKS, circuit_menu, quantum_evidence
from neuromod2.growing_coder import LEX, load_coder
from train import SEEDS


@torch.no_grad()
def score(model, question, gates):
    text = "\n".join(
        gate + "(" + ", ".join(str(p) for p in pins) + ")" for gate, *pins in gates
    )
    known = model.tokens
    prefix = [known.get(t, 1) for t in LEX.findall(question)]
    tokens = [known.get(t, 1) for t in LEX.findall(text)]
    stream = [known["<PAD>"]] * 6 + prefix + tokens
    windows = torch.tensor(
        [stream[i - 6 : i] for i in range(len(stream) - len(tokens), len(stream))]
    )
    scores = model.coder(windows).log_softmax(1)
    return float(scores[range(len(tokens)), tokens].mean())


def run(database):
    torch.set_num_threads(1)
    results = []
    for seed in SEEDS:
        model = load_coder(database, seed, workshop=True)
        for name, (_, question, _) in TASKS.items():
            menu = sorted(circuit_menu(name), key=lambda c: json.dumps(c))
            row = {"seed": seed, "task": name, "candidates": menu}
            for variant, words in (("with_prompt", question), ("empty_prompt", "")):
                logits = [score(model, words, c) for c in menu]
                gates = menu[max(range(len(menu)), key=logits.__getitem__)]
                e = quantum_evidence(name, json.dumps(gates))
                row[variant] = {
                    "mean_logprob": logits,
                    "choice": gates,
                    "passed": e.outputs == e.targets,
                }
            results.append(row)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("database", type=Path)
    print(json.dumps(run(p.parse_args().database), indent=2))
