"""A local Qwen proposal backend and an exhaustive small reversible-circuit evaluator."""

import json
import re
from itertools import product
from pathlib import Path

from .command import Evidence


def decode(text):
    text = text.strip()
    block = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if block:
        text = block[1]
    gates = json.loads(text)
    if not isinstance(gates, list) or len(gates) > 12:
        raise ValueError("Expected at most twelve gates")
    return gates


def reversible_outputs(gates, width):
    if type(width) is not int or width not in (2, 3):
        raise ValueError("This evaluator supports two or three wires")
    for g in gates:
        if not isinstance(g, list) or not g or not isinstance(g[0], str):
            raise ValueError("Invalid gate")
        n = {"X": 1, "CX": 2, "CCX": 3}.get(g[0])
        pins = g[1:]
        if (
            n is None
            or len(pins) != n
            or any(type(x) is not int or not 0 <= x < width for x in pins)
            or len(set(pins)) != n
        ):
            raise ValueError("Unknown gate or invalid pins")
    outputs = []
    for word in product((0, 1), repeat=width):
        state = list(word)
        for _, *pins in gates:
            if all(state[i] for i in pins[:-1]):
                state[pins[-1]] ^= 1
        outputs.append(tuple(state))
    return tuple(outputs)


TASKS = {
    "flip": (2, "Flip wire 1. Preserve wire 0.", lambda a, b: (a, b ^ 1)),
    "copy_xor": (
        2,
        "XOR wire 0 into wire 1. Preserve wire 0.",
        lambda a, b: (a, b ^ a),
    ),
    "swap": (2, "Swap wires 0 and 1 using CX gates.", lambda a, b: (b, a)),
    "parity": (
        3,
        "XOR the parity of wires 0 and 1 into wire 2. Preserve wires 0 and 1.",
        lambda a, b, c: (a, b, c ^ a ^ b),
    ),
    "majority": (
        3,
        "Toggle wire 2 exactly when wires 0 and 1 both equal 1. Preserve the two controls.",
        lambda a, b, c: (a, b, c ^ (a & b)),
    ),
    "swap_ends": (
        3,
        "Swap wires 0 and 2. Restore wire 1 for every input.",
        lambda a, b, c: (c, b, a),
    ),
}


def quantum_evidence(name, text):
    width, _, target = TASKS[name]
    targets = tuple(target(*w) for w in product((0, 1), repeat=width))
    try:
        gates = decode(text)
        return Evidence(True, reversible_outputs(gates, width), targets, len(gates))
    except (ValueError, TypeError):
        return Evidence(False, (None,) * len(targets), targets)


class LocalQwen:
    def __init__(self, path):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        path = Path(path).resolve(strict=True)
        self.tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, trust_remote_code=False
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, trust_remote_code=False, torch_dtype="auto"
        ).eval()

    def propose(self, prompt, max_tokens=112):
        import torch

        messages = [
            {
                "role": "system",
                "content": "You design small circuits. Answer with exactly one JSON array, without explanations.",
            },
            {"role": "user", "content": prompt},
        ]
        rendered = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(rendered, return_tensors="pt")
        with torch.inference_mode():
            ids = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        return self.tokenizer.decode(
            ids[0, inputs.input_ids.shape[1] :], skip_special_tokens=True
        )

    def rank_choices(self, prompt, labels):
        """Score complete, single-token choice labels at the first assistant position."""
        import torch

        messages = [
            {
                "role": "system",
                "content": "Select the circuit that meets the request. Answer with one letter.",
            },
            {"role": "user", "content": prompt},
        ]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        ids = [
            self.tokenizer.encode(label, add_special_tokens=False) for label in labels
        ]
        if any(len(row) != 1 for row in ids):
            raise ValueError("Each choice label must be a single token")
        inputs = self.tokenizer(text, return_tensors="pt")
        with torch.inference_mode():
            scores = (
                self.model(**inputs)
                .logits[0, -1, [row[0] for row in ids]]
                .float()
                .tolist()
            )
        return scores


def circuit_menu(name):
    """Fixed candidate circuits; the three display rotations control for answer position."""
    simple = {
        "flip": [["X", 1]],
        "copy_xor": [["CX", 0, 1]],
        "swap": [["CX", 0, 1], ["CX", 1, 0], ["CX", 0, 1]],
        "parity": [["CX", 0, 2], ["CX", 1, 2]],
        "majority": [["CCX", 0, 1, 2]],
        "swap_ends": [["CX", 0, 2], ["CX", 2, 0], ["CX", 0, 2]],
    }
    width = TASKS[name][0]
    return [simple[name], [["X", 0]], [["CX", 1, 0]] if width == 2 else [["CX", 2, 1]]]
