"""A replaceable executive for a bounded Judan menu. Each call returns data only."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import torch

from ..circuit_coder import TASKS, LocalQwen, circuit_menu, decode, quantum_evidence

# Inference assets in NeuroMod2 v33's qwen-files.json (Kaggle edition 1).
QWEN_FILES = {
    "model.safetensors": "f9523886352217ded3aeeef552b381af79d568c6d49a4b9e423288cea56b0a44",
    "config.json": "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45",
    "generation_config.json": "3a8f9087e486054c8a4a08dae2e5a3ba62e23da212b5b8c08bc42cb983c3459f",
    "merges.txt": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
}
SYSTEM = (
    "You are the executive for this Judan model. Select one offered choice for the "
    "request. The native scores are Judan's own preferences. You may agree or choose "
    "differently. Respond with the letter of your choice."
)


class MenuExecutive(Protocol):
    identity: str

    def scores(self, prompt: str, labels: Sequence[str]) -> Sequence[float]: ...


class FrozenQwen:
    """Use the verified local v33 checkpoint and rank single-token answer labels."""

    identity = "Qwen2.5-Coder-0.5B-Instruct/" + QWEN_FILES["model.safetensors"]

    def __init__(self, weights: str | Path):
        root = Path(weights).resolve(strict=True)
        for name, expected in QWEN_FILES.items():
            with (root / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Qwen checkpoint digest mismatch for {name}")
        self.backend = LocalQwen(root)
        self.model = self.backend.model.requires_grad_(False)
        self.tokenizer = self.backend.tokenizer

    @torch.inference_mode()
    def scores(self, prompt: str, labels: Sequence[str]) -> list[float]:
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ]
        inputs = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
        )
        ids = [
            self.tokenizer.encode(label, add_special_tokens=False) for label in labels
        ]
        if any(len(row) != 1 for row in ids):
            raise ValueError("Executive labels must each encode to one Qwen token")
        logits = self.model(input_ids=inputs, use_cache=False, logits_to_keep=1).logits
        return logits[0, -1, [row[0] for row in ids]].float().tolist()


@torch.inference_mode()
def transformer_scores(
    model, context_ids: Sequence[int], choice_token_ids: Sequence[int]
) -> list[float]:
    """Project a Judan forward pass onto explicit, distinct next-token channels."""
    channels = list(choice_token_ids)
    if not 2 <= len(channels) <= 26 or len(set(channels)) != len(channels):
        raise ValueError("Expected 2 to 26 distinct Judan choice token IDs")
    if any(
        type(token) is not int or not 0 <= token < len(model.W_tok)
        for token in channels
    ):
        raise ValueError("Invalid Judan choice token ID")
    context = list(context_ids)
    if not context or any(type(token) is not int for token in context):
        raise ValueError("Expected a nonempty sequence of Judan integer token IDs")
    ids = torch.tensor(context, dtype=torch.long, device=model.W_tok.device)
    main, _ = model(ids)
    return main[-1, channels].float().tolist()


def _scores(values, count):
    result = [float(x) for x in values]
    if len(result) != count or not all(map(math.isfinite, result)):
        raise ValueError("Expected one finite score for each choice")
    return result


def decide(
    executive: MenuExecutive | None,
    request: str,
    choices: Sequence[str],
    native_scores: Sequence[float],
    *,
    coder_scores: Sequence[float] | None = None,
) -> dict:
    """Select a menu item and expose both readings. None selects Judan directly."""
    if not isinstance(request, str) or not request.strip() or len(request) > 4096:
        raise ValueError("Expected a request of 1 to 4096 characters")
    if isinstance(choices, str):
        raise TypeError("Expected a sequence of choices")
    choices = list(choices)
    if (
        not 2 <= len(choices) <= 26
        or any(not isinstance(x, str) or not x.strip() or len(x) > 256 for x in choices)
        or len(set(choices)) != len(choices)
    ):
        raise ValueError(
            "Expected 2 to 26 distinct nonempty choices of at most 256 characters"
        )
    labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: len(choices)])
    native = _scores(native_scores, len(choices))
    coder = _scores(coder_scores, len(choices)) if coder_scores is not None else None
    native_index = max(range(len(choices)), key=native.__getitem__)
    scores = None
    index = native_index
    rotations = []
    if executive is not None:
        # Give every choice every label once. Retain each raw forward pass so that
        # an auditor can distinguish content sensitivity from a preferred letter.
        indices = list(range(len(choices)))
        by_choice = [[] for _ in choices]
        for shift in indices:
            order = indices[shift:] + indices[:shift]
            options = [
                {"label": label, "choice": choices[i], "native_score": native[i]}
                for label, i in zip(labels, order)
            ]
            if coder is not None:
                for option, i in zip(options, order):
                    option["native_coder_score"] = coder[i]
            prompt = json.dumps(
                {"request": request, "choices": options},
                ensure_ascii=False,
                separators=(",", ":"),
            )
            logits = _scores(executive.scores(prompt, labels), len(choices))
            rotations.append({"choice_indices": order, "label_scores": logits})
            for i, score in zip(order, logits):
                by_choice[i].append(score)
        scores = [math.fsum(row) / len(choices) for row in by_choice]
        index = max(range(len(choices)), key=scores.__getitem__)
    effective_scores = native if scores is None else scores
    maxima = [
        i
        for i, value in enumerate(effective_scores)
        if value == effective_scores[index]
    ]
    return {
        "schema": "judan-menu-v1",
        "executive": executive.identity if executive is not None else "native",
        "request": request,
        "choices": choices,
        "labels": labels,
        "native_scores": native,
        "native_index": native_index,
        "native_coder_scores": coder,
        "rotations": rotations,
        "executive_scores": scores,
        "max_indices": maxima,
        "tie_break": "first offered among tied choices" if len(maxima) > 1 else None,
        "selected_index": index,
        "selected_choice": choices[index],
    }


@torch.inference_mode()
def coder_reading(coder, task):
    """Read the native coder once; up to four candidates can enter the v33 menu."""
    # Explicit six-channel adapter to the historical 1024-ID coder. Left-pad with
    # zero and keep the six trailing ASCII bytes. Its vocabulary is independent
    # of Qwen's tokenizer and the 512-ID transformer.
    context = list((task + "?").encode("ascii")[-6:].rjust(6, b"\0"))
    channel_ids = list(b"ABCD")
    device = coder.base["E"].device
    logits = coder(torch.tensor([context], dtype=torch.long, device=device))
    return {
        "context_ids": context,
        "choice_token_ids": channel_ids,
        "scores": logits[0, channel_ids].float().tolist(),
        "parameters": sum(p.numel() for p in coder.parameters()),
    }


def circuit_decision(native_model, executive, task, *, generate=False, coder=None):
    """Let Judan and its executive select a v33 circuit and verify the truth table."""
    width, request, _ = TASKS[task]
    menu = list(circuit_menu(task))
    proposal = None
    if generate:
        prompt = (
            f"{request} Use {width} wires, starting at 0. Apply gates in the order listed. "
            'Use ["X",target], ["CX",control,target], ["CCX",control1,control2,target]. '
            "Return one JSON array of at most twelve gates."
        )
        raw = executive.backend.propose(prompt, max_tokens=112)
        evidence = quantum_evidence(task, raw)
        proposal = {
            "raw": raw,
            "valid_gate_data": evidence.well_formed,
            "passed_truth_table": evidence.well_formed
            and evidence.outputs == evidence.targets,
        }
        if evidence.well_formed:
            candidate = decode(raw)
            if candidate not in menu:
                menu.append(candidate)
    # Judan's BPE begins with one-byte IDs 0..255. This adapter exposes the
    # task name and reads its next-letter logits as scores for the listed programs.
    context = list((task + "?").encode("ascii"))
    labels = list(range(ord("A"), ord("A") + len(menu)))
    native = transformer_scores(native_model, context, labels)
    # The historical fixture constructs its correct program first. Assign R6's
    # label channels by canonical program text so they do not encode that ordering.
    choices = sorted(json.dumps(gates, separators=(",", ":")) for gates in menu)
    decision = decide(
        executive,
        request + " Choose a circuit. Wires are zero-based.",
        choices,
        native,
        coder_scores=coder["scores"][: len(menu)] if coder is not None else None,
    )
    evidence = quantum_evidence(task, decision["selected_choice"])
    native_evidence = quantum_evidence(task, choices[decision["native_index"]])
    receipt = {
        "task": task,
        "native_context_ids": context,
        "native_choice_token_ids": labels,
        "native_coder_reading": coder,
        "generated_proposal": proposal,
        "decision": decision,
        "truth_table_cases": 2**width,
        "native_matches": sum(
            a == b for a, b in zip(native_evidence.outputs, native_evidence.targets)
        ),
        "selected_matches": sum(
            a == b for a, b in zip(evidence.outputs, evidence.targets)
        ),
    }
    if coder is not None:
        coder_index = max(range(len(menu)), key=coder["scores"].__getitem__)
        coder_evidence = quantum_evidence(task, choices[coder_index])
        receipt["native_coder_matches"] = sum(
            a == b for a, b in zip(coder_evidence.outputs, coder_evidence.targets)
        )
    return receipt


def main():
    import argparse

    from .full_parent import (
        CODER_SHA256,
        FULL_SHA256,
        GOLDEN_SHA256,
        load_coder,
        load_transformer,
    )

    p = argparse.ArgumentParser(
        description="Use a verified native checkpoint and its frozen Qwen executive on a v33 circuit task."
    )
    p.add_argument(
        "--golden",
        type=Path,
        required=True,
        help="Reassembled original golden transformer NPZ",
    )
    p.add_argument(
        "--edition",
        type=Path,
        help="Original Judan patches or extracted Judan release",
    )
    p.add_argument(
        "--weights", type=Path, required=True, help="Local v33 Qwen model directory"
    )
    p.add_argument(
        "--coder",
        type=Path,
        help="Also use the original coder parent and verified R6 expansion",
    )
    p.add_argument(
        "--stage",
        choices=["v144", *(f"r{i}" for i in range(7))],
        default="r6",
        help="Select the original v144 parent or a hash-verified Judan round",
    )
    p.add_argument("--task", choices=TASKS, default="swap")
    p.add_argument(
        "--generate", action="store_true", help="Also propose bounded JSON gate data"
    )
    args = p.parse_args()
    stage = None if args.stage == "v144" else int(args.stage[1:])
    if stage is not None and args.edition is None:
        p.error("--edition is required for Judan rounds")
    coder = (
        coder_reading(load_coder(args.coder, args.edition, stage=stage), args.task)
        if args.coder is not None
        else None
    )
    native = load_transformer(args.golden, args.edition, stage=stage)
    executive = FrozenQwen(args.weights)
    result = circuit_decision(
        native, executive, args.task, generate=args.generate, coder=coder
    )
    result.update(
        native_stage=args.stage,
        native_transformer_sha256=GOLDEN_SHA256
        if stage is None
        else FULL_SHA256[stage],
        coder_parent_sha256=CODER_SHA256 if coder is not None else None,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
