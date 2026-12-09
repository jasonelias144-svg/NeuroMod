"""Continue a resident's growing coder and learn two local output conventions."""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import torch
from torch import nn

from .growing_coder import GrowingCoder, WorkshopCoder, restore, state

CONVENTIONS = ("dawn", "dusk")


class StudyCoder(WorkshopCoder):
    def __init__(self, coder, tokens):
        super().__init__(coder, tokens)
        self.polarity = nn.Linear(2, 1, bias=False)
        nn.init.zeros_(self.polarity.weight)

    @classmethod
    @torch.no_grad()
    def continue_from(cls, previous, width=832):
        old_width = previous.coder.input.out_features
        previous.coder.widen(width)
        learner = cls(previous.coder, previous.tokens)
        learner.readout.weight[:, :old_width].copy_(previous.readout.weight)
        learner.readout.bias.copy_(previous.readout.bias)
        return learner

    def complement(self, name):
        return bool(self.polarity.weight[0, CONVENTIONS.index(name)].item() > 0)

    @torch.no_grad()
    def learn_convention(self, name, complement):
        # One-hot inputs make the least-squares solution the signed label itself.
        self.polarity.weight[0, CONVENTIONS.index(name)] = 1 if complement else -1


def load_study_coder(database, seed=7, *, after=True):
    with closing(
        sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        vocab = state(db, seed, "dojo.coder")["vocabulary"]
        data = state(db, seed, "textbook.coder")
        model = StudyCoder(
            GrowingCoder(len(vocab), data["width"]), {v: i for i, v in enumerate(vocab)}
        )
        restore(db, model, data["tensors"])
        if after:
            restore(db, model.polarity, state(db, seed, "commission.coder")["polarity"])
    return model.eval()


def seal(commission):
    return hashlib.sha256(
        json.dumps(
            commission, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def open_commission(commission, digest, evaluator):
    if seal(commission) != digest:
        raise ValueError("Commission changed after sealing")
    return evaluator(commission)
