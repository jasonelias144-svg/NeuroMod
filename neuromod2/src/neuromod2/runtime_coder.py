"""A continuing resident with a learned four-reading circuit repair selector."""

import sqlite3
from contextlib import closing
from pathlib import Path

import torch
from torch import nn

from .growing_coder import GrowingCoder, restore, state
from .study_coder import StudyCoder

REPAIRS = ("keep", "invert", "xor_a", "xor_b")


class RuntimeCoder(StudyCoder):
    def __init__(self, coder, tokens):
        super().__init__(coder, tokens)
        self.repair = nn.Linear(4, len(REPAIRS))
        nn.init.zeros_(self.repair.weight)
        nn.init.zeros_(self.repair.bias)

    @classmethod
    def from_study(cls, previous):
        learner = cls.continue_from(previous, 896)
        learner.polarity.load_state_dict(previous.polarity.state_dict())
        return learner

    @staticmethod
    def differences(observed, requested):
        if (
            len(observed) != 4
            or len(requested) != 4
            or any(v not in (0, 1) for v in (*observed, *requested))
        ):
            raise ValueError("Both truth tables must have four binary readings.")
        return torch.tensor([float(a != b) for a, b in zip(observed, requested)])

    @torch.no_grad()
    def select_repair(self, observed, requested):
        x = self.differences(observed, requested)
        return REPAIRS[int(self.repair(x).argmax())]

    @torch.no_grad()
    def learn_repairs(self, examples):
        x = torch.stack([self.differences(a, b) for a, b, _ in examples]).double()
        x = torch.cat([x, torch.ones(len(x), 1, dtype=x.dtype)], dim=1)
        y = torch.nn.functional.one_hot(
            torch.tensor([REPAIRS.index(action) for _, _, action in examples]),
            len(REPAIRS),
        ).double()
        fit = torch.linalg.lstsq(x, y, driver="gelsd").solution.float()
        self.repair.weight.copy_(fit[:-1].T)
        self.repair.bias.copy_(fit[-1])


def load_runtime_coder(database, seed=7, *, after=True):
    uri = Path(database).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        vocab = state(db, seed, "dojo.coder")["vocabulary"]
        data = state(db, seed, "runtime.coder")
        model = RuntimeCoder(
            GrowingCoder(len(vocab), data["width"]), {v: i for i, v in enumerate(vocab)}
        )
        restore(db, model, data["tensors"])
        if after:
            restore(db, model.repair, state(db, seed, "bench.repair")["tensors"])
    return model.eval()
