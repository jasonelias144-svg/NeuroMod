"""A continuing resident that learns how each sending desk orders its four readings."""

import sqlite3
from contextlib import closing
from itertools import permutations
from pathlib import Path

import torch
from torch import nn

from .growing_coder import GrowingCoder, restore, state
from .repo_coder import RepoCoder

DESKS = ("gallery", "garden", "observatory")


class BridgeCoder(RepoCoder):
    def __init__(self, coder, tokens):
        super().__init__(coder, tokens)
        self.decoders = nn.ModuleDict({d: nn.Linear(4, 4, bias=False) for d in DESKS})
        with torch.no_grad():
            for adapter in self.decoders.values():
                adapter.weight.copy_(torch.eye(4))

    @classmethod
    @torch.no_grad()
    def from_repo(cls, previous):
        width = previous.coder.input.out_features
        learner = cls.continue_from(previous, 1024)
        learner.readout.weight[:, width:].zero_()
        learner.polarity.load_state_dict(previous.polarity.state_dict())
        learner.repair.load_state_dict(previous.repair.state_dict())
        learner.release_gate.load_state_dict(previous.release_gate.state_dict())
        return learner

    @staticmethod
    def _reading(bits):
        if len(bits) != 4 or any(v not in (0, 1) for v in bits):
            raise ValueError("Expected four binary readings")
        return list(bits)

    @torch.no_grad()
    def calibrate(self, desk, pairs):
        """Accept a new mapping only when every calibration pair identifies it uniquely."""
        rows = [
            (self._reading(raw), self._reading(reference)) for raw, reference in pairs
        ]
        matches = [
            perm
            for perm in permutations(range(4))
            if all([raw[i] for i in perm] == target for raw, target in rows)
        ]
        if len(matches) != 1:
            return False
        weight = self.decoders[desk].weight
        weight.copy_(
            torch.eye(4, device=weight.device, dtype=weight.dtype)[list(matches[0])]
        )
        return True

    @torch.no_grad()
    def decode(self, desk, received):
        weight = self.decoders[desk].weight
        bits = weight.new_tensor(self._reading(received))
        return self.decoders[desk](bits).to(torch.int).tolist()


def load_bridge_coder(database, seed=7, *, after=True):
    uri = Path(database).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        vocab = state(db, seed, "dojo.coder")["vocabulary"]
        data = state(db, seed, "bridge.coder")
        model = BridgeCoder(
            GrowingCoder(len(vocab), data["width"]), {v: i for i, v in enumerate(vocab)}
        )
        restore(db, model, data["tensors"])
        if after:
            restore(db, model.decoders, state(db, seed, "bench.translation")["tensors"])
    return model.eval()
