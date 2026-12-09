"""A coding-studio resident with a trainable rule for recording workshop results."""

import sqlite3
from contextlib import closing
from pathlib import Path

import torch
from torch import nn

from .bridge_coder import BridgeCoder
from .growing_coder import GrowingCoder, restore, state


class StudioCoder(BridgeCoder):
    def __init__(self, coder, tokens):
        super().__init__(coder, tokens)
        self.memory_gate = nn.Linear(3, 1)
        with torch.no_grad():
            # Before feedback, the newest observation replaces the previous one.
            self.memory_gate.weight.zero_()
            self.memory_gate.bias.fill_(0.5)

    @classmethod
    @torch.no_grad()
    def from_bridge(cls, prior):
        width = prior.coder.input.out_features
        model = cls.continue_from(prior, 1088)
        model.readout.weight[:, width:].zero_()
        for name in ("polarity", "repair", "release_gate", "decoders"):
            getattr(model, name).load_state_dict(getattr(prior, name).state_dict())
        return model

    @torch.no_grad()
    def remember(self, matches_request, authorized, newer):
        x = self.memory_gate.weight.new_tensor([matches_request, authorized, newer])
        return self.memory_gate(x).item() > 0

    def teach_memory(self, feedback):
        x = self.memory_gate.weight.new_tensor([row[:3] for row in feedback])
        y = x.new_tensor([row[3] for row in feedback])
        optimizer = torch.optim.SGD(self.memory_gate.parameters(), lr=0.8)
        for _ in range(160):
            optimizer.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(
                self.memory_gate(x).flatten(), y
            )
            loss.backward()
            optimizer.step()


def load_studio(database, seed=7, *, after=True):
    uri = Path(database).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        vocab = state(db, seed, "dojo.coder")["vocabulary"]
        data = state(db, seed, "studio.coder")
        model = StudioCoder(
            GrowingCoder(len(vocab), data["width"]), {v: i for i, v in enumerate(vocab)}
        )
        restore(db, model, data["tensors"])
        if after:
            restore(db, model.memory_gate, state(db, seed, "bench.memory")["tensors"])
    return model.eval()
