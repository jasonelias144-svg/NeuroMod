"""Continue a resident's coder and teach a local decision about dependent work."""

import sqlite3
from contextlib import closing
from pathlib import Path

import torch
from torch import nn

from .growing_coder import GrowingCoder, restore, state
from .runtime_coder import RuntimeCoder


class RepoCoder(RuntimeCoder):
    def __init__(self, coder, tokens):
        super().__init__(coder, tokens)
        self.release_gate = nn.Linear(2, 1)
        with torch.no_grad():
            # The entry policy trusts each station's local test independently.
            self.release_gate.weight.copy_(torch.tensor([[1.0, 0.0]]))
            self.release_gate.bias.fill_(-0.5)

    @classmethod
    @torch.no_grad()
    def from_runtime(cls, previous):
        width = previous.coder.input.out_features
        model = cls.continue_from(previous, 960)
        model.readout.weight[:, width:].zero_()
        model.polarity.load_state_dict(previous.polarity.state_dict())
        model.repair.load_state_dict(previous.repair.state_dict())
        return model

    @torch.no_grad()
    def allows(self, local_pass, prerequisites_pass):
        x = self.release_gate.weight.new_tensor([local_pass, prerequisites_pass])
        return self.release_gate(x).item() > 0.0

    def teach_release(self, examples):
        """Fit the release decision to observations from paired workshop trials."""
        x = self.release_gate.weight.new_tensor([r[:2] for r in examples])
        y = x.new_tensor([r[2] for r in examples])
        optimizer = torch.optim.SGD(self.release_gate.parameters(), lr=0.8)
        for _ in range(80):
            optimizer.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(
                self.release_gate(x).flatten(), y
            )
            loss.backward()
            optimizer.step()


def load_repo_coder(database, seed=7, *, after=True):
    uri = Path(database).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        vocab = state(db, seed, "dojo.coder")["vocabulary"]
        data = state(db, seed, "repo.coder")
        model = RepoCoder(
            GrowingCoder(len(vocab), data["width"]), {v: i for i, v in enumerate(vocab)}
        )
        restore(db, model, data["tensors"])
        if after:
            restore(db, model.release_gate, state(db, seed, "bench.release")["tensors"])
    return model.eval()
