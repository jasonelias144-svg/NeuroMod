"""Continue a studio resident with a learned order for testing four switch settings."""

import sqlite3
from contextlib import closing
from pathlib import Path

import torch
from torch import nn

from .bridge_coder import DESKS
from .growing_coder import GrowingCoder, restore, state
from .studio_coder import StudioCoder


class PortableCoder(StudioCoder):
    def __init__(self, coder, tokens):
        super().__init__(coder, tokens)
        self.priority = nn.Embedding(len(DESKS), 4)
        with torch.no_grad():
            self.priority.weight.zero_()

    @classmethod
    @torch.no_grad()
    def from_studio(cls, prior):
        width = prior.coder.input.out_features
        model = cls.continue_from(prior, 1152)
        model.readout.weight[:, width:].zero_()
        for name in ("polarity", "repair", "release_gate", "decoders", "memory_gate"):
            getattr(model, name).load_state_dict(getattr(prior, name).state_dict())
        return model

    @torch.no_grad()
    def probe_order(self, desk):
        scores = self.priority.weight[DESKS.index(desk)]
        return torch.argsort(scores, descending=True, stable=True).tolist()

    def teach_order(self, failures):
        """Fit the observed location of disagreements independently for each desk."""
        desks = torch.tensor(
            [DESKS.index(desk) for desk, _ in failures],
            device=self.priority.weight.device,
        )
        switch = torch.tensor([index for _, index in failures], device=desks.device)
        opt = torch.optim.SGD(self.priority.parameters(), lr=1)
        for _ in range(48):
            opt.zero_grad()
            nn.functional.cross_entropy(self.priority(desks), switch).backward()
            opt.step()


def load_portable(database, seed=7, *, after=True):
    with closing(
        sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        vocab = state(db, seed, "dojo.coder")["vocabulary"]
        data = state(db, seed, "portable.coder")
        model = PortableCoder(
            GrowingCoder(len(vocab), data["width"]), {v: i for i, v in enumerate(vocab)}
        )
        restore(db, model, data["tensors"])
        if after:
            restore(db, model.priority, state(db, seed, "bench.probes")["tensors"])
    return model.eval()
