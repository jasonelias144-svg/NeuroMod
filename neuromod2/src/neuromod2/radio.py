"""A factored two-token signaling game with separate sender and listener policies."""

from __future__ import annotations

import json
from collections.abc import Callable
from importlib.resources import files

import torch
from torch import nn

Message = tuple[int, int]
Channel = Callable[[Message], Message]


class Lexicon(nn.Module):
    """One small replaceable occupant mapping a symbol to another symbol."""

    def __init__(self, inputs, outputs, rng):
        super().__init__()
        self.logits = nn.Parameter(torch.randn(inputs, outputs, generator=rng) * 0.1)

    def forward(self, indices):
        return self.logits[indices]

    def predict(self, features):
        (index,) = features
        if type(index) is not int or not 0 <= index < self.logits.shape[0]:
            raise ValueError("symbol outside lexicon")
        return int(self.logits[index].argmax())

    def sample(self, indices, rng):
        probabilities = self(indices).softmax(-1)
        # Both roles keep trying alternatives even after their convention settles.
        probabilities = 0.90 * probabilities + 0.10 / probabilities.shape[-1]
        picked = torch.multinomial(probabilities, 1, generator=rng)
        return picked[:, 0], probabilities.gather(1, picked)[:, 0].log()


class RadioPair(nn.Module):
    def __init__(self, seed=7):
        super().__init__()
        rng = torch.Generator().manual_seed(seed)
        self.speakers = nn.ModuleList(Lexicon(n, 6, rng) for n in (4, 2))
        self.listeners = nn.ModuleList(Lexicon(6, n, rng) for n in (4, 2))

    def send(self, meaning: Message) -> Message:
        a, b = meaning
        return self.speakers[0].predict([a]), self.speakers[1].predict([b])

    def hear(self, received: Message) -> Message:
        a, b = received
        return self.listeners[0].predict([a]), self.listeners[1].predict([b])

    def practice(self, tasks, channel: Channel, *, seed=7, reawaken=False):
        """One optimizer per practice session. The only teaching signal is joint success."""
        if reawaken:
            # Caller requests exploration after observing a loss of coordination.
            with torch.no_grad():
                for weight in self.parameters():
                    weight.mul_(0.15)
        rng = torch.Generator().manual_seed(seed)
        optimizer = torch.optim.Adam(self.parameters(), lr=0.14)
        for batch in tasks:
            meanings = torch.tensor(batch, dtype=torch.long)
            if (
                meanings.ndim != 2
                or meanings.shape[0] == 0
                or meanings.shape[1] != 2
                or not (
                    (meanings >= 0).all()
                    and (meanings[:, 0] < 4).all()
                    and (meanings[:, 1] < 2).all()
                )
            ):
                raise ValueError("batch requires category and mode pairs in range")
            sent = [
                slot.sample(meanings[:, i], rng) for i, slot in enumerate(self.speakers)
            ]
            received = torch.tensor(
                [
                    channel(pair)
                    for pair in zip(sent[0][0].tolist(), sent[1][0].tolist())
                ],
                dtype=torch.long,
            )
            if (
                received.shape != meanings.shape
                or not ((received >= 0) & (received < 6)).all()
            ):
                raise ValueError("channel must return two tokens in range")
            decoded = [
                slot.sample(received[:, i], rng)
                for i, slot in enumerate(self.listeners)
            ]
            guesses = torch.stack([item[0] for item in decoded], dim=1)
            reward = (guesses == meanings).all(dim=1).float()
            credit = reward - reward.mean()
            log_prob = sum(item[1] for item in sent + decoded)
            loss = -(credit * log_prob).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    def export(self):
        return {
            "format": "neuromod2.radio.v2",
            "weights": {
                key: t.detach().tolist() for key, t in self.state_dict().items()
            },
        }

    @classmethod
    def from_memory(cls, memory):
        data = memory.get("radio", "pair")
        if data is None:
            data = json.loads(files("neuromod2").joinpath("radio.json").read_text())
        return cls.restore(data)

    @classmethod
    def restore(cls, data):
        if data["format"] != "neuromod2.radio.v2":
            raise ValueError("unexpected radio format")
        instance = cls()
        tensors = {
            k: torch.tensor(v, dtype=torch.float32) for k, v in data["weights"].items()
        }
        if not all(t.isfinite().all() for t in tensors.values()):
            raise ValueError("nonfinite radio checkpoint")
        instance.load_state_dict(tensors)
        return instance.eval()
