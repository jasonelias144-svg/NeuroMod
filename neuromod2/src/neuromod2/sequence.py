"""Two forms of working memory for delayed choices and hierarchical rules."""

import json
import math

import torch
from torch import nn


class CueAttention(nn.Module):
    """Learn which cue position predicts success from binary terminal feedback."""

    def __init__(self, positions: int):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(positions))
        self.direction = nn.Parameter(torch.ones(()))

    def forward(self, cues):
        present = cues != 0
        if not present.any(dim=-1).all():
            raise ValueError("each trial requires an observed cue")
        weights = (
            self.logits.expand_as(cues).masked_fill(~present, -torch.inf).softmax(-1)
        )
        return (weights * cues).sum(-1) * self.direction

    def fit_returns(self, observations, actions, rewards, epochs=45):
        # With two arms, failure of one identifies the other. No secret cue input.
        targets = torch.where(rewards > 0, actions, 1 - actions).float()
        optimizer = torch.optim.Adam(self.parameters(), lr=0.15)
        for _ in range(epochs):
            loss = nn.functional.binary_cross_entropy_with_logits(
                self(observations), targets
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


class ContextMemory:
    """Retain the most recent symbol in each declared scale."""

    def __init__(self, alphabets: tuple[str, ...]):
        self.alphabets = alphabets
        self.slots = [""] * len(alphabets)

    def observe(self, symbol):
        for index, alphabet in enumerate(self.alphabets):
            if symbol in alphabet:
                self.slots[index] = symbol
                self.slots[index + 1 :] = [""] * (len(self.slots) - index - 1)
                break
        return tuple(self.slots) + (symbol,)


class AdaptiveTable(nn.Module):
    """Grow one scalar logit per observed context; evict least used at a hard cap."""

    def __init__(self, capacity=128):
        super().__init__()
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.cells = nn.ParameterDict()
        self.usage = {}

    @staticmethod
    def _key(context):
        # UTF-8 tuple encoding avoids both key collisions and ParameterDict dots.
        return json.dumps(tuple(context), ensure_ascii=False).encode().hex()

    def predict(self, context):
        key = self._key(context)
        return int(key in self.cells and self.cells[key].item() > 0)

    def prune(self, count=1):
        if count < 0:
            raise ValueError("count must be nonnegative")
        for key in sorted(self.usage, key=self.usage.get)[:count]:
            del self.cells[key]
            del self.usage[key]

    def learn(self, context, chosen, reward):
        key = self._key(context)
        if key not in self.cells:
            if len(self.cells) == self.capacity:
                self.prune()
            self.cells[key] = nn.Parameter(torch.zeros(()))
            self.usage[key] = 0
        self.usage[key] += 1
        target = chosen if reward > 0 else 1 - chosen
        cell = self.cells[key]
        loss = nn.functional.binary_cross_entropy_with_logits(
            cell, cell.new_tensor(float(target))
        )
        (gradient,) = torch.autograd.grad(loss, cell)
        with torch.no_grad():
            cell.add_(gradient, alpha=-1.0)

    def export(self):
        return {
            "format": "neuromod2.context-logits.v1",
            "capacity": self.capacity,
            "cells": [
                {
                    "context": json.loads(bytes.fromhex(key)),
                    "logit": cell.item(),
                    "observations": self.usage[key],
                }
                for key, cell in self.cells.items()
            ],
        }

    @classmethod
    def restore(cls, data):
        if data["format"] != "neuromod2.context-logits.v1":
            raise ValueError("unrecognized executive checkpoint")
        model = cls(data["capacity"])
        if len(data["cells"]) > model.capacity:
            raise ValueError("checkpoint exceeds capacity")
        for row in data["cells"]:
            key = model._key(row["context"])
            value, count = row["logit"], row["observations"]
            if (
                key in model.cells
                or not math.isfinite(value)
                or not isinstance(count, int)
                or count < 1
            ):
                raise ValueError("invalid checkpoint cell")
            model.cells[key] = nn.Parameter(torch.tensor(value, dtype=torch.float32))
            model.usage[key] = count
        return model
