"""Learn four-note subjects and recognize their returns in interleaved, labelled scores."""

from collections import deque
from dataclasses import dataclass
from typing import Iterable

import torch
from torch import nn


@dataclass(frozen=True)
class MotifHit:
    voice: str
    name: str
    pitches: tuple[int, ...]
    frame: int


class MotifEar(nn.Module):
    """One specialist per demonstrated contour. A stream keeps four pitches per voice."""

    def __init__(self, state=None):
        super().__init__()
        self.subjects = nn.ParameterDict()
        if state is not None:
            for name, values in state["subjects"].items():
                self._add(name, torch.tensor(values, dtype=torch.float64))

    def _add(self, name, center):
        if center.shape != (3,) or not torch.isfinite(center).all():
            raise ValueError("Each prototype must contain three finite intervals")
        if name in self.subjects:
            raise ValueError(
                "An existing subject cannot be overwritten by a new lesson"
            )
        self.subjects[name] = nn.Parameter(center.detach().clone())

    def learn(self, name, phrases):
        notes = torch.as_tensor(phrases, dtype=torch.float64)
        if notes.ndim != 2 or notes.shape[1] != 4 or notes.shape[0] < 2:
            raise ValueError("Supply at least two four-note demonstrations")
        intervals = notes.diff(dim=1)
        center = intervals.mean(dim=0)
        if not torch.allclose(
            intervals, center.expand_as(intervals), atol=0.25, rtol=0
        ):
            raise ValueError("Demonstrations disagree about the contour")
        self._add(name, center)

    def forward(self, intervals):
        if not self.subjects:
            raise ValueError("No learned subjects")
        return (
            (intervals.unsqueeze(-2) - torch.stack(list(self.subjects.values())))
            .square()
            .sum(dim=-1)
        )

    @torch.no_grad()
    def listen(self, frames: Iterable, *, separate=True):
        memory = {}
        for i, (voice, pitch) in enumerate(frames):
            if not isinstance(pitch, int) or not 0 <= pitch <= 127:
                raise ValueError("Expected a MIDI note")
            key = voice if separate else "mixed"
            lane = memory.setdefault(key, deque(maxlen=4))
            lane.append(pitch)
            if len(lane) == 4 and self.subjects:
                distances = self(torch.tensor(tuple(lane), dtype=torch.float64).diff())
                j = int(distances.argmin())
                if distances[j] < 0.25:
                    yield MotifHit(key, tuple(self.subjects)[j], tuple(lane), i)

    def snapshot(self):
        return {"subjects": {k: v.detach().tolist() for k, v in self.subjects.items()}}

    def architecture(self):
        return {
            "input_intervals": 3,
            "specialist_width": len(self.subjects),
            "hidden_layers": 0,
            "prototype_connections": 3 * len(self.subjects),
            "history_per_voice": 4,
        }
