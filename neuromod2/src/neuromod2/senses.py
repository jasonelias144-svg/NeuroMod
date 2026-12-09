"""Five typed sensor channels and a bounded PyTorch classifier per channel."""

import hashlib
import json
import re
from collections.abc import Mapping
from importlib.resources import files
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

WIDTHS = {"VISUAL": 36, "AUDITORY": 16, "TEXTUAL": 128, "NUMERICAL": 3, "GENERAL": 16}


def encode(raw):
    if isinstance(raw, str):
        vector = torch.zeros(WIDTHS["TEXTUAL"])
        for word in re.findall(r"\w+", raw.casefold()):
            index = int.from_bytes(
                hashlib.blake2s(word.encode(), digest_size=4).digest(), "little"
            )
            vector[index % len(vector)] += 1
        channel = "TEXTUAL"
    elif isinstance(raw, (bytes, bytearray)):
        data = torch.tensor(list(raw), dtype=torch.long)
        vector = torch.bincount(data // 16, minlength=16).float()
        channel = "GENERAL"
    elif isinstance(raw, Mapping) and {"temp", "pressure", "flux"} <= raw.keys():
        data = torch.tensor(
            [raw[k] for k in ("temp", "pressure", "flux")], dtype=torch.float32
        )
        vector = data.sign() * data.abs().log1p()
        channel = "NUMERICAL"
    elif isinstance(raw, (Mapping, int, float, bool)) or raw is None:
        return encode(json.dumps(raw, sort_keys=True, allow_nan=False).encode())
    else:
        data = torch.as_tensor(raw, dtype=torch.float32)
        if data.ndim == 2 and min(data.shape) > 0:
            vector = F.adaptive_avg_pool2d(data[None, None], (6, 6)).flatten()
            vector = vector - vector.mean()
            channel = "VISUAL"
        elif data.ndim == 1 and data.numel() >= 4:
            spectrum = torch.fft.rfft(data - data.mean()).abs()[1:]
            vector = F.adaptive_avg_pool1d(spectrum[None, None], 16).flatten()
            channel = "AUDITORY"
        else:
            raise ValueError("expected a nonempty image or at least four audio samples")
    if not vector.isfinite().all():
        raise ValueError("sensor values must be finite")
    return channel, F.normalize(vector, dim=0)


class Reading(NamedTuple):
    label: str | None
    confidence: float
    channel: str


class SensorBank(nn.Module):
    """One running centroid per enrolled label and channel. Unobserved labels cannot vote."""

    def __init__(self, labels):
        super().__init__()
        self.labels = tuple(labels)
        if len(self.labels) < 2 or len(set(self.labels)) != len(self.labels):
            raise ValueError("provide at least two distinct labels")
        for name, size in WIDTHS.items():
            self.register_buffer(name, torch.zeros(len(self.labels), size))
            self.register_buffer(
                name + "_count", torch.zeros(len(self.labels), dtype=torch.long)
            )

    @torch.no_grad()
    def study(self, raw, label):
        channel, vec = encode(raw)
        if not vec.any():
            return
        idx = self.labels.index(label)
        counts = getattr(self, channel + "_count")
        counts[idx] += 1
        getattr(self, channel)[idx].lerp_(vec, 1 / int(counts[idx]))

    def evidence(self, raw):
        channel, vec = encode(raw)
        scores = F.normalize(getattr(self, channel), dim=1) @ vec
        trained = getattr(self, channel + "_count") > 0
        if trained.sum() < 2:
            return channel, torch.zeros_like(scores)
        # Zero vote for an ambiguous or out-of-family stimulus.
        scores = scores.masked_fill(~trained, -1.0)
        top, ids = scores.topk(2)
        votes = torch.zeros_like(scores)
        votes[ids[0]] = top[0].clamp(min=0) * (top[0] - top[1])
        return channel, votes

    def read(self, raw):
        channel, votes = self.evidence(raw)
        i = int(votes.argmax())
        return Reading(
            self.labels[i] if votes[i] > 0 else None, float(votes[i]), channel
        )

    def fuse(self, packets):
        # A burst on one channel cannot manufacture additional independent votes.
        groups = {}
        for raw in packets:
            channel, votes = self.evidence(raw)
            if channel not in groups:
                groups[channel] = [votes, 1]
            else:
                groups[channel][0] += votes
                groups[channel][1] += 1
        total = torch.zeros(len(self.labels))
        for votes, n in groups.values():
            total += votes / n
        values, ids = total.topk(2)
        return self.labels[int(ids[0])] if values[0] > values[1] else None

    def export(self):
        return {
            "labels": self.labels,
            "centroids": {k: v.tolist() for k, v in self.state_dict().items()},
        }

    @classmethod
    def packaged(cls):
        data = json.loads(files("neuromod2").joinpath("senses.json").read_text())
        bank = cls(data["labels"])
        bank.load_state_dict({k: torch.tensor(v) for k, v in data["centroids"].items()})
        return bank.eval()
