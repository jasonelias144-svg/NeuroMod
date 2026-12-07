"""Carry a fitted planar metric from the chemistry course to timed avatar journeys."""

import numpy as np
import torch
from torch import nn

FORMS = ("walker", "cycle", "heron", "kite")


class Surveyor(nn.Module):
    def __init__(self, state=None):
        super().__init__()
        self.metric = nn.Parameter(torch.zeros(3, dtype=torch.float64))
        self.ms_per_metre = nn.Parameter(
            torch.full((len(FORMS),), 400.0, dtype=torch.float64)
        )
        self.bend = nn.Parameter(torch.zeros((), dtype=torch.float64))
        if state is not None:
            if tuple(state["forms"]) != FORMS:
                raise ValueError("Unexpected form order")
            self.load_state_dict(
                {
                    k: torch.tensor(state[k], dtype=torch.float64)
                    for k in self.state_dict()
                }
            )

    @torch.no_grad()
    def fit_metric(self, samples):
        a = np.array([[x * x, x * y, y * y] for x, y, _ in samples], dtype=float)
        target = np.array([z for _, _, z in samples])
        weights, _, rank, _ = np.linalg.lstsq(a, target, rcond=None)
        if rank != 3 or np.max(np.abs(a @ weights - target)) > 1e-9:
            raise ValueError("Inconsistent metric samples")
        self.metric.copy_(torch.from_numpy(np.round(weights, 12) + 0.0))

    def squared(self, vectors):
        x, y = vectors.unbind(-1)
        return torch.stack((x * x, x * y, y * y), dim=-1) @ self.metric

    def lengths(self, segments):
        legs = torch.as_tensor(segments, dtype=torch.float64)
        chord = self.squared(legs.sum(0)).clamp_min(0).sqrt()
        via = self.squared(legs).clamp_min(0).sqrt().sum()
        return chord, via

    def forward(self, segments, index):
        straight, via = self.lengths(segments)
        return self.ms_per_metre[index] * (straight + self.bend * (via - straight))

    @torch.no_grad()
    def duration(self, segments, form):
        return round(self(segments, FORMS.index(form)).item())

    @torch.no_grad()
    def calibrate_pace(self, segments, form, elapsed):
        length, _ = self.lengths(segments)
        if length <= 0 or elapsed <= 0:
            raise ValueError("Need a positive measured leg")
        self.ms_per_metre[FORMS.index(form)] = round(elapsed / length.item(), 8)

    @torch.no_grad()
    def calibrate_bend(self, segments, form, elapsed):
        chord, via = self.lengths(segments)
        if via - chord < 1e-6:
            raise ValueError("Bend is unidentifiable on a straight path")
        rate = self.ms_per_metre[FORMS.index(form)].item()
        self.bend.fill_(round(((elapsed / rate - chord) / (via - chord)).item(), 8))

    def snapshot(self):
        return {
            "forms": list(FORMS),
            **{k: v.tolist() for k, v in self.state_dict().items()},
        }

    def architecture(self):
        return {
            "planar_features": 3,
            "metric_coefficients": 3,
            "form_paces": 4,
            "shared_bend_coefficient": 1,
            "hidden_layers": 0,
            "outputs": 1,
        }
