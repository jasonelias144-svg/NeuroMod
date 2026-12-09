"""Fit two monotone boundaries from labeled observations on the same PyTorch head."""

import torch
from torch import nn


class Greeting(nn.Module):
    def __init__(self, weights=(0.0, 50.0)):
        super().__init__()
        values = torch.as_tensor(weights, dtype=torch.float64)
        if values.shape != (2,) or not torch.isfinite(values).all():
            raise ValueError("Expected two finite thresholds")
        self.thresholds = nn.Parameter(values.clone())

    def forward(self, time_left, distance):
        return torch.stack(
            (
                torch.as_tensor(time_left, dtype=torch.float64) - self.thresholds[0],
                self.thresholds[1] - torch.as_tensor(distance, dtype=torch.float64),
            )
        )

    def choose(self, time_left, distance):
        if distance < 0:
            raise ValueError("Distance must be nonnegative")
        present, audible = self(time_left, distance).detach().tolist()
        if present < 0:
            return "quiet"
        return "chime" if audible >= 0 else "wave"

    @torch.no_grad()
    def fit_boundary(self, index, samples):
        """Midpoint of the tightest observed negative and positive examples; wait for both classes."""
        if index not in (0, 1):
            raise ValueError("Unknown boundary")
        yes = [x for x, label in samples if label]
        no = [x for x, label in samples if not label]
        if yes and no:
            low, high = (max(no), min(yes)) if index == 0 else (max(yes), min(no))
            if low >= high:
                raise ValueError("Observations violate the monotone boundary")
            self.thresholds[index] = (low + high) / 2

    def snapshot(self):
        return self.thresholds.detach().tolist()

    def architecture(self):
        return {
            "thresholds": 2,
            "input_features": 2,
            "hidden_layers": 0,
            "hidden_width": 0,
            "trainable_scalars": 2,
            "fixed_action_choices": 3,
        }
