"""Learn independent acceptance boundaries from labelled, one-factor rehearsal sweeps."""

import numpy as np
import torch
from torch import nn


class PromotionGate(nn.Module):
    def __init__(self, state=None):
        super().__init__()
        self.limits = nn.ParameterDict()
        self.scopes = {}
        if state is not None:
            for name, value in state["minimums"].items():
                self._append(name, value, state.get("scopes", {}).get(name))

    def _append(self, name, value, scope):
        if name in self.limits or not np.isfinite(value):
            raise ValueError("Each gate requires a new name and a finite threshold")
        self.limits[name] = nn.Parameter(
            torch.tensor(float(value), dtype=torch.float64)
        )

        if scope is not None:
            self.scopes[name] = scope

    def learn(self, name, observations, *, scope=None):
        """Place the boundary halfway between the closest opposite labels."""
        records = list(observations)
        if any(
            not isinstance(label, bool) or not np.isfinite(value)
            for value, label in records
        ):
            raise ValueError(
                "Each observation needs a finite reading and a boolean label"
            )
        rejected = [v for v, accepted in records if not accepted]
        accepted = [v for v, accepted in records if accepted]
        if not rejected or not accepted or max(rejected) >= min(accepted):
            raise ValueError("The lesson needs two separable classes")
        self._append(name, (max(rejected) + min(accepted)) / 2, scope)

    def active_names(self, context):
        return [
            name
            for name in self.limits
            if name not in self.scopes or self.scopes[name] == context
        ]

    def forward(self, readings, *, context=None):
        names = self.active_names(context)
        if not names or readings.shape[-1] != len(names):
            raise ValueError("Supply one column per active criterion")
        limits = torch.stack([self.limits[name] for name in names])
        return (torch.isfinite(readings) & (readings >= limits)).all(dim=-1)

    @torch.no_grad()
    def approve(self, observation, *, context=None):
        names = self.active_names(context)
        if not names or any(name not in observation for name in names):
            return False
        sample = torch.tensor(
            [observation[name] for name in names], dtype=torch.float64
        )
        return bool(self(sample, context=context))

    def snapshot(self):
        return {
            "scopes": dict(self.scopes),
            "minimums": {name: float(v.detach()) for name, v in self.limits.items()},
        }

    def architecture(self):
        return {
            "criteria": len(self.limits),
            "comparison_connections": len(self.limits),
            "hidden_layers": 0,
        }
