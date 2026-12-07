"""A signed clock reader and two context-indexed banks for learned travel delays."""

import numpy as np
import torch
from torch import nn

CONTEXTS = ("on_site", "walker", "cycle", "heron")


class Rendezvous(nn.Module):
    def __init__(self, state=None):
        super().__init__()
        self.clock = nn.Parameter(torch.zeros(2, dtype=torch.float64))
        self.stable = nn.Parameter(torch.zeros(len(CONTEXTS), dtype=torch.float64))
        self.fast = nn.Parameter(torch.zeros_like(self.stable))
        if state is not None:
            if tuple(state["contexts"]) != CONTEXTS:
                raise ValueError("Unexpected travel contexts")
            self.load_state_dict(
                {
                    k: torch.tensor(state[k], dtype=torch.float64)
                    for k in self.state_dict()
                }
            )

    @torch.no_grad()
    def learn_clock(self, samples):
        x = np.asarray([s[:2] for s in samples], dtype=float)
        y = np.asarray([s[2] for s in samples], dtype=float)
        weights, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
        # The exercise specifies whole clock ticks and integral coefficients.
        weights = np.rint(weights)
        if rank != 2 or not np.array_equal(x @ weights, y):
            raise ValueError("The signed-clock fit is underdetermined or inexact")
        self.clock.copy_(torch.from_numpy(weights))

    def forward(self, times, context):
        return times @ self.clock - (self.stable[context] + self.fast[context])

    @torch.no_grad()
    def wait(self, now, beat, form):
        times = torch.tensor([now, beat], dtype=self.clock.dtype)
        return max(0, round(self(times, CONTEXTS.index(form)).item()))

    @torch.no_grad()
    def observe_duration(self, form, duration):
        idx = CONTEXTS.index(form)
        self.fast[idx] = duration - self.stable[idx]

    @torch.no_grad()
    def consolidate(self, form):
        idx = CONTEXTS.index(form)
        self.stable[idx] += self.fast[idx]
        self.fast[idx] = 0

    def snapshot(self):
        return {
            "contexts": list(CONTEXTS),
            **{n: v.tolist() for n, v in self.state_dict().items()},
        }

    def architecture(self):
        return {
            "clock_inputs": 2,
            "clock_weights": 2,
            "contexts": len(CONTEXTS),
            "delay_parameters_per_context": 2,
            "hidden_layers": 0,
            "output": "departure wait, milliseconds",
        }
