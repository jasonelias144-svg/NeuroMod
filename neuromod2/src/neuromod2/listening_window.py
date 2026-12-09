"""Carry a two-input time budget into two rooms with individually fitted beat lengths."""

import torch
from torch import nn

ROOMS = ("circle", "ensemble")


class ListeningWindow(nn.Module):
    def __init__(self, state=None):
        super().__init__()
        self.base = nn.Parameter(torch.zeros(2, dtype=torch.float64))
        self.room_adjustment = nn.Parameter(torch.zeros(2, dtype=torch.float64))
        if state is not None:
            self.load_state_dict(
                {k: torch.tensor(v, dtype=torch.float64) for k, v in state.items()}
            )

    def forward(self, features):
        return features @ self.base

    @torch.no_grad()
    def fit_buffer(self, examples):
        rows = torch.tensor(examples, dtype=torch.float64)
        if int(torch.linalg.matrix_rank(rows[:, :2])) != 2:
            raise ValueError("Two independent features required")
        # A fixed-size normal system makes the serialized CPU result deterministic.
        x = rows[:, :2]
        self.base.copy_(torch.linalg.solve(x.T @ x, x.T @ rows[:, 2]))

    @torch.no_grad()
    def tune_room(self, room, wait, beats, observed_end):
        if beats <= 0:
            raise ValueError("A sounding phrase is required")
        self.room_adjustment[ROOMS.index(room)] = (
            observed_end - self.base[0] * wait
        ) / beats - self.base[1]

    def end_time(self, room, wait, beats):
        return float(
            (
                self.base[0] * wait
                + (self.base[1] + self.room_adjustment[ROOMS.index(room)]) * beats
            ).detach()
        )

    def choose(self, room, wait, window, options):
        return max(
            (
                beats
                for beats in options
                if self.end_time(room, wait, beats) <= window + 1e-8
            ),
            default=0,
        )

    def snapshot(self):
        return {name: value.tolist() for name, value in self.state_dict().items()}

    def architecture(self):
        return {
            "inputs": ["existing load or scheduled wait", "incoming load or beats"],
            "outputs": 1,
            "linear_weights": 2,
            "room_specific_residuals": 2,
            "hidden_layers": 0,
        }
