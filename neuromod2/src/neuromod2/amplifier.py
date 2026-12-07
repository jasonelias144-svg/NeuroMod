"""A scalar amplifier with an affine skip and a validation-selected number of hinges."""

from itertools import combinations

import torch
from torch import nn


class Amplifier(nn.Module):
    def __init__(self, state):
        super().__init__()
        knots, coefficients = state["knots"], state["coefficients"]
        if len(coefficients) != 2 + len(knots):
            raise ValueError("Expected an intercept, a slope and one gain per hinge")
        self.knots = nn.Parameter(torch.tensor(knots, dtype=torch.float64))
        self.coefficients = nn.Parameter(
            torch.tensor(coefficients, dtype=torch.float64)
        )

    def forward(self, x):
        x = torch.as_tensor(x, dtype=self.knots.dtype, device=self.knots.device)
        hinges = torch.relu(x.unsqueeze(-1) - self.knots)
        return (
            self.coefficients[0]
            + x * self.coefficients[1]
            + hinges @ self.coefficients[2:]
        )

    def snapshot(self):
        return {
            "knots": self.knots.detach().tolist(),
            "coefficients": self.coefficients.detach().tolist(),
        }

    def architecture(self):
        width = self.knots.numel()
        return {
            "hidden_width": width,
            "hidden_layers": int(width > 0),
            "connections": 1 + 2 * width,
            "trainable_scalars": sum(p.numel() for p in self.parameters()),
        }


def readings(rows):
    return torch.tensor(rows, dtype=torch.float64).unbind(dim=1)


@torch.no_grad()
def fit(training, validation):
    """Fit each width on training data. Validation admits a gain above the noise floor."""
    x, y = readings(training)
    vx, vy = readings(validation)
    grid = tuple(i / 10 for i in range(1, 10))
    trace = []
    chosen = None
    reference_error = None
    for width in range(3):
        best_loss = float("inf")
        for knots in combinations(grid, width):
            columns = [torch.ones_like(x), x, *(torch.relu(x - k) for k in knots)]
            design = torch.stack(columns, dim=1)
            gram = design.T @ design
            weights = torch.linalg.solve(
                gram + 1e-9 * torch.eye(len(columns), dtype=x.dtype), design.T @ y
            )
            loss = float((design @ weights - y).square().mean())
            if loss < best_loss:
                best_loss = loss
                state = {
                    "knots": list(knots),
                    "coefficients": [round(v, 10) for v in weights.tolist()],
                }
        candidate = Amplifier(state)
        error = float((candidate(vx) - vy).square().mean().sqrt())
        accepted = reference_error is None or reference_error - error > 0.003
        if accepted:
            chosen, reference_error = candidate, error
        trace.append(
            {
                "candidate": state,
                "validation_rmse": round(error, 9),
                "accepted": accepted,
            }
        )
    return chosen, trace
