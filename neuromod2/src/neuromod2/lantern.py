"""Calibrate a virtual lantern whose dial can leave relays latched."""

import torch

from .patterns import switches


THRESHOLDS = tuple(
    (high, low) for high in (0.15, 0.45, 0.75) for low in (-0.8, -0.5, -0.2)
)


def features(path, thresholds, history):
    if not path:
        raise ValueError("A dial trace needs at least one reading")
    x = path[-1]
    if history:
        return [1.0, x, *switches(path, thresholds)]
    return [1.0, x, x * x, x**3]


class LanternReader(torch.nn.Module):
    def __init__(self, state):
        super().__init__()
        self.thresholds = tuple(tuple(pair) for pair in state["thresholds"])
        for name in ("history", "dial"):
            self.register_buffer(name, torch.tensor(state[name], dtype=torch.float64))
        if self.history.shape != (2 + len(self.thresholds),) or self.dial.shape != (4,):
            raise ValueError("Invalid lantern checkpoint")

    @classmethod
    def fit(cls, readings):
        labels = torch.tensor([r["measured"] for r in readings], dtype=torch.float64)
        state = {"thresholds": THRESHOLDS}
        for name in ("history", "dial"):
            design = torch.tensor(
                [features(r["path"], THRESHOLDS, name == "history") for r in readings],
                dtype=torch.float64,
            )
            gram = design.T @ design
            penalty = torch.eye(len(gram), dtype=torch.float64) * 1e-5
            state[name] = torch.linalg.solve(gram + penalty, design.T @ labels).tolist()
        return cls(state)

    def snapshot(self):
        return {
            "thresholds": [list(p) for p in self.thresholds],
            "history": self.history.tolist(),
            "dial": self.dial.tolist(),
        }

    def predict(self, path, history=True):
        weights = self.history if history else self.dial
        x = features(path, self.thresholds, history)
        return float(torch.dot(weights, weights.new_tensor(x)))
