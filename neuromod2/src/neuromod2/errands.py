"""A two-input linear route-cost learner shared across the plaza and Commons."""

import torch
from torch import nn


class RouteCost(nn.Module):
    def __init__(self, weights=(0.0, 0.0)):
        super().__init__()
        w = torch.tensor(weights, dtype=torch.float64)
        if w.shape != (2,) or not torch.isfinite(w).all():
            raise ValueError("Expected two finite route costs")
        self.weights = nn.Parameter(w)

    def forward(self, features):
        return torch.as_tensor(features, dtype=self.weights.dtype) @ self.weights

    def train_cost(self, features, observed, rate):
        x = torch.as_tensor(features, dtype=self.weights.dtype)
        loss = (self(x) - observed).square() / 2
        (grad,) = torch.autograd.grad(loss, self.weights)
        with torch.no_grad():
            self.weights.add_(grad, alpha=-rate / max(1.0, x.square().sum().item()))

    def snapshot(self):
        return self.weights.detach().tolist()

    def architecture(self):
        return {
            "input_features": 2,
            "connections": 2,
            "output_scores_per_candidate": 1,
            "hidden_layers": 0,
            "hidden_width": 0,
            "trainable_scalars": 2,
        }

    @staticmethod
    def features(path, stop=None):
        return [len(path) - 1, int(stop is not None and stop not in path)]

    def choose(self, options, stop=None):
        return int(self([self.features(p, stop) for p in options]).argmin().item())
