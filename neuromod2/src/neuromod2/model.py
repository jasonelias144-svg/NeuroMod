"""A single trainable logit. The office owns the contract, the occupant owns weights."""

import torch
from torch import nn
from torch.nn import functional as F


class BinaryNeuron(nn.Module):
    def __init__(self, inputs: int = 3):
        super().__init__()
        if inputs < 1:
            raise ValueError("at least one input is required")
        self.weights = nn.Parameter(torch.zeros(inputs, dtype=torch.float64))
        self.bias = nn.Parameter(torch.zeros((), dtype=torch.float64))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return features @ self.weights + self.bias

    @torch.inference_mode()
    def predict(self, features) -> int:
        sample = torch.as_tensor(features, dtype=self.weights.dtype)
        if sample.shape != self.weights.shape or not sample.isfinite().all():
            raise ValueError("expected one finite observation matching the input width")
        return int(self(sample) >= 0)

    def learn(self, features, target: int, rate: float = 0.4) -> float:
        if target not in (0, 1) or not 0 < rate < float("inf"):
            raise ValueError(
                "expected a binary target and positive finite learning rate"
            )
        x = torch.as_tensor(features, dtype=self.weights.dtype)
        if x.shape != self.weights.shape or not x.isfinite().all():
            raise ValueError("expected one finite observation matching the input width")
        loss = F.binary_cross_entropy_with_logits(self(x), x.new_tensor(float(target)))
        self.zero_grad(set_to_none=True)
        loss.backward()
        with torch.no_grad():
            for parameter in self.parameters():
                parameter.add_(parameter.grad, alpha=-rate)
        return loss.item()
