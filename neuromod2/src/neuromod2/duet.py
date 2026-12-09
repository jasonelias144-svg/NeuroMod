"""Learn a contour preference from score-desk feedback, starting from interval recognition."""

import torch
from torch import nn
from .poetics import folded, intervals


def agreement(a, b):
    return sum(x == y for x, y in zip(a, b)) / max(len(a), len(b), 1)


class DuetReader(nn.Module):
    def __init__(self, state):
        super().__init__()
        weights = state["weights"]
        if len(weights) not in (1, 3):
            raise ValueError("Expected one interval weight or three ensemble weights")
        self.weights = nn.Parameter(torch.tensor(weights, dtype=torch.float64))

    def snapshot(self):
        return {"weights": self.weights.detach().tolist()}

    def architecture(self):
        width = self.weights.numel()
        return {
            "input_features": width,
            "output_scores_per_candidate": 1,
            "hidden_width": 0,
            "hidden_layers": 0,
            "connections": width,
            "trainable_scalars": width,
        }

    def features(self, call, answer, instrument):
        shared = agreement(folded(call), folded(answer))
        values = [shared]
        if self.weights.numel() == 3:
            signed = agreement(intervals(call), intervals(answer))
            values.extend(
                [
                    signed if instrument == "flute" else 0,
                    signed if instrument == "pluck" else 0,
                ]
            )
        return self.weights.new_tensor(values)

    def forward(self, call, candidates, instrument):
        return (
            torch.stack(
                [self.features(call, answer, instrument) for answer in candidates]
            )
            @ self.weights
        )

    def choice(self, call, candidates, instrument):
        return int(self(call, candidates, instrument).argmax())

    def expand(self):
        if self.weights.numel() != 1:
            raise ValueError("Already expanded")
        return DuetReader({"weights": [*self.snapshot()["weights"], 0.0, 0.0]})

    def learn_response(self, call, candidates, instrument, chosen, success):
        # Binary feedback identifies the other answer when a two-option rehearsal fails.
        if len(candidates) != 2:
            raise ValueError("This feedback rule needs exactly two options")
        label = chosen if success else 1 - chosen
        logits = self(call, candidates, instrument)
        loss = -torch.log_softmax(logits, dim=0)[label]
        (grad,) = torch.autograd.grad(loss, self.weights)
        with torch.no_grad():
            self.weights.sub_(0.25 * grad)
            self.weights.copy_(torch.round(self.weights * 1e10) / 1e10)


def foundation(examples):
    """Fit one unsigned-interval feature on labeled pairs from Gemini's listener arena."""
    head = DuetReader({"weights": [0.0]})
    for call, answer, recognized in examples:
        feature = head.features(call, answer, "flute")[0]
        logit = head.weights[0] * (feature - 0.5)
        loss = nn.functional.binary_cross_entropy_with_logits(
            logit, logit.new_tensor(float(recognized))
        )
        (grad,) = torch.autograd.grad(loss, head.weights)
        with torch.no_grad():
            head.weights.sub_(0.15 * grad)
            head.weights.copy_(torch.round(head.weights * 1e10) / 1e10)
    return head
