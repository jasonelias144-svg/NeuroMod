"""Learn action displacements from observed moves and advance after mastery."""

import torch
from torch import nn


class DirectionPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.delta = nn.Parameter(torch.zeros(4, 2))

    def learn_move(self, before, after, action):
        displacement = torch.tensor(after, dtype=self.delta.dtype) - torch.tensor(
            before
        )
        if torch.any(displacement):
            loss = (self.delta[action] - displacement).square().sum()
            (grad,) = torch.autograd.grad(loss, self.delta)
            with torch.no_grad():
                self.delta.add_(grad, alpha=0.25)

    @torch.inference_mode()
    def preference(self, point, target):
        difference = torch.tensor(target, dtype=self.delta.dtype) - torch.tensor(point)
        return (self.delta @ difference).argsort(descending=True, stable=True).tolist()


class ChallengeCourse:
    def __init__(self, successes=3):
        if successes < 1:
            raise ValueError("mastery requires at least one success")
        self.required = successes
        self.streak = self.episodes = 0
        self.level = 1

    def record(self, solved):
        self.episodes += 1
        self.streak = self.streak + 1 if solved else 0
        if self.streak >= self.required:
            self.level += 1
            self.streak = 0
