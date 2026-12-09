"""CPU linear motor policies optimized against actual episode returns."""

import numpy as np
import torch
from torch import nn


class Motor(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.weight = nn.Parameter(
            torch.as_tensor(weights, dtype=torch.float64).clone(), requires_grad=False
        )

    def forward(self, observation):
        return observation @ self.weight


def balance(env, motor: Motor, *, temporal=True):
    obs = np.asarray(env.reset())
    previous = obs
    for step in range(1, env.max_steps + 1):
        velocity = (obs - previous) / 0.02 if temporal else np.zeros_like(obs)
        features = torch.from_numpy(np.concatenate([obs, velocity]))
        action = int(motor(features).item() > 0)
        previous = obs
        obs, _, done, _ = env.step(action)
        obs = np.asarray(obs)
        if done:
            return step
    return env.max_steps


def fit_motor(make_env, rng, *, temporal=True):
    center, spread = np.zeros(4), np.ones(4)
    best, best_score = Motor(center), -1
    for _ in range(12):
        candidates = rng.normal(center, spread, size=(18, 4))
        seeds = rng.integers(0, 2**30, size=3)
        scores = [
            np.mean(
                [
                    balance(make_env(int(seed)), Motor(w), temporal=temporal)
                    for seed in seeds
                ]
            )
            for w in candidates
        ]
        index = int(np.argmax(scores))
        if scores[index] > best_score:
            best, best_score = Motor(candidates[index]), scores[index]
        if best_score == 200:
            break
        elite = candidates[np.argsort(scores)[-5:]]
        center, spread = elite.mean(0), np.maximum(elite.std(0), 0.15)
    return best


class MotorBank:
    """Probe incumbent, then retained alternatives, before training a new occupant."""

    def __init__(self, capacity=3):
        self.capacity = capacity
        self.motors = []
        self.active = None

    def adapt(self, evaluate, train, threshold):
        order = list(range(len(self.motors)))
        if self.active is not None:
            order.remove(self.active)
            order.insert(0, self.active)
        for index in order:
            if evaluate(self.motors[index]) >= threshold:
                self.active = index
                return index
        if len(self.motors) >= self.capacity:
            raise RuntimeError("motor bank capacity exhausted")
        self.motors.append(train())
        self.active = len(self.motors) - 1
        return self.active
