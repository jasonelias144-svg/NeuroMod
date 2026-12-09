"""Advance a bounded curriculum using observed changes in study and creation."""

from collections import deque
from dataclasses import dataclass, field


@dataclass
class Progress:
    trials: int = 0
    trend: deque = field(default_factory=lambda: deque(maxlen=4))
    completed: bool = False
    stalled: bool = False


class Practice:
    def __init__(self, prerequisites, *, mastery=0.8, patience=5, history=24):
        if not prerequisites or not 0 < mastery <= 1 or patience < 4 or history < 1:
            raise ValueError("invalid practice course")
        self.requires = {key: frozenset(deps) for key, deps in prerequisites.items()}
        reachable = set()
        while True:
            unlocked = {k for k, v in self.requires.items() if v <= reachable}
            if unlocked == reachable:
                break
            reachable = unlocked
        if reachable != self.requires.keys():
            raise ValueError("cyclic or missing prerequisites")
        self.progress = {k: Progress() for k in self.requires}
        self.mastery, self.patience = mastery, patience
        self.chronicle = deque(maxlen=history)

    def available(self):
        complete = {k for k, p in self.progress.items() if p.completed}
        return [
            k
            for k, p in self.progress.items()
            if not (p.completed or p.stalled) and self.requires[k] <= complete
        ]

    def choose(self):
        def priority(k):
            p = self.progress[k]
            growth = p.trend[-1] - p.trend[0] if len(p.trend) > 1 else 0.0
            return (p.trials == 0, growth + 1 / (1 + p.trials))

        return max(self.available(), key=priority, default=None)

    def record(self, name, recognized, created):
        if name not in self.available() or not all(
            0 <= x <= 1 for x in (recognized, created)
        ):
            raise ValueError("unavailable frontier or invalid observed fraction")
        p = self.progress[name]
        p.trials += 1
        p.trend.append((recognized + created) / 2)
        p.completed = min(recognized, created) >= self.mastery
        p.stalled = (
            not p.completed
            and p.trials >= self.patience
            and max(p.trend) - min(p.trend) < 0.08
        )
        self.chronicle.append((name, recognized, created))
