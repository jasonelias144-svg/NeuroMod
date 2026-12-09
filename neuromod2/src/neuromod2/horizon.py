"""Choose the next action from a goal, known prerequisites and actual receipts."""

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Step:
    name: str
    requires: frozenset
    adds: frozenset


class HorizonPlanner:
    def __init__(self, goals, operators, *, budget=512, history=16):
        self.goals = tuple(goals)
        self.operators = {op.name: op for op in operators}
        if not self.goals or min(budget, history) < 1:
            raise ValueError("positive search limits and at least one goal required")
        self.budget = budget
        self.blocked = set()
        self.reviewed = set()
        self.history = deque(maxlen=history)

    def choose(self, facts):
        facts = frozenset(facts)
        goal = next((g for g in self.goals if g not in facts), None)
        if goal is None:
            return None, ()
        # Search prerequisite chains by unit cost. A milestone is an intermediate fact.
        queue = deque([(facts, ())])
        seen = {facts}
        for _ in range(self.budget):
            if not queue:
                break
            state, path = queue.popleft()
            for op in self.operators.values():
                if op.name in self.blocked or not op.requires <= state:
                    continue
                following = state | op.adds
                if following in seen:
                    continue
                chain = (*path, op.name)
                if goal in following:
                    return goal, chain
                seen.add(following)
                queue.append((following, chain))
        return goal, (
            "REVIEW_MEMORY",
        ) if self.blocked and goal not in self.reviewed else ()

    def record(self, goal, action, success, *, recalled=()):
        if goal not in self.goals or (
            action != "REVIEW_MEMORY" and action not in self.operators
        ):
            raise ValueError("unknown goal or attempted action")
        if action == "REVIEW_MEMORY":
            if success:
                ops = list(recalled)
                if any(
                    op.name in self.operators and self.operators[op.name] != op
                    for op in ops
                ):
                    raise ValueError("conflicting recalled operator")
                self.operators.update((op.name, op) for op in ops)
                self.reviewed.add(goal)
        elif not success:
            self.blocked.add(action)
        self.history.append((goal, action, success))
