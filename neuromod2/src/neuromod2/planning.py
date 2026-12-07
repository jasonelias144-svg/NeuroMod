"""A small learned transition graph and a local map carried between steps."""

from collections import deque
from dataclasses import dataclass, field


@dataclass
class TransitionModel:
    actions: int
    transitions: dict = field(default_factory=dict)
    goals: set = field(default_factory=set)
    revisions: int = 0

    def observe(self, state, action, next_state, *, goal=False):
        edges = self.transitions.setdefault(state, {})
        if action in edges and edges[action] != next_state:
            # A changed effect also makes old negative results for this action
            # questionable. Reopen those probes while preserving other skills.
            for learned in self.transitions.values():
                learned.pop(action, None)
            self.revisions += 1
        edges[action] = next_state
        if goal:
            self.goals.add(next_state)

    def choose(self, state, rng):
        """Shortest known plan to a goal, otherwise probe a reachable unknown edge."""
        queue = deque([(state, None)])
        seen = {state}
        frontier = None
        while queue:
            here, first = queue.popleft()
            if first is not None and here in self.goals:
                return first
            edges = self.transitions.get(here, {})
            if frontier is None and len(edges) < self.actions:
                unknown = [a for a in range(self.actions) if a not in edges]
                frontier = int(rng.choice(unknown)) if first is None else first
            for action, there in edges.items():
                if there not in seen:
                    seen.add(there)
                    queue.append((there, action if first is None else first))
        return frontier if frontier is not None else int(rng.integers(self.actions))


class MapNavigator:
    """Compose a learned directional preference with detours on a local partial map."""

    moves = ((-1, 0), (1, 0), (0, -1), (0, 1))

    def __init__(self, preference):
        self.preference = preference
        self.blocked = set()

    def choose(self, obs):
        here, target = tuple(obs["pos"]), tuple(obs["target"])
        size = obs["grid_size"]
        for blocked, (dr, dc) in zip(obs["blocked"], self.moves):
            if blocked:
                self.blocked.add((here[0] + dr, here[1] + dc))
        queue = deque([(here, None)])
        seen = {here}
        while queue:
            cell, first = queue.popleft()
            if cell == target and first is not None:
                return first
            for action in self.preference(cell, target):
                dr, dc = self.moves[action]
                nxt = cell[0] + dr, cell[1] + dc
                if (
                    nxt in seen
                    or nxt in self.blocked
                    or not all(0 <= k < size for k in nxt)
                ):
                    continue
                seen.add(nxt)
                queue.append((nxt, action if first is None else first))
        raise ValueError("target unreachable on local map")


class RepeatableFields:
    """Compare independent replays of the same interventions before building a state key."""

    def __init__(self, names):
        self.names = tuple(sorted(names))
        self.unstable = set()

    def compare(self, left, right):
        for name in self.names:
            if left[name] != right[name]:
                self.unstable.add(name)

    def key(self, observation):
        return tuple(
            observation[name] for name in self.names if name not in self.unstable
        )

    def combined_goal(self, initial, current):
        switches = [
            name
            for name in self.names
            if name not in self.unstable
            and type(initial[name]) is int
            and initial[name] == 0
        ]
        return bool(switches) and all(current[name] == 1 for name in switches)
