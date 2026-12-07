"""Small replaceable motor and action-ranking heads for a four-body resident."""

from collections import OrderedDict, deque
import json
import math
from importlib.resources import files

import torch
from torch import nn


class BodyPolicy(nn.Module):
    """Eight joint targets and one shared score for locally available moves."""

    def __init__(self, cadence):
        super().__init__()
        self.cadence = float(cadence)
        self.motor = nn.Linear(5, 8, bias=False, dtype=torch.float64)
        self.rank = nn.Linear(4, 1, bias=False, dtype=torch.float64)

    def snapshot(self):
        return {
            "cadence": self.cadence,
            "weights": {k: v.tolist() for k, v in self.state_dict().items()},
        }

    @classmethod
    def restore(cls, data):
        policy = cls(data["cadence"])
        policy.load_state_dict(
            {
                k: torch.tensor(v, dtype=torch.float64)
                for k, v in data["weights"].items()
            }
        )
        return policy.eval()

    @classmethod
    def shipped(cls):
        return cls.restore(
            json.loads(files("neuromod2").joinpath("embodiment.json").read_bytes())
        )

    @torch.inference_mode()
    def joints(self, time, pitch, rate, slip, caution):
        phase = 2 * math.pi * time * self.cadence
        amplitude = 1 / (1 + 0.25 * min(2, max(0, slip)) + 0.2 * caution)
        feedback = min(0.35, max(-0.35, 0.65 * pitch + 0.12 * rate))
        x = [
            1,
            math.sin(phase) * amplitude,
            max(0, math.cos(phase)),
            max(0, -math.cos(phase)),
            feedback,
        ]
        return self.motor(torch.tensor(x, dtype=torch.float64)).tolist()

    @torch.inference_mode()
    def choose(self, options, caution=0.0):
        """Each row is (action, cue, novelty, progress, local risk)."""
        if not options:
            raise ValueError("no available action")
        x = torch.tensor([row[1:] for row in options], dtype=torch.float64)
        x[:, 3] *= 1 + caution
        return options[int(self.rank(x).argmax())][0]


class Recent(OrderedDict):
    """A bounded working map; each overwrite and eviction costs constant time."""

    def __init__(self, limit):
        super().__init__()
        self.limit = limit

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self.move_to_end(key)
        if len(self) > self.limit:
            self.popitem(last=False)

    def count(self, key):
        self[key] = self.get(key, 0) + 1


class Expedition:
    """A SQLite occupant retains four visits when reopened with a different body."""

    def __init__(self, memory, policy=None, *, transfer=True):
        self.memory = memory
        self.policy = policy if policy is not None else BodyPolicy.shipped()
        self.history = memory.get("embodiment", "visits") or []
        self.caution = (
            sum(v["adversity"] for v in self.history) / len(self.history)
            if transfer and self.history
            else 0.0
        )
        self.visits = Recent(48)
        self.avoided = Recent(16)
        self.chart = Recent(48)
        self.searched = Recent(48)
        self.rooms = Recent(16)

    def finish(self, body, adversity):
        if body not in ("navigator", "sphere", "manta", "quadruped"):
            raise ValueError("unknown body")
        if not 0 <= adversity <= 1:
            raise ValueError("adversity must be a rate between zero and one")
        self.history = [*self.history, {"body": body, "adversity": adversity}][-4:]
        self.memory.put("embodiment", "visits", self.history)

    def edge(self, position, edges):
        self.visits.count(position)
        options = [
            (
                edge,
                scent,
                1 / (1 + self.visits.get(target, 0)),
                0.0,
                min(2.0, self.avoided.get((position, edge), 0) + 0.1 * cost),
            )
            for edge, target, scent, cost in edges
        ]
        return self.policy.choose(options, self.caution)

    def room(self, position, kind, doors, pending, has_book):
        """Learn paths from open doors. Fetch a book before entering the discussion."""
        self.visits.count(position)
        goals = set(pending)
        if not has_book:
            goals.discard("chat_room:philosophy")
        if kind in goals:
            return "engage", position
        self.rooms[position] = list(doors)
        queue = deque((dest, label, dest) for dest, label in doors)
        seen = {position}
        while queue:
            dest, label, first = queue.popleft()
            if dest in seen:
                continue
            seen.add(dest)
            if label in goals:
                return "move", first
            queue.extend((adj, name, first) for adj, name in self.rooms.get(dest, ()))
        if not doors:
            return "engage", position
        return "move", self.policy.choose(
            [(dest, 0, 1 / (1 + self.visits.get(dest, 0)), 0, 0) for dest, _ in doors]
        )

    def dive(self, position, pings):
        self.visits.count(position)
        self.chart.update((coord, (kind, hint)) for coord, kind, hint in pings)
        x, y = position
        steps = ((0, 1), (1, 0), (0, -1), (-1, 0))
        nearby = {position, *((x + dx, y + dy) for dx, dy in steps)}
        if any(
            self.chart.get(p, ("", 0))[1] >= 0.32 for p in nearby - self.searched.keys()
        ):
            for cell in sorted(nearby):
                self.searched[cell] = True
            return "probe", (0, 0)
        options = []
        for dx, dy in steps:
            target = (x + dx, y + dy)
            if target not in self.chart or self.chart[target][0] == "REEF_WALL":
                continue
            kind, hint = self.chart[target]
            frontier = (
                sum(
                    (target[0] + a, target[1] + b) not in self.searched
                    for a, b in steps
                )
                / 4
            )
            options.append(
                (
                    (dx, dy),
                    hint if target not in self.searched else 0.0,
                    1 / (1 + self.visits.get(target, 0)),
                    frontier,
                    float(kind == "THERMAL_VENT"),
                )
            )
        return (
            ("glide", self.policy.choose(options, self.caution))
            if options
            else ("ping", (0, 0))
        )
