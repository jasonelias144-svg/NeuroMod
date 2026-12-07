"""Rehearse branches with a read-only world step; return a plan without acting."""

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Forecast:
    state: object
    reward: float
    goal: bool = False
    failed: bool = False


@dataclass(frozen=True)
class Plan:
    actions: tuple
    score: float
    reaches_goal: bool
    expansions: int


def rehearse(initial, actions, simulate, *, depth=3, budget=96):
    if min(depth, budget) < 0:
        raise ValueError("negative rehearsal limit")
    actions = tuple(actions)
    frontier = deque([(initial, (), 0.0)])
    best = Plan((), 0.0, False, 0)
    rank = None
    expansions = 0
    while frontier and expansions < budget:
        state, path, total = frontier.popleft()
        if len(path) >= depth:
            continue
        for action in actions:
            if expansions == budget:
                break
            predicted = simulate(state, action)
            expansions += 1
            if predicted.failed:
                continue
            branch = (*path, action)
            score = total + predicted.reward
            # Among goals prefer shorter paths, then projected return. Other
            # branches compare return first, so a short tempting action can win.
            priority = (
                (1, -len(branch), score) if predicted.goal else (0, score, -len(branch))
            )
            if rank is None or priority > rank:
                best = Plan(branch, score, predicted.goal, 0)
                rank = priority
            if not predicted.goal:
                frontier.append((predicted.state, branch, score))
    return Plan(best.actions, best.score, best.reaches_goal, expansions)


class Repertoire:
    """Keep successful rehearsals in a bounded private SQLite plan library."""

    def __init__(self, memory, capacity=24):
        self.db = memory.db
        self.capacity = capacity
        if capacity < 1:
            raise ValueError("positive repertoire capacity required")
        self.db.execute("""CREATE TABLE IF NOT EXISTS n2_rehearsal(
            id INTEGER PRIMARY KEY, scene TEXT NOT NULL UNIQUE, actions TEXT NOT NULL)""")

    def keep(self, scene, plan):
        import json

        if not plan.reaches_goal or not plan.actions:
            return
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO n2_rehearsal(scene,actions) VALUES(?,?)",
                (json.dumps(scene), json.dumps(plan.actions)),
            )
            self.db.execute(
                "DELETE FROM n2_rehearsal WHERE id IN (SELECT id FROM n2_rehearsal ORDER BY id DESC LIMIT -1 OFFSET ?)",
                (self.capacity,),
            )

    def suggest(self, scene, state, simulate):
        import json

        row = self.db.execute(
            "SELECT actions FROM n2_rehearsal WHERE scene=?", (json.dumps(scene),)
        ).fetchone()
        if not row:
            return ()
        actions = tuple(json.loads(row[0]))
        return () if simulate(state, actions[0]).failed else actions
