"""Weak evidence on separate ticks can suggest a choice. Warnings can veto it."""

from collections import Counter, defaultdict
from dataclasses import dataclass

from .storage import Memory


@dataclass(frozen=True)
class Suggestion:
    first: int | None
    chosen: int | None
    vetoed: bool


def attend(ticks, cues, purpose, *, warning=None, threshold=2):
    if threshold < 1:
        raise ValueError("threshold must be positive")
    support = Counter()
    strength = Counter()
    danger = defaultdict(int)
    for tick in ticks:
        sightings = Counter(cues.get(token) for token in tick)
        for evidence, multiplicity in sightings.items():
            if evidence is None:
                continue
            sector, kind = evidence
            if kind == purpose:
                # Multiple copies on the same tick never count as independent ticks.
                support[sector] += 1
                strength[sector] += min(2, multiplicity)
            elif kind == "danger":
                danger[sector] += 1
    ranked = sorted(
        (s for s, n in support.items() if n >= threshold),
        key=lambda s: (-support[s], -strength[s], s),
    )
    first = next(iter(ranked), None)
    chosen = next((s for s in ranked if s != warning and danger[s] < 2), None)
    return Suggestion(first, chosen, first is not None and first != chosen)


class PurposeCourse:
    """Persist progress towards a supplied sequence of goals from observed outcomes."""

    def __init__(self, memory: Memory, name: str, goals, quota=8):
        self.memory = memory
        self.goals = tuple(goals)
        if not self.goals or len(set(self.goals)) != len(self.goals) or quota < 1:
            raise ValueError("a course needs distinct goals and a positive quota")
        self.name = name
        self.quota = quota
        self.db = memory.db
        # Scratchpad uses the v1 file format. Course metadata prevents two
        # incompatible curricula from silently interpreting the same history.
        import json

        settings = json.dumps([self.goals, quota])
        with self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO scratchpad VALUES(?,?,?)",
                ("n2-purpose", name, settings),
            )
            if self.memory.get("n2-purpose", name) != [list(self.goals), quota]:
                raise ValueError("course configuration differs from stored course")
            self.db.execute("""CREATE TABLE IF NOT EXISTS n2_progress(
                course TEXT NOT NULL,event TEXT NOT NULL,outcome TEXT NOT NULL,
                progress INTEGER NOT NULL,PRIMARY KEY(course,event))""")

    def _total(self):
        return self.db.execute(
            "SELECT coalesce(max(progress),0) FROM n2_progress WHERE course=?",
            (self.name,),
        ).fetchone()[0]

    def _goal(self, total):
        return self.goals[min(total // self.quota, len(self.goals) - 1)]

    @property
    def active(self):
        return self._goal(self._total())

    def observe(self, event, outcome):
        with self.db:
            added = self.db.execute(
                "INSERT OR IGNORE INTO n2_progress VALUES(?,?,?,0)",
                (self.name, event, outcome),
            )
            if not added.rowcount:
                known = self.db.execute(
                    "SELECT outcome FROM n2_progress WHERE course=? AND event=?",
                    (self.name, event),
                ).fetchone()[0]
                if known != outcome:
                    raise ValueError("conflicting outcome for the same event")
                return
            total = self._total()
            self.db.execute(
                "UPDATE n2_progress SET progress=? WHERE course=? AND event=?",
                (total + int(self._goal(total) == outcome), self.name, event),
            )
