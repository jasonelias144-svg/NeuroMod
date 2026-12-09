"""Peer advice must survive a delayed delivery and a world check before adoption."""

from dataclasses import dataclass

import numpy as np

from .storage import Memory


@dataclass(frozen=True)
class Advice:
    event: str
    peer: str
    domain: str
    stage: int
    action: int
    tick: int


class AdviceDesk:
    """A resident's inbox, peer evidence, and currently verified rules in one database."""

    def __init__(self, memory: Memory, capacity=256):
        if capacity < 1:
            raise ValueError("positive inbox capacity required")
        self.capacity = capacity
        self.memory = memory
        self.db = memory.db
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS n2_advice(
                event TEXT PRIMARY KEY, peer TEXT NOT NULL, domain TEXT NOT NULL,
                stage INTEGER NOT NULL, action INTEGER NOT NULL, tick INTEGER NOT NULL,
                checked INTEGER, accepted INTEGER);
            CREATE INDEX IF NOT EXISTS n2_waiting ON n2_advice(checked,tick);
            CREATE INDEX IF NOT EXISTS n2_history ON n2_advice(domain,stage,checked,event);
        """)

    def receive(self, claim: Advice):
        if min(claim.tick, claim.stage, claim.action) < 0 or not all(
            (claim.event, claim.peer, claim.domain)
        ):
            raise ValueError("invalid claim")
        content = (claim.peer, claim.domain, claim.stage, claim.action, claim.tick)
        with self.db:
            inserted = self.db.execute(
                "INSERT INTO n2_advice(event,peer,domain,stage,action,tick) VALUES(?,?,?,?,?,?) ON CONFLICT(event) DO NOTHING",
                (claim.event, *content),
            )
            if (
                inserted.rowcount
                and self.db.execute(
                    "SELECT count(*) FROM n2_advice WHERE checked IS NULL"
                ).fetchone()[0]
                > self.capacity
            ):
                raise OverflowError("inbox full; retry after a probe")
            old = self.db.execute(
                "SELECT peer,domain,stage,action,tick FROM n2_advice WHERE event=?",
                (claim.event,),
            ).fetchone()
            if old != content:
                raise ValueError("event id reused with different content")

    def pending(self, tick, limit=16):
        if limit < 0:
            raise ValueError("negative inbox limit")
        rows = self.db.execute(
            """WITH rep AS (
            SELECT peer,domain,(1.0+sum(accepted))/(2+count(*)) AS score
            FROM n2_advice WHERE accepted IS NOT NULL GROUP BY peer,domain)
            SELECT a.event,a.peer,a.domain,a.stage,a.action,a.tick FROM n2_advice a
            LEFT JOIN rep USING(peer,domain) WHERE a.checked IS NULL AND a.tick<?
            ORDER BY a.tick,coalesce(rep.score,0.5) DESC,a.event LIMIT ?""",
            (tick, limit),
        )
        return [Advice(*row) for row in rows]

    def record_probe(self, event, tick, *, next_stage, hazard):
        """Applying the same receipt twice has no additional effect on rules or trust."""
        with self.db:
            # Claim the event before reading derived state; concurrent writers serialize.
            updated = self.db.execute(
                "UPDATE n2_advice SET checked=? WHERE event=? AND tick<? AND checked IS NULL",
                (tick, event, tick),
            )
            row = self.db.execute(
                "SELECT stage,tick,checked,accepted FROM n2_advice WHERE event=?",
                (event,),
            ).fetchone()
            if row is None:
                raise KeyError(event)
            stage, created, checked, previous = row
            accepted = next_stage == stage + 1 and not hazard
            if updated.rowcount == 0:
                if tick <= created:
                    raise ValueError("claim has not arrived")
                if checked != tick or previous != int(accepted):
                    raise ValueError("conflicting receipt; submit a new recheck")
                return accepted
            self.db.execute(
                "UPDATE n2_advice SET accepted=? WHERE event=?", (int(accepted), event)
            )
            return accepted

    def rule(self, domain, stage):
        # Order by observed time, including late-arriving evidence. An invalidated
        # winner stays revoked until a later successful probe supplies a rule.
        row = self.db.execute(
            """SELECT action,checked,event FROM n2_advice
            WHERE domain=? AND stage=? AND accepted=1 ORDER BY checked DESC,event DESC LIMIT 1""",
            (domain, stage),
        ).fetchone()
        if row is None:
            return None
        action, checked, event = row
        revoked = self.db.execute(
            """SELECT 1 FROM n2_advice WHERE domain=? AND stage=?
            AND action=? AND accepted=0 AND (checked,event)>(?,?) LIMIT 1""",
            (domain, stage, action, checked, event),
        ).fetchone()
        return None if revoked else action

    def reputation(self, peer, domain):
        wins, count = self.db.execute(
            "SELECT coalesce(sum(accepted),0),count(accepted) FROM n2_advice WHERE peer=? AND domain=?",
            (peer, domain),
        ).fetchone()
        return (wins + 1) / (count + 2)


class Worker:
    """Role arbitration from energy, fatigue, observed surprise and unmastered work."""

    def __init__(self, seed, energy=0.85, capacity=32):
        if capacity < 1:
            raise ValueError("positive worker memory capacity required")
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.energy = energy
        self.fatigue = 0.0
        self.due_check = None
        self.known = {}
        self.traces = {}
        self.attempts = {}
        self.starvations = 0

    def choose_role(self):
        if self.energy < 0.58:
            return "forage"
        if self.fatigue >= 0.72:
            return "sleep"
        if self.due_check is not None:
            return "verify"
        return "explore"

    def _counts(self, key, n_actions):
        if n_actions < 1:
            raise ValueError("positive action count required")
        if key not in self.attempts:
            if len(self.attempts) == self.capacity:
                oldest = next(iter(self.attempts))
                del self.attempts[oldest]
                self.known.pop(oldest, None)
                self.traces.pop(oldest, None)
                if self.due_check == oldest:
                    self.due_check = None
            self.attempts[key] = np.zeros(n_actions, dtype=int)
        counts = self.attempts[key]
        if len(counts) != n_actions:
            raise ValueError("action count changed for an existing worker context")
        return counts

    def action(self, domain, stage, n_actions):
        key = (domain, stage)
        counts = self._counts(key, n_actions)
        remembered = self.traces.get(key, self.known.get(key))
        if remembered is not None:
            return remembered
        return int(self.rng.choice(np.flatnonzero(counts == counts.min())))

    def observe(self, domain, stage, action, success, delta, n_actions):
        key = (domain, stage)
        if not 0 <= action < n_actions:
            raise ValueError("worker action outside context")
        counts = self._counts(key, n_actions)
        counts[action] += 1
        previous = self.traces.get(key, self.known.get(key))
        stale = previous == action and not success
        if success:
            self.traces[key] = action
            if self.due_check == key:
                self.due_check = None
        elif stale:
            self.due_check = key
            self.traces.pop(key, None)
            self.known.pop(key, None)
            counts[:] = 0
            counts[action] = 1
        self.energy = min(1.0, self.energy + delta)
        self.fatigue = min(1.0, self.fatigue + 0.12)

    def rest(self):
        self.known.update(self.traces)
        self.traces.clear()
        self.fatigue = 0.0
        self.energy = max(0.0, self.energy - 0.025)
