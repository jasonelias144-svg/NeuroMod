"""A bounded SQLite review ledger and the numerical/structural checks for a proposal."""

import math


class ReviewHistory:
    def __init__(self, connection, capacity=16):
        if capacity <= 0:
            raise ValueError("Expected a positive capacity")
        self.db = connection
        self.capacity = capacity
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS review_notes(key TEXT PRIMARY KEY,value TEXT NOT NULL,priority INTEGER NOT NULL,protected INTEGER NOT NULL)"
        )
        if (
            self.db.execute("SELECT COUNT(*) FROM review_notes").fetchone()[0]
            > capacity
        ):
            raise ValueError("The stored history exceeds this capacity")

    def record(self, key, value, priority=0, protected=False):
        with self.db:
            # Take a writer lock before counting to keep insert and eviction atomic.
            self.db.execute("UPDATE review_notes SET priority=priority WHERE 0")
            old = self.db.execute(
                "SELECT protected,value FROM review_notes WHERE key=?", (key,)
            ).fetchone()
            if old and old[0] and old[1] != value:
                return False
            if (
                not old
                and self.db.execute("SELECT COUNT(*) FROM review_notes").fetchone()[0]
                >= self.capacity
            ):
                victim = self.db.execute(
                    "SELECT key,priority FROM review_notes WHERE protected=0 ORDER BY priority,key LIMIT 1"
                ).fetchone()
                if victim is None or (not protected and priority < victim[1]):
                    return False
                self.db.execute("DELETE FROM review_notes WHERE key=?", (victim[0],))
            self.db.execute(
                """INSERT INTO review_notes VALUES(?,?,?,?) ON CONFLICT(key) DO UPDATE SET
                value=excluded.value,priority=max(review_notes.priority,excluded.priority),protected=max(review_notes.protected,excluded.protected)""",
                (key, value, priority, int(protected)),
            )
        return True

    def recall(self, key):
        result = self.db.execute(
            "SELECT value FROM review_notes WHERE key=?", (key,)
        ).fetchone()
        return result[0] if result else None


def meets_conditions(proposal, dependency_check_ok):
    cap = proposal.declared_max_entries
    return bool(
        dependency_check_ok
        and isinstance(cap, int)
        and 0 < cap <= 16
        and proposal.uses_salience_apoptosis
        and proposal.budget_decay_monotonic
        and proposal.sandbox_firewall_intact
        and proposal.preserves_genesis_archive
        and len(proposal.seed_deltas) >= 5
        and all(math.isfinite(x) and x > 0 for x in proposal.seed_deltas)
        and proposal.prior_rung_regression == 0
    )
