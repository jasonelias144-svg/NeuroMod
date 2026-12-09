"""Persist the bounded set of public telemetry events accepted at a desk."""

import math
import re
import sqlite3

LABEL = re.compile(r"[A-Za-z0-9_.-]{1,64}")


def valid_event(row):
    if not isinstance(row, dict):
        return False
    for key in ("event_key", "language"):
        value = row.get(key)
        if not isinstance(value, str) or not LABEL.fullmatch(value):
            return False
    score = row.get("salience")
    return type(score) in (float, int) and 0 <= score <= 1 and math.isfinite(score)


def ingest(db: sqlite3.Connection, rows):
    """Insert/update a validated batch, retaining the highest 16 scores."""
    events = list(rows)
    if not all(map(valid_event, events)):
        raise ValueError("Invalid telemetry batch")
    with db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS desk_events (event_key TEXT PRIMARY KEY, language TEXT NOT NULL, salience REAL NOT NULL CHECK(salience BETWEEN 0 AND 1))"
        )
        db.executemany(
            "INSERT INTO desk_events VALUES(:event_key,:language,:salience) ON CONFLICT(event_key) DO UPDATE SET language=excluded.language, salience=excluded.salience",
            events,
        )
        db.execute(
            "DELETE FROM desk_events WHERE event_key NOT IN (SELECT event_key FROM desk_events ORDER BY salience DESC,event_key LIMIT 16)"
        )
    return list(
        db.execute(
            "SELECT event_key,language,salience FROM desk_events ORDER BY salience DESC,event_key"
        )
    )
