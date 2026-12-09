"""Python-to-SQLite polyglot bridge adapter (Rung 171)."""
import sqlite3

MAX_ENTRIES = 16


class PolyglotBridgeStore:
    def __init__(self, schema_sql):
        self.conn = sqlite3.connect(":memory:")
        self.conn.executescript(schema_sql)

    def put_bounded(self, event_key, language, salience):
        self.conn.execute(
            "INSERT OR REPLACE INTO bridge_events (event_key, language, salience) VALUES (?, ?, ?)",
            (event_key, language, float(salience)),
        )
        rows = self.conn.execute(
            "SELECT event_key FROM bridge_events ORDER BY salience DESC"
        ).fetchall()
        if len(rows) > MAX_ENTRIES:
            for (victim,) in rows[MAX_ENTRIES:]:
                self.conn.execute("DELETE FROM bridge_events WHERE event_key = ?", (victim,))
        self.conn.commit()
        return self.count()

    def count(self):
        return int(self.conn.execute("SELECT COUNT(*) FROM bridge_events").fetchone()[0])

    def close(self):
        self.conn.close()
