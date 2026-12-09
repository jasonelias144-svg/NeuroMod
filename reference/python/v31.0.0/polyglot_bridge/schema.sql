CREATE TABLE IF NOT EXISTS bridge_events (
    event_key TEXT PRIMARY KEY,
    language TEXT NOT NULL,
    salience REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_bridge_sal ON bridge_events(salience DESC);
