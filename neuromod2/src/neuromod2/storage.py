"""One SQLite file per occupant. Episodes and scratch entries use the v1 formats."""

import io
import json
import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import torch

from .model import BinaryNeuron


class Memory:
    def __init__(self, path: str | Path, *, capacity: int = 500):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.db = sqlite3.connect(path, timeout=10)
        try:
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS episodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, task TEXT NOT NULL,
                    output_json TEXT NOT NULL, verified INTEGER NOT NULL,
                    consolidated INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(
                    task, output_json, content='episodes', content_rowid='id'
                );
                CREATE TRIGGER IF NOT EXISTS episodes_ai AFTER INSERT ON episodes BEGIN
                    INSERT INTO episodes_fts(rowid, task, output_json)
                    VALUES(new.id, new.task, new.output_json);
                END;
                CREATE TRIGGER IF NOT EXISTS episodes_ad AFTER DELETE ON episodes BEGIN
                    INSERT INTO episodes_fts(episodes_fts,rowid,task,output_json)
                    VALUES('delete',old.id,old.task,old.output_json);
                END;
                CREATE TABLE IF NOT EXISTS scratchpad (
                    ref TEXT NOT NULL, key TEXT NOT NULL, value_json TEXT NOT NULL,
                    PRIMARY KEY(ref,key)
                );
                CREATE TABLE IF NOT EXISTS trust_matrix (
                    owner_id TEXT NOT NULL, domain TEXT NOT NULL, module_id TEXT NOT NULL,
                    trust REAL NOT NULL, calibration_bias REAL NOT NULL, calls INTEGER NOT NULL,
                    updated_at REAL NOT NULL, PRIMARY KEY(owner_id,domain,module_id)
                );
                CREATE TABLE IF NOT EXISTS n2_checkpoint (
                    name TEXT PRIMARY KEY, inputs INTEGER NOT NULL, weights BLOB NOT NULL
                );
            """)
            self.bounded_schema = "last_accessed" in {
                row[1] for row in self.db.execute("PRAGMA table_info(episodes)")
            }
        except BaseException:
            self.db.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.db.close()

    def remember(self, task, answer, *, verified: bool):
        encoded = json.dumps(answer, allow_nan=False)
        now = time.time()
        fields = "task,output_json,verified,created_at"
        args = [task, encoded, int(verified), now]
        if self.bounded_schema:
            fields += ",last_accessed"
            args.append(now)
        with self.db:
            self.db.execute(
                f"INSERT INTO episodes({fields}) VALUES({','.join('?' for _ in args)})",
                args,
            )
            self.db.execute(
                """
                DELETE FROM episodes WHERE id IN (
                    SELECT id FROM episodes ORDER BY verified DESC, id DESC LIMIT -1 OFFSET ?
                )
            """,
                (self.capacity,),
            )

    def recall(self, query: str, limit: int = 3) -> list:
        tokens = re.findall(r"\w+", query)[:8]
        if not tokens or limit <= 0:
            return []
        terms = " OR ".join(f'"{token}"' for token in tokens)
        rows = self.db.execute(
            """
            SELECT e.task, e.output_json FROM episodes_fts JOIN episodes e
              ON e.id=episodes_fts.rowid WHERE episodes_fts MATCH ? AND e.verified=1
            ORDER BY bm25(episodes_fts), e.id DESC LIMIT ?
        """,
            (terms, limit),
        )
        return [(task, json.loads(output)) for task, output in rows]

    def exact_answer(self, task, features):
        rows = self.db.execute(
            """SELECT output_json FROM episodes
            WHERE task=? AND verified=1 ORDER BY id DESC""",
            (task,),
        )
        for (encoded,) in rows:
            item = json.loads(encoded)
            if isinstance(item, dict) and item.get("features") == list(features):
                answer = item.get("answer")
                if type(answer) is int:
                    return answer
        return None

    def put(self, ref, key, value):
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO scratchpad VALUES(?,?,?)",
                (ref, key, json.dumps(value, allow_nan=False)),
            )

    def get(self, ref, key):
        row = self.db.execute(
            "SELECT value_json FROM scratchpad WHERE ref=? AND key=?", (ref, key)
        ).fetchone()
        return json.loads(row[0]) if row else None

    def trust(self, owner, domain, module):
        row = self.db.execute(
            """SELECT trust FROM trust_matrix
            WHERE owner_id=? AND domain=? AND module_id=?""",
            (owner, domain, module),
        ).fetchone()
        return row[0] if row else 0.5

    def feedback(self, owner, domain, module, accepted):
        # Updating from the row inside SQLite preserves concurrent observations.
        with self.db:
            self.db.execute(
                """
                INSERT INTO trust_matrix VALUES(?,?,?,?,0,1,?)
                ON CONFLICT(owner_id,domain,module_id) DO UPDATE SET
                trust=(trust_matrix.trust*(trust_matrix.calls+1)+?)/(trust_matrix.calls+2),
                calls=trust_matrix.calls+1, updated_at=excluded.updated_at
            """,
                (
                    owner,
                    domain,
                    module,
                    (0.5 + accepted) / 2,
                    time.time(),
                    int(accepted),
                ),
            )

    def save(self, name: str, model: BinaryNeuron):
        with closing(io.BytesIO()) as stream:
            torch.save(model.state_dict(), stream)
            with self.db:
                self.db.execute(
                    "INSERT OR REPLACE INTO n2_checkpoint VALUES(?,?,?)",
                    (name, model.weights.numel(), stream.getvalue()),
                )

    def load(self, name: str) -> BinaryNeuron:
        row = self.db.execute(
            "SELECT inputs,weights FROM n2_checkpoint WHERE name=?", (name,)
        ).fetchone()
        if row is None:
            raise KeyError(name)
        model = BinaryNeuron(row[0])
        model.load_state_dict(
            torch.load(io.BytesIO(row[1]), map_location="cpu", weights_only=True)
        )
        return model
