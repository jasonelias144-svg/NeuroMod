from __future__ import annotations

import json
import os
import re
import sqlite3
import tempfile
import threading
import time
import unittest
from typing import Any, Dict, List


class BoundedModuleMemoryDB:
    """
    Self-pruning per-module SQLite + FTS5 memory store.
    Retention priority (highest to lowest):
      1. Unconsolidated verified episodes (waiting for next LoRA consolidation)
      2. High-utility consolidated episodes (frequently recalled via hit_count / recency)
      3. Unused consolidated episodes (knowledge already baked into LoRA weights)
      4. Old unverified failures (pruned first)
    """

    def __init__(
        self,
        db_path: str,
        max_episodes: int = 500,
        max_unverified: int = 50,
    ) -> None:
        self.db_path = db_path
        self.max_episodes = max_episodes
        self.max_unverified = max_unverified
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA auto_vacuum=INCREMENTAL;")
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS episodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task TEXT NOT NULL,
                output_json TEXT NOT NULL,
                verified INTEGER NOT NULL,
                consolidated INTEGER NOT NULL DEFAULT 0,
                hit_count INTEGER NOT NULL DEFAULT 0,
                last_accessed REAL NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(
                task, output_json, content='episodes', content_rowid='id'
            );
            CREATE TRIGGER IF NOT EXISTS episodes_ai AFTER INSERT ON episodes BEGIN
                INSERT INTO episodes_fts(rowid, task, output_json)
                VALUES (new.id, new.task, new.output_json);
            END;
            CREATE TRIGGER IF NOT EXISTS episodes_ad AFTER DELETE ON episodes BEGIN
                INSERT INTO episodes_fts(episodes_fts, rowid, task, output_json)
                VALUES ('delete', old.id, old.task, old.output_json);
            END;
            """
        )
        self._conn.commit()

    def store_experience(self, task: str, output: Dict[str, Any], verified: bool) -> int:
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO episodes (task, output_json, verified, consolidated, hit_count, last_accessed, created_at)
                VALUES (?, ?, ?, 0, 0, ?, ?)
                """,
                (task, json.dumps(output), int(verified), now, now),
            )
            self._conn.commit()
            row_id = int(cur.lastrowid)
            self.prune()
            return row_id

    def retrieve_few_shot(self, task_query: str, limit: int = 2) -> List[Dict[str, Any]]:
        tokens = re.findall(r"[A-Za-z0-9_]+", task_query)
        if not tokens:
            return []
        fts_query = " OR ".join(tokens[:8])
        now = time.time()
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT e.id, e.task, e.output_json
                FROM episodes_fts f
                JOIN episodes e ON e.id = f.rowid
                WHERE episodes_fts MATCH ? AND e.verified = 1
                ORDER BY bm25(episodes_fts)
                LIMIT ?
                """,
                (fts_query, limit),
            ).fetchall()
            if rows:
                self._conn.executemany(
                    "UPDATE episodes SET hit_count = hit_count + 1, last_accessed = ? WHERE id = ?",
                    [(now, r[0]) for r in rows],
                )
                self._conn.commit()
            return [{"id": r[0], "task": r[1], "output": json.loads(r[2])} for r in rows]

    def mark_consolidated(self, episode_ids: List[int]) -> None:
        with self._lock:
            self._conn.executemany(
                "UPDATE episodes SET consolidated = 1 WHERE id = ?", [(i,) for i in episode_ids]
            )
            self._conn.commit()

    def count(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0])

    def prune(self) -> int:
        """Enforces bounded retention while protecting unconsolidated & high-utility episodes."""
        deleted = 0
        with self._lock:
            # 1. Trim excess unverified failures first (oldest first)
            cur = self._conn.execute(
                """
                DELETE FROM episodes WHERE id IN (
                    SELECT id FROM episodes
                    WHERE verified = 0
                    ORDER BY created_at DESC
                    LIMIT -1 OFFSET ?
                )
                """,
                (self.max_unverified,),
            )
            deleted += cur.rowcount

            # 2. If total count still exceeds max_episodes, evict lowest-priority rows:
            #    priority: unverified -> consolidated (lowest hit_count, oldest access) -> unconsolidated oldest
            total = self.count()
            overflow = total - self.max_episodes
            if overflow > 0:
                cur = self._conn.execute(
                    """
                    DELETE FROM episodes WHERE id IN (
                        SELECT id FROM episodes
                        ORDER BY
                            verified ASC,
                            consolidated DESC,
                            hit_count ASC,
                            last_accessed ASC
                        LIMIT ?
                    )
                    """,
                    (overflow,),
                )
                deleted += cur.rowcount

            if deleted > 0:
                self._conn.commit()
                self._conn.execute("PRAGMA incremental_vacuum(32);")
            return deleted

    def close(self) -> None:
        with self._lock:
            self._conn.close()


# =============================================================================
# UNIT TESTS: BOUNDED RETENTION, UTILITY PROTECTION & FTS5 SYNC
# =============================================================================

class TestBoundedModuleMemory(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmpdir.name, "bounded.db")

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_strict_row_cap_and_unverified_eviction(self) -> None:
        db = BoundedModuleMemoryDB(self.db_path, max_episodes=20, max_unverified=3)
        for i in range(15):
            db.store_experience(f"failed attempt {i}", {"err": i}, verified=False)
        self.assertEqual(db.count(), 3)  # Unverified buffer strictly capped

        for i in range(50):
            db.store_experience(f"verified sql query {i}", {"sql": f"SELECT {i};"}, verified=True)
        self.assertLessEqual(db.count(), 20)
        db.close()

    def test_pruning_protects_unconsolidated_and_high_hit_episodes(self) -> None:
        db = BoundedModuleMemoryDB(self.db_path, max_episodes=4, max_unverified=1)

        # 2 consolidated episodes: one unused ("stale_alpha"), one frequently recalled ("hot_beta")
        stale_id = db.store_experience("stale_alpha unused query", {"sql": "SELECT 0;"}, verified=True)
        hot_id = db.store_experience("hot_beta active users query", {"sql": "SELECT 1;"}, verified=True)
        db.mark_consolidated([stale_id, hot_id])

        # Recall hot_beta 3 times so its hit_count rises
        for _ in range(3):
            hits = db.retrieve_few_shot("hot_beta active users")
            self.assertEqual(hits[0]["id"], hot_id)

        # Insert 3 fresh unconsolidated verified episodes -> triggers pruning to max_episodes=4
        fresh_ids = [
            db.store_experience(f"fresh_gamma_{i} query", {"sql": f"SELECT {i+2};"}, verified=True)
            for i in range(3)
        ]

        self.assertEqual(db.count(), 4)
        # stale_alpha must be evicted first; hot_beta and all 3 fresh unconsolidated must survive!
        self.assertEqual(db.retrieve_few_shot("stale_alpha"), [])  # Also confirms FTS5 delete trigger works!
        self.assertEqual(db.retrieve_few_shot("hot_beta")[0]["id"], hot_id)
        for idx, fid in enumerate(fresh_ids):
            self.assertEqual(db.retrieve_few_shot(f"fresh_gamma_{idx}")[0]["id"], fid)
        db.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
