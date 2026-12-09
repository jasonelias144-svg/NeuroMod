from __future__ import annotations

import json
import os
import re
import sqlite3
import tempfile
import threading
import time
import unittest
from typing import Any, Dict, List, Optional

from fractal_hardened import ThreadSafeScratchpad
from fractal_ummi_v2 import Budget, Request, Response
from order1_substrate import (
    BackendProfile,
    BackendResult,
    CallableBackend,
    ModelBackend,
    SwappableOrder1Module,
)


# =============================================================================
# 1. PER-MODULE LIGHTWEIGHT SQLITE MEMORY (Fast Episodic + Slow LoRA Export)
# =============================================================================

class ModuleMemoryDB:
    """
    Lightweight, portable SQLite database attached to a single Order-1 module.
    Implements Complementary Learning Systems (CLS):
      - Fast path: instant FTS5 episodic recall injected as few-shot context.
      - Slow path: exports curated verified episodes to JSONL for LoRA weight updates.
    """

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS episodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task TEXT NOT NULL,
                output_json TEXT NOT NULL,
                verified INTEGER NOT NULL,
                consolidated INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(
                task, output_json, content='episodes', content_rowid='id'
            );
            CREATE TRIGGER IF NOT EXISTS episodes_ai AFTER INSERT ON episodes BEGIN
                INSERT INTO episodes_fts(rowid, task, output_json)
                VALUES (new.id, new.task, new.output_json);
            END;
            """
        )
        self._conn.commit()

    def store_experience(self, task: str, output: Dict[str, Any], verified: bool) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO episodes (task, output_json, verified, consolidated, created_at) VALUES (?, ?, ?, 0, ?)",
                (task, json.dumps(output), int(verified), time.time()),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def retrieve_few_shot(self, task_query: str, limit: int = 2) -> List[Dict[str, Any]]:
        """Sub-millisecond FTS5 lookup of past verified episodes for instant adaptation."""
        tokens = re.findall(r"[A-Za-z0-9_]+", task_query)
        if not tokens:
            return []
        fts_query = " OR ".join(tokens[:8])
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT e.task, e.output_json
                FROM episodes_fts f
                JOIN episodes e ON e.id = f.rowid
                WHERE episodes_fts MATCH ? AND e.verified = 1
                ORDER BY bm25(episodes_fts)
                LIMIT ?
                """,
                (fts_query, limit),
            ).fetchall()
            return [{"task": r[0], "output": json.loads(r[1])} for r in rows]

    def export_lora_dataset(self, jsonl_path: str, system_prompt: str, min_examples: int = 2) -> int:
        """
        Slow-learning consolidation ("sleep cycle"):
        Exports unconsolidated verified episodes to standard chat JSONL for LoRA training
        (compatible with mlx-lm, unsloth, PEFT/TRL) and marks them consolidated=1.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, task, output_json FROM episodes WHERE verified = 1 AND consolidated = 0 ORDER BY id"
            ).fetchall()
            if len(rows) < min_examples:
                return 0
            with open(jsonl_path, "w", encoding="utf-8") as fh:
                for _, task, out_json in rows:
                    record = {
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": task},
                            {"role": "assistant", "content": out_json},
                        ]
                    }
                    fh.write(json.dumps(record) + "\n")
            ids = [(r[0],) for r in rows]
            self._conn.executemany("UPDATE episodes SET consolidated = 1 WHERE id = ?", ids)
            self._conn.commit()
            return len(rows)

    def close(self) -> None:
        with self._lock:
            self._conn.close()


# =============================================================================
# 2. DUAL-MEMORY ORDER-1 MODULE (Fast SQLite Recall + Slow LoRA Hot-Swap)
# =============================================================================

class LearningOrder1Module(SwappableOrder1Module):
    """Order-1 module equipped with its own private SQLite episodic database."""

    def __init__(
        self,
        module_id: str,
        capabilities: List[str],
        scratchpad: ThreadSafeScratchpad,
        backend: ModelBackend,
        memory_db: ModuleMemoryDB,
        few_shot_k: int = 2,
    ) -> None:
        super().__init__(module_id, capabilities, scratchpad, backend)
        self.memory = memory_db
        self.few_shot_k = few_shot_k

    def invoke(self, req: Request) -> Response:
        # Fast-learning path: enrich request payload with private SQLite episodic recall
        recalled = self.memory.retrieve_few_shot(req.task, limit=self.few_shot_k)
        enriched_req = Request(
            task=req.task,
            payload={**req.payload, "module_memory": recalled},
            scratchpad_ref=req.scratchpad_ref,
            budget=req.budget,
            priors=req.priors,
        )
        return super().invoke(enriched_req)

    def learn_from_outcome(self, task: str, output: Dict[str, Any], verified: bool) -> None:
        """Record fast episodic experience immediately after boundary verification."""
        self.memory.store_experience(task, output, verified=verified)

    def consolidate_and_upgrade(
        self,
        jsonl_path: str,
        system_prompt: str,
        trainer_fn: Optional[callable] = None,
        min_examples: int = 2,
    ) -> int:
        """
        Slow-learning path: export new verified episodes to LoRA JSONL, optionally run
        local LoRA trainer_fn(jsonl_path) -> new ModelBackend, and hot-swap weights in place.
        """
        exported = self.memory.export_lora_dataset(jsonl_path, system_prompt, min_examples=min_examples)
        if exported > 0 and trainer_fn is not None:
            upgraded_backend = trainer_fn(jsonl_path)
            self.swap_backend(upgraded_backend)
        return exported


# =============================================================================
# 3. UNIT TESTS: FAST EPISODIC ADAPTATION & SLOW LORA CONSOLIDATION
# =============================================================================

class TestComplementaryLearningModule(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmpdir.name, "sql_module.db")
        self.jsonl_path = os.path.join(self.tmpdir.name, "lora_train.jsonl")
        self.mem = ModuleMemoryDB(self.db_path)

    def tearDown(self) -> None:
        self.mem.close()
        self.tmpdir.cleanup()

    def test_fast_episodic_recall_improves_next_call_immediately(self) -> None:
        sb = ThreadSafeScratchpad()

        # Backend succeeds ONLY when it sees a relevant past example in `module_memory`
        def memory_aware_slm(req: Request, _sb) -> BackendResult:
            past = req.payload.get("module_memory", [])
            if past:
                return BackendResult({"sql": past[0]["output"]["sql"], "used_memory": True}, 0.94, 80)
            return BackendResult({"sql": "SELECT wrong FROM users;", "used_memory": False}, 0.55, 80)

        mod = LearningOrder1Module(
            "sql-learner-1.5b", ["sql"], sb,
            CallableBackend(BackendProfile("local", "qwen2.5:1.5b", "lightweight", 85, 1.0), memory_aware_slm),
            self.mem,
        )

        # Call 1: Cold memory -> misses
        r1 = mod.invoke(Request("Select active users by status_code", {}, sb.create(), Budget(1, 2000, 200)))
        self.assertFalse(r1.output["used_memory"])

        # Fast learning: store verified correction in the module's private SQLite DB
        mod.learn_from_outcome("Select active users by status_code", {"sql": "SELECT id FROM users WHERE status_code = 1;"}, verified=True)

        # Call 2: Instant improvement via FTS5 recall with zero weight updates!
        r2 = mod.invoke(Request("Fetch active users using status_code", {}, sb.create(), Budget(1, 2000, 200)))
        self.assertTrue(r2.output["used_memory"])
        self.assertEqual(r2.output["sql"], "SELECT id FROM users WHERE status_code = 1;")

    def test_slow_lora_consolidation_exports_jsonl_and_hot_swaps_adapter(self) -> None:
        sb = ThreadSafeScratchpad()
        base_backend = CallableBackend(
            BackendProfile("local", "qwen2.5:1.5b-base", "lightweight", 90, 1.0),
            lambda r, _: BackendResult({"ver": "base"}, 0.80, 90),
        )
        mod = LearningOrder1Module("sql-learner", ["sql"], sb, base_backend, self.mem)

        mod.learn_from_outcome("Count active users", {"sql": "SELECT COUNT(*) FROM users WHERE status_code = 1;"}, verified=True)
        mod.learn_from_outcome("List distinct regions", {"sql": "SELECT DISTINCT region FROM orders;"}, verified=True)
        mod.learn_from_outcome("Failed attempt", {"sql": "BAD SQL"}, verified=False)  # Must NOT be exported

        def mock_lora_trainer(path: str) -> ModelBackend:
            with open(path, "r", encoding="utf-8") as fh:
                lines = [json.loads(line) for line in fh]
            self.assertEqual(len(lines), 2)
            self.assertEqual(lines[0]["messages"][1]["content"], "Count active users")
            return CallableBackend(
                BackendProfile("local-lora", "qwen2.5:1.5b+sql-lora-v1", "lightweight", 90, 1.0),
                lambda r, _: BackendResult({"ver": "lora-v1"}, 0.95, 85),
            )

        exported = mod.consolidate_and_upgrade(self.jsonl_path, "Return SQL JSON.", trainer_fn=mock_lora_trainer, min_examples=2)
        self.assertEqual(exported, 2)
        self.assertIn("sql-lora-v1", mod.invoke(Request("test", {}, sb.create(), Budget(1, 1000, 100))).trace_summary)

        # Idempotent: calling consolidate again exports 0 until new verified episodes arrive
        self.assertEqual(mod.consolidate_and_upgrade(self.jsonl_path, "Return SQL JSON.", min_examples=1), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
