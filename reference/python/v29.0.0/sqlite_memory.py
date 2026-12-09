from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import threading
import time
import unittest
import uuid
from typing import Any, Dict, List, Optional, Tuple

from executable_emergence import DomainPlasticTrustMatrix, EXEC_SUITE, Order2DomainCascade, _GOOD_ANSWERS
from fractal_ummi_v2 import Budget, DownwardPriors, Manifest, Request, Scratchpad, TrustRecord
from order1_substrate import BackendProfile, BackendResult, CallableBackend, SwappableOrder1Module


# =============================================================================
# 1. SQLITE-BACKED PLASTIC TRUST MATRIX (Persists Learned Routing Across Restarts)
# =============================================================================

class SQLiteTrustMatrix(DomainPlasticTrustMatrix):
    """WAL-mode SQLite persistence for learned domain trust & calibration bias."""

    def __init__(
        self,
        db_path: str,
        owner_id: str,
        module_ids: List[str],
        initial_trust: float = 0.80,
        lr: float = 0.40,
    ) -> None:
        super().__init__(module_ids, initial_trust=initial_trust, lr=lr)
        self.db_path = db_path
        self.owner_id = owner_id
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS trust_matrix (
                owner_id TEXT NOT NULL,
                domain TEXT NOT NULL,
                module_id TEXT NOT NULL,
                trust REAL NOT NULL,
                calibration_bias REAL NOT NULL,
                calls INTEGER NOT NULL,
                updated_at REAL NOT NULL,
                PRIMARY KEY (owner_id, domain, module_id)
            )
            """
        )
        self._conn.commit()
        self._load_existing()

    def _load_existing(self) -> None:
        with self._lock:
            cur = self._conn.execute(
                "SELECT domain, module_id, trust, calibration_bias, calls FROM trust_matrix WHERE owner_id = ?",
                (self.owner_id,),
            )
            for domain, mid, trust, bias, calls in cur.fetchall():
                self.records[(domain, mid)] = TrustRecord(trust=trust, calibration_bias=bias, calls=calls)

    def update(self, domain: str, mid: str, reported_conf: float, passed: bool) -> float:
        with self._lock:
            delta = super().update(domain, mid, reported_conf, passed)
            rec = self.records[(domain, mid)]
            self._conn.execute(
                """
                INSERT INTO trust_matrix (owner_id, domain, module_id, trust, calibration_bias, calls, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(owner_id, domain, module_id) DO UPDATE SET
                    trust = excluded.trust,
                    calibration_bias = excluded.calibration_bias,
                    calls = excluded.calls,
                    updated_at = excluded.updated_at
                """,
                (self.owner_id, domain, mid, rec.trust, rec.calibration_bias, rec.calls, time.time()),
            )
            self._conn.commit()
            return delta

    def close(self) -> None:
        with self._lock:
            self._conn.close()


# =============================================================================
# 2. SQLITE SHARED SCRATCHPAD + FTS5 EPISODIC MEMORY
# =============================================================================

class SQLiteScratchpad(Scratchpad):
    """Durable, ACID-safe shared blackboard + FTS5 episodic recall in one .db file."""

    def __init__(self, db_path: str) -> None:
        super().__init__()
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS scratchpad (
                ref TEXT NOT NULL,
                key TEXT NOT NULL,
                value_json TEXT NOT NULL,
                PRIMARY KEY (ref, key)
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS episodic_fts USING fts5(
                task, domain, winner_module, output_json, confidence UNINDEXED
            );
            """
        )
        self._conn.commit()

    def create(self, initial: Optional[Dict[str, Any]] = None) -> str:
        ref = f"sb://{uuid.uuid4().hex[:8]}"
        if initial:
            with self._lock:
                for k, v in initial.items():
                    self.write(ref, k, v)
        return ref

    def write(self, ref: str, key: str, value: Any) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO scratchpad (ref, key, value_json) VALUES (?, ?, ?)
                ON CONFLICT(ref, key) DO UPDATE SET value_json = excluded.value_json
                """,
                (ref, key, json.dumps(value)),
            )
            self._conn.commit()

    def read(self, ref: str, key: Optional[str] = None) -> Any:
        with self._lock:
            if key is not None:
                row = self._conn.execute(
                    "SELECT value_json FROM scratchpad WHERE ref = ? AND key = ?", (ref, key)
                ).fetchone()
                return json.loads(row[0]) if row else None
            rows = self._conn.execute(
                "SELECT key, value_json FROM scratchpad WHERE ref = ?", (ref,)
            ).fetchall()
            return {k: json.loads(v) for k, v in rows}

    def record_episode(self, task: str, domain: str, winner: str, output: Dict[str, Any], confidence: float) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO episodic_fts (task, domain, winner_module, output_json, confidence) VALUES (?, ?, ?, ?, ?)",
                (task, domain, winner, json.dumps(output), str(confidence)),
            )
            self._conn.commit()

    def recall_similar(self, query: str, limit: int = 3) -> List[Dict[str, Any]]:
        """Instant local full-text recall of past verified solutions via SQLite FTS5."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT task, domain, winner_module, output_json, confidence
                FROM episodic_fts WHERE episodic_fts MATCH ? ORDER BY rank LIMIT ?
                """,
                (query, limit),
            ).fetchall()
            return [
                {
                    "task": r[0],
                    "domain": r[1],
                    "winner": r[2],
                    "output": json.loads(r[3]),
                    "confidence": float(r[4]),
                }
                for r in rows
            ]

    def close(self) -> None:
        with self._lock:
            self._conn.close()


# =============================================================================
# 3. VERIFICATION SUITE: RESTART PERSISTENCE & FTS5 EPISODIC RECALL
# =============================================================================

class TestSQLiteFractalMemory(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmpdir.name, "fractal_memory.db")

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _build_o2(self, sb: SQLiteScratchpad, trust: SQLiteTrustMatrix) -> Order2DomainCascade:
        task_map = {t.id: t for t in EXEC_SUITE}
        spec_a = SwappableOrder1Module(
            "slm-sql-1.5b", ["sql"], sb,
            CallableBackend(
                BackendProfile("local", "sql-1.5b", "lightweight", 90, 1.0),
                lambda r, _: BackendResult(
                    {"answer": _GOOD_ANSWERS[r.payload["tid"]] if r.payload["domain"] == "sql" else "BAD"}, 0.90, 95
                ),
            ),
        )
        spec_b = SwappableOrder1Module(
            "slm-code-3b", ["python", "regex"], sb,
            CallableBackend(
                BackendProfile("local", "code-3b", "lightweight", 140, 1.5),
                lambda r, _: BackendResult(
                    {"answer": _GOOD_ANSWERS[r.payload["tid"]] if r.payload["domain"] != "sql" else "BAD"}, 0.90, 110
                ),
            ),
        )
        verifier = SwappableOrder1Module(
            "exec-verifier", ["verify"], sb,
            CallableBackend(
                BackendProfile("sandbox", "sqlite+ast+re", "deterministic", 8, 0.05),
                lambda r, s: (
                    lambda chk: BackendResult({"passed": chk[0]}, 0.99, 0)
                )(task_map[r.payload["tid"]].check_fn(str((s.read(r.scratchpad_ref, "candidate") or {}).get("answer", "")))),
            ),
        )
        return Order2DomainCascade(
            Manifest("persistent-o2", 2, ["sql", "python", "regex"], 200, 1.5),
            sb, {"slm-sql-1.5b": spec_a, "slm-code-3b": spec_b}, verifier, trust,
        )

    def test_learned_division_of_labor_survives_full_restart(self) -> None:
        # Session 1: Cold start learns domain ownership and persists to SQLite
        sb1 = SQLiteScratchpad(self.db_path)
        trust1 = SQLiteTrustMatrix(self.db_path, "o2-main", ["slm-sql-1.5b", "slm-code-3b"], lr=0.45)
        o2_session1 = self._build_o2(sb1, trust1)
        s1_escalations = 0
        for t in EXEC_SUITE:
            res = o2_session1.invoke(
                Request(t.prompt, {"tid": t.id, "domain": t.domain}, sb1.create(), Budget(2, 4000, 500), DownwardPriors(exploration_temp=0.05))
            )
            self.assertEqual(res.status, "ok")
            s1_escalations += int("escalated" in res.trace_summary)
            sb1.record_episode(t.prompt, t.domain, res.trace_summary, res.output, res.confidence)
        sb1.close()
        trust1.close()
        self.assertGreater(s1_escalations, 0)

        # Session 2: Brand-new objects reload SQLite -> 0 escalations from the very first call!
        sb2 = SQLiteScratchpad(self.db_path)
        trust2 = SQLiteTrustMatrix(self.db_path, "o2-main", ["slm-sql-1.5b", "slm-code-3b"], lr=0.45)
        o2_session2 = self._build_o2(sb2, trust2)
        s2_escalations = 0
        for t in EXEC_SUITE:
            res = o2_session2.invoke(
                Request(t.prompt, {"tid": t.id, "domain": t.domain}, sb2.create(), Budget(2, 4000, 500), DownwardPriors(exploration_temp=0.05))
            )
            self.assertEqual(res.status, "ok")
            s2_escalations += int("escalated" in res.trace_summary)
        self.assertEqual(s2_escalations, 0)

        # Verify FTS5 episodic recall works instantaneously across restarts
        hits = sb2.recall_similar("region OR zip")
        self.assertEqual(len(hits), 2)
        domains_recalled = {h["domain"] for h in hits}
        self.assertEqual(domains_recalled, {"sql", "regex"})
        sb2.close()
        trust2.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
