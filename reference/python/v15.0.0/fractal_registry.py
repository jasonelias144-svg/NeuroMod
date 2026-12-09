from __future__ import annotations

import os
import sqlite3
import tempfile
import threading
import time
import unittest
from typing import Any, Dict, List, Optional

from fractal_hardened import ThreadSafeScratchpad
from fractal_ummi_v2 import Budget, Manifest, Request, Response, UMMIModule
from order1_substrate import BackendProfile, BackendResult, CallableBackend, SwappableOrder1Module


# =============================================================================
# 1. DYNAMIC MODULE REGISTRY (Hot-Plug Discovery Across Arbitrary Orders)
# =============================================================================

class ModuleRegistry:
    """
    Thread-safe catalog where Order-1, Order-2, and Order-N black boxes
    register by Manifest so higher-order commanders discover peers dynamically.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._modules: Dict[str, UMMIModule] = {}

    def register(self, module: UMMIModule) -> None:
        with self._lock:
            self._modules[module.manifest.id] = module

    def unregister(self, module_id: str) -> None:
        with self._lock:
            self._modules.pop(module_id, None)

    def get(self, module_id: str) -> Optional[UMMIModule]:
        with self._lock:
            return self._modules.get(module_id)

    def find_by_capability(
        self,
        capability: str,
        max_order: Optional[int] = None,
        max_cost: Optional[float] = None,
    ) -> List[UMMIModule]:
        with self._lock:
            matches = [
                m for m in self._modules.values()
                if capability in m.manifest.capabilities
                and (max_order is None or m.manifest.order <= max_order)
                and (max_cost is None or m.manifest.relative_cost <= max_cost)
            ]
            return sorted(matches, key=lambda m: (m.manifest.relative_cost, m.manifest.median_ms))


# =============================================================================
# 2. SQLITE TELEMETRY LEDGER (Fractal Observability Across Orders)
# =============================================================================

class TelemetryLedger:
    """Records lightweight execution spans for every Order-N call into WAL SQLite."""

    def __init__(self, db_path: str) -> None:
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS spans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                module_id TEXT NOT NULL,
                order_level INTEGER NOT NULL,
                status TEXT NOT NULL,
                latency_ms INTEGER NOT NULL,
                tokens_used INTEGER NOT NULL,
                confidence REAL NOT NULL,
                calibration_delta REAL NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        self._conn.commit()

    def record(self, run_id: str, manifest: Manifest, res: Response) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO spans
                    (run_id, module_id, order_level, status, latency_ms, tokens_used, confidence, calibration_delta, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    manifest.id,
                    manifest.order,
                    res.status,
                    res.latency_ms,
                    res.tokens_used,
                    res.confidence,
                    res.error_signals.calibration_delta,
                    time.time(),
                ),
            )
            self._conn.commit()

    def summary_by_module(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT
                    module_id,
                    order_level,
                    COUNT(*) AS calls,
                    ROUND(AVG(latency_ms), 1) AS avg_ms,
                    SUM(tokens_used) AS total_tokens,
                    ROUND(AVG(confidence), 3) AS avg_conf
                FROM spans
                GROUP BY module_id, order_level
                ORDER BY order_level DESC, total_tokens DESC
                """
            ).fetchall()
            return [
                {
                    "module_id": r[0],
                    "order": r[1],
                    "calls": r[2],
                    "avg_ms": r[3],
                    "total_tokens": r[4],
                    "avg_conf": r[5],
                }
                for r in rows
            ]

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class ObservedModule(UMMIModule):
    """Transparent UMMI decorator that logs every invoke() span to TelemetryLedger."""

    def __init__(self, inner: UMMIModule, ledger: TelemetryLedger) -> None:
        super().__init__(inner.manifest, inner.scratchpad)
        self._inner = inner
        self._ledger = ledger

    def invoke(self, req: Request) -> Response:
        res = self._inner.invoke(req)
        self._ledger.record(req.scratchpad_ref, self._inner.manifest, res)
        return res


# =============================================================================
# 3. UNIT TESTS: HOT-PLUG DISCOVERY & TELEMETRY AGGREGATION
# =============================================================================

class TestRegistryAndTelemetry(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmpdir.name, "telemetry.db")
        self.ledger = TelemetryLedger(self.db_path)

    def tearDown(self) -> None:
        self.ledger.close()
        self.tmpdir.cleanup()

    def test_dynamic_capability_discovery_and_hot_unplug(self) -> None:
        sb = ThreadSafeScratchpad()
        reg = ModuleRegistry()
        cheap_sql = SwappableOrder1Module(
            "sql-1.5b", ["sql"], sb,
            CallableBackend(BackendProfile("local", "1.5b", "lightweight", 80, 1.0),
                            lambda r, _: BackendResult({"sql": "SELECT 1;"}, 0.90, 50)),
        )
        frontier_sql = SwappableOrder1Module(
            "sql-pro", ["sql", "reasoning"], sb,
            CallableBackend(BackendProfile("cloud", "pro", "frontier", 1500, 20.0),
                            lambda r, _: BackendResult({"sql": "SELECT 1;"}, 0.98, 200)),
        )
        reg.register(frontier_sql)
        reg.register(cheap_sql)

        # Sorted cheapest-first; cost filter excludes frontier
        all_sql = [m.manifest.id for m in reg.find_by_capability("sql")]
        self.assertEqual(all_sql, ["sql-1.5b", "sql-pro"])
        budget_sql = [m.manifest.id for m in reg.find_by_capability("sql", max_cost=5.0)]
        self.assertEqual(budget_sql, ["sql-1.5b"])

        reg.unregister("sql-1.5b")
        self.assertEqual([m.manifest.id for m in reg.find_by_capability("sql")], ["sql-pro"])

    def test_observed_module_logs_spans_to_sqlite_ledger(self) -> None:
        sb = ThreadSafeScratchpad()
        raw = SwappableOrder1Module(
            "sql-1.5b", ["sql"], sb,
            CallableBackend(BackendProfile("local", "1.5b", "lightweight", 80, 1.0),
                            lambda r, _: BackendResult({"sql": "SELECT 1;"}, 0.92, 60)),
        )
        obs = ObservedModule(raw, self.ledger)
        for _ in range(3):
            res = obs.invoke(Request("q", {}, sb.create(), Budget(1, 2000, 200)))
            self.assertEqual(res.status, "ok")

        summary = self.ledger.summary_by_module()
        self.assertEqual(len(summary), 1)
        self.assertEqual(summary[0]["module_id"], "sql-1.5b")
        self.assertEqual(summary[0]["calls"], 3)
        self.assertEqual(summary[0]["total_tokens"], 180)
        self.assertAlmostEqual(summary[0]["avg_conf"], 0.92)


if __name__ == "__main__":
    unittest.main(verbosity=2)
