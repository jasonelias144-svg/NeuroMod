from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
import threading
import time
import unittest
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from fractal_hardened import ThreadSafeScratchpad
from fractal_ummi_v2 import (
    Budget,
    DownwardPriors,
    Manifest,
    Request,
    Response,
    UMMIModule,
    UpwardErrorSignals,
)
from order1_substrate import (
    BackendProfile,
    BackendResult,
    CallableBackend,
    SwappableOrder1Module,
)


# =============================================================================
# 1. PER-ORDER SQLITE L1 CACHE (CPU-Style Sub-Millisecond Short-Circuit)
# =============================================================================

class OrderL1Cache:
    """Tiny WAL-mode SQLite L1 cache attached to any promoted order boundary."""

    def __init__(self, db_path: str, ttl_seconds: float = 3600.0) -> None:
        self.ttl_seconds = ttl_seconds
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS l1_cache (
                cache_key TEXT PRIMARY KEY,
                output_json TEXT NOT NULL,
                confidence REAL NOT NULL,
                expires_at REAL NOT NULL
            )
            """
        )
        self._conn.commit()

    @staticmethod
    def make_key(module_id: str, task: str, risk_posture: str) -> str:
        norm = f"{module_id}|{risk_posture}|{' '.join(task.lower().split())}"
        return hashlib.sha256(norm.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Optional[tuple[Dict[str, Any], float]]:
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT output_json, confidence, expires_at FROM l1_cache WHERE cache_key = ?", (key,)
            ).fetchone()
            if not row:
                return None
            if row[2] < now:
                self._conn.execute("DELETE FROM l1_cache WHERE cache_key = ?", (key,))
                self._conn.commit()
                return None
            return json.loads(row[0]), float(row[1])

    def put(self, key: str, output: Dict[str, Any], confidence: float) -> None:
        expires = time.time() + self.ttl_seconds
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO l1_cache (cache_key, output_json, confidence, expires_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    output_json = excluded.output_json,
                    confidence = excluded.confidence,
                    expires_at = excluded.expires_at
                """,
                (key, json.dumps(output), confidence, expires),
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()


# =============================================================================
# 2. TOPOLOGY KERNELS (With Upward Verified Fast-Exit Skip Connection)
# =============================================================================

class TopologyKernel(ABC):
    name: str

    @abstractmethod
    def execute(
        self,
        children: List[UMMIModule],
        req: Request,
        scratchpad: ThreadSafeScratchpad,
    ) -> tuple[str, Dict, float, int, List[UpwardErrorSignals], str]:
        ...


class PipelineKernel(TopologyKernel):
    """Sequential assembly line with ResNet-style upward fast-exit skip."""
    name = "pipeline"

    def execute(self, children, req, scratchpad):
        total_tokens = 0
        traces: List[str] = []
        child_errors: List[UpwardErrorSignals] = []
        current_payload = dict(req.payload)
        last_conf = 1.0
        child_budget = req.budget.slice_for_child(1.0 / max(1, len(children)))
        child_priors = req.priors.for_child()

        for child in children:
            res = child.invoke(Request(req.task, current_payload, req.scratchpad_ref, child_budget, child_priors))
            total_tokens += res.tokens_used
            traces.append(res.trace_summary)
            child_errors.append(res.error_signals)
            last_conf = min(last_conf, res.confidence)
            if res.status != "ok":
                clean_err_out = {k: v for k, v in res.output.items() if k != "cancel_token"}
                return res.status, clean_err_out, last_conf, total_tokens, child_errors, " -> ".join(traces)

            # Upward Residual Fast-Exit: skip remaining stages if deterministically verified
            if res.output.get("__fast_exit__") is True and res.confidence >= 0.98:
                clean_out = {k: v for k, v in res.output.items() if k not in ("__fast_exit__", "cancel_token")}
                return "ok", clean_out, res.confidence, total_tokens, child_errors, " -> ".join(traces) + " [fast_exit]"

            current_payload = {**current_payload, **res.output}

        clean_payload = {k: v for k, v in current_payload.items() if k != "cancel_token"}
        return "ok", clean_payload, round(last_conf, 3), total_tokens, child_errors, " -> ".join(traces)


class FallbackCascadeKernel(TopologyKernel):
    """Tries children in priority order until one meets the caller's min_confidence gate."""
    name = "fallback_cascade"

    def execute(self, children, req, scratchpad):
        total_tokens = 0
        traces: List[str] = []
        child_errors: List[UpwardErrorSignals] = []
        child_priors = req.priors.for_child()
        best_res: Optional[Response] = None

        for child in children:
            res = child.invoke(
                Request(req.task, req.payload, req.scratchpad_ref, req.budget.slice_for_child(0.5), child_priors)
            )
            total_tokens += res.tokens_used
            traces.append(res.trace_summary)
            child_errors.append(res.error_signals)
            if best_res is None or res.confidence > best_res.confidence:
                best_res = res
            if res.status == "ok" and res.confidence >= req.priors.min_confidence:
                return "ok", res.output, res.confidence, total_tokens, child_errors, " | ".join(traces)

        assert best_res is not None
        return best_res.status, best_res.output, best_res.confidence, total_tokens, child_errors, " | ".join(traces)


# =============================================================================
# 3. PROMOTED ORDER MODULE (Downward Root-Intent Skip + Per-Order L1 Cache)
# =============================================================================

class PromotedOrderModule(UMMIModule):
    def __init__(
        self,
        manifest: Manifest,
        scratchpad: ThreadSafeScratchpad,
        children: List[UMMIModule],
        kernel: TopologyKernel,
        l1_cache: Optional[OrderL1Cache] = None,
    ) -> None:
        super().__init__(manifest, scratchpad)
        self._children = children
        self._kernel = kernel
        self._l1_cache = l1_cache

    def invoke(self, req: Request) -> Response:
        if req.budget.remaining_depth <= 0:
            return Response(
                status="budget_exhausted",
                output={},
                confidence=0.0,
                latency_ms=1,
                tokens_used=0,
                trace_summary=f"[{self.manifest.id}|O{self.manifest.order}:depth_limit]",
            )

        # Downward Residual Skip: stamp immutable __root_intent__ once at the outermost entry
        if self.scratchpad.read(req.scratchpad_ref, "__root_intent__") is None:
            self.scratchpad.write(req.scratchpad_ref, "__root_intent__", req.task)

        # CPU-Style Per-Order L1 Cache lookup
        cache_key = None
        if self._l1_cache is not None:
            cache_key = OrderL1Cache.make_key(self.manifest.id, req.task, req.priors.risk_posture)
            hit = self._l1_cache.get(cache_key)
            if hit is not None:
                cached_out, cached_conf = hit
                return Response(
                    status="ok",
                    output=cached_out,
                    confidence=cached_conf,
                    latency_ms=1,
                    tokens_used=0,
                    trace_summary=f"[{self.manifest.id}|O{self.manifest.order}:L1_cache_hit]",
                )

        t0 = time.perf_counter()
        status, output, conf, tokens, child_errors, inner_trace = self._kernel.execute(
            self._children, req, self.scratchpad
        )
        elapsed_ms = max(1, int((time.perf_counter() - t0) * 1000))
        coarse_err = UpwardErrorSignals.coarse_grain(child_errors, resolved_claims=set())

        if self._l1_cache is not None and cache_key is not None and status == "ok" and conf >= req.priors.min_confidence:
            self._l1_cache.put(cache_key, output, conf)

        return Response(
            status=status,
            output=output,
            confidence=conf,
            latency_ms=elapsed_ms,
            tokens_used=tokens,
            trace_summary=f"[{self.manifest.id}|O{self.manifest.order}:{self._kernel.name}]({inner_trace})",
            error_signals=coarse_err,
        )


def promote_order(
    module_id: str,
    children: List[UMMIModule],
    kernel: TopologyKernel,
    scratchpad: ThreadSafeScratchpad,
    emergent_capabilities: Optional[List[str]] = None,
    l1_cache: Optional[OrderL1Cache] = None,
) -> PromotedOrderModule:
    if not children:
        raise ValueError("Cannot promote an empty child list.")

    new_order = max(c.manifest.order for c in children) + 1
    caps = sorted({cap for c in children for cap in c.manifest.capabilities} | set(emergent_capabilities or []))
    manifest = Manifest(
        id=module_id,
        order=new_order,
        capabilities=caps,
        median_ms=sum(c.manifest.median_ms for c in children),
        relative_cost=round(sum(c.manifest.relative_cost for c in children), 2),
    )
    return PromotedOrderModule(manifest, scratchpad, children, kernel, l1_cache=l1_cache)


# =============================================================================
# 4. UNIT TESTS: HETEROGENEOUS STACKING, RESIDUAL SKIPS & L1 CACHE
# =============================================================================

class TestOrderPromotionOperator(unittest.TestCase):
    def test_heterogeneous_order1_to_order2_pipeline_to_order3_cascade(self) -> None:
        sb = ThreadSafeScratchpad()
        draft_fast = SwappableOrder1Module(
            "draft-fast-1b", ["draft"], sb,
            CallableBackend(BackendProfile("local", "1b", "lightweight", 40, 0.5),
                            lambda r, _: BackendResult({"text": "rough draft"}, 0.60, 40)),
        )
        polish_fast = SwappableOrder1Module(
            "polish-1b", ["polish"], sb,
            CallableBackend(BackendProfile("local", "1b", "lightweight", 40, 0.5),
                            lambda r, _: BackendResult({"text": r.payload["text"] + " [polished]"}, 0.65, 35)),
        )
        deep_solver = SwappableOrder1Module(
            "deep-3b", ["draft", "polish"], sb,
            CallableBackend(BackendProfile("local", "3b", "lightweight", 150, 2.0),
                            lambda r, _: BackendResult({"text": "rigorous verified answer"}, 0.94, 120)),
        )

        o2_pipeline = promote_order(
            "fast-writer-o2", [draft_fast, polish_fast], PipelineKernel(), sb, ["fast_writing"]
        )
        o3_cascade = promote_order(
            "adaptive-author-o3", [o2_pipeline, deep_solver], FallbackCascadeKernel(), sb, ["adaptive_authoring"]
        )
        self.assertEqual(o2_pipeline.manifest.order, 2)
        self.assertEqual(o3_cascade.manifest.order, 3)

        res_fast = o3_cascade.invoke(
            Request("Quick note", {}, sb.create(), Budget(3, 5000, 1000), DownwardPriors(min_confidence=0.55))
        )
        self.assertEqual(res_fast.output["text"], "rough draft [polished]")
        self.assertNotIn("deep-3b", res_fast.trace_summary)

        res_strict = o3_cascade.invoke(
            Request("Critical spec", {}, sb.create(), Budget(3, 5000, 1000), DownwardPriors(min_confidence=0.90))
        )
        self.assertEqual(res_strict.output["text"], "rigorous verified answer")
        self.assertIn("deep-3b", res_strict.trace_summary)

    def test_promotion_enforces_depth_budget_boundary(self) -> None:
        sb = ThreadSafeScratchpad()
        leaf = SwappableOrder1Module(
            "leaf", ["x"], sb,
            CallableBackend(BackendProfile("local", "1b", "lightweight", 10, 0.5),
                            lambda r, _: BackendResult({"x": 1}, 0.9, 10)),
        )
        o2 = promote_order("o2", [leaf], PipelineKernel(), sb)
        res = o2.invoke(Request("q", {}, sb.create(), Budget(remaining_depth=0, max_latency_ms=1000, max_tokens=100)))
        self.assertEqual(res.status, "budget_exhausted")

    def test_downward_root_intent_skip_preserves_original_prompt(self) -> None:
        sb = ThreadSafeScratchpad()
        leaf = SwappableOrder1Module(
            "leaf", ["read"], sb,
            CallableBackend(
                BackendProfile("local", "1b", "lightweight", 10, 0.5),
                lambda r, s: BackendResult({"seen_root": s.read(r.scratchpad_ref, "__root_intent__")}, 0.95, 20),
            ),
        )
        o2 = promote_order("o2", [leaf], PipelineKernel(), sb)
        o3 = promote_order("o3", [o2], FallbackCascadeKernel(), sb)
        res = o3.invoke(Request("Original immutable user goal", {}, sb.create(), Budget(3, 2000, 500)))
        self.assertEqual(res.output["seen_root"], "Original immutable user goal")

    def test_upward_fast_exit_skips_downstream_pipeline_stages(self) -> None:
        sb = ThreadSafeScratchpad()
        stage2_calls = {"n": 0}

        stage1 = SwappableOrder1Module(
            "exact-tool", ["sql"], sb,
            CallableBackend(BackendProfile("tool", "exact", "deterministic", 2, 0.01),
                            lambda r, _: BackendResult({"sql": "SELECT 42;", "__fast_exit__": True}, 0.99, 0)),
        )
        stage2 = SwappableOrder1Module(
            "heavy-polish", ["sql"], sb,
            CallableBackend(
                BackendProfile("local", "7b", "lightweight", 400, 3.0),
                lambda r, _: (stage2_calls.__setitem__("n", stage2_calls["n"] + 1) or BackendResult({"sql": "POLISHED"}, 0.95, 150)),
            ),
        )
        o2 = promote_order("o2-fast-exit", [stage1, stage2], PipelineKernel(), sb)
        res = o2.invoke(Request("Exact lookup", {}, sb.create(), Budget(2, 2000, 500)))
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.output["sql"], "SELECT 42;")
        self.assertEqual(stage2_calls["n"], 0)
        self.assertIn("[fast_exit]", res.trace_summary)

    def test_per_order_sqlite_l1_cache_hits_with_zero_tokens(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = OrderL1Cache(os.path.join(tmpdir, "l1.db"), ttl_seconds=60.0)
            sb = ThreadSafeScratchpad()
            calls = {"n": 0}

            def counted_leaf(r, _):
                calls["n"] += 1
                return BackendResult({"ans": "computed"}, 0.93, 120)

            leaf = SwappableOrder1Module(
                "leaf", ["q"], sb,
                CallableBackend(BackendProfile("local", "3b", "lightweight", 100, 1.0), counted_leaf),
            )
            o2 = promote_order("cached-o2", [leaf], PipelineKernel(), sb, l1_cache=cache)

            r1 = o2.invoke(Request("  What is 2+2?  ", {}, sb.create(), Budget(2, 2000, 500)))
            r2 = o2.invoke(Request("what is 2+2?", {}, sb.create(), Budget(2, 2000, 500)))
            self.assertEqual(calls["n"], 1)  # Second call never touched the child model
            self.assertEqual(r1.tokens_used, 120)
            self.assertEqual(r2.tokens_used, 0)
            self.assertEqual(r2.output["ans"], "computed")
            self.assertIn("L1_cache_hit", r2.trace_summary)
            cache.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
