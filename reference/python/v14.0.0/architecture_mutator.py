from __future__ import annotations

import copy
import json
import os
import tempfile
import time
import unittest
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from fractal_blueprint import compile_blueprint
from fractal_hardened import ThreadSafeScratchpad
from fractal_registry import ModuleRegistry, ObservedModule, TelemetryLedger
from fractal_ummi_v2 import Budget, DownwardPriors, Request, UMMIModule
from order1_substrate import BackendProfile, BackendResult, CallableBackend, SwappableOrder1Module


# =============================================================================
# 1. MUTATION REPORT & POLICY THRESHOLDS
# =============================================================================

@dataclass(frozen=True)
class MutationReport:
    mutated: bool
    mutation_type: str  # "none" | "promote_fallback_cascade" | "promote_subsumption" | "enable_l1_cache"
    target_id: str
    reason: str
    metrics: Dict[str, Any] = field(default_factory=dict)
    new_root_id: Optional[str] = None


def save_blueprint(spec: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(spec, f, indent=2)


def load_blueprint(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _collect_referenced_ids(spec: Dict[str, Any]) -> set[str]:
    ids: set[str] = set()
    if spec.get("type") == "ref":
        ids.add(spec["module_id"])
    elif spec.get("type") == "promoted":
        ids.add(spec["id"])
        for child in spec.get("children", []):
            ids |= _collect_referenced_ids(child)
    return ids


# =============================================================================
# 2. TELEMETRY-DRIVEN ARCHITECTURE MUTATOR (Topological Plasticity)
# =============================================================================

class ArchitectureMutator:
    """
    Inspects SQLite TelemetryLedger spans for a compiled blueprint's root module
    and applies structural mutations to the JSON blueprint when reliability or
    latency thresholds are breached:

      1. Low confidence / high error rate -> wrap in Order-(N+1) fallback_cascade
         with a stronger peer discovered from ModuleRegistry.
      2. High latency -> wrap in Order-(N+1) subsumption with a fast Order-1
         reflex discovered from ModuleRegistry (plus L1 cache).
      3. High latency with no reflex candidate -> enable per-order L1 cache.
    """

    def __init__(
        self,
        min_calls: int = 3,
        latency_threshold_ms: float = 100.0,
        min_confidence: float = 0.75,
        max_error_rate: float = 0.25,
        reflex_threshold: float = 0.85,
    ) -> None:
        self.min_calls = min_calls
        self.latency_threshold_ms = latency_threshold_ms
        self.min_confidence = min_confidence
        self.max_error_rate = max_error_rate
        self.reflex_threshold = reflex_threshold

    def _query_module_metrics(self, ledger: TelemetryLedger, module_id: str) -> Optional[Dict[str, Any]]:
        with ledger._lock:
            row = ledger._conn.execute(
                """
                SELECT
                    COUNT(*) AS calls,
                    ROUND(AVG(latency_ms), 1) AS avg_ms,
                    ROUND(AVG(confidence), 3) AS avg_conf,
                    SUM(CASE WHEN status != 'ok' THEN 1 ELSE 0 END) AS error_calls,
                    SUM(tokens_used) AS total_tokens
                FROM spans
                WHERE module_id = ?
                """,
                (module_id,),
            ).fetchone()
        if not row or row[0] == 0:
            return None
        calls = int(row[0])
        error_calls = int(row[3] or 0)
        return {
            "calls": calls,
            "avg_ms": float(row[1]),
            "avg_conf": float(row[2]),
            "error_rate": round(error_calls / calls, 3),
            "total_tokens": int(row[4] or 0),
        }

    def _find_reflex_candidate(
        self,
        registry: ModuleRegistry,
        exclude_ids: set[str],
        capability: Optional[str] = None,
    ) -> Optional[UMMIModule]:
        with registry._lock:
            candidates = [
                m for m in registry._modules.values()
                if m.manifest.order == 1
                and m.manifest.id not in exclude_ids
                and (capability is None or capability in m.manifest.capabilities)
            ]
        if not candidates:
            return None
        return min(candidates, key=lambda m: (m.manifest.median_ms, m.manifest.relative_cost))

    def _find_fallback_candidate(
        self,
        registry: ModuleRegistry,
        exclude_ids: set[str],
        capability: Optional[str] = None,
    ) -> Optional[UMMIModule]:
        with registry._lock:
            candidates = [
                m for m in registry._modules.values()
                if m.manifest.id not in exclude_ids
                and (capability is None or capability in m.manifest.capabilities)
            ]
        if not candidates:
            return None
        # Prefer highest-capability / frontier peer (highest relative_cost as proxy for capacity)
        return max(candidates, key=lambda m: (m.manifest.relative_cost, len(m.manifest.capabilities)))

    def mutate(
        self,
        blueprint: Dict[str, Any],
        ledger: TelemetryLedger,
        registry: ModuleRegistry,
        reflex_capability: Optional[str] = None,
        fallback_capability: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], MutationReport]:
        mutated_spec = copy.deepcopy(blueprint)
        target_id = mutated_spec["id"] if mutated_spec.get("type") == "promoted" else mutated_spec["module_id"]
        metrics = self._query_module_metrics(ledger, target_id)

        if metrics is None or metrics["calls"] < self.min_calls:
            return mutated_spec, MutationReport(
                mutated=False,
                mutation_type="none",
                target_id=target_id,
                reason=f"Insufficient telemetry ({0 if not metrics else metrics['calls']}/{self.min_calls} calls).",
                metrics=metrics or {},
            )

        existing_ids = _collect_referenced_ids(mutated_spec)
        current_kernel = mutated_spec.get("kernel")

        # Priority 1: Reliability / Confidence Degradation -> Promote with FallbackCascade
        if metrics["avg_conf"] < self.min_confidence or metrics["error_rate"] > self.max_error_rate:
            if current_kernel != "fallback_cascade":
                fallback = self._find_fallback_candidate(registry, existing_ids, capability=fallback_capability)
                if fallback is not None:
                    new_id = f"{target_id}-guarded"
                    wrapped = {
                        "type": "promoted",
                        "id": new_id,
                        "kernel": "fallback_cascade",
                        "l1_cache": True,
                        "capabilities": list(mutated_spec.get("capabilities", [])),
                        "children": [
                            mutated_spec,
                            {"type": "ref", "module_id": fallback.manifest.id},
                        ],
                    }
                    return wrapped, MutationReport(
                        mutated=True,
                        mutation_type="promote_fallback_cascade",
                        target_id=target_id,
                        reason=(
                            f"Low reliability (avg_conf={metrics['avg_conf']}, "
                            f"error_rate={metrics['error_rate']}); wrapped with fallback {fallback.manifest.id!r}."
                        ),
                        metrics=metrics,
                        new_root_id=new_id,
                    )

        # Priority 2: Latency Bottleneck -> Promote with Subsumption (Fast Reflex + L1 Cache)
        if metrics["avg_ms"] >= self.latency_threshold_ms:
            if current_kernel != "subsumption":
                reflex = self._find_reflex_candidate(registry, existing_ids, capability=reflex_capability)
                if reflex is not None:
                    new_id = f"{target_id}-subsumed"
                    wrapped = {
                        "type": "promoted",
                        "id": new_id,
                        "kernel": "subsumption",
                        "kernel_config": {"reflex_threshold": self.reflex_threshold},
                        "l1_cache": True,
                        "capabilities": list(mutated_spec.get("capabilities", [])),
                        "children": [
                            {"type": "ref", "module_id": reflex.manifest.id},
                            mutated_spec,
                        ],
                    }
                    return wrapped, MutationReport(
                        mutated=True,
                        mutation_type="promote_subsumption",
                        target_id=target_id,
                        reason=(
                            f"High latency (avg_ms={metrics['avg_ms']} >= {self.latency_threshold_ms}); "
                            f"promoted under subsumption with reflex {reflex.manifest.id!r}."
                        ),
                        metrics=metrics,
                        new_root_id=new_id,
                    )

            # Fallback Latency Optimization: Enable L1 cache if not already active
            if mutated_spec.get("type") == "promoted" and not mutated_spec.get("l1_cache"):
                mutated_spec["l1_cache"] = True
                mutated_spec.setdefault("l1_ttl_seconds", 3600.0)
                return mutated_spec, MutationReport(
                    mutated=True,
                    mutation_type="enable_l1_cache",
                    target_id=target_id,
                    reason=f"High latency (avg_ms={metrics['avg_ms']}); enabled per-order L1 cache.",
                    metrics=metrics,
                    new_root_id=target_id,
                )

        return mutated_spec, MutationReport(
            mutated=False,
            mutation_type="none",
            target_id=target_id,
            reason="Telemetry within healthy operating bounds.",
            metrics=metrics,
        )


# =============================================================================
# 3. UNIT TESTS: CLOSED-LOOP OBSERVE -> MUTATE -> RECOMPILE -> IMPROVE
# =============================================================================

class TestArchitectureMutator(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.ledger = TelemetryLedger(os.path.join(self.tmpdir.name, "telemetry.db"))
        self.sb = ThreadSafeScratchpad()
        self.reg = ModuleRegistry()

    def tearDown(self) -> None:
        self.ledger.close()
        self.tmpdir.cleanup()

    def test_slow_pipeline_mutates_to_order3_subsumption_and_cuts_latency(self) -> None:
        # Register fast reflex + two slower deliberative stages
        self.reg.register(SwappableOrder1Module(
            "reflex-1b", ["fast_qa"], self.sb,
            CallableBackend(
                BackendProfile("local", "1b", "lightweight", 15, 0.2),
                lambda r, _: BackendResult(
                    {"text": "instant reflex"}, 0.93 if "easy" in r.task.lower() else 0.40, 20
                ),
            ),
        ))

        def slow_draft(r: Request, _sb: Any) -> BackendResult:
            time.sleep(0.055)
            return BackendResult({"text": "slow draft"}, 0.92, 80)

        def slow_polish(r: Request, _sb: Any) -> BackendResult:
            time.sleep(0.055)
            return BackendResult({"text": r.payload["text"] + " + polished"}, 0.94, 60)

        self.reg.register(SwappableOrder1Module(
            "draft-3b", ["draft"], self.sb,
            CallableBackend(BackendProfile("local", "3b", "lightweight", 60, 1.0), slow_draft),
        ))
        self.reg.register(SwappableOrder1Module(
            "polish-3b", ["polish"], self.sb,
            CallableBackend(BackendProfile("local", "3b", "lightweight", 60, 1.0), slow_polish),
        ))

        initial_bp = {
            "type": "promoted",
            "id": "author-pipe-o2",
            "kernel": "pipeline",
            "capabilities": ["authoring"],
            "children": [
                {"type": "ref", "module_id": "draft-3b"},
                {"type": "ref", "module_id": "polish-3b"},
            ],
        }

        # 1. Compile and run 3 observed calls (~110ms each)
        o2_root = ObservedModule(compile_blueprint(initial_bp, self.reg, self.sb), self.ledger)
        for i in range(3):
            res = o2_root.invoke(Request(f"Easy prompt {i}", {}, self.sb.create(), Budget(3, 3000, 500)))
            self.assertEqual(res.status, "ok")

        # 2. Mutate based on telemetry
        mutator = ArchitectureMutator(min_calls=3, latency_threshold_ms=80.0)
        evolved_bp, report = mutator.mutate(initial_bp, self.ledger, self.reg, reflex_capability="fast_qa")

        self.assertTrue(report.mutated)
        self.assertEqual(report.mutation_type, "promote_subsumption")
        self.assertEqual(evolved_bp["kernel"], "subsumption")

        # Persist and reload evolved JSON blueprint
        bp_path = os.path.join(self.tmpdir.name, "evolved.json")
        save_blueprint(evolved_bp, bp_path)
        reloaded_bp = load_blueprint(bp_path)

        # 3. Recompile evolved Order-3 system and verify reflex speedup
        o3_root = compile_blueprint(reloaded_bp, self.reg, self.sb, cache_dir=self.tmpdir.name)
        self.assertEqual(o3_root.manifest.order, 3)

        r_fast = o3_root.invoke(Request("Easy prompt now", {}, self.sb.create(), Budget(3, 3000, 500)))
        self.assertEqual(r_fast.output["text"], "instant reflex")
        self.assertLess(r_fast.latency_ms, 50)

        # 4. Idempotency: re-running mutator on already-subsumed root does not double-wrap
        o3_obs = ObservedModule(o3_root, self.ledger)
        for _ in range(3):
            o3_obs.invoke(Request("Hard prompt", {}, self.sb.create(), Budget(3, 3000, 500)))
        _, second_report = mutator.mutate(reloaded_bp, self.ledger, self.reg, reflex_capability="fast_qa")
        self.assertFalse(second_report.mutated)

        if o3_root._l1_cache is not None:
            o3_root._l1_cache.close()

    def test_low_confidence_node_mutates_to_fallback_cascade_and_recovers(self) -> None:
        self.reg.register(SwappableOrder1Module(
            "weak-1b", ["sql"], self.sb,
            CallableBackend(
                BackendProfile("local", "1b", "lightweight", 20, 0.5),
                lambda r, _: BackendResult({"sql": "SELECT ?"}, 0.42, 30),
            ),
        ))
        self.reg.register(SwappableOrder1Module(
            "frontier-pro", ["sql", "reasoning"], self.sb,
            CallableBackend(
                BackendProfile("cloud", "pro", "frontier", 200, 15.0),
                lambda r, _: BackendResult({"sql": "SELECT id FROM users;"}, 0.97, 120),
            ),
        ))

        fragile_bp = {
            "type": "promoted",
            "id": "sql-pipe-o2",
            "kernel": "pipeline",
            "capabilities": ["sql"],
            "children": [{"type": "ref", "module_id": "weak-1b"}],
        }

        obs_o2 = ObservedModule(compile_blueprint(fragile_bp, self.reg, self.sb), self.ledger)
        for _ in range(3):
            obs_o2.invoke(Request("Query users", {}, self.sb.create(), Budget(3, 3000, 500)))

        mutator = ArchitectureMutator(min_calls=3, min_confidence=0.75)
        evolved_bp, report = mutator.mutate(fragile_bp, self.ledger, self.reg, fallback_capability="sql")

        self.assertTrue(report.mutated)
        self.assertEqual(report.mutation_type, "promote_fallback_cascade")
        self.assertEqual(evolved_bp["kernel"], "fallback_cascade")

        o3_guarded = compile_blueprint(evolved_bp, self.reg, self.sb, cache_dir=self.tmpdir.name)
        self.assertEqual(o3_guarded.manifest.order, 3)

        res = o3_guarded.invoke(
            Request("Query users", {}, self.sb.create(), Budget(3, 3000, 500), DownwardPriors(min_confidence=0.85))
        )
        self.assertEqual(res.output["sql"], "SELECT id FROM users;")
        self.assertGreaterEqual(res.confidence, 0.95)

        if o3_guarded._l1_cache is not None:
            o3_guarded._l1_cache.close()

    def test_healthy_architecture_makes_no_mutation(self) -> None:
        self.reg.register(SwappableOrder1Module(
            "solid-3b", ["qa"], self.sb,
            CallableBackend(
                BackendProfile("local", "3b", "lightweight", 25, 1.0),
                lambda r, _: BackendResult({"text": "clean answer"}, 0.95, 40),
            ),
        ))
        healthy_bp = {
            "type": "promoted",
            "id": "healthy-o2",
            "kernel": "pipeline",
            "capabilities": ["qa"],
            "children": [{"type": "ref", "module_id": "solid-3b"}],
        }
        obs = ObservedModule(compile_blueprint(healthy_bp, self.reg, self.sb), self.ledger)
        for _ in range(3):
            obs.invoke(Request("Hi", {}, self.sb.create(), Budget(2, 2000, 300)))

        mutator = ArchitectureMutator(min_calls=3, latency_threshold_ms=100.0, min_confidence=0.75)
        unchanged_bp, report = mutator.mutate(healthy_bp, self.ledger, self.reg)
        self.assertFalse(report.mutated)
        self.assertEqual(report.mutation_type, "none")
        self.assertEqual(unchanged_bp, healthy_bp)


if __name__ == "__main__":
    unittest.main(verbosity=2)
