from __future__ import annotations

import copy
import json
import os
import tempfile
import threading
import time
import unittest
import urllib.request
from dataclasses import dataclass, field
from http.server import ThreadingHTTPServer
from typing import Any, Dict, List, Optional

from architecture_canary import CanaryDecision, CanaryDeployment
from architecture_mutator import ArchitectureMutator, MutationReport, load_blueprint, save_blueprint
from fractal_blueprint import compile_blueprint
from fractal_hardened import ThreadSafeScratchpad
from fractal_registry import ModuleRegistry, ObservedModule, TelemetryLedger
from fractal_ummi_v2 import Budget, Request, Response, UMMIModule
from order1_substrate import BackendProfile, BackendResult, CallableBackend, SwappableOrder1Module
from ummi_gateway import make_gateway_handler


# =============================================================================
# 1. EVOLUTION AUDIT EVENT
# =============================================================================

@dataclass(frozen=True)
class EvolutionEvent:
    timestamp: float
    stage: str  # "canary_started" | "promoted" | "rolled_back"
    mutation_type: str
    from_id: str
    to_id: str
    reason: str
    metrics: Dict[str, Any] = field(default_factory=dict)


def _close_l1_cache_safe(module: Optional[UMMIModule]) -> None:
    if module is None:
        return
    cache = getattr(module, "_l1_cache", None)
    if cache is not None:
        try:
            cache.close()
        except Exception:
            pass


# =============================================================================
# 2. SELF-EVOLVING RUNTIME CONTROLLER (UMMI-Compliant Autonomous Lifecycle)
# =============================================================================

class SelfEvolvingModule(UMMIModule):
    """
    Single UMMI-compliant runtime controller that wires together:
      ObservedModule (TelemetryLedger) -> ArchitectureMutator -> CanaryDeployment

    Any caller (CLI, higher-order UMMI module, or ummi_gateway HTTP server)
    simply calls invoke(Request). Behind the scenes, the controller:
      1. Records telemetry spans on every live request.
      2. Periodically checks ArchitectureMutator for bottlenecks.
      3. Compiles proposed mutations into an isolated CanaryDeployment.
      4. Automatically promotes winning architectures (persisting the evolved
         JSON blueprint) or rolls back regressions with cooldown protection.
    """

    def __init__(
        self,
        initial_blueprint: Dict[str, Any],
        registry: ModuleRegistry,
        scratchpad: ThreadSafeScratchpad,
        ledger: TelemetryLedger,
        mutator: Optional[ArchitectureMutator] = None,
        blueprint_path: Optional[str] = None,
        cache_dir: Optional[str] = None,
        check_interval: int = 5,
        canary_trials: int = 4,
        min_latency_reduction: float = 0.20,
        min_conf_gain: float = 0.05,
        max_conf_regression: float = 0.03,
        rollback_cooldown_calls: int = 10,
        reflex_capability: Optional[str] = None,
        fallback_capability: Optional[str] = None,
    ) -> None:
        self._lock = threading.RLock()
        self._registry = registry
        self._ledger = ledger
        self._mutator = mutator or ArchitectureMutator(min_calls=check_interval)
        self._blueprint_path = blueprint_path
        self._cache_dir = cache_dir

        self.check_interval = max(1, check_interval)
        self.canary_trials = max(1, canary_trials)
        self.min_latency_reduction = min_latency_reduction
        self.min_conf_gain = min_conf_gain
        self.max_conf_regression = max_conf_regression
        self.rollback_cooldown_calls = max(1, rollback_cooldown_calls)
        self.reflex_capability = reflex_capability
        self.fallback_capability = fallback_capability

        # Load existing evolved blueprint from disk if present; otherwise seed disk
        if blueprint_path and os.path.exists(blueprint_path):
            self._current_blueprint = load_blueprint(blueprint_path)
        else:
            self._current_blueprint = copy.deepcopy(initial_blueprint)
            if blueprint_path:
                save_blueprint(self._current_blueprint, blueprint_path)

        self._active_module: UMMIModule = compile_blueprint(
            self._current_blueprint, self._registry, scratchpad, cache_dir=self._cache_dir
        )
        self._observed_active = ObservedModule(self._active_module, self._ledger)
        super().__init__(self._active_module.manifest, scratchpad)

        self._mode = "steady"  # "steady" | "canary"
        self._active_canary: Optional[CanaryDeployment] = None
        self._pending_blueprint: Optional[Dict[str, Any]] = None
        self._pending_report: Optional[MutationReport] = None
        self._pending_candidate: Optional[UMMIModule] = None

        self._calls_since_check = 0
        self._cooldown_remaining = 0
        self._history: List[EvolutionEvent] = []

    @property
    def mode(self) -> str:
        with self._lock:
            return self._mode

    @property
    def current_blueprint(self) -> Dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._current_blueprint)

    @property
    def evolution_history(self) -> List[EvolutionEvent]:
        with self._lock:
            return list(self._history)

    def _maybe_start_canary_locked(self) -> None:
        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            return

        self._calls_since_check += 1
        if self._calls_since_check < self.check_interval:
            return
        self._calls_since_check = 0

        cand_bp, report = self._mutator.mutate(
            self._current_blueprint,
            self._ledger,
            self._registry,
            reflex_capability=self.reflex_capability,
            fallback_capability=self.fallback_capability,
        )
        if not report.mutated:
            return

        candidate = compile_blueprint(
            cand_bp, self._registry, self.scratchpad, cache_dir=self._cache_dir
        )
        canary = CanaryDeployment(
            incumbent=self._active_module,
            candidate=candidate,
            scratchpad=self.scratchpad,
            candidate_blueprint=cand_bp,
            blueprint_path=self._blueprint_path,
            min_trials=self.canary_trials,
            min_latency_reduction=self.min_latency_reduction,
            min_conf_gain=self.min_conf_gain,
            max_conf_regression=self.max_conf_regression,
        )
        self._active_canary = canary
        self._pending_blueprint = cand_bp
        self._pending_report = report
        self._pending_candidate = candidate
        self._mode = "canary"
        self._history.append(
            EvolutionEvent(
                timestamp=time.time(),
                stage="canary_started",
                mutation_type=report.mutation_type,
                from_id=self._active_module.manifest.id,
                to_id=candidate.manifest.id,
                reason=report.reason,
                metrics=dict(report.metrics),
            )
        )

    def _reconcile_canary_locked(self, decision: CanaryDecision) -> None:
        if decision.outcome == "evaluating":
            return

        assert self._pending_report is not None
        old_id = self._active_module.manifest.id

        if decision.outcome == "promoted":
            assert self._pending_candidate is not None and self._pending_blueprint is not None
            old_mod = self._active_module
            self._active_module = self._pending_candidate
            self._current_blueprint = self._pending_blueprint
            self._observed_active = ObservedModule(self._active_module, self._ledger)
            self.manifest = self._active_module.manifest
            _close_l1_cache_safe(old_mod)

            self._history.append(
                EvolutionEvent(
                    timestamp=time.time(),
                    stage="promoted",
                    mutation_type=self._pending_report.mutation_type,
                    from_id=old_id,
                    to_id=self._active_module.manifest.id,
                    reason=decision.reason,
                    metrics={
                        "incumbent": decision.incumbent_metrics,
                        "candidate": decision.candidate_metrics,
                    },
                )
            )
        else:
            cand_id = self._pending_candidate.manifest.id if self._pending_candidate else "unknown"
            _close_l1_cache_safe(self._pending_candidate)
            self._cooldown_remaining = self.rollback_cooldown_calls
            self._history.append(
                EvolutionEvent(
                    timestamp=time.time(),
                    stage="rolled_back",
                    mutation_type=self._pending_report.mutation_type,
                    from_id=old_id,
                    to_id=cand_id,
                    reason=decision.reason,
                    metrics={
                        "incumbent": decision.incumbent_metrics,
                        "candidate": decision.candidate_metrics,
                    },
                )
            )

        self._active_canary = None
        self._pending_blueprint = None
        self._pending_report = None
        self._pending_candidate = None
        self._calls_since_check = 0
        self._mode = "steady"

    def invoke(self, req: Request) -> Response:
        with self._lock:
            mode = self._mode
            canary = self._active_canary
            observed = self._observed_active

        if mode == "canary" and canary is not None:
            res = canary.invoke(req)
            decision = canary.decision
            with self._lock:
                if self._active_canary is canary:
                    self._reconcile_canary_locked(decision)
            return res

        res = observed.invoke(req)
        with self._lock:
            if self._mode == "steady":
                self._maybe_start_canary_locked()
        return res

    def close(self) -> None:
        with self._lock:
            _close_l1_cache_safe(self._active_module)
            _close_l1_cache_safe(self._pending_candidate)


# =============================================================================
# 3. UNIT TESTS: AUTONOMOUS EVOLUTION, ROLLBACK COOLDOWN, AND HTTP GATEWAY
# =============================================================================

class TestSelfEvolvingRuntime(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.ledger = TelemetryLedger(os.path.join(self.tmpdir.name, "telemetry.db"))
        self.sb = ThreadSafeScratchpad()
        self.reg = ModuleRegistry()

    def tearDown(self) -> None:
        self.ledger.close()
        self.tmpdir.cleanup()

    def test_autonomous_end_to_end_evolution_from_order2_to_order3(self) -> None:
        self.reg.register(SwappableOrder1Module(
            "reflex-1b", ["fast_qa"], self.sb,
            CallableBackend(
                BackendProfile("local", "1b", "lightweight", 10, 0.2),
                lambda r, _: BackendResult({"text": "fast reflex answer"}, 0.93, 20),
            ),
        ))

        def slow_stage(r: Request, _sb: Any) -> BackendResult:
            time.sleep(0.055)
            return BackendResult({"text": "slow pipeline answer"}, 0.94, 80)

        self.reg.register(SwappableOrder1Module(
            "slow-3b", ["qa"], self.sb,
            CallableBackend(BackendProfile("local", "3b", "lightweight", 60, 1.0), slow_stage),
        ))

        initial_bp = {
            "type": "promoted",
            "id": "qa-pipe-o2",
            "kernel": "pipeline",
            "capabilities": ["qa"],
            "children": [{"type": "ref", "module_id": "slow-3b"}],
        }
        bp_path = os.path.join(self.tmpdir.name, "blueprint.json")

        runtime = SelfEvolvingModule(
            initial_blueprint=initial_bp,
            registry=self.reg,
            scratchpad=self.sb,
            ledger=self.ledger,
            mutator=ArchitectureMutator(min_calls=3, latency_threshold_ms=40.0),
            blueprint_path=bp_path,
            cache_dir=self.tmpdir.name,
            check_interval=3,
            canary_trials=3,
            min_latency_reduction=0.25,
            reflex_capability="fast_qa",
        )
        try:
            self.assertEqual(runtime.manifest.order, 2)

            # Calls 1-3: steady Order-2 -> triggers canary on call 3
            for i in range(3):
                r = runtime.invoke(Request(f"Prompt {i}", {}, self.sb.create(), Budget(3, 3000, 500)))
                self.assertEqual(r.output["text"], "slow pipeline answer")
            self.assertEqual(runtime.mode, "canary")

            # Calls 4-6: canary shadow evaluation -> promotes Order-3 on call 6
            for i in range(3):
                r = runtime.invoke(Request(f"Shadow {i}", {}, self.sb.create(), Budget(3, 3000, 500)))
                self.assertEqual(r.output["text"], "slow pipeline answer")

            self.assertEqual(runtime.mode, "steady")
            self.assertEqual(runtime.manifest.order, 3)
            self.assertEqual([e.stage for e in runtime.evolution_history], ["canary_started", "promoted"])
            self.assertEqual(load_blueprint(bp_path)["kernel"], "subsumption")

            # Call 7: live traffic now runs directly on fast Order-3 subsumption
            r_live = runtime.invoke(Request("Post-evolution", {}, self.sb.create(), Budget(3, 3000, 500)))
            self.assertEqual(r_live.output["text"], "fast reflex answer")
            self.assertLess(r_live.latency_ms, 35)
        finally:
            runtime.close()

    def test_autonomous_rollback_and_cooldown_on_regressing_mutation(self) -> None:
        # Fast reflex with noticeable confidence drop (0.86 vs incumbent 0.95 -> regresses > 0.03)
        self.reg.register(SwappableOrder1Module(
            "overeager-1b", ["fast_qa"], self.sb,
            CallableBackend(
                BackendProfile("local", "1b", "lightweight", 10, 0.2),
                lambda r, _: BackendResult({"text": "sloppy reflex"}, 0.86, 15),
            ),
        ))

        def slow_accurate(r: Request, _sb: Any) -> BackendResult:
            time.sleep(0.055)
            return BackendResult({"text": "accurate answer"}, 0.95, 80)

        self.reg.register(SwappableOrder1Module(
            "accurate-3b", ["qa"], self.sb,
            CallableBackend(BackendProfile("local", "3b", "lightweight", 60, 1.0), slow_accurate),
        ))

        initial_bp = {
            "type": "promoted",
            "id": "accurate-o2",
            "kernel": "pipeline",
            "capabilities": ["qa"],
            "children": [{"type": "ref", "module_id": "accurate-3b"}],
        }
        bp_path = os.path.join(self.tmpdir.name, "blueprint_rb.json")

        runtime = SelfEvolvingModule(
            initial_blueprint=initial_bp,
            registry=self.reg,
            scratchpad=self.sb,
            ledger=self.ledger,
            mutator=ArchitectureMutator(min_calls=3, latency_threshold_ms=40.0, reflex_threshold=0.85),
            blueprint_path=bp_path,
            cache_dir=self.tmpdir.name,
            check_interval=3,
            canary_trials=3,
            max_conf_regression=0.03,
            rollback_cooldown_calls=5,
            reflex_capability="fast_qa",
        )
        try:
            # 3 steady calls -> canary starts; 3 canary calls -> rolled back
            for i in range(6):
                r = runtime.invoke(Request(f"Task {i}", {}, self.sb.create(), Budget(3, 3000, 500)))
                self.assertEqual(r.output["text"], "accurate answer")

            self.assertEqual(runtime.mode, "steady")
            self.assertEqual(runtime.manifest.order, 2)
            self.assertEqual([e.stage for e in runtime.evolution_history], ["canary_started", "rolled_back"])
            self.assertEqual(load_blueprint(bp_path)["kernel"], "pipeline")

            # Cooldown prevents immediate thrashing on next 3 calls
            for i in range(3):
                runtime.invoke(Request(f"Cooldown {i}", {}, self.sb.create(), Budget(3, 3000, 500)))
            self.assertEqual(runtime.mode, "steady")
            self.assertEqual(len(runtime.evolution_history), 2)
        finally:
            runtime.close()

    def test_mounts_directly_behind_ummi_http_gateway(self) -> None:
        self.reg.register(SwappableOrder1Module(
            "echo-1b", ["qa"], self.sb,
            CallableBackend(
                BackendProfile("local", "1b", "lightweight", 10, 0.2),
                lambda r, _: BackendResult({"text": f"gateway:{r.task}"}, 0.94, 25),
            ),
        ))
        bp = {
            "type": "promoted",
            "id": "evolving-gateway-o2",
            "kernel": "pipeline",
            "capabilities": ["qa"],
            "children": [{"type": "ref", "module_id": "echo-1b"}],
        }
        runtime = SelfEvolvingModule(
            initial_blueprint=bp,
            registry=self.reg,
            scratchpad=self.sb,
            ledger=self.ledger,
            check_interval=10,
        )
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_gateway_handler(runtime, self.sb))
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            payload = json.dumps({
                "model": "evolving-gateway-o2",
                "messages": [{"role": "user", "content": "hello fractal"}],
            }).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            parsed = json.loads(body["choices"][0]["message"]["content"])
            self.assertEqual(parsed["text"], "gateway:hello fractal")
        finally:
            server.shutdown()
            server.server_close()
            runtime.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
