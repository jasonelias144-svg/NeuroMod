from __future__ import annotations

import json
import socket
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional

from fractal_ummi_v2 import (
    Budget,
    DownwardPriors,
    Manifest,
    Order2PlasticCascade,
    Request,
    Scratchpad,
    TrustRecord,
    UMMIModule,
    UpwardErrorSignals,
)
from order1_substrate import (
    BackendProfile,
    BackendResult,
    CallableBackend,
    CostAwareTrustMatrix,
    OpenAICompatibleBackend,
    SwappableOrder1Module,
)


# =============================================================================
# 1. THREAD-SAFE SCRATCHPAD (RLock-guarded for concurrent HTTP / async workers)
# =============================================================================

class ThreadSafeScratchpad(Scratchpad):
    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.RLock()

    def create(self, initial: Optional[Dict[str, Any]] = None) -> str:
        with self._lock:
            return super().create(initial)

    def read(self, ref: str, key: Optional[str] = None) -> Any:
        with self._lock:
            val = super().read(ref, key)
            return dict(val) if isinstance(val, dict) else val

    def write(self, ref: str, key: str, value: Any) -> None:
        with self._lock:
            super().write(ref, key, value)


# =============================================================================
# 2. RECOVERABLE PLASTIC TRUST MATRIX (Thread-Safe + Periodic Shadow Probing)
# =============================================================================

class RecoverableTrustMatrix(CostAwareTrustMatrix):
    """
    Thread-safe plastic trust matrix with periodic recovery probing:
    if a degraded module hasn't been tried in `probe_interval` dispatches,
    it is given a single probe chance so repaired/upgraded models can recover.
    """

    def __init__(
        self,
        initial_trust: Dict[str, float],
        lr: float = 0.35,
        probe_interval: int = 4,
    ) -> None:
        super().__init__(initial_trust, lr=lr)
        self._lock = threading.RLock()
        self.probe_interval = probe_interval
        self._dispatch_count = 0
        self._last_tried: Dict[str, int] = {mid: 0 for mid in initial_trust}

    def select_primary(self, candidates: List[str], exploration_temp: float) -> str:
        with self._lock:
            self._dispatch_count += 1
            # Check if any sidelined candidate is due for a recovery probe
            for mid in candidates:
                stale_for = self._dispatch_count - self._last_tried.get(mid, 0)
                if stale_for >= self.probe_interval:
                    self._last_tried[mid] = self._dispatch_count
                    return mid
            chosen = super().select_primary(candidates, exploration_temp)
            self._last_tried[chosen] = self._dispatch_count
            return chosen

    def calibrate_confidence(self, module_id: str, raw_confidence: float) -> float:
        with self._lock:
            return super().calibrate_confidence(module_id, raw_confidence)

    def update(self, module_id: str, reported_conf: float, verified_score: float) -> float:
        with self._lock:
            self._last_tried[module_id] = self._dispatch_count
            return super().update(module_id, reported_conf, verified_score)


# =============================================================================
# 3. RESILIENT OPENAI-COMPATIBLE BACKEND (Survives Malformed JSON & Timeouts)
# =============================================================================

class ResilientOpenAIBackend(OpenAICompatibleBackend):
    """
    Catches real-world local/cloud inference failures (malformed JSON, HTTP 5xx,
    timeouts) and converts them into structured UMMI error signals instead of crashing.
    """

    def generate(self, req: Request, scratchpad: Scratchpad) -> BackendResult:
        try:
            return super().generate(req, scratchpad)
        except json.JSONDecodeError as exc:
            return BackendResult(
                output={"error": "malformed_json", "detail": str(exc)},
                raw_confidence=0.0,
                tokens_used=0,
                error_signals=UpwardErrorSignals(
                    novelty_score=1.0,
                    residual_uncertainty=["Backend emitted malformed JSON"],
                ),
            )
        except (TimeoutError, socket.timeout, urllib.error.URLError) as exc:
            return BackendResult(
                output={"error": "transport_or_timeout", "detail": str(exc)},
                raw_confidence=0.0,
                tokens_used=0,
                error_signals=UpwardErrorSignals(
                    novelty_score=1.0,
                    residual_uncertainty=["Backend timed out or unreachable"],
                ),
            )


# =============================================================================
# 4. CHAOS, CONCURRENCY & RECOVERY TEST SUITE
# =============================================================================

class _ChaosHandler(BaseHTTPRequestHandler):
    mode = "malformed_json"  # "malformed_json" | "slow_timeout"

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        if self.mode == "slow_timeout":
            time.sleep(0.45)
        payload = json.dumps({
            "choices": [{"message": {"content": '{"sql": "SELECT * FROM truncated...'}}],
            "usage": {"total_tokens": 12},
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        try:
            self.wfile.write(payload)
        except BrokenPipeError:
            pass


class TestFractalHardening(unittest.TestCase):
    def setUp(self) -> None:
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _ChaosHandler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def test_concurrent_scratchpad_and_trust_updates(self) -> None:
        sb = ThreadSafeScratchpad()
        tm = RecoverableTrustMatrix({"m1": 0.80, "m2": 0.80}, lr=0.20, probe_interval=100)
        errors: List[Exception] = []

        def worker(idx: int) -> None:
            try:
                ref = sb.create({"worker": idx})
                sb.write(ref, "val", idx * 2)
                assert sb.read(ref, "val") == idx * 2
                tm.update("m1", 0.85, 1.0)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        self.assertEqual(tm.records["m1"].calls, 20)

    def test_resilient_backend_handles_malformed_json(self) -> None:
        _ChaosHandler.mode = "malformed_json"
        sb = ThreadSafeScratchpad()
        backend = ResilientOpenAIBackend(
            BackendProfile("local", "tiny-1b", "lightweight", 80, 0.5),
            f"http://127.0.0.1:{self.port}/v1/chat/completions", "none", "JSON only",
        )
        res = backend.generate(Request("sql", {}, sb.create(), Budget(1, 2000, 100)), sb)
        self.assertEqual(res.output["error"], "malformed_json")
        self.assertEqual(res.raw_confidence, 0.0)
        self.assertEqual(res.error_signals.novelty_score, 1.0)

    def test_resilient_backend_handles_timeout(self) -> None:
        _ChaosHandler.mode = "slow_timeout"
        sb = ThreadSafeScratchpad()
        backend = ResilientOpenAIBackend(
            BackendProfile("local", "slow-7b", "lightweight", 500, 2.0),
            f"http://127.0.0.1:{self.port}/v1/chat/completions", "none", "JSON only",
        )
        # Budget forces a 120ms socket timeout against a 450ms server stall
        res = backend.generate(Request("sql", {}, sb.create(), Budget(1, 120, 100)), sb)
        self.assertEqual(res.output["error"], "transport_or_timeout")
        self.assertEqual(res.raw_confidence, 0.0)

    def test_order2_survives_malformed_primary_via_escalation(self) -> None:
        _ChaosHandler.mode = "malformed_json"
        sb = ThreadSafeScratchpad()
        broken_primary = SwappableOrder1Module(
            "broken-primary", ["sql"], sb,
            ResilientOpenAIBackend(
                BackendProfile("local", "bad-1b", "lightweight", 80, 0.5),
                f"http://127.0.0.1:{self.port}/v1/chat/completions", "none", "JSON only",
            ),
        )
        healthy_backup = SwappableOrder1Module(
            "healthy-backup", ["sql"], sb,
            CallableBackend(
                BackendProfile("local", "good-3b", "lightweight", 140, 1.0),
                lambda r, s: BackendResult({"sql": "SELECT 1;"}, 0.92, 90),
            ),
        )
        verifier = SwappableOrder1Module(
            "verifier", ["verify"], sb,
            CallableBackend(
                BackendProfile("tool", "sql-check", "deterministic", 5, 0.01),
                lambda r, s: BackendResult({"passed": "sql" in (s.read(r.scratchpad_ref, "candidate") or {})}, 0.99, 0),
            ),
        )
        tm = RecoverableTrustMatrix({"broken-primary": 0.95, "healthy-backup": 0.75}, lr=0.4)
        o2 = Order2PlasticCascade(
            Manifest("resilient-o2", 2, ["sql"], 200, 1.5),
            sb, {"broken-primary": broken_primary, "healthy-backup": healthy_backup}, verifier, tm,
        )
        res = o2.invoke(Request("Run SQL", {}, sb.create(), Budget(2, 3000, 500)))
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.output["sql"], "SELECT 1;")
        self.assertLess(tm.records["broken-primary"].trust, tm.records["healthy-backup"].trust)

    def test_shadow_probing_recovers_repaired_module(self) -> None:
        tm = RecoverableTrustMatrix({"alpha": 0.90, "beta": 0.85}, lr=0.40, probe_interval=4)
        # Degrade alpha so beta takes over
        tm.update("alpha", 0.90, 0.0)
        self.assertLess(tm.records["alpha"].trust, tm.records["beta"].trust)

        selected_history: List[str] = []
        for _ in range(8):
            chosen = tm.select_primary(["alpha", "beta"], exploration_temp=0.0)
            selected_history.append(chosen)
            # Both modules are now healthy (alpha has been repaired!)
            tm.update(chosen, 0.90, 1.0)

        # Alpha must have been probed back into rotation and recovered trust
        self.assertIn("alpha", selected_history)
        self.assertGreater(tm.records["alpha"].trust, 0.70)


if __name__ == "__main__":
    unittest.main(verbosity=2)
