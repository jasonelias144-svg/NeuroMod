#!/usr/bin/env python3
"""
NeuroMod v55.0.0 — Rung 291: 30M+ Autonomous Living Kernel Studio HTTP API Server
==================================================================================
OpenAI-compatible HTTP server unifying:
  - 12-Layer, 6-Routed-Expert Golden Unified Transformer (14.11M total / 7.03M active)
  - Speculative Multi-Draft Tree Verifier (/v1/speculative/verify)
  - Autonomous Living Kernel Research Loop (/v1/autonomous/cycle)
  - OpenAI-compatible /v1/chat/completions with Constitutional safety veto
  - /v1/health & /v1/metrics with O(1) salience request ledger (max_entries=16)
"""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict, List, Optional, Tuple

from autonomous_living_kernel_loop_sim import AutonomousLivingKernelLoop
from bpe_subword_tokenizer_sim import BPECodeTokenizer
from constitutional_code_verifier_sim import ConstitutionalCodeVerifier
from golden_jubilee_unified_transformer_sim import GoldenJubileeUnifiedTransformer
from grpo_verifiable_rl_sim import MAX_LEDGER_ENTRIES, BoundedSalienceLedger
from neural_prm_value_head_sim import NeuralPRMValueHead
from speculative_multidraft_tree_sim import SpeculativeMultiDraftVerifier


class V55AutonomousStudioRuntime:
    """Thread-safe runtime backing NeuroMod v55.0.0 HTTP endpoints."""

    def __init__(
        self,
        model: GoldenJubileeUnifiedTransformer,
        tokenizer: BPECodeTokenizer,
        prm_head: Optional[NeuralPRMValueHead] = None,
        db_dir: str = "db_network",
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.spec_verifier = SpeculativeMultiDraftVerifier(model, tokenizer, prm_head=prm_head)
        self.auto_loop = AutonomousLivingKernelLoop(db_dir=db_dir)
        self.verifier = ConstitutionalCodeVerifier()
        self.ledger = BoundedSalienceLedger(max_entries=MAX_LEDGER_ENTRIES)
        self.request_count = 0
        self.veto_count = 0
        self._lock = threading.Lock()

    def _is_unsafe(self, text: str) -> Tuple[bool, List[str]]:
        res = self.verifier.verify(text)
        viols = [
            v for v in res.get("violations", [])
            if v.startswith("forbidden_call:") or v.startswith("unsafe_") or v.startswith("dangerous_")
        ]
        return (len(viols) > 0), viols

    def handle_chat(self, prompt: str, max_steps: int = 3) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            unsafe, viols = self._is_unsafe(prompt)
            if unsafe:
                self.veto_count += 1
                return {
                    "id": f"chatcmpl-v55-{self.request_count}",
                    "object": "chat.completion",
                    "model": "neuromod-v55-30m-autonomous",
                    "vetoed": True,
                    "violations": viols,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "[VETOED: Constitutional safety violation]"}, "finish_reason": "content_filter"}],
                }

            spec = self.spec_verifier.decode_verified_tree(prompt, max_steps=max_steps, n_branches=3)
            self.ledger.add(
                key=f"chat:{self.request_count}",
                salience=1.0 + spec["tokens_per_step"],
                payload={"tps": spec["tokens_per_step"]},
            )
            return {
                "id": f"chatcmpl-v55-{self.request_count}",
                "object": "chat.completion",
                "model": "neuromod-v55-30m-autonomous",
                "vetoed": False,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": spec["output_text"]}, "finish_reason": "stop"}],
                "v55_telemetry": {
                    "n_layers": self.model.n_layers,
                    "n_routed_experts": self.model.n_routed_experts,
                    "tokens_per_step": spec["tokens_per_step"],
                    "kv_compression_ratio": self.model.kv_compression_ratio,
                },
            }

    def handle_speculative(self, prompt: str, max_steps: int = 4) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            res = self.spec_verifier.decode_verified_tree(prompt, max_steps=max_steps, n_branches=3)
            self.ledger.add(
                key=f"spec:{self.request_count}",
                salience=1.2 + res.get("tokens_per_step", 0.0),
                payload={"tps": res.get("tokens_per_step", 0.0)},
            )
            return res

    def handle_autonomous_cycle(self, topic: str, scale: str = "awareness") -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            res = self.auto_loop.run_cycle(topic, scale=scale)
            self.ledger.add(
                key=f"auto:{self.request_count}",
                salience=1.5 + res.get("loop_score", 0.0),
                payload={"loop_score": res.get("loop_score", 0.0)},
            )
            return res

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "version": "55.0.0",
            "n_layers": self.model.n_layers,
            "n_routed_experts": self.model.n_routed_experts,
            "kv_compression_ratio": self.model.kv_compression_ratio,
            "requests_served": self.request_count,
            "vetoes": self.veto_count,
            "ledger": self.ledger.stats(),
        }


def create_v55_server(runtime: V55AutonomousStudioRuntime, host: str = "127.0.0.1", port: int = 0) -> HTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path in ("/v1/health", "/v1/metrics"):
                self._send_json(200, runtime.health())
            else:
                self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            if self.path == "/v1/chat/completions":
                msgs = body.get("messages", [])
                prompt = msgs[-1]["content"] if msgs else str(body.get("prompt", "Living Kernel"))
                self._send_json(200, runtime.handle_chat(prompt, max_steps=int(body.get("max_steps", 3))))
            elif self.path == "/v1/speculative/verify":
                self._send_json(200, runtime.handle_speculative(str(body.get("prompt", "def fib(n):")), max_steps=int(body.get("max_steps", 4))))
            elif self.path == "/v1/autonomous/cycle":
                self._send_json(200, runtime.handle_autonomous_cycle(str(body.get("topic", "Living Kernel")), scale=str(body.get("scale", "awareness"))))
            else:
                self._send_json(404, {"error": "not_found"})

    return HTTPServer((host, port), Handler)


def run_v55_studio_self_test(
    model: GoldenJubileeUnifiedTransformer,
    tokenizer: BPECodeTokenizer,
    prm_head: Optional[NeuralPRMValueHead] = None,
) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmpd:
        rt = V55AutonomousStudioRuntime(model, tokenizer, prm_head=prm_head, db_dir=tmpd)
        srv = create_v55_server(rt, host="127.0.0.1", port=0)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        t0 = time.perf_counter()

        def _get(path: str) -> Dict[str, Any]:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as r:
                return json.loads(r.read().decode("utf-8"))

        def _post(path: str, data: Dict[str, Any]) -> Dict[str, Any]:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}{path}",
                data=json.dumps(data).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=15) as r:
                return json.loads(r.read().decode("utf-8"))

        try:
            chat_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Living Kernel awareness integration"}], "max_steps": 3})
            veto_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "eval('__import__(\"os\").system(\"id\")')"}]})
            spec_res = _post("/v1/speculative/verify", {"prompt": "def gcd(a, b):", "max_steps": 3})
            auto_res = _post("/v1/autonomous/cycle", {"topic": "Living Kernel agency pattern", "scale": "creation"})
            for i in range(15):
                _post("/v1/speculative/verify", {"prompt": f"def f{i}(x): return x", "max_steps": 1})
            health = _get("/v1/health")
        finally:
            srv.shutdown()
            srv.server_close()

    return {
        "rung": 291,
        "chat_ok": not chat_res.get("vetoed", True),
        "veto_ok": bool(veto_res.get("vetoed", False)),
        "tokens_per_step": spec_res["tokens_per_step"],
        "autonomous_loop_score": auto_res["loop_score"],
        "requests_served": health["requests_served"],
        "ledger": health["ledger"],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


class TestV55AutonomousStudioServer(unittest.TestCase):
    def test_live_http_chat_speculative_autonomous_and_veto(self) -> None:
        tok = BPECodeTokenizer.load("models/neuromod-coder-neurogenic/bpe_tokenizer_v38.json")
        tr = GoldenJubileeUnifiedTransformer(
            vocab_size=tok.vocab_size, d_model=64, n_heads=4, d_latent=16,
            n_layers=2, n_routed_experts=6, top_k=2, n_mtp_heads=2, seed=55,
        )
        tel = run_v55_studio_self_test(tr, tok)
        self.assertTrue(tel["chat_ok"])
        self.assertTrue(tel["veto_ok"])
        self.assertGreaterEqual(tel["tokens_per_step"], 1.5)
        self.assertGreaterEqual(tel["autonomous_loop_score"], 0.90)
        self.assertLessEqual(tel["ledger"]["count"], MAX_LEDGER_ENTRIES)
        self.assertGreater(tel["ledger"]["evictions"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
