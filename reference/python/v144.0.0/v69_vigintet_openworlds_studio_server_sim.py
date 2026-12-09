#!/usr/bin/env python3
"""
NeuroMod v69.0.0 — Rung 361: Vigintet (20-Expert) & Open-Worlds / Lean Bridge Studio API Server
=================================================================================================
OpenAI-compatible HTTP server unifying NeuroMod v69.0.0 (20-Expert / 5.5x Sparsity Milestone):
  - 12-Layer, 20-Routed-Expert (Vigintet! 5.50x+ sparsity) Golden Unified Transformer
  - /v1/chat/completions      -> OpenAI-compatible chat with Constitutional safety veto
  - /v1/open_worlds/afford    -> Rung 359 Open-Worlds Symbolic State-Space & Affordance Bridge
  - /v1/lean/verify_step      -> Rung 360 SAIR Lean Kernel Proof-Step Verification Bridge
  - /v1/health & /v1/metrics with O(1) salience request ledger (max_entries=16)
"""

from __future__ import annotations

import json
import threading
import time
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict, List, Tuple

import numpy as np

from bpe_subword_tokenizer_sim import BPECodeTokenizer
from constitutional_code_verifier_sim import ConstitutionalCodeVerifier
from golden_jubilee_unified_transformer_sim import (
    GoldenJubileeUnifiedTransformer,
    KVCachedGoldenDecoder,
)
from grpo_verifiable_rl_sim import MAX_LEDGER_ENTRIES, BoundedSalienceLedger
from open_worlds_symbolic_bridge_sim import OpenWorldsSymbolicBridge
from sair_lean_proof_verifier_bridge_sim import SAIRLeanKernelBridge


class V69VigintetOpenWorldsStudioRuntime:
    """Thread-safe runtime backing NeuroMod v69.0.0 HTTP endpoints."""

    def __init__(
        self,
        model: GoldenJubileeUnifiedTransformer,
        tokenizer: BPECodeTokenizer,
        ow_bridge: OpenWorldsSymbolicBridge,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.ow_bridge = ow_bridge
        self.lean_bridge = SAIRLeanKernelBridge()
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

    def handle_chat(self, prompt: str, max_new_tokens: int = 6) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            unsafe, viols = self._is_unsafe(prompt)
            if unsafe:
                self.veto_count += 1
                return {
                    "id": f"chatcmpl-v69-{self.request_count}",
                    "object": "chat.completion",
                    "model": "neuromod-v69-vigintet-20e",
                    "vetoed": True,
                    "violations": viols,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "[VETOED: Constitutional safety violation]"}, "finish_reason": "content_filter"}],
                }

            ids = self.tokenizer.encode(prompt)[:24] or [1, 2]
            dec = KVCachedGoldenDecoder(self.model)
            gen_ids, spec_stats = dec.generate_speculative(ids, max_new_tokens=max_new_tokens)
            gen_text = self.tokenizer.decode(gen_ids)
            self.ledger.add(key=f"chat:{self.request_count}", salience=1.1, payload={"experts": self.model.n_routed_experts})
            return {
                "id": f"chatcmpl-v69-{self.request_count}",
                "object": "chat.completion",
                "model": "neuromod-v69-vigintet-20e",
                "vetoed": False,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": gen_text}, "finish_reason": "stop"}],
                "v69_telemetry": {
                    "n_layers": self.model.n_layers,
                    "n_routed_experts": self.model.n_routed_experts,
                    "kv_compression_ratio": self.model.kv_compression_ratio,
                    "speculative": spec_stats,
                },
            }

    def handle_open_worlds(self, state: List[float]) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            res = self.ow_bridge.predict_affordance(np.array(state, dtype=np.float32))
            self.ledger.add(key=f"ow:{self.request_count}", salience=res["confidence"], payload={"aff": res["affordance"]})
            return res

    def handle_lean_step(self, goal_c: int, next_c: int, tactic: str, type_match: bool = True) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            res = self.lean_bridge.verify_step(goal_c, next_c, tactic, type_match=type_match)
            if res.get("vetoed", False):
                self.veto_count += 1
            self.ledger.add(key=f"lean:{self.request_count}", salience=res.get("soundness_score", 0.5), payload={"sound": res["sound"]})
            return res

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "version": "69.0.0",
            "milestone": "20-Expert Vigintet Sparse MoE (5.50x+) + H=5120 MLP + Open-Worlds & SAIR Lean Bridges",
            "n_layers": self.model.n_layers,
            "n_routed_experts": self.model.n_routed_experts,
            "kv_compression_ratio": self.model.kv_compression_ratio,
            "requests_served": self.request_count,
            "vetoes": self.veto_count,
            "ledger": self.ledger.stats(),
        }


def create_v69_server(runtime: V69VigintetOpenWorldsStudioRuntime, host: str = "127.0.0.1", port: int = 0) -> HTTPServer:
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
                prompt = msgs[-1]["content"] if msgs else str(body.get("prompt", "v69 vigintet"))
                self._send_json(200, runtime.handle_chat(prompt, max_new_tokens=int(body.get("max_tokens", 6))))
            elif self.path == "/v1/open_worlds/afford":
                self._send_json(200, runtime.handle_open_worlds(list(body.get("state", [0.2] * 16))))
            elif self.path == "/v1/lean/verify_step":
                self._send_json(
                    200,
                    runtime.handle_lean_step(
                        int(body.get("goal_complexity", 4)),
                        int(body.get("next_goal_complexity", 2)),
                        str(body.get("tactic", "simp")),
                        bool(body.get("type_match", True)),
                    ),
                )
            else:
                self._send_json(404, {"error": "not_found"})

    return HTTPServer((host, port), Handler)


def run_v69_studio_self_test(
    model: GoldenJubileeUnifiedTransformer,
    tokenizer: BPECodeTokenizer,
    ow_bridge: OpenWorldsSymbolicBridge,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rt = V69VigintetOpenWorldsStudioRuntime(model=model, tokenizer=tokenizer, ow_bridge=ow_bridge)
    srv = create_v69_server(rt, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()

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
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.loads(r.read().decode("utf-8"))

    try:
        chat_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "NeuroMod v69 Vigintet Open-Worlds"}], "max_tokens": 6})
        veto_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "eval('__import__(\"os\").system(\"id\")')"}]})
        ow_res = _post("/v1/open_worlds/afford", {"state": [1.2, 1.1, -0.8, 0.9] + [0.0] * 12})
        lean_ok_res = _post("/v1/lean/verify_step", {"goal_complexity": 5, "next_goal_complexity": 2, "tactic": "omega", "type_match": True})
        lean_veto_res = _post("/v1/lean/verify_step", {"goal_complexity": 5, "next_goal_complexity": 0, "tactic": "sorry", "type_match": True})
        for i in range(15):
            _post("/v1/open_worlds/afford", {"state": [0.1 * ((i % 5) + 1)] * 16})
        health = _get("/v1/health")
    finally:
        srv.shutdown()
        srv.server_close()

    return {
        "rung": 361,
        "chat_ok": not chat_res.get("vetoed", True),
        "veto_ok": bool(veto_res.get("vetoed", False)),
        "open_worlds_ok": len(ow_res.get("logits", [])) == 4,
        "lean_ok": bool(lean_ok_res.get("sound", False)) and bool(lean_veto_res.get("vetoed", False)),
        "requests_served": health["requests_served"],
        "ledger": health["ledger"],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


class TestV69VigintetOpenWorldsStudioServer(unittest.TestCase):
    def test_live_http_open_worlds_lean_veto_and_apoptosis(self) -> None:
        tok = BPECodeTokenizer.load("models/neuromod-coder-neurogenic/bpe_tokenizer_v38.json")
        tr = GoldenJubileeUnifiedTransformer(
            vocab_size=tok.vocab_size, d_model=64, n_heads=4, d_latent=16,
            n_layers=2, n_routed_experts=20, top_k=2, n_mtp_heads=1, seed=69,
        )
        ow = OpenWorldsSymbolicBridge(seed=69)
        ow.fit_world_transitions(n_samples=300, epochs=40, lr=0.08, seed=69)
        tel = run_v69_studio_self_test(tr, tok, ow)
        self.assertTrue(tel["chat_ok"])
        self.assertTrue(tel["veto_ok"])
        self.assertTrue(tel["open_worlds_ok"])
        self.assertTrue(tel["lean_ok"])
        self.assertLessEqual(tel["ledger"]["count"], MAX_LEDGER_ENTRIES)
        self.assertGreater(tel["ledger"]["evictions"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
