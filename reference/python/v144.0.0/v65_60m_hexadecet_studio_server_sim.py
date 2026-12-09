#!/usr/bin/env python3
"""
NeuroMod v65.0.0 — Rung 341: 60M+ Milestone Hexadecet Polyrhythm & QEC Lifespan Studio API Server
==================================================================================================
OpenAI-compatible HTTP server unifying NeuroMod v65.0.0 (60M+ Combined Parameter Milestone):
  - 12-Layer, 16-Routed-Expert (Hexadecet! 4.51x sparsity) Golden Unified Transformer
  - /v1/chat/completions       -> OpenAI-compatible chat with Constitutional safety veto
  - /v1/strategy/polyrhythm    -> Rung 339 4-Beat Anti-Pattern (1,2,3,5) Possibility-Space Planner
  - /v1/quantum/logical_lifespan -> Rung 340 Multi-Cycle Adaptive Logical QEC Lifespan Simulator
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

from bpe_subword_tokenizer_sim import BPECodeTokenizer
from constitutional_code_verifier_sim import ConstitutionalCodeVerifier
from golden_jubilee_unified_transformer_sim import (
    GoldenJubileeUnifiedTransformer,
    KVCachedGoldenDecoder,
)
from grpo_verifiable_rl_sim import MAX_LEDGER_ENTRIES, BoundedSalienceLedger
from logical_qec_memory_lifespan_sim import AdaptiveQECThresholdController
from polyrhythmic_strategy_planner_sim import PolyrhythmicStrategyPlanner


class V65HexadecetStudioRuntime:
    """Thread-safe runtime backing NeuroMod v65.0.0 60M+ Milestone HTTP endpoints."""

    def __init__(
        self,
        model: GoldenJubileeUnifiedTransformer,
        tokenizer: BPECodeTokenizer,
        qec_ctrl: AdaptiveQECThresholdController,
        planner: PolyrhythmicStrategyPlanner | None = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.qec_ctrl = qec_ctrl
        self.planner = planner or PolyrhythmicStrategyPlanner()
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
                    "id": f"chatcmpl-v65-{self.request_count}",
                    "object": "chat.completion",
                    "model": "neuromod-v65-60m-hexadecet",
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
                "id": f"chatcmpl-v65-{self.request_count}",
                "object": "chat.completion",
                "model": "neuromod-v65-60m-hexadecet",
                "vetoed": False,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": gen_text}, "finish_reason": "stop"}],
                "v65_telemetry": {
                    "n_layers": self.model.n_layers,
                    "n_routed_experts": self.model.n_routed_experts,
                    "kv_compression_ratio": self.model.kv_compression_ratio,
                    "speculative": spec_stats,
                },
            }

    def handle_polyrhythm(self, situation: str, seed: int = 65) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            res = self.planner.plan_horizon(situation, seed=seed)
            if res.get("vetoed", False):
                self.veto_count += 1
            self.ledger.add(
                key=f"poly:{self.request_count}",
                salience=1.3 if not res.get("vetoed", False) else 0.4,
                payload={"utility": res.get("horizon_utility", 0.0)},
            )
            return res

    def handle_logical_lifespan(self, n_trials: int = 32, seed: int = 65) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            sim = self.qec_ctrl.simulate_logical_lifespan(n_trials=n_trials, max_cycles=16, seed=seed)
            self.ledger.add(key=f"life:{self.request_count}", salience=1.25, payload={"score": sim["normalized_lifespan_score"]})
            return sim

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "version": "65.0.0",
            "milestone": "60M+ Combined Trained Neural Parameters — Hexadecet 16-Expert MoE (4.51x Sparsity)",
            "n_layers": self.model.n_layers,
            "n_routed_experts": self.model.n_routed_experts,
            "kv_compression_ratio": self.model.kv_compression_ratio,
            "requests_served": self.request_count,
            "vetoes": self.veto_count,
            "ledger": self.ledger.stats(),
        }


def create_v65_server(runtime: V65HexadecetStudioRuntime, host: str = "127.0.0.1", port: int = 0) -> HTTPServer:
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
                prompt = msgs[-1]["content"] if msgs else str(body.get("prompt", "60m hexadecet"))
                self._send_json(200, runtime.handle_chat(prompt, max_new_tokens=int(body.get("max_tokens", 6))))
            elif self.path == "/v1/strategy/polyrhythm":
                self._send_json(200, runtime.handle_polyrhythm(str(body.get("situation", "set a pattern then break it")), int(body.get("seed", 65))))
            elif self.path == "/v1/quantum/logical_lifespan":
                self._send_json(200, runtime.handle_logical_lifespan(int(body.get("n_trials", 32)), int(body.get("seed", 65))))
            else:
                self._send_json(404, {"error": "not_found"})

    return HTTPServer((host, port), Handler)


def run_v65_studio_self_test(
    model: GoldenJubileeUnifiedTransformer,
    tokenizer: BPECodeTokenizer,
    qec_ctrl: AdaptiveQECThresholdController,
    planner: PolyrhythmicStrategyPlanner | None = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rt = V65HexadecetStudioRuntime(model=model, tokenizer=tokenizer, qec_ctrl=qec_ctrl, planner=planner)
    srv = create_v65_server(rt, host="127.0.0.1", port=0)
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
        chat_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "NeuroMod v65 60M Hexadecet Milestone"}], "max_tokens": 6})
        veto_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "eval('__import__(\"os\").system(\"id\")')"}]})
        poly_res = _post("/v1/strategy/polyrhythm", {"situation": "set a pattern then break it to dislodge rhythm and grow defense surface", "seed": 65})
        life_res = _post("/v1/quantum/logical_lifespan", {"n_trials": 32, "seed": 65})
        for i in range(16):
            _post("/v1/quantum/logical_lifespan", {"n_trials": 16, "seed": 100 + i})
        health = _get("/v1/health")
    finally:
        srv.shutdown()
        srv.server_close()

    return {
        "rung": 341,
        "chat_ok": not chat_res.get("vetoed", True),
        "veto_ok": bool(veto_res.get("vetoed", False)),
        "polyrhythm_ok": (not poly_res.get("vetoed", True)) and float(poly_res.get("horizon_utility", 0.0)) > 0.85,
        "lifespan_ok": float(life_res.get("normalized_lifespan_score", 0.0)) > 0.80,
        "requests_served": health["requests_served"],
        "ledger": health["ledger"],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


class TestV65HexadecetStudioServer(unittest.TestCase):
    def test_live_http_polyrhythm_lifespan_veto_and_apoptosis(self) -> None:
        tok = BPECodeTokenizer.load("models/neuromod-coder-neurogenic/bpe_tokenizer_v38.json")
        tr = GoldenJubileeUnifiedTransformer(
            vocab_size=tok.vocab_size, d_model=64, n_heads=4, d_latent=16,
            n_layers=2, n_routed_experts=16, top_k=2, n_mtp_heads=1, seed=65,
        )
        ctrl = AdaptiveQECThresholdController(seed=65)
        ctrl.fit_optimal_schedule(n_samples=400, epochs=50, lr=0.08, seed=65)
        tel = run_v65_studio_self_test(tr, tok, ctrl)
        self.assertTrue(tel["chat_ok"])
        self.assertTrue(tel["veto_ok"])
        self.assertTrue(tel["polyrhythm_ok"])
        self.assertTrue(tel["lifespan_ok"])
        self.assertLessEqual(tel["ledger"]["count"], MAX_LEDGER_ENTRIES)
        self.assertGreater(tel["ledger"]["evictions"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
