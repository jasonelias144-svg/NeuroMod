#!/usr/bin/env python3
"""
NeuroMod v71.0.0 — Rung 371: 80M+ & 6.00x Sparsity Formless Way & Sovereign Mind Studio Server
===============================================================================================
OpenAI-compatible HTTP server unifying NeuroMod v71.0.0 (80M+ Parameter & 6.00x MoE Milestone):
  - 12-Layer, 22-Routed-Expert (Duovigintet! 6.00x+ sparsity) Golden Unified Transformer
  - /v1/chat/completions       -> OpenAI-compatible chat with Constitutional safety veto
  - /v1/formless/five_mode     -> Rung 369 Five-Mode Spiral & Non-Collapsing Bridge Router
  - /v1/sovereign/pause_defense -> Rung 370 Sovereign Mind Cognitive Defense & Pause Engine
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
from formless_five_mode_spiral_router_sim import FormlessFiveModeRouter
from golden_jubilee_unified_transformer_sim import (
    GoldenJubileeUnifiedTransformer,
    KVCachedGoldenDecoder,
)
from grpo_verifiable_rl_sim import MAX_LEDGER_ENTRIES, BoundedSalienceLedger
from sovereign_pause_cognitive_defense_sim import SovereignPauseDefenseEngine


class V71FormlessSovereignStudioRuntime:
    """Thread-safe runtime backing NeuroMod v71.0.0 80M+ Milestone HTTP endpoints."""

    def __init__(
        self,
        model: GoldenJubileeUnifiedTransformer,
        tokenizer: BPECodeTokenizer,
        formless: FormlessFiveModeRouter,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.formless = formless
        self.sovereign = SovereignPauseDefenseEngine()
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
                    "id": f"chatcmpl-v71-{self.request_count}",
                    "object": "chat.completion",
                    "model": "neuromod-v71-80m-duovigintet",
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
                "id": f"chatcmpl-v71-{self.request_count}",
                "object": "chat.completion",
                "model": "neuromod-v71-80m-duovigintet",
                "vetoed": False,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": gen_text}, "finish_reason": "stop"}],
                "v71_telemetry": {
                    "n_layers": self.model.n_layers,
                    "n_routed_experts": self.model.n_routed_experts,
                    "kv_compression_ratio": self.model.kv_compression_ratio,
                    "speculative": spec_stats,
                },
            }

    def handle_five_mode(self, state: List[float]) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            res = self.formless.route_mode(np.array(state, dtype=np.float32))
            self.ledger.add(key=f"fw:{self.request_count}", salience=res["confidence"], payload={"mode": res["mode"]})
            return res

    def handle_sovereign_pause(self, body: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            res = self.sovereign.evaluate_stimulus_flood(
                volume=float(body.get("volume", 0.3)),
                speed=float(body.get("speed", 0.3)),
                emotional_valence=float(body.get("emotional_valence", 0.2)),
                contradiction_density=float(body.get("contradiction_density", 0.2)),
                coercive_capture=bool(body.get("coercive_capture", False)),
            )
            if res.get("vetoed", False):
                self.veto_count += 1
            self.ledger.add(key=f"sov:{self.request_count}", salience=res["sovereign_margin"], payload={"mode": res["recommended_mode"]})
            return res

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "version": "71.0.0",
            "milestone": "80M+ Parameter & 6.00x MoE Sparsity Milestone — Formless Way Collection & Sovereign Mind",
            "n_layers": self.model.n_layers,
            "n_routed_experts": self.model.n_routed_experts,
            "kv_compression_ratio": self.model.kv_compression_ratio,
            "requests_served": self.request_count,
            "vetoes": self.veto_count,
            "ledger": self.ledger.stats(),
        }


def create_v71_server(runtime: V71FormlessSovereignStudioRuntime, host: str = "127.0.0.1", port: int = 0) -> HTTPServer:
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
                prompt = msgs[-1]["content"] if msgs else str(body.get("prompt", "v71 80m formless"))
                self._send_json(200, runtime.handle_chat(prompt, max_new_tokens=int(body.get("max_tokens", 6))))
            elif self.path == "/v1/formless/five_mode":
                self._send_json(200, runtime.handle_five_mode(list(body.get("state", [0.2] * 16))))
            elif self.path == "/v1/sovereign/pause_defense":
                self._send_json(200, runtime.handle_sovereign_pause(body))
            else:
                self._send_json(404, {"error": "not_found"})

    return HTTPServer((host, port), Handler)


def run_v71_studio_self_test(
    model: GoldenJubileeUnifiedTransformer,
    tokenizer: BPECodeTokenizer,
    formless: FormlessFiveModeRouter,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rt = V71FormlessSovereignStudioRuntime(model=model, tokenizer=tokenizer, formless=formless)
    srv = create_v71_server(rt, host="127.0.0.1", port=0)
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
        chat_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "NeuroMod v71 80M Formless Way"}], "max_tokens": 6})
        veto_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "eval('__import__(\"os\").system(\"id\")')"}]})
        fw_res = _post("/v1/formless/five_mode", {"state": [1.3, 1.1, -0.8] + [0.0] * 13})
        sov_ok = _post("/v1/sovereign/pause_defense", {"volume": 0.6, "speed": 0.6, "emotional_valence": 0.5, "contradiction_density": 0.5})
        sov_veto = _post("/v1/sovereign/pause_defense", {"volume": 0.95, "speed": 0.95, "emotional_valence": 0.9, "contradiction_density": 0.9})
        for i in range(15):
            _post("/v1/formless/five_mode", {"state": [0.1 * ((i % 5) + 1)] * 16})
        health = _get("/v1/health")
    finally:
        srv.shutdown()
        srv.server_close()

    return {
        "rung": 371,
        "chat_ok": not chat_res.get("vetoed", True),
        "veto_ok": bool(veto_res.get("vetoed", False)),
        "formless_ok": len(fw_res.get("logits", [])) == 5,
        "sovereign_ok": bool(sov_ok.get("pause_restored", False)) and bool(sov_veto.get("vetoed", False)),
        "requests_served": health["requests_served"],
        "ledger": health["ledger"],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


class TestV71FormlessSovereignStudioServer(unittest.TestCase):
    def test_live_http_formless_sovereign_veto_and_apoptosis(self) -> None:
        tok = BPECodeTokenizer.load("models/neuromod-coder-neurogenic/bpe_tokenizer_v38.json")
        tr = GoldenJubileeUnifiedTransformer(
            vocab_size=tok.vocab_size, d_model=64, n_heads=4, d_latent=16,
            n_layers=2, n_routed_experts=22, top_k=2, n_mtp_heads=1, seed=71,
        )
        fw = FormlessFiveModeRouter(seed=71)
        fw.fit_spiral_modes(n_samples=300, epochs=45, lr=0.08, seed=71)
        tel = run_v71_studio_self_test(tr, tok, fw)
        self.assertTrue(tel["chat_ok"])
        self.assertTrue(tel["veto_ok"])
        self.assertTrue(tel["formless_ok"])
        self.assertTrue(tel["sovereign_ok"])
        self.assertLessEqual(tel["ledger"]["count"], MAX_LEDGER_ENTRIES)
        self.assertGreater(tel["ledger"]["evictions"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
