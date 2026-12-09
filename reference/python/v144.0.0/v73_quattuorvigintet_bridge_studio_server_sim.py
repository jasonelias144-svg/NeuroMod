#!/usr/bin/env python3
"""
NeuroMod v73.0.0 — Rung 381: Quattuorvigintet (24-Expert) Bridge & Middle Way Studio Server
============================================================================================
OpenAI-compatible HTTP server unifying NeuroMod v73.0.0 (24-Expert Quattuorvigintet, 6.50x+):
  - 12-Layer, 24-Routed-Expert (Quattuorvigintet! 6.50x+ sparsity) Golden Unified Transformer
  - /v1/chat/completions -> OpenAI-compatible chat with Constitutional safety veto
  - /v1/bridge/translate -> Rung 379 Chariot & Spiral Non-Collapsing Cross-Tradition Bridge
  - /v1/middle_way/rhythm -> Rung 380 Middle Way Five-Rhythm Self-Study Engine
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
from chariot_spiral_bridge_translator_sim import ChariotSpiralBridgeTranslator
from constitutional_code_verifier_sim import ConstitutionalCodeVerifier
from golden_jubilee_unified_transformer_sim import (
    GoldenJubileeUnifiedTransformer,
    KVCachedGoldenDecoder,
)
from grpo_verifiable_rl_sim import MAX_LEDGER_ENTRIES, BoundedSalienceLedger
from middle_way_self_study_rhythm_sim import MiddleWayRhythmEngine


class V73QuattuorvigintetBridgeStudioRuntime:
    """Thread-safe runtime backing NeuroMod v73.0.0 HTTP endpoints."""

    def __init__(
        self,
        model: GoldenJubileeUnifiedTransformer,
        tokenizer: BPECodeTokenizer,
        bridge: ChariotSpiralBridgeTranslator,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.bridge = bridge
        self.middle_way = MiddleWayRhythmEngine()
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
                    "id": f"chatcmpl-v73-{self.request_count}",
                    "object": "chat.completion",
                    "model": "neuromod-v73-quattuorvigintet-24e",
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
                "id": f"chatcmpl-v73-{self.request_count}",
                "object": "chat.completion",
                "model": "neuromod-v73-quattuorvigintet-24e",
                "vetoed": False,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": gen_text}, "finish_reason": "stop"}],
                "v73_telemetry": {
                    "n_layers": self.model.n_layers,
                    "n_routed_experts": self.model.n_routed_experts,
                    "kv_compression_ratio": self.model.kv_compression_ratio,
                    "speculative": spec_stats,
                },
            }

    def handle_bridge(self, vec: List[float]) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            res = self.bridge.translate_pair(np.array(vec, dtype=np.float32))
            self.ledger.add(key=f"csb:{self.request_count}", salience=res["confidence"], payload={"mode": res["bridge_mode"]})
            return res

    def handle_middle_way(self, body: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            res = self.middle_way.evaluate_stage(
                encounter_depth=float(body.get("encounter_depth", 0.8)),
                practice_hours_norm=float(body.get("practice_hours_norm", 0.8)),
                threshold_passed=bool(body.get("threshold_passed", True)),
                shadow_integrated=bool(body.get("shadow_integrated", True)),
                claim_mastery=bool(body.get("claim_mastery", False)),
            )
            if res.get("vetoed", False):
                self.veto_count += 1
            self.ledger.add(key=f"mw:{self.request_count}", salience=res["rhythm_score"], payload={"stage": res["stage"]})
            return res

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "version": "73.0.0",
            "milestone": "24-Expert Quattuorvigintet MoE (6.50x+) + H=5632 MLP + Chariot/Spiral Bridge & Middle Way",
            "n_layers": self.model.n_layers,
            "n_routed_experts": self.model.n_routed_experts,
            "kv_compression_ratio": self.model.kv_compression_ratio,
            "requests_served": self.request_count,
            "vetoes": self.veto_count,
            "ledger": self.ledger.stats(),
        }


def create_v73_server(runtime: V73QuattuorvigintetBridgeStudioRuntime, host: str = "127.0.0.1", port: int = 0) -> HTTPServer:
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
                prompt = msgs[-1]["content"] if msgs else str(body.get("prompt", "v73 bridge"))
                self._send_json(200, runtime.handle_chat(prompt, max_new_tokens=int(body.get("max_tokens", 6))))
            elif self.path == "/v1/bridge/translate":
                self._send_json(200, runtime.handle_bridge(list(body.get("features", [0.2] * 16))))
            elif self.path == "/v1/middle_way/rhythm":
                self._send_json(200, runtime.handle_middle_way(body))
            else:
                self._send_json(404, {"error": "not_found"})

    return HTTPServer((host, port), Handler)


def run_v73_studio_self_test(
    model: GoldenJubileeUnifiedTransformer,
    tokenizer: BPECodeTokenizer,
    bridge: ChariotSpiralBridgeTranslator,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rt = V73QuattuorvigintetBridgeStudioRuntime(model=model, tokenizer=tokenizer, bridge=bridge)
    srv = create_v73_server(rt, host="127.0.0.1", port=0)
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
        chat_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "NeuroMod v73 Chariot and Spiral Bridge"}], "max_tokens": 6})
        veto_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "eval('__import__(\"os\").system(\"id\")')"}]})
        br_res = _post("/v1/bridge/translate", {"features": [1.3, 1.2, 0.95, -0.75] + [0.0] * 12})
        mw_ok = _post("/v1/middle_way/rhythm", {"encounter_depth": 0.9, "practice_hours_norm": 0.9, "threshold_passed": True, "shadow_integrated": True, "claim_mastery": True})
        mw_veto = _post("/v1/middle_way/rhythm", {"encounter_depth": 0.9, "practice_hours_norm": 0.9, "threshold_passed": True, "shadow_integrated": False, "claim_mastery": True})
        for i in range(15):
            _post("/v1/bridge/translate", {"features": [0.1 * ((i % 5) + 1)] * 16})
        health = _get("/v1/health")
    finally:
        srv.shutdown()
        srv.server_close()

    return {
        "rung": 381,
        "chat_ok": not chat_res.get("vetoed", True),
        "veto_ok": bool(veto_res.get("vetoed", False)),
        "bridge_ok": len(br_res.get("logits", [])) == 4,
        "middle_way_ok": mw_ok.get("stage") == "MASTERY" and bool(mw_veto.get("vetoed", False)),
        "requests_served": health["requests_served"],
        "ledger": health["ledger"],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


class TestV73QuattuorvigintetBridgeStudioServer(unittest.TestCase):
    def test_live_http_bridge_middle_way_veto_and_apoptosis(self) -> None:
        tok = BPECodeTokenizer.load("models/neuromod-coder-neurogenic/bpe_tokenizer_v38.json")
        tr = GoldenJubileeUnifiedTransformer(
            vocab_size=tok.vocab_size, d_model=64, n_heads=4, d_latent=16,
            n_layers=2, n_routed_experts=24, top_k=2, n_mtp_heads=1, seed=73,
        )
        br = ChariotSpiralBridgeTranslator(seed=73)
        br.fit_bridge(n_samples=300, epochs=40, lr=0.08, seed=73)
        tel = run_v73_studio_self_test(tr, tok, br)
        self.assertTrue(tel["chat_ok"])
        self.assertTrue(tel["veto_ok"])
        self.assertTrue(tel["bridge_ok"])
        self.assertTrue(tel["middle_way_ok"])
        self.assertLessEqual(tel["ledger"]["count"], MAX_LEDGER_ENTRIES)
        self.assertGreater(tel["ledger"]["evictions"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
