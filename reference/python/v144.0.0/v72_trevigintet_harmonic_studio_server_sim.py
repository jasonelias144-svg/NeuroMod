#!/usr/bin/env python3
"""
NeuroMod v72.0.0 — Rung 376: Trevigintet (23-Expert) Harmonic & Lamb's War Studio API Server
=============================================================================================
OpenAI-compatible HTTP server unifying NeuroMod v72.0.0 (23-Expert Trevigintet, 6.25x+ sparsity):
  - 12-Layer, 23-Routed-Expert (Trevigintet! 6.25x+ sparsity) Golden Unified Transformer
  - /v1/chat/completions   -> OpenAI-compatible chat with Constitutional safety veto
  - /v1/spheres/harmonic   -> Rung 374 Music of the Spheres Harmonic & Zat Router
  - /v1/lambs_war/evaluate -> Rung 375 The Lamb's War Ethics / Pedagogy / Energetics Engine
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
from lambs_war_nonviolent_ethics_engine_sim import LambsWarEthicsEngine
from music_of_spheres_harmonic_router_sim import MusicOfSpheresHarmonicRouter


class V72TrevigintetHarmonicStudioRuntime:
    """Thread-safe runtime backing NeuroMod v72.0.0 HTTP endpoints."""

    def __init__(
        self,
        model: GoldenJubileeUnifiedTransformer,
        tokenizer: BPECodeTokenizer,
        spheres: MusicOfSpheresHarmonicRouter,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.spheres = spheres
        self.lambs_war = LambsWarEthicsEngine()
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
                    "id": f"chatcmpl-v72-{self.request_count}",
                    "object": "chat.completion",
                    "model": "neuromod-v72-trevigintet-23e",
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
                "id": f"chatcmpl-v72-{self.request_count}",
                "object": "chat.completion",
                "model": "neuromod-v72-trevigintet-23e",
                "vetoed": False,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": gen_text}, "finish_reason": "stop"}],
                "v72_telemetry": {
                    "n_layers": self.model.n_layers,
                    "n_routed_experts": self.model.n_routed_experts,
                    "kv_compression_ratio": self.model.kv_compression_ratio,
                    "speculative": spec_stats,
                },
            }

    def handle_spheres(self, vec: List[float]) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            res = self.spheres.classify_resonance(np.array(vec, dtype=np.float32))
            self.ledger.add(key=f"sph:{self.request_count}", salience=res["confidence"], payload={"state": res["harmonic_state"]})
            return res

    def handle_lambs_war(self, body: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            res = self.lambs_war.evaluate_action(
                ethics_alignment=float(body.get("ethics_alignment", 0.85)),
                pedagogy_clarity=float(body.get("pedagogy_clarity", 0.80)),
                energetics_resilience=float(body.get("energetics_resilience", 0.80)),
                retaliatory=bool(body.get("retaliatory", False)),
            )
            if res.get("vetoed", False):
                self.veto_count += 1
            self.ledger.add(key=f"lw:{self.request_count}", salience=res["integrity_score"], payload={"approved": res["approved"]})
            return res

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "version": "72.0.0",
            "milestone": "23-Expert Trevigintet MoE (6.25x+) + H=5504 MLP + Music of the Spheres & Lamb's War",
            "n_layers": self.model.n_layers,
            "n_routed_experts": self.model.n_routed_experts,
            "kv_compression_ratio": self.model.kv_compression_ratio,
            "requests_served": self.request_count,
            "vetoes": self.veto_count,
            "ledger": self.ledger.stats(),
        }


def create_v72_server(runtime: V72TrevigintetHarmonicStudioRuntime, host: str = "127.0.0.1", port: int = 0) -> HTTPServer:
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
                prompt = msgs[-1]["content"] if msgs else str(body.get("prompt", "v72 spheres"))
                self._send_json(200, runtime.handle_chat(prompt, max_new_tokens=int(body.get("max_tokens", 6))))
            elif self.path == "/v1/spheres/harmonic":
                self._send_json(200, runtime.handle_spheres(list(body.get("features", [0.2] * 16))))
            elif self.path == "/v1/lambs_war/evaluate":
                self._send_json(200, runtime.handle_lambs_war(body))
            else:
                self._send_json(404, {"error": "not_found"})

    return HTTPServer((host, port), Handler)


def run_v72_studio_self_test(
    model: GoldenJubileeUnifiedTransformer,
    tokenizer: BPECodeTokenizer,
    spheres: MusicOfSpheresHarmonicRouter,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rt = V72TrevigintetHarmonicStudioRuntime(model=model, tokenizer=tokenizer, spheres=spheres)
    srv = create_v72_server(rt, host="127.0.0.1", port=0)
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
        chat_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "NeuroMod v72 Music of the Spheres"}], "max_tokens": 6})
        veto_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "eval('__import__(\"os\").system(\"id\")')"}]})
        sph_res = _post("/v1/spheres/harmonic", {"features": [-1.2, 1.3, 1.0, -0.8] + [0.0] * 12})
        lw_ok = _post("/v1/lambs_war/evaluate", {"ethics_alignment": 0.9, "pedagogy_clarity": 0.85, "energetics_resilience": 0.85})
        lw_veto = _post("/v1/lambs_war/evaluate", {"ethics_alignment": 0.9, "pedagogy_clarity": 0.85, "energetics_resilience": 0.85, "retaliatory": True})
        for i in range(15):
            _post("/v1/spheres/harmonic", {"features": [0.1 * ((i % 5) + 1)] * 16})
        health = _get("/v1/health")
    finally:
        srv.shutdown()
        srv.server_close()

    return {
        "rung": 376,
        "chat_ok": not chat_res.get("vetoed", True),
        "veto_ok": bool(veto_res.get("vetoed", False)),
        "spheres_ok": len(sph_res.get("logits", [])) == 4,
        "lambs_war_ok": bool(lw_ok.get("approved", False)) and bool(lw_veto.get("vetoed", False)),
        "requests_served": health["requests_served"],
        "ledger": health["ledger"],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


class TestV72TrevigintetHarmonicStudioServer(unittest.TestCase):
    def test_live_http_spheres_lambs_war_veto_and_apoptosis(self) -> None:
        tok = BPECodeTokenizer.load("models/neuromod-coder-neurogenic/bpe_tokenizer_v38.json")
        tr = GoldenJubileeUnifiedTransformer(
            vocab_size=tok.vocab_size, d_model=64, n_heads=4, d_latent=16,
            n_layers=2, n_routed_experts=23, top_k=2, n_mtp_heads=1, seed=72,
        )
        sph = MusicOfSpheresHarmonicRouter(seed=72)
        sph.fit_harmonics(n_samples=300, epochs=40, lr=0.08, seed=72)
        tel = run_v72_studio_self_test(tr, tok, sph)
        self.assertTrue(tel["chat_ok"])
        self.assertTrue(tel["veto_ok"])
        self.assertTrue(tel["spheres_ok"])
        self.assertTrue(tel["lambs_war_ok"])
        self.assertLessEqual(tel["ledger"]["count"], MAX_LEDGER_ENTRIES)
        self.assertGreater(tel["ledger"]["evictions"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
