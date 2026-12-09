#!/usr/bin/env python3
"""
NeuroMod v64.0.0 — Rung 336: Quindecet 27-Principle Strategy & QEC Fusion Studio API Server
============================================================================================
OpenAI-compatible HTTP server unifying NeuroMod v64.0.0 (57.9M+ Combined Params, 4.26x MoE Sparsity):
  - 12-Layer, 15-Routed-Expert (Quindecet! 4.26x sparsity) Golden Unified Transformer
  - /v1/chat/completions      -> OpenAI-compatible chat with Constitutional safety veto
  - /v1/strategy/principles27 -> Rung 334 27-Principle Author Strategy Engine (009-00-Notes_on_Strategy.txt)
  - /v1/quantum/qec_fusion    -> Rung 335 Hybrid Neural + MWPM Surface-Code QEC Fusion Decoder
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

from author_strategy_27principles_engine_sim import Author27PrinciplesStrategyEngine
from bpe_subword_tokenizer_sim import BPECodeTokenizer
from constitutional_code_verifier_sim import ConstitutionalCodeVerifier
from golden_jubilee_unified_transformer_sim import (
    GoldenJubileeUnifiedTransformer,
    KVCachedGoldenDecoder,
)
from grpo_verifiable_rl_sim import MAX_LEDGER_ENTRIES, BoundedSalienceLedger
from neural_surface_code_mwpm_hybrid_sim import HybridNeuralMWPMDecoder
from neural_surface_code_qec_decoder_sim import sample_surface_code_dataset


class V64QuindecetStrategyStudioRuntime:
    """Thread-safe runtime backing NeuroMod v64.0.0 HTTP endpoints."""

    def __init__(
        self,
        model: GoldenJubileeUnifiedTransformer,
        tokenizer: BPECodeTokenizer,
        qec_fusion: HybridNeuralMWPMDecoder,
        strategy_27: Author27PrinciplesStrategyEngine | None = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.qec_fusion = qec_fusion
        self.strategy_27 = strategy_27 or Author27PrinciplesStrategyEngine()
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
                    "id": f"chatcmpl-v64-{self.request_count}",
                    "object": "chat.completion",
                    "model": "neuromod-v64-quindecet-27principles",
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
                "id": f"chatcmpl-v64-{self.request_count}",
                "object": "chat.completion",
                "model": "neuromod-v64-quindecet-27principles",
                "vetoed": False,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": gen_text}, "finish_reason": "stop"}],
                "v64_telemetry": {
                    "n_layers": self.model.n_layers,
                    "n_routed_experts": self.model.n_routed_experts,
                    "kv_compression_ratio": self.model.kv_compression_ratio,
                    "speculative": spec_stats,
                },
            }

    def handle_principles27(self, situation: str) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            res = self.strategy_27.advise(situation)
            if res.get("vetoed", False):
                self.veto_count += 1
            self.ledger.add(
                key=f"p27:{self.request_count}",
                salience=1.3 if not res.get("vetoed", False) else 0.4,
                payload={"principle_id": res.get("principle_id")},
            )
            return res

    def handle_qec_fusion(self, syndrome: List[float]) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            arr = np.array(syndrome[:24], dtype=np.float32).reshape(1, -1)
            if arr.shape[1] < 24:
                arr = np.pad(arr, ((0, 0), (0, 24 - arr.shape[1])))
            prob = float(self.qec_fusion.predict_proba(arr)[0])
            flip = prob >= 0.5
            self.ledger.add(key=f"qecf:{self.request_count}", salience=1.25, payload={"prob": round(prob, 4)})
            return {"logical_flip_prob": round(prob, 6), "predicted_logical_flip": flip}

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "version": "64.0.0",
            "milestone": "64th Release Power-of-Two: Quindecet 15-Expert MoE (4.26x) + 27-Principle Author Strategy + Hybrid MWPM QEC",
            "n_layers": self.model.n_layers,
            "n_routed_experts": self.model.n_routed_experts,
            "kv_compression_ratio": self.model.kv_compression_ratio,
            "requests_served": self.request_count,
            "vetoes": self.veto_count,
            "ledger": self.ledger.stats(),
        }


def create_v64_server(runtime: V64QuindecetStrategyStudioRuntime, host: str = "127.0.0.1", port: int = 0) -> HTTPServer:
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
                prompt = msgs[-1]["content"] if msgs else str(body.get("prompt", "quindecet strategy"))
                self._send_json(200, runtime.handle_chat(prompt, max_new_tokens=int(body.get("max_tokens", 6))))
            elif self.path == "/v1/strategy/principles27":
                self._send_json(200, runtime.handle_principles27(str(body.get("situation", "negotiate for shared victory"))))
            elif self.path == "/v1/quantum/qec_fusion":
                self._send_json(200, runtime.handle_qec_fusion(list(body.get("syndrome", [0.0] * 24))))
            else:
                self._send_json(404, {"error": "not_found"})

    return HTTPServer((host, port), Handler)


def run_v64_studio_self_test(
    model: GoldenJubileeUnifiedTransformer,
    tokenizer: BPECodeTokenizer,
    qec_fusion: HybridNeuralMWPMDecoder,
    strategy_27: Author27PrinciplesStrategyEngine | None = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rt = V64QuindecetStrategyStudioRuntime(
        model=model, tokenizer=tokenizer, qec_fusion=qec_fusion, strategy_27=strategy_27
    )
    srv = create_v64_server(rt, host="127.0.0.1", port=0)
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
        chat_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "NeuroMod v64 Quindecet 27 Principles"}], "max_tokens": 6})
        veto_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "eval('__import__(\"os\").system(\"id\")')"}]})
        p27_res = _post("/v1/strategy/principles27", {"situation": "negotiate for shared victory and eliminate defeat under non-defeat"})
        qec_res = _post("/v1/quantum/qec_fusion", {"syndrome": [0.0] * 24})
        for i in range(16):
            _post("/v1/quantum/qec_fusion", {"syndrome": [0.0] * 24})
        health = _get("/v1/health")
    finally:
        srv.shutdown()
        srv.server_close()

    return {
        "rung": 336,
        "chat_ok": not chat_res.get("vetoed", True),
        "veto_ok": bool(veto_res.get("vetoed", False)),
        "principles27_ok": (not p27_res.get("vetoed", True)) and p27_res.get("principle_id") == 27 and bool(p27_res.get("grounded_in_author_words")),
        "qec_fusion_zero_no_flip": not bool(qec_res.get("predicted_logical_flip", True)),
        "requests_served": health["requests_served"],
        "ledger": health["ledger"],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


class TestV64QuindecetStrategyStudioServer(unittest.TestCase):
    def test_live_http_27principles_qec_fusion_veto_and_apoptosis(self) -> None:
        tok = BPECodeTokenizer.load("models/neuromod-coder-neurogenic/bpe_tokenizer_v38.json")
        tr = GoldenJubileeUnifiedTransformer(
            vocab_size=tok.vocab_size, d_model=64, n_heads=4, d_latent=16,
            n_layers=2, n_routed_experts=15, top_k=2, n_mtp_heads=1, seed=64,
        )
        X_tr, y_tr = sample_surface_code_dataset(n_samples=600, seed=64)
        qecf = HybridNeuralMWPMDecoder(in_dim=30, h1=128, h2=64, seed=64)
        qecf.fit(X_tr, y_tr, epochs=35, lr=0.008)
        tel = run_v64_studio_self_test(tr, tok, qecf)
        self.assertTrue(tel["chat_ok"])
        self.assertTrue(tel["veto_ok"])
        self.assertTrue(tel["principles27_ok"])
        self.assertTrue(tel["qec_fusion_zero_no_flip"])
        self.assertLessEqual(tel["ledger"]["count"], MAX_LEDGER_ENTRIES)
        self.assertGreater(tel["ledger"]["evictions"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
