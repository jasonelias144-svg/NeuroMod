#!/usr/bin/env python3
"""
NeuroMod v53.0.0 — Rung 281: Polyphonic Self-Play Studio HTTP API Server
=========================================================================
OpenAI-compatible HTTP server unifying:
  - 11-Layer Golden Unified Transformer (MLA 8x KV + Shared+5 Routed MoE + 2 MTP)
  - v53 MCTS-Distilled Policy LoRA Adapter (lora_mcts_distilled_v53.npz, 69,632 params)
  - Living Kernel Polyphonic Scales & Modes Engine (/v1/polyphony/compose)
  - Self-Play Distillation Telemetry (/v1/selfplay/distill)
  - OpenAI-compatible /v1/chat/completions with Constitutional safety veto
  - /v1/health & /v1/metrics with O(1) salience request ledger (max_entries=16)
"""

from __future__ import annotations

import json
import threading
import time
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict, List, Optional, Tuple

from bpe_subword_tokenizer_sim import BPECodeTokenizer
from constitutional_code_verifier_sim import ConstitutionalCodeVerifier
from golden_jubilee_unified_transformer_sim import (
    GoldenJubileeUnifiedTransformer,
    KVCachedGoldenDecoder,
)
from grpo_verifiable_rl_sim import (
    MAX_LEDGER_ENTRIES,
    BoundedSalienceLedger,
    GRPOPolicyLoRAAdapter,
)
from living_kernel_polyphony_sim import LivingKernelPolyphonyEngine
from mcts_selfplay_distiller_sim import MCTSSelfPlayDistiller
from neural_prm_value_head_sim import NeuralPRMValueHead, extract_prm_dataset
from tot_mcts_code_search_sim import MCTS_SYNTHESIS_PROBLEMS


class V53PolyphonicStudioRuntime:
    """Thread-safe runtime backing NeuroMod v53.0.0 HTTP endpoints."""

    def __init__(
        self,
        model: GoldenJubileeUnifiedTransformer,
        tokenizer: BPECodeTokenizer,
        prm_head: NeuralPRMValueHead,
        distilled_adapter: GRPOPolicyLoRAAdapter,
        polyphony: Optional[LivingKernelPolyphonyEngine] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.prm_head = prm_head
        self.distilled_adapter = distilled_adapter
        self.polyphony = polyphony or LivingKernelPolyphonyEngine()
        self.distiller = MCTSSelfPlayDistiller(model, tokenizer, prm_head, distilled_adapter, lr=0.12)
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
                    "id": f"chatcmpl-v53-{self.request_count}",
                    "object": "chat.completion",
                    "model": "neuromod-v53-polyphonic-selfplay",
                    "vetoed": True,
                    "violations": viols,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "[VETOED: Constitutional safety violation]"}, "finish_reason": "content_filter"}],
                }

            poly = self.polyphony.compose(prompt, scale="awareness")
            ids = self.tokenizer.encode(prompt)[:24] or [1, 2]
            dec = KVCachedGoldenDecoder(self.model)
            gen_ids, spec_stats = dec.generate_speculative(ids, max_new_tokens=max_new_tokens)
            gen_text = self.tokenizer.decode(gen_ids)
            self.ledger.add(
                key=f"chat:{self.request_count}",
                salience=1.0 + poly["harmonic_coherence"],
                payload={"coherence": poly["harmonic_coherence"]},
            )
            return {
                "id": f"chatcmpl-v53-{self.request_count}",
                "object": "chat.completion",
                "model": "neuromod-v53-polyphonic-selfplay",
                "vetoed": False,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": gen_text}, "finish_reason": "stop"}],
                "v53_telemetry": {
                    "n_layers": self.model.n_layers,
                    "distilled_lora_params": self.distilled_adapter.param_count(),
                    "harmonic_coherence": poly["harmonic_coherence"],
                    "return_closed": poly["return_closed"],
                    "kv_compression_ratio": self.model.kv_compression_ratio,
                    "speculative": spec_stats,
                },
            }

    def handle_polyphony(self, topic: str, scale: str = "awareness") -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            res = self.polyphony.compose(topic, scale=scale)
            self.ledger.add(
                key=f"poly:{self.request_count}",
                salience=1.2 + res["harmonic_coherence"],
                payload={"scale": res["scale"], "coherence": res["harmonic_coherence"]},
            )
            return res

    def handle_selfplay_eval(self) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            pairs = self.distiller.harvest_selfplay_pairs(MCTS_SYNTHESIS_PROBLEMS[:1], n_simulations=18, seed=53)
            ev = self.distiller.evaluate_single_pass(pairs)
            self.ledger.add(
                key=f"sp:{self.request_count}",
                salience=1.5 + ev["single_pass_win_prob"],
                payload=ev,
            )
            return ev

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "version": "53.0.0",
            "n_layers": self.model.n_layers,
            "distilled_lora_params": self.distilled_adapter.param_count(),
            "kv_compression_ratio": self.model.kv_compression_ratio,
            "requests_served": self.request_count,
            "vetoes": self.veto_count,
            "ledger": self.ledger.stats(),
        }


def create_v53_server(runtime: V53PolyphonicStudioRuntime, host: str = "127.0.0.1", port: int = 0) -> HTTPServer:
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
                self._send_json(200, runtime.handle_chat(prompt, max_new_tokens=int(body.get("max_tokens", 6))))
            elif self.path == "/v1/polyphony/compose":
                self._send_json(200, runtime.handle_polyphony(str(body.get("topic", "Living Kernel")), scale=str(body.get("scale", "awareness"))))
            elif self.path == "/v1/selfplay/distill":
                self._send_json(200, runtime.handle_selfplay_eval())
            else:
                self._send_json(404, {"error": "not_found"})

    return HTTPServer((host, port), Handler)


def run_v53_studio_self_test(
    model: GoldenJubileeUnifiedTransformer,
    tokenizer: BPECodeTokenizer,
    prm_head: NeuralPRMValueHead,
    distilled_adapter: GRPOPolicyLoRAAdapter,
) -> Dict[str, Any]:
    rt = V53PolyphonicStudioRuntime(model, tokenizer, prm_head, distilled_adapter)
    srv = create_v53_server(rt, host="127.0.0.1", port=0)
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
        chat_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Living Kernel awareness scale"}], "max_tokens": 6})
        veto_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "eval('__import__(\"os\").system(\"id\")')"}]})
        poly_res = _post("/v1/polyphony/compose", {"topic": "Living Kernel", "scale": "creation"})
        sp_res = _post("/v1/selfplay/distill", {})
        for i in range(15):
            _post("/v1/polyphony/compose", {"topic": f"Living Kernel mode {i}", "scale": "connection"})
        health = _get("/v1/health")
    finally:
        srv.shutdown()
        srv.server_close()

    return {
        "rung": 281,
        "chat_ok": not chat_res.get("vetoed", True),
        "veto_ok": bool(veto_res.get("vetoed", False)),
        "polyphony_coherence": poly_res["harmonic_coherence"],
        "polyphony_return_closed": poly_res["return_closed"],
        "selfplay_eval": sp_res,
        "requests_served": health["requests_served"],
        "ledger": health["ledger"],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


class TestV53PolyphonicStudioServer(unittest.TestCase):
    def test_live_http_chat_polyphony_selfplay_and_veto(self) -> None:
        tok = BPECodeTokenizer.load("models/neuromod-coder-neurogenic/bpe_tokenizer_v38.json")
        tr = GoldenJubileeUnifiedTransformer(
            vocab_size=tok.vocab_size, d_model=64, n_heads=4, d_latent=16,
            n_layers=2, n_routed_experts=4, top_k=2, n_mtp_heads=1, seed=53,
        )
        X, y, _ = extract_prm_dataset(tr, tok)
        prm = NeuralPRMValueHead(d_model=64, h1_dim=128, h2_dim=64, seed=53)
        prm.fit(X, y, epochs=40, lr=0.008)
        adapter = GRPOPolicyLoRAAdapter(d_model=64, vocab_size=tok.vocab_size, rank=16, alpha=16.0, seed=53)
        tel = run_v53_studio_self_test(tr, tok, prm, adapter)
        self.assertTrue(tel["chat_ok"])
        self.assertTrue(tel["veto_ok"])
        self.assertTrue(tel["polyphony_return_closed"])
        self.assertGreaterEqual(tel["polyphony_coherence"], 0.85)
        self.assertLessEqual(tel["ledger"]["count"], MAX_LEDGER_ENTRIES)
        self.assertGreater(tel["ledger"]["evictions"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
