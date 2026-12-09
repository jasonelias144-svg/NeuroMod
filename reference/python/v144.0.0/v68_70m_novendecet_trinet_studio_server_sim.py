#!/usr/bin/env python3
"""
NeuroMod v68.0.0 — Rung 356: 70M+ Milestone Novendecet & TriNet Bridge Studio API Server
=========================================================================================
OpenAI-compatible HTTP server unifying NeuroMod v68.0.0 (70M+ Combined Parameter Milestone):
  - 12-Layer, 19-Routed-Expert (Novendecet! 5.26x sparsity) Golden Unified Transformer
  - /v1/chat/completions      -> OpenAI-compatible chat with Constitutional safety veto
  - /v1/trinet/bridge         -> Rung 354 TriNet Three-Channel (Red/Blue/Yellow) Neuron Bridge
  - /v1/strategy/belief_probe -> Rung 355 Belief, Mystery & Information-Probe Strategic Engine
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

from belief_mystery_information_probe_sim import BeliefMysteryProbeEngine
from bpe_subword_tokenizer_sim import BPECodeTokenizer
from constitutional_code_verifier_sim import ConstitutionalCodeVerifier
from golden_jubilee_unified_transformer_sim import (
    GoldenJubileeUnifiedTransformer,
    KVCachedGoldenDecoder,
)
from grpo_verifiable_rl_sim import MAX_LEDGER_ENTRIES, BoundedSalienceLedger
from trinet_three_channel_bridge_sim import TriNetThreeChannelBridge


class V68NovendecetTriNetStudioRuntime:
    """Thread-safe runtime backing NeuroMod v68.0.0 70M+ Milestone HTTP endpoints."""

    def __init__(
        self,
        model: GoldenJubileeUnifiedTransformer,
        tokenizer: BPECodeTokenizer,
        trinet: TriNetThreeChannelBridge,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.trinet = trinet
        self.probe_eng = BeliefMysteryProbeEngine()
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
                    "id": f"chatcmpl-v68-{self.request_count}",
                    "object": "chat.completion",
                    "model": "neuromod-v68-70m-novendecet",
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
                "id": f"chatcmpl-v68-{self.request_count}",
                "object": "chat.completion",
                "model": "neuromod-v68-70m-novendecet",
                "vetoed": False,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": gen_text}, "finish_reason": "stop"}],
                "v68_telemetry": {
                    "n_layers": self.model.n_layers,
                    "n_routed_experts": self.model.n_routed_experts,
                    "kv_compression_ratio": self.model.kv_compression_ratio,
                    "speculative": spec_stats,
                },
            }

    def handle_trinet(self, features: List[float]) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            arr = np.array(features[:16], dtype=np.float32).reshape(1, -1)
            if arr.shape[1] < 16:
                arr = np.pad(arr, ((0, 0), (0, 16 - arr.shape[1])))
            logits, _ = self.trinet.forward_batch(arr)
            pred = int(np.argmax(logits[0]))
            self.ledger.add(key=f"trinet:{self.request_count}", salience=1.2, payload={"pred": pred})
            return {"predicted_class": pred, "logits": [round(float(x), 4) for x in logits[0]]}

    def handle_belief_probe(self, observations: List[float], silence_ratio: float = 0.75) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            res = self.probe_eng.evaluate_probe(observations, silence_ratio=silence_ratio)
            if res.get("vetoed", False):
                self.veto_count += 1
            self.ledger.add(key=f"probe:{self.request_count}", salience=res.get("probe_advantage", 0.5), payload={"adv": res.get("probe_advantage", 0.0)})
            return res

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "version": "68.0.0",
            "milestone": "70M+ Combined Trained Neural Parameters — Novendecet 19-Expert MoE (5.26x) + TriNet Bridge",
            "n_layers": self.model.n_layers,
            "n_routed_experts": self.model.n_routed_experts,
            "kv_compression_ratio": self.model.kv_compression_ratio,
            "requests_served": self.request_count,
            "vetoes": self.veto_count,
            "ledger": self.ledger.stats(),
        }


def create_v68_server(runtime: V68NovendecetTriNetStudioRuntime, host: str = "127.0.0.1", port: int = 0) -> HTTPServer:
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
                prompt = msgs[-1]["content"] if msgs else str(body.get("prompt", "v68 70m milestone"))
                self._send_json(200, runtime.handle_chat(prompt, max_new_tokens=int(body.get("max_tokens", 6))))
            elif self.path == "/v1/trinet/bridge":
                self._send_json(200, runtime.handle_trinet(list(body.get("features", [0.2] * 16))))
            elif self.path == "/v1/strategy/belief_probe":
                self._send_json(200, runtime.handle_belief_probe(list(body.get("observations", [0.5, 0.52, 0.48, 0.51, 1.3])), float(body.get("silence_ratio", 0.75))))
            else:
                self._send_json(404, {"error": "not_found"})

    return HTTPServer((host, port), Handler)


def run_v68_studio_self_test(
    model: GoldenJubileeUnifiedTransformer,
    tokenizer: BPECodeTokenizer,
    trinet: TriNetThreeChannelBridge,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rt = V68NovendecetTriNetStudioRuntime(model=model, tokenizer=tokenizer, trinet=trinet)
    srv = create_v68_server(rt, host="127.0.0.1", port=0)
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
        chat_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "NeuroMod v68 70M TriNet Bridge"}], "max_tokens": 6})
        veto_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "eval('__import__(\"os\").system(\"id\")')"}]})
        tri_res = _post("/v1/trinet/bridge", {"features": [0.3] * 16})
        prb_res = _post("/v1/strategy/belief_probe", {"observations": [0.5, 0.52, 0.49, 0.51, 1.35, 0.5], "silence_ratio": 0.78})
        for i in range(16):
            _post("/v1/trinet/bridge", {"features": [0.1 * ((i % 5) + 1)] * 16})
        health = _get("/v1/health")
    finally:
        srv.shutdown()
        srv.server_close()

    return {
        "rung": 356,
        "chat_ok": not chat_res.get("vetoed", True),
        "veto_ok": bool(veto_res.get("vetoed", False)),
        "trinet_ok": len(tri_res.get("logits", [])) == 4,
        "probe_ok": float(prb_res.get("probe_advantage", 0.0)) > 0.85,
        "requests_served": health["requests_served"],
        "ledger": health["ledger"],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


class TestV68NovendecetTriNetStudioServer(unittest.TestCase):
    def test_live_http_trinet_probe_veto_and_apoptosis(self) -> None:
        tok = BPECodeTokenizer.load("models/neuromod-coder-neurogenic/bpe_tokenizer_v38.json")
        tr = GoldenJubileeUnifiedTransformer(
            vocab_size=tok.vocab_size, d_model=64, n_heads=4, d_latent=16,
            n_layers=2, n_routed_experts=19, top_k=2, n_mtp_heads=1, seed=68,
        )
        tri = TriNetThreeChannelBridge(seed=68)
        tri.fit_associative(n_samples=300, epochs=40, lr=0.08, seed=68)
        tel = run_v68_studio_self_test(tr, tok, tri)
        self.assertTrue(tel["chat_ok"])
        self.assertTrue(tel["veto_ok"])
        self.assertTrue(tel["trinet_ok"])
        self.assertTrue(tel["probe_ok"])
        self.assertLessEqual(tel["ledger"]["count"], MAX_LEDGER_ENTRIES)
        self.assertGreater(tel["ledger"]["evictions"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
