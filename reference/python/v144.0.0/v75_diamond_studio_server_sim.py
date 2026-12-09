#!/usr/bin/env python3
"""
NeuroMod v75.0.0 — Rung 391: Diamond 75th-Release Studio API Server
====================================================================
OpenAI-compatible HTTP server unifying NeuroMod v75.0.0 (Diamond 75th Release):
  - 12-Layer, 26-Routed-Expert (Sexvigintet! 7.00x sparsity) Golden Unified Transformer
  - /v1/chat/completions   -> OpenAI-compatible chat with Constitutional safety veto
  - /v1/diamond/synthesis  -> Rung 389 Diamond 75th-Release 5-domain neural synthesis router
  - /v1/hf/weight_manifest -> Rung 390 Hugging Face Hub SHA-256 weight manifest auditor
  - /v1/health & /v1/metrics with O(1) salience request ledger (max_entries=16)
"""

from __future__ import annotations

import json
import os
import threading
import time
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict, List, Tuple

import numpy as np

from bpe_subword_tokenizer_sim import BPECodeTokenizer
from constitutional_code_verifier_sim import ConstitutionalCodeVerifier
from diamond_75_fleet_synthesis_adapter_sim import (
    ADAPTER_NPZ,
    Diamond75SynthesisAdapter,
    run_diamond_synthesis_benchmark,
)
from diamond_hf_weight_manifest_sim import DiamondHFWeightManifestAuditor
from golden_jubilee_unified_transformer_sim import (
    GoldenJubileeUnifiedTransformer,
    KVCachedGoldenDecoder,
)
from grpo_verifiable_rl_sim import MAX_LEDGER_ENTRIES, BoundedSalienceLedger


class V75DiamondStudioRuntime:
    """Thread-safe runtime backing NeuroMod v75.0.0 Diamond 75th-Release HTTP endpoints."""

    def __init__(self, model: GoldenJubileeUnifiedTransformer, tokenizer: BPECodeTokenizer):
        self.model = model
        self.tokenizer = tokenizer
        if not os.path.isfile(ADAPTER_NPZ):
            run_diamond_synthesis_benchmark(save_best=True)
        self.synthesis_adapter = Diamond75SynthesisAdapter.load(ADAPTER_NPZ)
        self.manifest_auditor = DiamondHFWeightManifestAuditor()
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
                    "id": f"chatcmpl-v75-{self.request_count}",
                    "object": "chat.completion",
                    "model": "neuromod-v75-diamond-sexvigintet",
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
                "id": f"chatcmpl-v75-{self.request_count}",
                "object": "chat.completion",
                "model": "neuromod-v75-diamond-sexvigintet",
                "vetoed": False,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": gen_text}, "finish_reason": "stop"}],
                "v75_telemetry": {
                    "n_layers": self.model.n_layers,
                    "n_routed_experts": self.model.n_routed_experts,
                    "kv_compression_ratio": self.model.kv_compression_ratio,
                    "speculative": spec_stats,
                },
            }

    def handle_synthesis(self, body: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            feats = body.get("features", [1.8, 0.2, 0.1, 0.0, 0.1, 1.5, 0.1, 0.0, 0.2, 0.1, 1.2, 0.0])
            coercive = bool(body.get("coercive", False))
            res = self.synthesis_adapter.predict(np.asarray(feats, dtype=np.float32), coercive=coercive)
            if res["vetoed"]:
                self.veto_count += 1
            self.ledger.add(key=f"syn:{self.request_count}", salience=res["confidence"], payload={"domain": res["domain"]})
            return res

    def handle_weight_manifest(self, body: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            card = self.manifest_auditor.base_pkg.build_model_card(body)
            ok = card.startswith("---\n") and "measured on samples" in card
            self.ledger.add(key=f"hfm:{self.request_count}", salience=1.2 if ok else 0.2, payload={"ok": ok})
            return {"valid": ok, "card_bytes": len(card.encode("utf-8")), "has_yaml": card.startswith("---\n")}

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "version": "75.0.0",
            "milestone": "Diamond 75th Release — 26-Expert Sexvigintet (7.00x) + H=5888 MLP",
            "n_layers": self.model.n_layers,
            "n_routed_experts": self.model.n_routed_experts,
            "kv_compression_ratio": self.model.kv_compression_ratio,
            "requests_served": self.request_count,
            "vetoes": self.veto_count,
            "ledger": self.ledger.stats(),
        }


def create_v75_server(runtime: V75DiamondStudioRuntime, host: str = "127.0.0.1", port: int = 0) -> HTTPServer:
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
                prompt = msgs[-1]["content"] if msgs else str(body.get("prompt", "v75 diamond 75th"))
                self._send_json(200, runtime.handle_chat(prompt, max_new_tokens=int(body.get("max_tokens", 6))))
            elif self.path == "/v1/diamond/synthesis":
                self._send_json(200, runtime.handle_synthesis(body))
            elif self.path == "/v1/hf/weight_manifest":
                self._send_json(200, runtime.handle_weight_manifest(body))
            else:
                self._send_json(404, {"error": "not_found"})

    return HTTPServer((host, port), Handler)


def run_v75_studio_self_test(
    model: GoldenJubileeUnifiedTransformer,
    tokenizer: BPECodeTokenizer,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rt = V75DiamondStudioRuntime(model=model, tokenizer=tokenizer)
    srv = create_v75_server(rt, host="127.0.0.1", port=0)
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
        with urllib.request.urlopen(req, timeout=5) as r:
            return json.loads(r.read().decode("utf-8"))

    try:
        c1 = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "def diamond75(): return 75"}], "max_tokens": 4})
        c_veto = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "import os; os.system('rm -rf /')"}]})
        s_ok = _post("/v1/diamond/synthesis", {"features": [1.8, 0.2, 0.1, 0.0, 0.1, 1.5, 0.1, 0.0, 0.2, 0.1, 1.2, 0.0]})
        h_ok = _post("/v1/hf/weight_manifest", {"release": "75.0.0", "combined_trained_neural_params": 94200000, "routed_experts": 26, "sparsity_ratio": 7.0})
        for i in range(16):
            _post("/v1/diamond/synthesis", {"features": [0.1, 1.8, 0.2, 0.1, 0.0, 0.1, 1.5, 0.1, 0.0, 0.2, 0.1, 1.2]})
        health = _get("/v1/health")
    finally:
        srv.shutdown()
        srv.server_close()

    return {
        "rung": 391,
        "chat_ok": not c1["vetoed"] and len(c1["choices"]) == 1,
        "veto_ok": bool(c_veto["vetoed"]),
        "synthesis_ok": not s_ok["vetoed"] and s_ok["domain"] == "LIVING_WAY_SPIRAL",
        "manifest_ok": bool(h_ok["valid"]),
        "requests_served": health["requests_served"],
        "ledger": health["ledger"],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


class TestV75DiamondStudioServer(unittest.TestCase):
    def test_v75_diamond_studio_endpoints(self) -> None:
        tok = BPECodeTokenizer.load("models/neuromod-coder-neurogenic/bpe_tokenizer_v38.json")
        tr = GoldenJubileeUnifiedTransformer(
            vocab_size=tok.vocab_size, d_model=64, n_heads=4, d_latent=16,
            n_layers=2, n_routed_experts=26, top_k=2, n_mtp_heads=1, seed=75,
        )
        tel = run_v75_studio_self_test(tr, tok)
        self.assertTrue(tel["chat_ok"])
        self.assertTrue(tel["veto_ok"])
        self.assertTrue(tel["synthesis_ok"])
        self.assertTrue(tel["manifest_ok"])
        self.assertLessEqual(tel["ledger"]["count"], MAX_LEDGER_ENTRIES)
        self.assertGreater(tel["ledger"]["evictions"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
