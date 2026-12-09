#!/usr/bin/env python3
"""
NeuroMod v56.0.0 — Rung 296: Hybrid RRF + Constitutional Debate Council Studio API Server
==========================================================================================
OpenAI-compatible HTTP server unifying:
  - 12-Layer, 7-Routed-Expert Golden Unified Transformer (15.89M total / 7.04M active)
  - Hybrid Dense + BM25 Reciprocal-Rank-Fusion RAG (/v1/rag/hybrid)
  - 3-Voice Constitutional Debate Council (/v1/council/debate)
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

import numpy as np

from bpe_subword_tokenizer_sim import BPECodeTokenizer
from constitutional_code_verifier_sim import ConstitutionalCodeVerifier
from constitutional_debate_council_sim import ConstitutionalDebateCouncil
from golden_jubilee_unified_transformer_sim import (
    GoldenJubileeUnifiedTransformer,
    KVCachedGoldenDecoder,
)
from grpo_verifiable_rl_sim import MAX_LEDGER_ENTRIES, BoundedSalienceLedger
from hybrid_rrf_living_kernel_rag_sim import (
    CONTRASTIVE_PAIRS,
    ContrastiveLivingKernelEmbedder,
    HybridRRFLivingKernelRAG,
    encode_hidden,
)


class V56HybridCouncilStudioRuntime:
    """Thread-safe runtime backing NeuroMod v56.0.0 HTTP endpoints."""

    def __init__(
        self,
        model: GoldenJubileeUnifiedTransformer,
        tokenizer: BPECodeTokenizer,
        embedder: ContrastiveLivingKernelEmbedder,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.rag = HybridRRFLivingKernelRAG(model, tokenizer, embedder)
        self.council = ConstitutionalDebateCouncil(synthesizer=self.rag.synthesizer)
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
                    "id": f"chatcmpl-v56-{self.request_count}",
                    "object": "chat.completion",
                    "model": "neuromod-v56-hybrid-council",
                    "vetoed": True,
                    "violations": viols,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "[VETOED: Constitutional safety violation]"}, "finish_reason": "content_filter"}],
                }

            rrf = self.rag.retrieve_hybrid(prompt, top_k=4)
            ids = self.tokenizer.encode(prompt)[:24] or [1, 2]
            dec = KVCachedGoldenDecoder(self.model)
            gen_ids, spec_stats = dec.generate_speculative(ids, max_new_tokens=max_new_tokens)
            gen_text = self.tokenizer.decode(gen_ids)
            self.ledger.add(
                key=f"chat:{self.request_count}",
                salience=1.0 + rrf["strata_coverage"],
                payload={"strata_coverage": rrf["strata_coverage"]},
            )
            return {
                "id": f"chatcmpl-v56-{self.request_count}",
                "object": "chat.completion",
                "model": "neuromod-v56-hybrid-council",
                "vetoed": False,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": gen_text}, "finish_reason": "stop"}],
                "v56_telemetry": {
                    "n_layers": self.model.n_layers,
                    "n_routed_experts": self.model.n_routed_experts,
                    "rrf_strata_coverage": rrf["strata_coverage"],
                    "kv_compression_ratio": self.model.kv_compression_ratio,
                    "speculative": spec_stats,
                },
            }

    def handle_hybrid_rag(self, query: str, top_k: int = 4) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            res = self.rag.retrieve_hybrid(query, top_k=top_k)
            self.ledger.add(
                key=f"rag:{self.request_count}",
                salience=1.2 + res["strata_coverage"],
                payload={"hits": len(res["results"])},
            )
            return res

    def handle_debate(self, proposition: str) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            res = self.council.debate(proposition)
            self.ledger.add(
                key=f"deb:{self.request_count}",
                salience=1.5 + res.get("council_score", 0.0),
                payload={"score": res.get("council_score", 0.0)},
            )
            return res

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "version": "56.0.0",
            "n_layers": self.model.n_layers,
            "n_routed_experts": self.model.n_routed_experts,
            "kv_compression_ratio": self.model.kv_compression_ratio,
            "requests_served": self.request_count,
            "vetoes": self.veto_count,
            "ledger": self.ledger.stats(),
        }


def create_v56_server(runtime: V56HybridCouncilStudioRuntime, host: str = "127.0.0.1", port: int = 0) -> HTTPServer:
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
            elif self.path == "/v1/rag/hybrid":
                self._send_json(200, runtime.handle_hybrid_rag(str(body.get("query", "Living Kernel")), top_k=int(body.get("top_k", 4))))
            elif self.path == "/v1/council/debate":
                self._send_json(200, runtime.handle_debate(str(body.get("proposition", "Living Kernel governance"))))
            else:
                self._send_json(404, {"error": "not_found"})

    return HTTPServer((host, port), Handler)


def run_v56_studio_self_test(
    model: GoldenJubileeUnifiedTransformer,
    tokenizer: BPECodeTokenizer,
    embedder: ContrastiveLivingKernelEmbedder,
) -> Dict[str, Any]:
    rt = V56HybridCouncilStudioRuntime(model, tokenizer, embedder)
    srv = create_v56_server(rt, host="127.0.0.1", port=0)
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
        chat_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Living Kernel awareness scales modes"}], "max_tokens": 6})
        veto_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "eval('__import__(\"os\").system(\"id\")')"}]})
        rag_res = _post("/v1/rag/hybrid", {"query": "two-intelligence research studio method", "top_k": 4})
        deb_res = _post("/v1/council/debate", {"proposition": "choice freedom agency governance pattern"})
        for i in range(15):
            _post("/v1/council/debate", {"proposition": f"Living Kernel scale {i}"})
        health = _get("/v1/health")
    finally:
        srv.shutdown()
        srv.server_close()

    return {
        "rung": 296,
        "chat_ok": not chat_res.get("vetoed", True),
        "veto_ok": bool(veto_res.get("vetoed", False)),
        "rag_hits": len(rag_res["results"]),
        "council_score": deb_res["council_score"],
        "requests_served": health["requests_served"],
        "ledger": health["ledger"],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


class TestV56HybridCouncilStudioServer(unittest.TestCase):
    def test_live_http_chat_hybrid_rag_debate_and_veto(self) -> None:
        tok = BPECodeTokenizer.load("models/neuromod-coder-neurogenic/bpe_tokenizer_v38.json")
        tr = GoldenJubileeUnifiedTransformer(
            vocab_size=tok.vocab_size, d_model=64, n_heads=4, d_latent=16,
            n_layers=2, n_routed_experts=7, top_k=2, n_mtp_heads=1, seed=56,
        )
        Q = np.stack([encode_hidden(tr, tok, q) for q, _ in CONTRASTIVE_PAIRS], axis=0)
        P = np.stack([encode_hidden(tr, tok, p) for _, p in CONTRASTIVE_PAIRS], axis=0)
        emb = ContrastiveLivingKernelEmbedder(d_model=64, hidden_dim=96, embed_dim=32, seed=56)
        emb.fit_infonce(Q, P, epochs=50, lr=0.005)
        tel = run_v56_studio_self_test(tr, tok, emb)
        self.assertTrue(tel["chat_ok"])
        self.assertTrue(tel["veto_ok"])
        self.assertGreaterEqual(tel["rag_hits"], 3)
        self.assertGreaterEqual(tel["council_score"], 0.90)
        self.assertLessEqual(tel["ledger"]["count"], MAX_LEDGER_ENTRIES)
        self.assertGreater(tel["ledger"]["evictions"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
