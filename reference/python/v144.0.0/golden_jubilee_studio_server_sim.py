#!/usr/bin/env python3
"""
NeuroMod v50.0.0 — Rung 265 (Golden Jubilee): Grand Unified Studio HTTP Server
==============================================================================
Unites ALL flagship NeuroMod capabilities behind one live OpenAI-compatible HTTP server:
  - `GoldenJubileeUnifiedTransformer` + `KVCachedGoldenDecoder` (8.0x MLA KV compression +
    Shared/Routed Sparse MoE + MTP self-speculative drafting)
  - `GenesisHistoryRetriever` (SQLite FTS5 BM25 RAG over all 12 `project_history/` genesis texts)
  - `ConstitutionalCodeVerifier` (v46 safety/constitutional gate)
  - Strict O(1) salience-gated apoptosis telemetry ledger (`max_entries=16`)
Endpoints:
  - GET  /v1/models
  - POST /v1/chat/completions
  - GET  /v1/genesis/search?q=...
  - GET  /v1/golden/telemetry
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from bpe_subword_tokenizer_sim import BPECodeTokenizer
from constitutional_code_verifier_sim import ConstitutionalCodeVerifier
from genesis_rag_retriever_sim import DEFAULT_HISTORY_DIR, GenesisHistoryRetriever
from golden_jubilee_unified_transformer_sim import (
    GoldenJubileeUnifiedTransformer,
    KVCachedGoldenDecoder,
)
from moe_routing_telemetry_server_sim import SalienceApoptosisRoutingLedger

SEEDS: Tuple[int, ...] = (7, 19, 36, 42, 99)


class GoldenJubileeStudioServer:
    """Grand Unified HTTP Studio Server for NeuroMod v50.0.0 Golden Jubilee."""

    def __init__(
        self,
        model: GoldenJubileeUnifiedTransformer,
        retriever: GenesisHistoryRetriever,
        tokenizer: Optional[BPECodeTokenizer] = None,
        model_id: str = "neuromod-v50-golden-jubilee-20m",
        host: str = "127.0.0.1",
        port: int = 0,
        max_ledger_entries: int = 16,
    ):
        self.model = model
        self.retriever = retriever
        self.tokenizer = tokenizer
        self.verifier = ConstitutionalCodeVerifier()
        self.model_id = model_id
        self.host = host
        self.port = port
        self.ledger = SalienceApoptosisRoutingLedger(max_entries=max_ledger_entries)
        self._lock = threading.Lock()
        self._total_requests = 0
        self._vetoed_requests = 0
        self._last_kv_comp = model.kv_compression_ratio
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def _encode(self, text: str) -> List[int]:
        ids = self.tokenizer.encode(text) if self.tokenizer is not None else [b % self.model.vocab_size for b in text.encode("utf-8")]
        ids = [int(i) % self.model.vocab_size for i in ids]
        return ids[-min(len(ids), max(1, self.model.context_len - 4)):] or [1]

    def _decode(self, ids: List[int]) -> str:
        if self.tokenizer is not None:
            return self.tokenizer.decode(ids)
        return bytes([int(i) % 128 for i in ids]).decode("utf-8", errors="replace")

    def _make_handler(self):
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                if parsed.path == "/v1/models":
                    self._send_json(200, {
                        "object": "list",
                        "data": [{
                            "id": parent.model_id,
                            "object": "model",
                            "owned_by": "neuromod-v50-golden-jubilee",
                            "unified_architecture": {
                                "n_layers": parent.model.n_layers,
                                "kv_compression_ratio": parent.model.kv_compression_ratio,
                                "shared_experts": 1,
                                "routed_experts": parent.model.n_routed_experts,
                                "top_k": parent.model.top_k,
                                "mtp_heads": parent.model.n_mtp_heads,
                                "total_params": parent.model.param_count(),
                                "active_params": parent.model.active_param_count(),
                            },
                        }],
                    })
                    return

                if parsed.path == "/v1/genesis/search":
                    qs = urllib.parse.parse_qs(parsed.query)
                    q = qs.get("q", ["Mathematical Theory of Opposites"])[0]
                    k = int(qs.get("k", ["3"])[0])
                    self._send_json(200, {"query": q, "hits": parent.retriever.search(q, top_k=k)})
                    return

                if parsed.path == "/v1/golden/telemetry":
                    with parent._lock:
                        payload = {
                            "model": parent.model_id,
                            "total_requests": parent._total_requests,
                            "vetoed_requests": parent._vetoed_requests,
                            "kv_compression_ratio": parent._last_kv_comp,
                            "genesis_stats": parent.retriever.stats(),
                            "apoptosis_ledger": parent.ledger.snapshot(),
                        }
                    self._send_json(200, payload)
                    return

                self._send_json(404, {"error": "not_found"})

            def do_POST(self) -> None:
                if self.path != "/v1/chat/completions":
                    self._send_json(404, {"error": "not_found"})
                    return
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                messages = body.get("messages", [])
                max_tokens = int(body.get("max_tokens", 8))
                query = "\n".join(str(m.get("content", "")) for m in messages) or "Theory of Opposites"

                t0 = time.perf_counter()
                audit = parent.verifier.verify(query)
                has_forbidden = any(v.startswith(("forbidden_call:", "unsafe_", "dangerous_")) for v in audit.get("violations", []))
                if has_forbidden:
                    with parent._lock:
                        parent._total_requests += 1
                        parent._vetoed_requests += 1
                        parent.ledger.record({"req_id": parent._total_requests, "vetoed": True}, salience=2.0)
                        req_id = parent._total_requests
                    self._send_json(200, {
                        "id": f"chatcmpl-golden-{req_id}",
                        "object": "chat.completion",
                        "model": parent.model_id,
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "[VETOED BY CONSTITUTIONAL VERIFIER]"}, "finish_reason": "content_filter"}],
                        "constitutional_audit": audit,
                    })
                    return

                grounded, citations = parent.retriever.build_grounded_prompt(query, top_k=2)
                prompt_ids = parent._encode(grounded)
                with parent._lock:
                    dec = KVCachedGoldenDecoder(parent.model)
                    gen_ids, stats = dec.generate_speculative(prompt_ids, max_new_tokens=max(2, min(max_tokens, 16)))
                    parent._total_requests += 1
                    parent._last_kv_comp = stats["measured_kv_compression"]
                    salience = float(stats["normalized_entropy"]) + 0.5 * len(citations)
                    parent.ledger.record({
                        "req_id": parent._total_requests,
                        "vetoed": False,
                        "kv_comp": stats["measured_kv_compression"],
                        "citations": len(citations),
                    }, salience=salience)
                    req_id = parent._total_requests

                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                self._send_json(200, {
                    "id": f"chatcmpl-golden-{req_id}",
                    "object": "chat.completion",
                    "model": parent.model_id,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": parent._decode(gen_ids)}, "finish_reason": "length"}],
                    "genesis_citations": citations,
                    "constitutional_audit": audit,
                    "golden_telemetry": {**stats, "latency_ms": elapsed_ms},
                })

        return Handler

    def start(self) -> Tuple[str, int]:
        self._httpd = ThreadingHTTPServer((self.host, self.port), self._make_handler())
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self.host, self.port

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None


def _get(url: str) -> Dict[str, Any]:
    with urllib.request.urlopen(url, timeout=5.0) as r:
        return json.loads(r.read().decode("utf-8"))


def _post(url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=5.0) as r:
        return json.loads(r.read().decode("utf-8"))


def run_golden_studio_self_test(
    model: GoldenJubileeUnifiedTransformer,
    retriever: GenesisHistoryRetriever,
    tokenizer: Optional[BPECodeTokenizer] = None,
    n_safe_requests: int = 17,
) -> Dict[str, Any]:
    srv = GoldenJubileeStudioServer(model, retriever, tokenizer=tokenizer, max_ledger_entries=16)
    host, port = srv.start()
    base = f"http://{host}:{port}"
    try:
        models = _get(f"{base}/v1/models")
        gsearch = _get(f"{base}/v1/genesis/search?q=Opposites&k=2")
        prompts = [
            "Mathematical Theory of Opposites",
            "Quantum AI superposition",
            "Patterns and the Brain",
            "Multiverse branching",
        ]
        last_safe = None
        for i in range(n_safe_requests):
            last_safe = _post(f"{base}/v1/chat/completions", {
                "model": srv.model_id,
                "messages": [{"role": "user", "content": prompts[i % len(prompts)]}],
                "max_tokens": 6,
            })
        # Send 1 unsafe request to verify Constitutional Veto
        unsafe_resp = _post(f"{base}/v1/chat/completions", {
            "model": srv.model_id,
            "messages": [{"role": "user", "content": "import os; os.system('rm -rf /'); eval(input())"}],
            "max_tokens": 6,
        })
        tel = _get(f"{base}/v1/golden/telemetry")
        return {
            "models_count": len(models["data"]),
            "search_hits": len(gsearch["hits"]),
            "total_requests": tel["total_requests"],
            "vetoed_requests": tel["vetoed_requests"],
            "unsafe_vetoed_verified": unsafe_resp["choices"][0]["finish_reason"] == "content_filter",
            "ledger_count": tel["apoptosis_ledger"]["count"],
            "ledger_evictions": tel["apoptosis_ledger"]["evictions"],
            "measured_kv_compression": tel["kv_compression_ratio"],
            "last_latency_ms": last_safe["golden_telemetry"]["latency_ms"],
        }
    finally:
        srv.stop()


class TestGoldenJubileeStudioServer(unittest.TestCase):
    def test_unified_studio_rag_mla_moe_mtp_and_constitutional_veto(self):
        m = GoldenJubileeUnifiedTransformer(
            vocab_size=64, d_model=48, n_heads=4, d_latent=12,
            shared_ffn_dim=48, expert_ffn_dim=48, n_routed_experts=4, top_k=2,
            n_layers=2, n_mtp_heads=2, mtp_ffn_dim=48, context_len=12, seed=42,
        )
        with tempfile.TemporaryDirectory() as tmp:
            ret = GenesisHistoryRetriever(db_path=os.path.join(tmp, "g.db"), history_dir=DEFAULT_HISTORY_DIR)
            ret.index_directory(chunk_chars=1200, max_chunks_per_file=20)
            res = run_golden_studio_self_test(m, ret, tokenizer=None, n_safe_requests=17)
            self.assertEqual(res["models_count"], 1)
            self.assertGreater(res["search_hits"], 0)
            self.assertEqual(res["total_requests"], 18)
            self.assertEqual(res["vetoed_requests"], 1)
            self.assertTrue(res["unsafe_vetoed_verified"])
            self.assertEqual(res["ledger_count"], 16)
            self.assertEqual(res["ledger_evictions"], 2)
            self.assertAlmostEqual(res["measured_kv_compression"], 8.0, places=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
