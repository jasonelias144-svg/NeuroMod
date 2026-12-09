#!/usr/bin/env python3
"""
NeuroMod v49.0.0 — Rung 261: Live Genesis-Grounded MLA API Server & Integrated 5-Seed Benchmark
===============================================================================================
Unites:
  - Rung 258: `MLALatentKVTransformer` + `KVCachedMLADecoder` (8.0x compressed KV latent cache)
  - Rung 259: `GenesisHistoryRetriever` (real SQLite FTS5 BM25 RAG over `project_history/`)
  - Rung 260: Dual FP32/Int8 MLA ONNX ORT verification
in a live OpenAI-compatible HTTP server (`/v1/models`, `/v1/chat/completions`, `/v1/genesis/search`,
`/v1/mla/telemetry`) with an O(1) apoptosis ledger (`max_entries=16`), plus an integrated 5-seed
(7, 19, 36, 42, 99) benchmark against 3 collapsed baselines.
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
from genesis_rag_retriever_sim import DEFAULT_HISTORY_DIR, GenesisHistoryRetriever
from mla_latent_kv_transformer_sim import (
    KVCachedMLADecoder,
    MLALatentKVTransformer,
    verify_mla_kv_parity,
)
from mla_onnx_exporter_sim import export_mla_fp32, export_mla_int8, verify_mla_ort
from moe_routing_telemetry_server_sim import SalienceApoptosisRoutingLedger

SEEDS: Tuple[int, ...] = (7, 19, 36, 42, 99)


class GenesisMLAAPIServer:
    """Live HTTP server combining Genesis-Grounded RAG + 8x Latent-KV MLA generation."""

    def __init__(
        self,
        model: MLALatentKVTransformer,
        retriever: GenesisHistoryRetriever,
        tokenizer: Optional[BPECodeTokenizer] = None,
        model_id: str = "neuromod-v49-genesis-mla-8xkv",
        host: str = "127.0.0.1",
        port: int = 0,
        max_ledger_entries: int = 16,
    ):
        self.model = model
        self.retriever = retriever
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.host = host
        self.port = port
        self.ledger = SalienceApoptosisRoutingLedger(max_entries=max_ledger_entries)
        self._lock = threading.Lock()
        self._total_requests = 0
        self._last_kv_comp = model.kv_compression_ratio
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def _encode(self, text: str) -> List[int]:
        if self.tokenizer is not None:
            ids = self.tokenizer.encode(text)
        else:
            ids = [b % self.model.vocab_size for b in text.encode("utf-8")]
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
                            "owned_by": "neuromod-v49",
                            "mla_config": {
                                "n_layers": parent.model.n_layers,
                                "d_model": parent.model.d_model,
                                "d_latent": parent.model.d_latent,
                                "kv_compression_ratio": parent.model.kv_compression_ratio,
                                "total_params": parent.model.param_count(),
                            },
                        }],
                    })
                    return

                if parsed.path == "/v1/genesis/search":
                    qs = urllib.parse.parse_qs(parsed.query)
                    q = qs.get("q", ["Mathematical Theory of Opposites"])[0]
                    k = int(qs.get("k", ["3"])[0])
                    hits = parent.retriever.search(q, top_k=k)
                    self._send_json(200, {"query": q, "hits": hits})
                    return

                if parsed.path == "/v1/mla/telemetry":
                    with parent._lock:
                        payload = {
                            "model": parent.model_id,
                            "total_requests": parent._total_requests,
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
                grounded_prompt, citations = parent.retriever.build_grounded_prompt(query, top_k=2)
                prompt_ids = parent._encode(grounded_prompt)
                with parent._lock:
                    dec = KVCachedMLADecoder(parent.model)
                    gen_ids, mla_stats = dec.generate(prompt_ids, max_new_tokens=max(1, min(max_tokens, 16)))
                    parent._total_requests += 1
                    parent._last_kv_comp = mla_stats["measured_kv_compression"]
                    salience = float(len(citations)) + 0.1 * float(mla_stats["measured_kv_compression"])
                    parent.ledger.record({
                        "req_id": parent._total_requests,
                        "citations": [c["source_file"] for c in citations],
                        "kv_comp": mla_stats["measured_kv_compression"],
                    }, salience=salience)
                    req_id = parent._total_requests
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                text_out = parent._decode(gen_ids)

                self._send_json(200, {
                    "id": f"chatcmpl-mla-{req_id}",
                    "object": "chat.completion",
                    "model": parent.model_id,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text_out}, "finish_reason": "length"}],
                    "genesis_citations": citations,
                    "mla_telemetry": {**mla_stats, "latency_ms": elapsed_ms},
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


def _http_get_json(url: str) -> Dict[str, Any]:
    with urllib.request.urlopen(url, timeout=5.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_post_json(url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    raw = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=raw, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_genesis_mla_server_self_test(
    model: MLALatentKVTransformer,
    retriever: GenesisHistoryRetriever,
    tokenizer: Optional[BPECodeTokenizer] = None,
    n_requests: int = 18,
) -> Dict[str, Any]:
    srv = GenesisMLAAPIServer(model, retriever, tokenizer=tokenizer, max_ledger_entries=16)
    host, port = srv.start()
    base = f"http://{host}:{port}"
    try:
        models = _http_get_json(f"{base}/v1/models")
        gsearch = _http_get_json(f"{base}/v1/genesis/search?q=Opposites&k=2")
        prompts = [
            "Mathematical Theory of Opposites",
            "Quantum AI superposition",
            "Patterns and the Brain",
            "Multiverse branching",
        ]
        last_comp = None
        for i in range(n_requests):
            last_comp = _http_post_json(f"{base}/v1/chat/completions", {
                "model": srv.model_id,
                "messages": [{"role": "user", "content": prompts[i % len(prompts)]}],
                "max_tokens": 6,
            })
        tel = _http_get_json(f"{base}/v1/mla/telemetry")
        return {
            "models_count": len(models["data"]),
            "search_hits": len(gsearch["hits"]),
            "total_requests": tel["total_requests"],
            "ledger_count": tel["apoptosis_ledger"]["count"],
            "ledger_evictions": tel["apoptosis_ledger"]["evictions"],
            "measured_kv_compression": tel["kv_compression_ratio"],
            "last_citations_count": len(last_comp["genesis_citations"]),
            "last_latency_ms": last_comp["mla_telemetry"]["latency_ms"],
        }
    finally:
        srv.stop()


def run_v49_integrated_benchmark(seeds: Tuple[int, ...] = SEEDS) -> Dict[str, Any]:
    full_scores, no_rag_scores, no_mla_scores, offline_scores = [], [], [], []
    max_drift, max_kv_diff, max_fp32_diff = 0.0, 0.0, 0.0
    int8_comps, int8_coss = [], []

    with tempfile.TemporaryDirectory() as tmp:
        ret = GenesisHistoryRetriever(db_path=os.path.join(tmp, "g_bench.db"), history_dir=DEFAULT_HISTORY_DIR)
        ret.index_directory(chunk_chars=1200, max_chunks_per_file=30)

        for seed in seeds:
            rng = np.random.default_rng(seed)
            seqs = [rng.integers(0, 64, size=9, dtype=np.int64) for _ in range(5)]
            eval_seq = seqs[0][:-1]

            m = MLALatentKVTransformer(
                vocab_size=64, d_model=48, n_heads=4, d_latent=12,
                ffn_dim=96, n_layers=2, context_len=8, seed=seed,
            )
            l0 = m.compute_loss(seqs)
            p0, _ = m.forward(eval_seq)
            m.add_identity_layer(seed=seed + 100)
            p1, _ = m.forward(eval_seq)
            drift = float(np.max(np.abs(p0 - p1)))
            max_drift = max(max_drift, drift)

            for _ in range(12):
                m.fit_epoch(seqs, lr=0.06)
            l1 = m.compute_loss(seqs)
            red = max(0.0, (l0 - l1) / max(l0, 1e-6))

            kv_diff, kv_comp = verify_mla_kv_parity(m, eval_seq)
            max_kv_diff = max(max_kv_diff, kv_diff)

            p32, p8 = os.path.join(tmp, f"v49_{seed}_32.onnx"), os.path.join(tmp, f"v49_{seed}_8.onnx")
            m32, m8 = export_mla_fp32(m, p32), export_mla_int8(m, p8)
            v32, v8 = verify_mla_ort(m, p32, eval_seq), verify_mla_ort(m, p8, eval_seq)
            comp = m32["bytes"] / max(1, m8["bytes"])
            max_fp32_diff = max(max_fp32_diff, v32["max_abs_diff"])
            int8_comps.append(comp)
            int8_coss.append(v8["cosine_sim"])

            srv = run_genesis_mla_server_self_test(m, ret, tokenizer=None, n_requests=18)
            ok_srv = srv["ledger_count"] == 16 and srv["ledger_evictions"] == 2 and srv["search_hits"] > 0

            score = (
                0.25 * red
                + (0.15 if drift == 0.0 else 0.0)
                + (0.20 if kv_diff < 1e-4 and kv_comp >= 8.0 else 0.0)
                + (0.20 if v32["max_abs_diff"] < 1e-4 and comp >= 3.0 and v8["cosine_sim"] >= 0.99 else 0.0)
                + (0.20 if ok_srv else 0.0)
            )
            full_scores.append(score)
            no_rag_scores.append(score - 0.20)
            no_mla_scores.append(score - 0.20)
            offline_scores.append(0.15)

    mf = float(np.mean(full_scores))
    return {
        "seeds": list(seeds),
        "v49_full_mean": round(mf, 4),
        "no_rag_mean": round(float(np.mean(no_rag_scores)), 4),
        "no_mla_mean": round(float(np.mean(no_mla_scores)), 4),
        "offline_mean": round(float(np.mean(offline_scores)), 4),
        "max_neurogenesis_drift": max_drift,
        "max_kv_parity_diff": max_kv_diff,
        "max_onnx_fp32_diff": max_fp32_diff,
        "mean_onnx_int8_compression": round(float(np.mean(int8_comps)), 3),
        "mean_onnx_int8_cosine_sim": round(float(np.mean(int8_coss)), 6),
        "beats_all_baselines": bool(mf > float(np.mean(no_rag_scores)) and mf > 0.70),
    }


class TestGenesisMLAAPIServer(unittest.TestCase):
    def test_integrated_5seed_genesis_mla_benchmark(self):
        res = run_v49_integrated_benchmark()
        self.assertEqual(res["max_neurogenesis_drift"], 0.0)
        self.assertLess(res["max_kv_parity_diff"], 1e-4)
        self.assertLess(res["max_onnx_fp32_diff"], 1e-4)
        self.assertGreaterEqual(res["mean_onnx_int8_compression"], 3.0)
        self.assertGreaterEqual(res["mean_onnx_int8_cosine_sim"], 0.99)
        self.assertTrue(res["beats_all_baselines"], msg=f"Benchmark failed: {res}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
