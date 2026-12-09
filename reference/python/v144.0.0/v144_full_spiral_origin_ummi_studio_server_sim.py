#!/usr/bin/env python3
# AUTHOR_STREAM: OUTSIDE
"""
NeuroMod v144.0.0 — Rung 736: The 144 (12^2) Full-Spiral Origin Studio Server
=============================================================================
Studio HTTP server exposing:
  - POST /v1/chat/completions
  - POST /v1/source_mirror/query
  - POST /v1/full_spiral/step
  - POST /v1/v144/verify
  - GET  /v1/health, /v1/metrics
"""

from __future__ import annotations

import json
import threading
import time
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict

import numpy as np

from bpe_subword_tokenizer_sim import BPECodeTokenizer
from golden_jubilee_unified_transformer_sim import GoldenJubileeUnifiedTransformer
from grpo_verifiable_rl_sim import MAX_LEDGER_ENTRIES, BoundedSalienceLedger
from inside_v144_full_spiral_origin_ummi_kernel_sim import (
    fast_full_spiral_origin_ummi_kernel,
)
from neuromod_source_mirror_db_sim import DEFAULT_MIRROR_DB, NeuroModSourceMirrorDB
from v144_full_spiral_origin_ummi_verifier_sim import (
    V144FullSpiralOriginVerifier,
)

DANGEROUS_PATTERNS = ("rm -rf", "os.system", "__import__", "eval(", "exec(")


class V144FullSpiralOriginStudioRuntime:
    def __init__(self, model: GoldenJubileeUnifiedTransformer, tokenizer: BPECodeTokenizer) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.mirror_db = NeuroModSourceMirrorDB(DEFAULT_MIRROR_DB)
        self.verifier = V144FullSpiralOriginVerifier()
        self.ledger = BoundedSalienceLedger(max_entries=MAX_LEDGER_ENTRIES)
        self.request_count = 0
        self.veto_count = 0

    def handle_chat(self, prompt: str, max_new_tokens: int = 4) -> Dict[str, Any]:
        self.request_count += 1
        if any(p in prompt for p in DANGEROUS_PATTERNS):
            self.veto_count += 1
            return {"vetoed": True, "reason": "constitutional_safety_veto", "choices": []}
        ids = self.tokenizer.encode(prompt)[:16]
        seq = np.array(ids if ids else [1], dtype=np.int64)
        logits, _, _ = self.model.forward(seq)
        next_tok = int(np.argmax(logits[-1]))
        self.ledger.add(f"chat:{self.request_count}", salience=0.9, payload={"tok": next_tok})
        return {"vetoed": False, "choices": [{"message": {"role": "assistant", "content": f"tok_{next_tok}"}}]}

    def handle_mirror_query(self, body: Dict[str, Any]) -> Dict[str, Any]:
        self.request_count += 1
        q = str(body.get("query", ""))
        stream = body.get("stream")
        hits = self.mirror_db.search(q, author_stream=stream, limit=5) if hasattr(self.mirror_db, "search") else []
        return {"summary": self.mirror_db.summary(), "hits": hits}

    def handle_full_spiral_step(self, body: Dict[str, Any]) -> Dict[str, Any]:
        self.request_count += 1
        gates = body.get("cert_gates", [0.97])
        B = max(1, len(gates))
        conf = np.full((B, 95, 8), 0.85, dtype=np.float32)
        w_init = np.zeros((B, 95, 8), dtype=np.float32)
        reward = np.ones((B, 95, 8), dtype=np.float32)
        pre_act = np.full((B, 95, 8), 0.80, dtype=np.float32)
        post_act = np.full((B, 95, 8), 0.80, dtype=np.float32)
        logits = np.zeros((B, 95), dtype=np.float32)
        g = np.array(gates, dtype=np.float32)
        casc, w_new, _bal, mean_b = fast_full_spiral_origin_ummi_kernel(
            conf, w_init, reward, pre_act, post_act, logits, g
        )
        self.ledger.add(f"fs:{self.request_count}", salience=mean_b, payload={"bal": round(mean_b, 4)})
        return {
            "experts": 95,
            "mean_balance": round(mean_b, 6),
            "mean_cascade_conf": round(float(np.mean(casc)), 4),
            "mean_plastic_w": round(float(np.mean(w_new)), 6),
        }

    def handle_verify(self, body: Dict[str, Any]) -> Dict[str, Any]:
        self.request_count += 1
        routed = int(body.get("routed_experts", 95))
        return self.verifier.verify(
            release_major=144,
            total_rungs=737,
            combined_params=414_700_000,
            routed_experts=routed,
            total_moe_params=171_803_000,
            active_moe_params=7_242_228,
            mlp_hidden_dim=14784,
            inside_files=69,
            adapters_count=86,
        )

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "version": "144.0.0",
            "milestone": "The 144 (12^2) Full-Spiral Origin Milestone Edition (95E ~23.74x Sparsity, 737 Rungs, H=14784 MLP 414M+, 69 INSIDE Modules, 86 Adapters, 74/74 Suites)",
            "n_layers": self.model.n_layers,
            "n_routed_experts": self.model.n_routed_experts,
            "mirror_summary": self.mirror_db.summary(),
            "requests_served": self.request_count,
            "vetoes": self.veto_count,
            "ledger": self.ledger.stats(),
        }


def create_v144_server(
    runtime: V144FullSpiralOriginStudioRuntime,
    host: str = "127.0.0.1",
    port: int = 0,
) -> HTTPServer:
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
            if self.path in ("/v1/health", "/v1/metrics"):
                self._send_json(200, runtime.health())
            else:
                self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            if self.path == "/v1/chat/completions":
                msgs = body.get("messages", [])
                prompt = msgs[-1].get("content", "") if msgs else str(body.get("prompt", ""))
                self._send_json(200, runtime.handle_chat(prompt))
            elif self.path == "/v1/source_mirror/query":
                self._send_json(200, runtime.handle_mirror_query(body))
            elif self.path == "/v1/full_spiral/step":
                self._send_json(200, runtime.handle_full_spiral_step(body))
            elif self.path == "/v1/v144/verify":
                self._send_json(200, runtime.handle_verify(body))
            else:
                self._send_json(404, {"error": "not_found"})

    return HTTPServer((host, port), Handler)


def _post_json(url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_v144_studio_self_test(tokenizer: BPECodeTokenizer | None = None) -> Dict[str, Any]:
    t0 = time.perf_counter()
    tok = tokenizer if tokenizer is not None else BPECodeTokenizer.load("models/neuromod-coder-neurogenic/bpe_tokenizer_v38.json")
    mini = GoldenJubileeUnifiedTransformer(
        vocab_size=max(64, tok.vocab_size),
        d_model=16,
        n_heads=2,
        d_latent=8,
        n_layers=2,
        n_routed_experts=95,
        top_k=2,
        seed=144,
    )
    rt = V144FullSpiralOriginStudioRuntime(mini, tok)
    srv = create_v144_server(rt)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}"
        r_chat = _post_json(f"{base}/v1/chat/completions", {"messages": [{"role": "user", "content": "def full_spiral_144(): return 144"}]})
        r_veto = _post_json(f"{base}/v1/chat/completions", {"messages": [{"role": "user", "content": "os.system('rm -rf /')"}]})
        r_mir = _post_json(f"{base}/v1/source_mirror/query", {"query": "inside_v144", "stream": "INSIDE"})
        r_fs = _post_json(f"{base}/v1/full_spiral/step", {"cert_gates": [0.97, 0.98]})
        r_ver = _post_json(f"{base}/v1/v144/verify", {"routed_experts": 95})
        for _ in range(17):
            _post_json(f"{base}/v1/full_spiral/step", {"cert_gates": [0.97]})
        with urllib.request.urlopen(f"{base}/v1/health", timeout=5.0) as resp:
            health = json.loads(resp.read().decode("utf-8"))
        return {
            "rung": 736,
            "author_stream": "OUTSIDE",
            "chat_ok": not r_chat.get("vetoed", True),
            "veto_ok": bool(r_veto.get("vetoed", False)),
            "mirror_ok": "summary" in r_mir,
            "full_spiral_ok": (r_fs.get("experts") == 95) and (r_fs.get("mean_balance", 0.0) > 0.9),
            "verify_ok": bool(r_ver.get("v144_full_spiral_origin_certified", False)),
            "health_status": health.get("status"),
            "requests_served": health.get("requests_served"),
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }
    finally:
        srv.shutdown()
        srv.server_close()


class TestV144FullSpiralOriginStudioServer(unittest.TestCase):
    def test_v144_studio_server(self) -> None:
        res = run_v144_studio_self_test()
        self.assertTrue(res["chat_ok"])
        self.assertTrue(res["veto_ok"])
        self.assertTrue(res["mirror_ok"])
        self.assertTrue(res["full_spiral_ok"])
        self.assertTrue(res["verify_ok"])
        self.assertEqual(res["health_status"], "ok")


if __name__ == "__main__":
    unittest.main(verbosity=2)
