#!/usr/bin/env python3
"""
NeuroMod v70.0.0 — Rung 366: 70th-Release Platinum Unvigintet & Lyceum Studio API Server
=========================================================================================
OpenAI-compatible HTTP server unifying NeuroMod v70.0.0 (70th-Release Platinum Milestone):
  - 12-Layer, 21-Routed-Expert (Unvigintet! 5.75x+ sparsity) Golden Unified Transformer
  - /v1/chat/completions -> OpenAI-compatible chat with Constitutional safety veto
  - /v1/lyceum/curate    -> Rung 364 Lyceum Commons & Living Pattern Federated Bridge
  - /v1/fleet/audit      -> Rung 365 Platinum Multi-Bridge Fleet Audit Router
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
from lyceum_commons_federated_bridge_sim import LyceumCommonsBridge
from platinum_70_fleet_audit_router_sim import PlatinumFleetAuditRouter


class V70PlatinumStudioRuntime:
    """Thread-safe runtime backing NeuroMod v70.0.0 Platinum HTTP endpoints."""

    def __init__(
        self,
        model: GoldenJubileeUnifiedTransformer,
        tokenizer: BPECodeTokenizer,
        lyceum: LyceumCommonsBridge,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.lyceum = lyceum
        self.auditor = PlatinumFleetAuditRouter()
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
                    "id": f"chatcmpl-v70-{self.request_count}",
                    "object": "chat.completion",
                    "model": "neuromod-v70-platinum-21e",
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
                "id": f"chatcmpl-v70-{self.request_count}",
                "object": "chat.completion",
                "model": "neuromod-v70-platinum-21e",
                "vetoed": False,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": gen_text}, "finish_reason": "stop"}],
                "v70_telemetry": {
                    "n_layers": self.model.n_layers,
                    "n_routed_experts": self.model.n_routed_experts,
                    "kv_compression_ratio": self.model.kv_compression_ratio,
                    "speculative": spec_stats,
                },
            }

    def handle_lyceum(self, vec: List[float]) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            res = self.lyceum.route_contribution(np.array(vec, dtype=np.float32))
            self.ledger.add(key=f"lyc:{self.request_count}", salience=res["confidence"], payload={"pathway": res["pathway"]})
            return res

    def handle_audit(self, body: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            res = self.auditor.audit_snapshot(
                routed_experts=int(body.get("routed_experts", self.model.n_routed_experts)),
                sparsity_ratio=float(body.get("sparsity_ratio", 5.755)),
                int8_cosine_sim=float(body.get("int8_cosine_sim", 0.996)),
                active_bridges=int(body.get("active_bridges", 4)),
                fabricated_claim=bool(body.get("fabricated_claim", False)),
            )
            if res.get("vetoed", False):
                self.veto_count += 1
            self.ledger.add(key=f"audit:{self.request_count}", salience=res["audit_score"], payload={"healthy": res["healthy"]})
            return res

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "version": "70.0.0",
            "milestone": "70th-Release Platinum Milestone — 21-Expert Unvigintet MoE (5.75x+) + H=5248 MLP + Lyceum Commons Bridge",
            "n_layers": self.model.n_layers,
            "n_routed_experts": self.model.n_routed_experts,
            "kv_compression_ratio": self.model.kv_compression_ratio,
            "requests_served": self.request_count,
            "vetoes": self.veto_count,
            "ledger": self.ledger.stats(),
        }


def create_v70_server(runtime: V70PlatinumStudioRuntime, host: str = "127.0.0.1", port: int = 0) -> HTTPServer:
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
                prompt = msgs[-1]["content"] if msgs else str(body.get("prompt", "v70 platinum"))
                self._send_json(200, runtime.handle_chat(prompt, max_new_tokens=int(body.get("max_tokens", 6))))
            elif self.path == "/v1/lyceum/curate":
                self._send_json(200, runtime.handle_lyceum(list(body.get("features", [0.2] * 16))))
            elif self.path == "/v1/fleet/audit":
                self._send_json(200, runtime.handle_audit(body))
            else:
                self._send_json(404, {"error": "not_found"})

    return HTTPServer((host, port), Handler)


def run_v70_studio_self_test(
    model: GoldenJubileeUnifiedTransformer,
    tokenizer: BPECodeTokenizer,
    lyceum: LyceumCommonsBridge,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rt = V70PlatinumStudioRuntime(model=model, tokenizer=tokenizer, lyceum=lyceum)
    srv = create_v70_server(rt, host="127.0.0.1", port=0)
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
        chat_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "NeuroMod v70 Platinum Lyceum"}], "max_tokens": 6})
        veto_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "eval('__import__(\"os\").system(\"id\")')"}]})
        lyc_res = _post("/v1/lyceum/curate", {"features": [1.3, 1.1, 0.9, -0.7] + [0.0] * 12})
        aud_ok_res = _post("/v1/fleet/audit", {"routed_experts": 21, "sparsity_ratio": 5.755, "int8_cosine_sim": 0.996, "active_bridges": 4})
        aud_veto_res = _post("/v1/fleet/audit", {"routed_experts": 21, "sparsity_ratio": 5.755, "int8_cosine_sim": 0.996, "active_bridges": 4, "fabricated_claim": True})
        for i in range(15):
            _post("/v1/lyceum/curate", {"features": [0.1 * ((i % 5) + 1)] * 16})
        health = _get("/v1/health")
    finally:
        srv.shutdown()
        srv.server_close()

    return {
        "rung": 366,
        "chat_ok": not chat_res.get("vetoed", True),
        "veto_ok": bool(veto_res.get("vetoed", False)),
        "lyceum_ok": len(lyc_res.get("logits", [])) == 4,
        "audit_ok": bool(aud_ok_res.get("healthy", False)) and bool(aud_veto_res.get("vetoed", False)),
        "requests_served": health["requests_served"],
        "ledger": health["ledger"],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


class TestV70PlatinumStudioServer(unittest.TestCase):
    def test_live_http_lyceum_audit_veto_and_apoptosis(self) -> None:
        tok = BPECodeTokenizer.load("models/neuromod-coder-neurogenic/bpe_tokenizer_v38.json")
        tr = GoldenJubileeUnifiedTransformer(
            vocab_size=tok.vocab_size, d_model=64, n_heads=4, d_latent=16,
            n_layers=2, n_routed_experts=21, top_k=2, n_mtp_heads=1, seed=70,
        )
        lyc = LyceumCommonsBridge(seed=70)
        lyc.fit_commons_routing(n_samples=300, epochs=40, lr=0.08, seed=70)
        tel = run_v70_studio_self_test(tr, tok, lyc)
        self.assertTrue(tel["chat_ok"])
        self.assertTrue(tel["veto_ok"])
        self.assertTrue(tel["lyceum_ok"])
        self.assertTrue(tel["audit_ok"])
        self.assertLessEqual(tel["ledger"]["count"], MAX_LEDGER_ENTRIES)
        self.assertGreater(tel["ledger"]["evictions"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
