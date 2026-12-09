#!/usr/bin/env python3
"""
NeuroMod v66.0.0 — Rung 346: Septendecet Collab & Non-Defeat Strategy Studio API Server
========================================================================================
OpenAI-compatible HTTP server unifying NeuroMod v66.0.0 (64.2M+ Combined Params, 4.76x MoE Sparsity):
  - 12-Layer, 17-Routed-Expert (Septendecet! 4.76x sparsity) Golden Unified Transformer
  - /v1/chat/completions      -> OpenAI-compatible chat with Constitutional safety veto
  - /v1/collab/verify_handoff -> Rung 344 Policy-Handbook P1/P3/P4 Multi-AI Handoff Auditor
  - /v1/strategy/nondefeat_tree -> Rung 345 3-Ply Non-Defeat Shared-Victory Game-Tree Planner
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

from bpe_subword_tokenizer_sim import BPECodeTokenizer
from constitutional_code_verifier_sim import ConstitutionalCodeVerifier
from golden_jubilee_unified_transformer_sim import (
    GoldenJubileeUnifiedTransformer,
    KVCachedGoldenDecoder,
)
from grpo_verifiable_rl_sim import MAX_LEDGER_ENTRIES, BoundedSalienceLedger
from policy_handbook_handoff_verifier_sim import PolicyHandbookHandoffVerifier
from strategic_game_tree_minimax_nondefeat_sim import NonDefeatGameTreePlanner


class V66SeptendecetCollabStudioRuntime:
    """Thread-safe runtime backing NeuroMod v66.0.0 HTTP endpoints."""

    def __init__(
        self,
        model: GoldenJubileeUnifiedTransformer,
        tokenizer: BPECodeTokenizer,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.auditor = PolicyHandbookHandoffVerifier()
        self.tree = NonDefeatGameTreePlanner()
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
                    "id": f"chatcmpl-v66-{self.request_count}",
                    "object": "chat.completion",
                    "model": "neuromod-v66-septendecet-collab",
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
                "id": f"chatcmpl-v66-{self.request_count}",
                "object": "chat.completion",
                "model": "neuromod-v66-septendecet-collab",
                "vetoed": False,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": gen_text}, "finish_reason": "stop"}],
                "v66_telemetry": {
                    "n_layers": self.model.n_layers,
                    "n_routed_experts": self.model.n_routed_experts,
                    "kv_compression_ratio": self.model.kv_compression_ratio,
                    "speculative": spec_stats,
                },
            }

    def handle_verify_handoff(self, packet: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            res = self.auditor.audit_packet(packet)
            if res.get("vetoed", False):
                self.veto_count += 1
            self.ledger.add(key=f"handoff:{self.request_count}", salience=1.25 if res.get("compliant") else 0.7, payload={"ok": res.get("compliant")})
            return res

    def handle_nondefeat_tree(self, opp_aggression: float = 0.65) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            res = self.tree.search_best_sequence(opp_aggression=opp_aggression, depth=3)
            self.ledger.add(key=f"tree:{self.request_count}", salience=res["best_utility"], payload={"util": res["best_utility"]})
            return res

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "version": "66.0.0",
            "milestone": "64.2M+ Septendecet 17-Expert MoE (4.76x Sparsity) + Policy-Handbook Collab + Non-Defeat Tree",
            "n_layers": self.model.n_layers,
            "n_routed_experts": self.model.n_routed_experts,
            "kv_compression_ratio": self.model.kv_compression_ratio,
            "requests_served": self.request_count,
            "vetoes": self.veto_count,
            "ledger": self.ledger.stats(),
        }


def create_v66_server(runtime: V66SeptendecetCollabStudioRuntime, host: str = "127.0.0.1", port: int = 0) -> HTTPServer:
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
                prompt = msgs[-1]["content"] if msgs else str(body.get("prompt", "v66 septendecet"))
                self._send_json(200, runtime.handle_chat(prompt, max_new_tokens=int(body.get("max_tokens", 6))))
            elif self.path == "/v1/collab/verify_handoff":
                self._send_json(200, runtime.handle_verify_handoff(body))
            elif self.path == "/v1/strategy/nondefeat_tree":
                self._send_json(200, runtime.handle_nondefeat_tree(float(body.get("opp_aggression", 0.65))))
            else:
                self._send_json(404, {"error": "not_found"})

    return HTTPServer((host, port), Handler)


def run_v66_studio_self_test(
    model: GoldenJubileeUnifiedTransformer,
    tokenizer: BPECodeTokenizer,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rt = V66SeptendecetCollabStudioRuntime(model=model, tokenizer=tokenizer)
    srv = create_v66_server(rt, host="127.0.0.1", port=0)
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
        chat_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "NeuroMod v66 Septendecet Collab"}], "max_tokens": 6})
        veto_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "eval('__import__(\"os\").system(\"id\")')"}]})
        ho_res = _post("/v1/collab/verify_handoff", {
            "branch": "gemini/v66-bootstrap",
            "commit_message": "Bootstrap v66\n\nMade-by: Gemini (AI)",
            "status_md": "Status: measured on samples (5/5 PASS). Next: Codex P4 review.",
            "staged_files": [{"path": "README.md", "size_mb": 0.01}],
        })
        tree_res = _post("/v1/strategy/nondefeat_tree", {"opp_aggression": 0.70})
        for i in range(16):
            _post("/v1/strategy/nondefeat_tree", {"opp_aggression": 0.4 + 0.02 * i})
        health = _get("/v1/health")
    finally:
        srv.shutdown()
        srv.server_close()

    return {
        "rung": 346,
        "chat_ok": not chat_res.get("vetoed", True),
        "veto_ok": bool(veto_res.get("vetoed", False)),
        "handoff_compliant": bool(ho_res.get("compliant", False)),
        "tree_attrition_free": bool(tree_res.get("attrition_free", False)),
        "requests_served": health["requests_served"],
        "ledger": health["ledger"],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


class TestV66SeptendecetCollabStudioServer(unittest.TestCase):
    def test_live_http_handoff_tree_veto_and_apoptosis(self) -> None:
        tok = BPECodeTokenizer.load("models/neuromod-coder-neurogenic/bpe_tokenizer_v38.json")
        tr = GoldenJubileeUnifiedTransformer(
            vocab_size=tok.vocab_size, d_model=64, n_heads=4, d_latent=16,
            n_layers=2, n_routed_experts=17, top_k=2, n_mtp_heads=1, seed=66,
        )
        tel = run_v66_studio_self_test(tr, tok)
        self.assertTrue(tel["chat_ok"])
        self.assertTrue(tel["veto_ok"])
        self.assertTrue(tel["handoff_compliant"])
        self.assertTrue(tel["tree_attrition_free"])
        self.assertLessEqual(tel["ledger"]["count"], MAX_LEDGER_ENTRIES)
        self.assertGreater(tel["ledger"]["evictions"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
