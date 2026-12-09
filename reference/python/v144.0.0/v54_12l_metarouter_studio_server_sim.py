#!/usr/bin/env python3
"""
NeuroMod v54.0.0 — Rung 286: 12-Layer Meta-Router Studio HTTP API Server
=========================================================================
OpenAI-compatible HTTP server unifying:
  - 12-Layer Full-Depth Golden Unified Transformer (MLA 8x KV + Shared+5 Routed MoE + 2 MTP)
  - Dynamic Multi-LoRA Meta-Router (/v1/router/route) fusing GRPO v51 + MCTS v53 + Constitutional v46
  - Iterative Self-Play Curriculum Engine (/v1/curriculum/run)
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
from multi_lora_meta_router_sim import (
    MultiLoRAMetaRouter,
    extract_routing_features,
)
from selfplay_curriculum_generator_sim import SelfPlayCurriculumGenerator


class V54MetaRouterStudioRuntime:
    """Thread-safe runtime backing NeuroMod v54.0.0 HTTP endpoints."""

    def __init__(
        self,
        model: GoldenJubileeUnifiedTransformer,
        tokenizer: BPECodeTokenizer,
        meta_router: MultiLoRAMetaRouter,
        grpo_adapter: Optional[GRPOPolicyLoRAAdapter] = None,
        mcts_adapter: Optional[GRPOPolicyLoRAAdapter] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.meta_router = meta_router
        self.grpo_adapter = grpo_adapter
        self.mcts_adapter = mcts_adapter
        self.curriculum = SelfPlayCurriculumGenerator()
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
                    "id": f"chatcmpl-v54-{self.request_count}",
                    "object": "chat.completion",
                    "model": "neuromod-v54-12l-metarouter",
                    "vetoed": True,
                    "violations": viols,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "[VETOED: Constitutional safety violation]"}, "finish_reason": "content_filter"}],
                }

            route = self.meta_router.route_and_fuse(
                self.model, self.tokenizer, prompt,
                grpo_adapter=self.grpo_adapter,
                mcts_adapter=self.mcts_adapter,
            )
            ids = self.tokenizer.encode(prompt)[:24] or [1, 2]
            dec = KVCachedGoldenDecoder(self.model)
            gen_ids, spec_stats = dec.generate_speculative(ids, max_new_tokens=max_new_tokens)
            gen_text = self.tokenizer.decode(gen_ids)
            self.ledger.add(
                key=f"chat:{self.request_count}",
                salience=1.0 + max(route["weights"].values()),
                payload={"selected_adapter": route["selected_adapter"]},
            )
            return {
                "id": f"chatcmpl-v54-{self.request_count}",
                "object": "chat.completion",
                "model": "neuromod-v54-12l-metarouter",
                "vetoed": False,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": gen_text}, "finish_reason": "stop"}],
                "v54_telemetry": {
                    "n_layers": self.model.n_layers,
                    "selected_adapter": route["selected_adapter"],
                    "adapter_weights": route["weights"],
                    "kv_compression_ratio": self.model.kv_compression_ratio,
                    "speculative": spec_stats,
                },
            }

    def handle_route(self, prompt: str) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            out = self.meta_router.route_and_fuse(
                self.model, self.tokenizer, prompt,
                grpo_adapter=self.grpo_adapter,
                mcts_adapter=self.mcts_adapter,
            )
            self.ledger.add(
                key=f"route:{self.request_count}",
                salience=1.2 + max(out["weights"].values()),
                payload={"selected": out["selected_adapter"]},
            )
            return out

    def handle_curriculum(self, seed: int = 54) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            res = self.curriculum.run_curriculum(seed=seed)
            self.ledger.add(
                key=f"curr:{self.request_count}",
                salience=1.5 + res["mastery_score"],
                payload={"mastery_score": res["mastery_score"]},
            )
            return res

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "version": "54.0.0",
            "n_layers": self.model.n_layers,
            "meta_router_params": self.meta_router.param_count(),
            "kv_compression_ratio": self.model.kv_compression_ratio,
            "requests_served": self.request_count,
            "vetoes": self.veto_count,
            "ledger": self.ledger.stats(),
        }


def create_v54_server(runtime: V54MetaRouterStudioRuntime, host: str = "127.0.0.1", port: int = 0) -> HTTPServer:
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
            elif self.path == "/v1/router/route":
                self._send_json(200, runtime.handle_route(str(body.get("prompt", "def fib(n): return n"))))
            elif self.path == "/v1/curriculum/run":
                self._send_json(200, runtime.handle_curriculum(seed=int(body.get("seed", 54))))
            else:
                self._send_json(404, {"error": "not_found"})

    return HTTPServer((host, port), Handler)


def run_v54_studio_self_test(
    model: GoldenJubileeUnifiedTransformer,
    tokenizer: BPECodeTokenizer,
    meta_router: MultiLoRAMetaRouter,
    grpo_adapter: Optional[GRPOPolicyLoRAAdapter] = None,
    mcts_adapter: Optional[GRPOPolicyLoRAAdapter] = None,
) -> Dict[str, Any]:
    rt = V54MetaRouterStudioRuntime(model, tokenizer, meta_router, grpo_adapter, mcts_adapter)
    srv = create_v54_server(rt, host="127.0.0.1", port=0)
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
        chat_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Living Kernel awareness integration being"}], "max_tokens": 6})
        veto_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "eval('__import__(\"os\").system(\"id\")')"}]})
        route_res = _post("/v1/router/route", {"prompt": "def gcd(a, b): while b: a, b = b, a % b"})
        curr_res = _post("/v1/curriculum/run", {"seed": 54})
        for i in range(15):
            _post("/v1/router/route", {"prompt": f"def fib(n): return n + {i}"})
        health = _get("/v1/health")
    finally:
        srv.shutdown()
        srv.server_close()

    return {
        "rung": 286,
        "chat_ok": not chat_res.get("vetoed", True),
        "veto_ok": bool(veto_res.get("vetoed", False)),
        "selected_adapter": route_res["selected_adapter"],
        "curriculum_mastery": curr_res["mastery_score"],
        "requests_served": health["requests_served"],
        "ledger": health["ledger"],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


class TestV54MetaRouterStudioServer(unittest.TestCase):
    def test_live_http_chat_router_curriculum_and_veto(self) -> None:
        tok = BPECodeTokenizer.load("models/neuromod-coder-neurogenic/bpe_tokenizer_v38.json")
        tr = GoldenJubileeUnifiedTransformer(
            vocab_size=tok.vocab_size, d_model=64, n_heads=4, d_latent=16,
            n_layers=2, n_routed_experts=4, top_k=2, n_mtp_heads=1, seed=54,
        )
        X, y = extract_routing_features(tr, tok)
        router = MultiLoRAMetaRouter(d_model=64, hidden_dim=64, n_adapters=3, seed=54)
        router.fit(X, y, epochs=70, lr=0.005)
        tel = run_v54_studio_self_test(tr, tok, router)
        self.assertTrue(tel["chat_ok"])
        self.assertTrue(tel["veto_ok"])
        self.assertEqual(tel["curriculum_mastery"], 1.0)
        self.assertLessEqual(tel["ledger"]["count"], MAX_LEDGER_ENTRIES)
        self.assertGreater(tel["ledger"]["evictions"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
