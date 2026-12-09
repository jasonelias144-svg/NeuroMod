#!/usr/bin/env python3
"""
NeuroMod v52.0.0 — Rung 276: ToT-MCTS + Two-Intelligence Research Studio API Server
====================================================================================
OpenAI-compatible HTTP server unifying:
  - 10-Layer Golden Unified Transformer (MLA 8x KV + Shared+5 Routed MoE + 2 MTP)
  - Trained Neural PRM Value Head (neural_prm_value_v52.npz, 164,609 params)
  - Tree-of-Thought MCTS Code Searcher (/v1/mcts/solve)
  - Two-Intelligence Research Studio (/v1/studio/deliberate)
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
from grpo_verifiable_rl_sim import MAX_LEDGER_ENTRIES, BoundedSalienceLedger
from neural_prm_value_head_sim import NeuralPRMValueHead, extract_prm_dataset
from tot_mcts_code_search_sim import MCTS_SYNTHESIS_PROBLEMS, ToTMCTSCodeSearcher
from two_intelligence_studio_sim import TwoIntelligenceResearchStudio


class V52ToTStudioRuntime:
    """Thread-safe runtime backing NeuroMod v52.0.0 HTTP endpoints."""

    def __init__(
        self,
        model: GoldenJubileeUnifiedTransformer,
        tokenizer: BPECodeTokenizer,
        prm_head: NeuralPRMValueHead,
        studio: Optional[TwoIntelligenceResearchStudio] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.prm_head = prm_head
        self.searcher = ToTMCTSCodeSearcher(model, tokenizer, prm_head)
        self.studio = studio or TwoIntelligenceResearchStudio()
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
                    "id": f"chatcmpl-v52-{self.request_count}",
                    "object": "chat.completion",
                    "model": "neuromod-v52-tot-studio",
                    "vetoed": True,
                    "violations": viols,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "[VETOED: Constitutional safety violation]"}, "finish_reason": "content_filter"}],
                }

            delib = self.studio.deliberate(prompt, per_stratum=1)
            ids = self.tokenizer.encode(prompt)[:24] or [1, 2]
            dec = KVCachedGoldenDecoder(self.model)
            gen_ids, spec_stats = dec.generate_speculative(ids, max_new_tokens=max_new_tokens)
            gen_text = self.tokenizer.decode(gen_ids)
            self.ledger.add(
                key=f"chat:{self.request_count}",
                salience=1.0 + delib["rigor_score"],
                payload={"rigor_score": delib["rigor_score"]},
            )
            return {
                "id": f"chatcmpl-v52-{self.request_count}",
                "object": "chat.completion",
                "model": "neuromod-v52-tot-studio",
                "vetoed": False,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": gen_text}, "finish_reason": "stop"}],
                "v52_telemetry": {
                    "n_layers": self.model.n_layers,
                    "prm_head_params": self.prm_head.param_count(),
                    "studio_rigor_score": delib["rigor_score"],
                    "strata_covered": delib["strata_covered"],
                    "kv_compression_ratio": self.model.kv_compression_ratio,
                    "speculative": spec_stats,
                },
            }

    def handle_mcts(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            p_idx = int(payload.get("problem_index", 0)) % len(MCTS_SYNTHESIS_PROBLEMS)
            prob = MCTS_SYNTHESIS_PROBLEMS[p_idx]
            n_sim = int(payload.get("simulations", 18))
            res = self.searcher.search(prob, n_simulations=n_sim, seed=52 + self.request_count)
            self.ledger.add(
                key=f"mcts:{self.request_count}",
                salience=1.5 + res["exec_pass_rate"],
                payload={"problem": prob["problem_id"], "pass_rate": res["exec_pass_rate"]},
            )
            return res

    def handle_deliberate(self, topic: str, per_stratum: int = 1) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            res = self.studio.deliberate(topic, per_stratum=per_stratum)
            self.ledger.add(
                key=f"studio:{self.request_count}",
                salience=1.2 + res.get("rigor_score", 0.0),
                payload={"vetoed": res.get("vetoed", False)},
            )
            return res

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "version": "52.0.0",
            "n_layers": self.model.n_layers,
            "prm_head_params": self.prm_head.param_count(),
            "kv_compression_ratio": self.model.kv_compression_ratio,
            "requests_served": self.request_count,
            "vetoes": self.veto_count,
            "ledger": self.ledger.stats(),
        }


def create_v52_server(runtime: V52ToTStudioRuntime, host: str = "127.0.0.1", port: int = 0) -> HTTPServer:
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
            elif self.path == "/v1/mcts/solve":
                self._send_json(200, runtime.handle_mcts(body))
            elif self.path == "/v1/studio/deliberate":
                self._send_json(200, runtime.handle_deliberate(str(body.get("topic", "Living Kernel")), per_stratum=int(body.get("per_stratum", 1))))
            else:
                self._send_json(404, {"error": "not_found"})

    return HTTPServer((host, port), Handler)


def run_v52_studio_self_test(
    model: GoldenJubileeUnifiedTransformer,
    tokenizer: BPECodeTokenizer,
    prm_head: NeuralPRMValueHead,
) -> Dict[str, Any]:
    rt = V52ToTStudioRuntime(model, tokenizer, prm_head)
    srv = create_v52_server(rt, host="127.0.0.1", port=0)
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
        chat_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "two-intelligence research studio method"}], "max_tokens": 6})
        veto_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "eval('__import__(\"os\").system(\"id\")')"}]})
        mcts_res = _post("/v1/mcts/solve", {"problem_index": 0, "simulations": 18})
        delib_res = _post("/v1/studio/deliberate", {"topic": "Living Kernel choice freedom agency pattern", "per_stratum": 1})
        for i in range(15):
            _post("/v1/studio/deliberate", {"topic": f"Living Kernel method {i}", "per_stratum": 1})
        health = _get("/v1/health")
    finally:
        srv.shutdown()
        srv.server_close()

    return {
        "rung": 276,
        "chat_ok": not chat_res.get("vetoed", True),
        "veto_ok": bool(veto_res.get("vetoed", False)),
        "mcts_pass_rate": mcts_res["exec_pass_rate"],
        "studio_rigor_score": delib_res["rigor_score"],
        "requests_served": health["requests_served"],
        "ledger": health["ledger"],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


class TestV52ToTStudioServer(unittest.TestCase):
    def test_live_http_chat_mcts_studio_and_veto(self) -> None:
        tok = BPECodeTokenizer.load("models/neuromod-coder-neurogenic/bpe_tokenizer_v38.json")
        tr = GoldenJubileeUnifiedTransformer(
            vocab_size=tok.vocab_size, d_model=64, n_heads=4, d_latent=16,
            n_layers=2, n_routed_experts=4, top_k=2, n_mtp_heads=1, seed=52,
        )
        X, y, _ = extract_prm_dataset(tr, tok)
        prm = NeuralPRMValueHead(d_model=64, h1_dim=128, h2_dim=64, seed=52)
        prm.fit(X, y, epochs=40, lr=0.008)
        tel = run_v52_studio_self_test(tr, tok, prm)
        self.assertTrue(tel["chat_ok"])
        self.assertTrue(tel["veto_ok"])
        self.assertEqual(tel["mcts_pass_rate"], 1.0)
        self.assertGreaterEqual(tel["studio_rigor_score"], 0.80)
        self.assertLessEqual(tel["ledger"]["count"], MAX_LEDGER_ENTRIES)
        self.assertGreater(tel["ledger"]["evictions"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
