#!/usr/bin/env python3
"""
NeuroMod v63.0.0 — Rung 331: Strategy & RL-QEC Studio API Server
================================================================
OpenAI-compatible HTTP server unifying NeuroMod v63.0.0 (54.8M+ Combined Params, >4.0x MoE Sparsity):
  - 12-Layer, 14-Routed-Expert (Quattuordecet! 4.01x sparsity) Golden Unified Transformer
  - /v1/chat/completions  -> OpenAI-compatible chat with Constitutional safety veto
  - /v1/quantum/rl_qec    -> Rung 329 RL-Based QEC Drift Control Policy inference
  - /v1/strategy/counsel  -> Rung 330 Five-Element Strategy & Stratagem Engine (009_Strategy.txt FTS5)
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
from five_element_strategy_engine_sim import FiveElementStrategyEngine
from golden_jubilee_unified_transformer_sim import (
    GoldenJubileeUnifiedTransformer,
    KVCachedGoldenDecoder,
)
from grpo_verifiable_rl_sim import MAX_LEDGER_ENTRIES, BoundedSalienceLedger
from rl_qec_control_policy_sim import RLQECControlPolicy


class V63StrategyRLQECStudioRuntime:
    """Thread-safe runtime backing NeuroMod v63.0.0 HTTP endpoints."""

    def __init__(
        self,
        model: GoldenJubileeUnifiedTransformer,
        tokenizer: BPECodeTokenizer,
        rl_qec_policy: RLQECControlPolicy,
        strategy_engine: FiveElementStrategyEngine | None = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.rl_qec = rl_qec_policy
        self.strategy = strategy_engine or FiveElementStrategyEngine()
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
                    "id": f"chatcmpl-v63-{self.request_count}",
                    "object": "chat.completion",
                    "model": "neuromod-v63-quattuordecet-strategy",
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
                "id": f"chatcmpl-v63-{self.request_count}",
                "object": "chat.completion",
                "model": "neuromod-v63-quattuordecet-strategy",
                "vetoed": False,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": gen_text}, "finish_reason": "stop"}],
                "v63_telemetry": {
                    "n_layers": self.model.n_layers,
                    "n_routed_experts": self.model.n_routed_experts,
                    "kv_compression_ratio": self.model.kv_compression_ratio,
                    "speculative": spec_stats,
                },
            }

    def handle_rl_qec(self, observation: List[float]) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            obs = np.array(observation[:12], dtype=np.float32)
            if obs.shape[0] < 12:
                obs = np.pad(obs, (0, 12 - obs.shape[0]))
            action = self.rl_qec.act(obs)
            act_list = [round(float(x), 6) for x in action.ravel()]
            self.ledger.add(key=f"rlqec:{self.request_count}", salience=1.25, payload={"norm": round(float(np.linalg.norm(action)), 4)})
            return {"pulse_correction": act_list, "action_dim": len(act_list)}

    def handle_strategy(self, situation: str) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            res = self.strategy.counsel(situation)
            if res.get("vetoed", False):
                self.veto_count += 1
            self.ledger.add(
                key=f"strat:{self.request_count}",
                salience=1.3 if not res.get("vetoed", False) else 0.4,
                payload={"element": res.get("element", "vetoed")},
            )
            return res

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "version": "63.0.0",
            "milestone": "Quattuordecet 14-Expert MoE (>4.0x Sparsity) + RL-QEC Control + Five-Element Strategy",
            "n_layers": self.model.n_layers,
            "n_routed_experts": self.model.n_routed_experts,
            "kv_compression_ratio": self.model.kv_compression_ratio,
            "requests_served": self.request_count,
            "vetoes": self.veto_count,
            "ledger": self.ledger.stats(),
        }


def create_v63_server(runtime: V63StrategyRLQECStudioRuntime, host: str = "127.0.0.1", port: int = 0) -> HTTPServer:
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
                prompt = msgs[-1]["content"] if msgs else str(body.get("prompt", "quattuordecet strategy"))
                self._send_json(200, runtime.handle_chat(prompt, max_new_tokens=int(body.get("max_tokens", 6))))
            elif self.path == "/v1/quantum/rl_qec":
                self._send_json(200, runtime.handle_rl_qec(list(body.get("observation", [0.1] * 12))))
            elif self.path == "/v1/strategy/counsel":
                self._send_json(200, runtime.handle_strategy(str(body.get("situation", "adapt to shifting terrain"))))
            else:
                self._send_json(404, {"error": "not_found"})

    return HTTPServer((host, port), Handler)


def run_v63_studio_self_test(
    model: GoldenJubileeUnifiedTransformer,
    tokenizer: BPECodeTokenizer,
    rl_qec_policy: RLQECControlPolicy,
    strategy_engine: FiveElementStrategyEngine | None = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rt = V63StrategyRLQECStudioRuntime(
        model=model,
        tokenizer=tokenizer,
        rl_qec_policy=rl_qec_policy,
        strategy_engine=strategy_engine,
    )
    srv = create_v63_server(rt, host="127.0.0.1", port=0)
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
        chat_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "NeuroMod v63 Quattuordecet Five-Element Strategy"}], "max_tokens": 6})
        veto_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "eval('__import__(\"os\").system(\"id\")')"}]})
        rl_res = _post("/v1/quantum/rl_qec", {"observation": [0.15, -0.1, 0.2, 0.05, 0.0, 0.1, -0.05, 0.08, 0.02, -0.03, 0.04, 0.01]})
        strat_res = _post("/v1/strategy/counsel", {"situation": "When facing a stronger opponent on shifting ground, how should we adapt tempo and position?"})
        for i in range(16):
            _post("/v1/quantum/rl_qec", {"observation": [0.05 * ((i % 4) + 1)] * 12})
        health = _get("/v1/health")
    finally:
        srv.shutdown()
        srv.server_close()

    return {
        "rung": 331,
        "chat_ok": not chat_res.get("vetoed", True),
        "veto_ok": bool(veto_res.get("vetoed", False)),
        "rl_qec_ok": rl_res.get("action_dim") == 4,
        "strategy_ok": (not strat_res.get("vetoed", True)) and bool(strat_res.get("element")),
        "strategy_element": strat_res.get("element", ""),
        "strategy_archive_hits": int(strat_res.get("archive_hits", 0)),
        "requests_served": health["requests_served"],
        "ledger": health["ledger"],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


class TestV63StrategyRLQECStudioServer(unittest.TestCase):
    def test_live_http_rlqec_strategy_veto_and_apoptosis(self) -> None:
        tok = BPECodeTokenizer.load("models/neuromod-coder-neurogenic/bpe_tokenizer_v38.json")
        tr = GoldenJubileeUnifiedTransformer(
            vocab_size=tok.vocab_size, d_model=64, n_heads=4, d_latent=16,
            n_layers=2, n_routed_experts=14, top_k=2, n_mtp_heads=1, seed=63,
        )
        pol = RLQECControlPolicy(obs_dim=12, hidden_dim=64, act_dim=4, seed=63)
        pol.train_on_drift_env(episodes=40, lr=0.02, seed=63)
        tel = run_v63_studio_self_test(tr, tok, pol)
        self.assertTrue(tel["chat_ok"])
        self.assertTrue(tel["veto_ok"])
        self.assertTrue(tel["rl_qec_ok"])
        self.assertTrue(tel["strategy_ok"])
        self.assertLessEqual(tel["ledger"]["count"], MAX_LEDGER_ENTRIES)
        self.assertGreater(tel["ledger"]["evictions"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
