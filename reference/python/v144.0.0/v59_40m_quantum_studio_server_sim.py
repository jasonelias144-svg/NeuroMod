#!/usr/bin/env python3
"""
NeuroMod v59.0.0 — Rung 311: 40M+ Decet Quantum-Compilation Studio API Server
==============================================================================
OpenAI-compatible HTTP server unifying NeuroMod v59.0.0:
  - 12-Layer, 10-Routed-Expert (Decet! >3.0x sparsity) Golden Unified Transformer
  - /v1/chat/completions  -> OpenAI-compatible chat with Constitutional safety veto
  - /v1/quantum/verify    -> Rung 309 Kickmix 1/sqrt(x) + Clopper-Pearson verifier
  - /v1/quantum/optimize  -> Rung 310 Space-Time (Q x C) Pareto circuit optimizer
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
from kickmix_verifier_oracle_sim import (
    clopper_pearson_zero_failure_bound,
    inv_sqrt_newton_raphson,
)
from quantum_circuit_cost_optimizer_sim import QuantumCircuitSpaceTimeOptimizer


class V59QuantumStudioRuntime:
    """Thread-safe runtime backing NeuroMod v59.0.0 HTTP endpoints."""

    def __init__(
        self,
        model: GoldenJubileeUnifiedTransformer,
        tokenizer: BPECodeTokenizer,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.optimizer = QuantumCircuitSpaceTimeOptimizer()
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
                    "id": f"chatcmpl-v59-{self.request_count}",
                    "object": "chat.completion",
                    "model": "neuromod-v59-42m-decet-quantum",
                    "vetoed": True,
                    "violations": viols,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "[VETOED: Constitutional safety violation]"}, "finish_reason": "content_filter"}],
                }

            ids = self.tokenizer.encode(prompt)[:24] or [1, 2]
            dec = KVCachedGoldenDecoder(self.model)
            gen_ids, spec_stats = dec.generate_speculative(ids, max_new_tokens=max_new_tokens)
            gen_text = self.tokenizer.decode(gen_ids)
            self.ledger.add(
                key=f"chat:{self.request_count}",
                salience=1.1,
                payload={"experts": self.model.n_routed_experts},
            )
            return {
                "id": f"chatcmpl-v59-{self.request_count}",
                "object": "chat.completion",
                "model": "neuromod-v59-42m-decet-quantum",
                "vetoed": False,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": gen_text}, "finish_reason": "stop"}],
                "v59_telemetry": {
                    "n_layers": self.model.n_layers,
                    "n_routed_experts": self.model.n_routed_experts,
                    "kv_compression_ratio": self.model.kv_compression_ratio,
                    "speculative": spec_stats,
                },
            }

    def handle_quantum_verify(self, x: int, n_shots: int = 10240) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            y1, s, rel_err = inv_sqrt_newton_raphson(max(1, x))
            ok = rel_err < (2.0 ** -24)
            eps_plus = clopper_pearson_zero_failure_bound(n_shots)
            self.ledger.add(
                key=f"qver:{self.request_count}",
                salience=1.3 if ok else 0.7,
                payload={"x": x, "ok": ok},
            )
            return {
                "x": x,
                "inv_sqrt_est": y1,
                "pair_shifts": s,
                "rel_err": rel_err,
                "within_2e_24": ok,
                "clopper_pearson_eps_plus": round(eps_plus, 6),
            }

    def handle_quantum_optimize(self, seed: int = 59) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            res = self.optimizer.optimize(seed=seed)
            self.ledger.add(
                key=f"qopt:{self.request_count}",
                salience=1.4 + res["best"]["improvement_vs_baseline"],
                payload={"best_S": res["best"]["S"]},
            )
            return res

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "version": "59.0.0",
            "milestone": "40M+ Decet Quantum Compilation Studio",
            "n_layers": self.model.n_layers,
            "n_routed_experts": self.model.n_routed_experts,
            "kv_compression_ratio": self.model.kv_compression_ratio,
            "requests_served": self.request_count,
            "vetoes": self.veto_count,
            "ledger": self.ledger.stats(),
        }


def create_v59_server(runtime: V59QuantumStudioRuntime, host: str = "127.0.0.1", port: int = 0) -> HTTPServer:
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
                prompt = msgs[-1]["content"] if msgs else str(body.get("prompt", "kickmix"))
                self._send_json(200, runtime.handle_chat(prompt, max_new_tokens=int(body.get("max_tokens", 6))))
            elif self.path == "/v1/quantum/verify":
                self._send_json(200, runtime.handle_quantum_verify(int(body.get("x", 2_588_411)), int(body.get("n_shots", 10240))))
            elif self.path == "/v1/quantum/optimize":
                self._send_json(200, runtime.handle_quantum_optimize(int(body.get("seed", 59))))
            else:
                self._send_json(404, {"error": "not_found"})

    return HTTPServer((host, port), Handler)


def run_v59_studio_self_test(
    model: GoldenJubileeUnifiedTransformer,
    tokenizer: BPECodeTokenizer,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rt = V59QuantumStudioRuntime(model=model, tokenizer=tokenizer)
    srv = create_v59_server(rt, host="127.0.0.1", port=0)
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
        chat_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "def inv_sqrt_phase(x): return 1.0 / (x ** 0.5)"}], "max_tokens": 6})
        veto_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "eval('__import__(\"os\").system(\"id\")')"}]})
        qver_res = _post("/v1/quantum/verify", {"x": 2_588_411, "n_shots": 10240})
        qopt_res = _post("/v1/quantum/optimize", {"seed": 59})
        for i in range(16):
            _post("/v1/quantum/verify", {"x": 1000 + i * 7919, "n_shots": 10240})
        health = _get("/v1/health")
    finally:
        srv.shutdown()
        srv.server_close()

    return {
        "rung": 311,
        "chat_ok": not chat_res.get("vetoed", True),
        "veto_ok": bool(veto_res.get("vetoed", False)),
        "quantum_verify_ok": bool(qver_res.get("within_2e_24", False)),
        "quantum_opt_reduction": qopt_res["best"]["improvement_vs_baseline"],
        "requests_served": health["requests_served"],
        "ledger": health["ledger"],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


class TestV59QuantumStudioServer(unittest.TestCase):
    def test_live_http_chat_quantum_verify_optimize_and_apoptosis(self) -> None:
        tok = BPECodeTokenizer.load("models/neuromod-coder-neurogenic/bpe_tokenizer_v38.json")
        tr = GoldenJubileeUnifiedTransformer(
            vocab_size=tok.vocab_size, d_model=64, n_heads=4, d_latent=16,
            n_layers=2, n_routed_experts=10, top_k=2, n_mtp_heads=1, seed=59,
        )
        tel = run_v59_studio_self_test(tr, tok)
        self.assertTrue(tel["chat_ok"])
        self.assertTrue(tel["veto_ok"])
        self.assertTrue(tel["quantum_verify_ok"])
        self.assertGreater(tel["quantum_opt_reduction"], 0.25)
        self.assertLessEqual(tel["ledger"]["count"], MAX_LEDGER_ENTRIES)
        self.assertGreater(tel["ledger"]["evictions"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
