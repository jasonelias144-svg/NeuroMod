#!/usr/bin/env python3
"""
NeuroMod v61.0.0 — Rung 321: Duodecet 12-Expert Compiler & Evolutionary Search Studio Server
=============================================================================================
OpenAI-compatible HTTP server unifying NeuroMod v61.0.0:
  - 12-Layer, 12-Routed-Expert (Duodecet! 3.51x sparsity) Golden Unified Transformer
  - /v1/chat/completions  -> OpenAI-compatible chat with Constitutional safety veto
  - /v1/quantum/compile   -> Rung 319 SoA binary circuit compiler + uint64 Fiat-Shamir verify
  - /v1/quantum/evolve    -> Rung 320 Evolutionary space-time circuit compiler search
  - /v1/health & /v1/metrics with O(1) salience request ledger (max_entries=16)
"""

from __future__ import annotations

import json
import math
import threading
import time
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict, List, Tuple

import numpy as np

from bpe_subword_tokenizer_sim import BPECodeTokenizer
from constitutional_code_verifier_sim import ConstitutionalCodeVerifier
from evolutionary_circuit_search_sim import EvolutionaryCircuitSearcher
from golden_jubilee_unified_transformer_sim import (
    GoldenJubileeUnifiedTransformer,
    KVCachedGoldenDecoder,
)
from grpo_verifiable_rl_sim import MAX_LEDGER_ENTRIES, BoundedSalienceLedger
from kickmix_soa_binary_compiler_sim import (
    TWO_64,
    SoABinaryCircuit,
    exact_inv_sqrt_u64_turns,
    u64_circular_dist,
)
from kickmix_verifier_oracle_sim import inv_sqrt_newton_raphson


class V61DuodecetCompilerStudioRuntime:
    """Thread-safe runtime backing NeuroMod v61.0.0 HTTP endpoints."""

    def __init__(
        self,
        model: GoldenJubileeUnifiedTransformer,
        tokenizer: BPECodeTokenizer,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.searcher = EvolutionaryCircuitSearcher()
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
                    "id": f"chatcmpl-v61-{self.request_count}",
                    "object": "chat.completion",
                    "model": "neuromod-v61-48m-duodecet",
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
                "id": f"chatcmpl-v61-{self.request_count}",
                "object": "chat.completion",
                "model": "neuromod-v61-48m-duodecet",
                "vetoed": False,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": gen_text}, "finish_reason": "stop"}],
                "v61_telemetry": {
                    "n_layers": self.model.n_layers,
                    "n_routed_experts": self.model.n_routed_experts,
                    "kv_compression_ratio": self.model.kv_compression_ratio,
                    "speculative": spec_stats,
                },
            }

    def handle_compile(self, x: int) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            xi = max(1, x)
            y1, _, _ = inv_sqrt_newton_raphson(xi)
            est_u64 = int(round((y1 % 1.0) * float(TWO_64))) & (TWO_64 - 1)
            ref_u64 = exact_inv_sqrt_u64_turns(xi)
            dist = u64_circular_dist(est_u64, ref_u64)
            tol_u64 = max(1, int((2.0 ** -24) * (1.0 / math.sqrt(float(xi))) * float(TWO_64)))

            circ = SoABinaryCircuit(n_qubits=3)
            circ.add_toffoli(0, 1, 2)
            circ.add_z_pow_u64(2, est_u64)
            circ.add_hmr_and(0, 1, 2)
            blob = circ.to_bytes()
            circ2 = SoABinaryCircuit.from_bytes(blob)
            fs_seed = circ2.fiat_shamir_seed()
            st, ph = circ2.simulate_u64([1, 1, 0], np.random.default_rng(fs_seed))
            ok = (st == [1, 1, 0]) and (ph == est_u64) and (dist <= tol_u64)
            self.ledger.add(key=f"cmp:{self.request_count}", salience=1.3 if ok else 0.6, payload={"bytes": len(blob), "ok": ok})
            return {
                "x": xi,
                "kmb_bytes": len(blob),
                "fiat_shamir_seed": fs_seed,
                "u64_verified": ok,
            }

    def handle_evolve(self, seed: int = 61) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            res = self.searcher.evolve(seed=seed)
            self.ledger.add(key=f"evo:{self.request_count}", salience=1.4 + res["best"]["improvement"], payload={"S": res["best"]["S"]})
            return res

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "version": "61.0.0",
            "n_layers": self.model.n_layers,
            "n_routed_experts": self.model.n_routed_experts,
            "kv_compression_ratio": self.model.kv_compression_ratio,
            "requests_served": self.request_count,
            "vetoes": self.veto_count,
            "ledger": self.ledger.stats(),
        }


def create_v61_server(runtime: V61DuodecetCompilerStudioRuntime, host: str = "127.0.0.1", port: int = 0) -> HTTPServer:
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
                prompt = msgs[-1]["content"] if msgs else str(body.get("prompt", "duodecet"))
                self._send_json(200, runtime.handle_chat(prompt, max_new_tokens=int(body.get("max_tokens", 6))))
            elif self.path == "/v1/quantum/compile":
                self._send_json(200, runtime.handle_compile(int(body.get("x", 2_588_411))))
            elif self.path == "/v1/quantum/evolve":
                self._send_json(200, runtime.handle_evolve(int(body.get("seed", 61))))
            else:
                self._send_json(404, {"error": "not_found"})

    return HTTPServer((host, port), Handler)


def run_v61_studio_self_test(
    model: GoldenJubileeUnifiedTransformer,
    tokenizer: BPECodeTokenizer,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rt = V61DuodecetCompilerStudioRuntime(model=model, tokenizer=tokenizer)
    srv = create_v61_server(rt, host="127.0.0.1", port=0)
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
        chat_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Duodecet 12-expert SoA binary compiler"}], "max_tokens": 6})
        veto_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "eval('__import__(\"os\").system(\"id\")')"}]})
        cmp_res = _post("/v1/quantum/compile", {"x": 2_588_411})
        evo_res = _post("/v1/quantum/evolve", {"seed": 61})
        for i in range(16):
            _post("/v1/quantum/compile", {"x": 700 + i * 4099})
        health = _get("/v1/health")
    finally:
        srv.shutdown()
        srv.server_close()

    return {
        "rung": 321,
        "chat_ok": not chat_res.get("vetoed", True),
        "veto_ok": bool(veto_res.get("vetoed", False)),
        "u64_compile_verified": bool(cmp_res.get("u64_verified", False)),
        "evo_spacetime_reduction": evo_res["best"]["improvement"],
        "requests_served": health["requests_served"],
        "ledger": health["ledger"],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


class TestV61DuodecetCompilerStudioServer(unittest.TestCase):
    def test_live_http_compile_evolve_veto_and_apoptosis(self) -> None:
        tok = BPECodeTokenizer.load("models/neuromod-coder-neurogenic/bpe_tokenizer_v38.json")
        tr = GoldenJubileeUnifiedTransformer(
            vocab_size=tok.vocab_size, d_model=64, n_heads=4, d_latent=16,
            n_layers=2, n_routed_experts=12, top_k=2, n_mtp_heads=1, seed=61,
        )
        tel = run_v61_studio_self_test(tr, tok)
        self.assertTrue(tel["chat_ok"])
        self.assertTrue(tel["veto_ok"])
        self.assertTrue(tel["u64_compile_verified"])
        self.assertGreater(tel["evo_spacetime_reduction"], 0.35)
        self.assertLessEqual(tel["ledger"]["count"], MAX_LEDGER_ENTRIES)
        self.assertGreater(tel["ledger"]["evictions"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
