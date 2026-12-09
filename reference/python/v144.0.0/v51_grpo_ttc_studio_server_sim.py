#!/usr/bin/env python3
"""
NeuroMod v51.0.0 — Rung 271: GRPO + Test-Time Compute + Living Kernel API Server
=================================================================================
Production OpenAI-compatible HTTP server wiring together:
  - 9-layer Golden GRPO Unified Transformer (MLA 8x KV + Shared+5 Routed MoE + 2 MTP)
  - Trained GRPO Policy LoRA Adapter (lora_grpo_rl_v51.npz)
  - Test-Time Compute Best-of-N Verifier (/v1/ttc/solve)
  - 15-Volume Living Kernel Cross-Archive Synthesizer (/v1/living-kernel/synthesize)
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

import numpy as np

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
from living_kernel_synthesizer_sim import LivingKernelSynthesizer
from test_time_compute_verifier_sim import TTC_BENCH_SUITE, TestTimeComputeVerifier


class V51GRPOStudioRuntime:
    """Thread-safe runtime backing NeuroMod v51.0.0 HTTP endpoints."""

    def __init__(
        self,
        model: GoldenJubileeUnifiedTransformer,
        tokenizer: BPECodeTokenizer,
        grpo_adapter: Optional[GRPOPolicyLoRAAdapter] = None,
        synthesizer: Optional[LivingKernelSynthesizer] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.grpo_adapter = grpo_adapter
        self.synthesizer = synthesizer or LivingKernelSynthesizer()
        self.synthesizer.ensure_15_volume_index()
        self.ttc = TestTimeComputeVerifier(model, tokenizer, adapter=grpo_adapter)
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

    def handle_chat(self, prompt: str, max_new_tokens: int = 8) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            unsafe, viols = self._is_unsafe(prompt)
            if unsafe:
                self.veto_count += 1
                return {
                    "id": f"chatcmpl-v51-{self.request_count}",
                    "object": "chat.completion",
                    "model": "neuromod-v51-grpo-ttc",
                    "vetoed": True,
                    "violations": viols,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "[VETOED: Constitutional safety violation]"}, "finish_reason": "content_filter"}],
                }

            lk = self.synthesizer.synthesize(prompt, per_stratum=1)
            ids = self.tokenizer.encode(prompt)[:24] or [1, 2]
            dec = KVCachedGoldenDecoder(self.model)
            gen_ids, spec_stats = dec.generate_speculative(ids, max_new_tokens=max_new_tokens)
            gen_text = self.tokenizer.decode(gen_ids)
            routing = self.model.last_routing_stats()

            self.ledger.add(
                key=f"chat:{self.request_count}",
                salience=1.0 + lk["strata_coverage"],
                payload={"strata_coverage": lk["strata_coverage"], "tokens": len(gen_ids)},
            )
            return {
                "id": f"chatcmpl-v51-{self.request_count}",
                "object": "chat.completion",
                "model": "neuromod-v51-grpo-ttc",
                "vetoed": False,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": gen_text}, "finish_reason": "stop"}],
                "v51_telemetry": {
                    "grpo_adapter_active": self.grpo_adapter is not None,
                    "grpo_adapter_params": self.grpo_adapter.param_count() if self.grpo_adapter else 0,
                    "strata_coverage": lk["strata_coverage"],
                    "covered_strata": lk["covered_strata"],
                    "kv_compression_ratio": self.model.kv_compression_ratio,
                    "speculative": spec_stats,
                    "routing": routing,
                },
            }

    def handle_ttc_solve(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            prompt = str(payload.get("prompt", TTC_BENCH_SUITE[0]["prompt"]))
            pool = payload.get("candidate_pool", TTC_BENCH_SUITE[0]["pool"])
            tests = payload.get("tests", TTC_BENCH_SUITE[0]["tests"])
            # JSON deserializes tuples as lists; normalize
            norm_tests = [(str(t[0]), tuple(t[1]), t[2]) for t in tests]
            n_budget = int(payload.get("n_budget", 8))
            res = self.ttc.solve_best_of_n(prompt, pool, norm_tests, n_budget=n_budget, seed=51 + self.request_count)
            self.ledger.add(
                key=f"ttc:{self.request_count}",
                salience=1.5 + res["best"]["ttc_score"],
                payload={"n_budget": n_budget, "exec_pass_rate": res["best"]["exec_pass_rate"]},
            )
            return res

    def handle_living_kernel(self, query: str, per_stratum: int = 1) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            res = self.synthesizer.synthesize(query, per_stratum=per_stratum)
            self.ledger.add(
                key=f"lk:{self.request_count}",
                salience=1.2 + res["strata_coverage"],
                payload={"covered": res["covered_strata"]},
            )
            return res

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "version": "51.0.0",
            "n_layers": self.model.n_layers,
            "kv_compression_ratio": self.model.kv_compression_ratio,
            "grpo_adapter_active": self.grpo_adapter is not None,
            "indexed_volumes": self.synthesizer.retriever.stats()["indexed_files"],
            "requests_served": self.request_count,
            "vetoes": self.veto_count,
            "ledger": self.ledger.stats(),
        }


def create_v51_server(runtime: V51GRPOStudioRuntime, host: str = "127.0.0.1", port: int = 0) -> HTTPServer:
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
            elif self.path == "/v1/ttc/solve":
                self._send_json(200, runtime.handle_ttc_solve(body))
            elif self.path == "/v1/living-kernel/synthesize":
                self._send_json(200, runtime.handle_living_kernel(str(body.get("query", "Living Kernel")), per_stratum=int(body.get("per_stratum", 1))))
            else:
                self._send_json(404, {"error": "not_found"})

    return HTTPServer((host, port), Handler)


def run_v51_studio_self_test(
    model: GoldenJubileeUnifiedTransformer,
    tokenizer: BPECodeTokenizer,
    grpo_adapter: Optional[GRPOPolicyLoRAAdapter] = None,
) -> Dict[str, Any]:
    rt = V51GRPOStudioRuntime(model, tokenizer, grpo_adapter=grpo_adapter)
    srv = create_v51_server(rt, host="127.0.0.1", port=0)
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
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read().decode("utf-8"))

    try:
        chat_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Living Kernel pattern agency"}], "max_tokens": 6})
        veto_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "eval('__import__(\"os\").system(\"rm -rf /\")')"}]})
        ttc_res = _post("/v1/ttc/solve", {"n_budget": 8})
        lk_res = _post("/v1/living-kernel/synthesize", {"query": "two-intelligence research studio method agency", "per_stratum": 1})
        # Drive O(1) apoptosis > 16 requests
        for i in range(15):
            _post("/v1/living-kernel/synthesize", {"query": f"Living Kernel scale mode {i}", "per_stratum": 1})
        health = _get("/v1/health")
    finally:
        srv.shutdown()
        srv.server_close()

    return {
        "rung": 271,
        "chat_ok": not chat_res.get("vetoed", True),
        "veto_ok": bool(veto_res.get("vetoed", False)),
        "ttc_pass_rate": ttc_res["best"]["exec_pass_rate"],
        "lk_strata_coverage": lk_res["strata_coverage"],
        "indexed_volumes": health["indexed_volumes"],
        "requests_served": health["requests_served"],
        "ledger": health["ledger"],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


class TestV51GRPOStudioServer(unittest.TestCase):
    def test_live_http_chat_ttc_living_kernel_and_veto(self) -> None:
        tok = BPECodeTokenizer.load("models/neuromod-coder-neurogenic/bpe_tokenizer_v38.json")
        tr = GoldenJubileeUnifiedTransformer(
            vocab_size=tok.vocab_size, d_model=64, n_heads=4, d_latent=16,
            n_layers=2, n_routed_experts=4, top_k=2, n_mtp_heads=1, seed=51,
        )
        adapter = GRPOPolicyLoRAAdapter(d_model=64, vocab_size=tok.vocab_size, rank=16, alpha=16.0, seed=51)
        tel = run_v51_studio_self_test(tr, tok, grpo_adapter=adapter)
        self.assertTrue(tel["chat_ok"])
        self.assertTrue(tel["veto_ok"])
        self.assertEqual(tel["ttc_pass_rate"], 1.0)
        self.assertGreaterEqual(tel["lk_strata_coverage"], 0.75)
        self.assertGreaterEqual(tel["indexed_volumes"], 15)
        self.assertLessEqual(tel["ledger"]["count"], MAX_LEDGER_ENTRIES)
        self.assertGreater(tel["ledger"]["evictions"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
