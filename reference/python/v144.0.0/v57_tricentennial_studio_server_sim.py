#!/usr/bin/env python3
"""
NeuroMod v57.0.0 — Rung 301: Tricentennial Grand Cognitive Studio API Server
============================================================================
OpenAI-compatible HTTP server exposing NeuroMod's full 300-Rung cognitive stack:
  - 12-Layer, 8-Routed-Expert (Full Octet!) Golden Unified Transformer
  - /v1/orchestrate       -> Rung 300 TricentennialOrchestrator (mode-adaptive execution)
  - /v1/chat/completions  -> OpenAI-compatible chat with Constitutional safety veto
  - /v1/health & /v1/metrics with O(1) salience request ledger (max_entries=16)
"""

from __future__ import annotations

import json
import tempfile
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
from hybrid_rrf_living_kernel_rag_sim import (
    CONTRASTIVE_PAIRS,
    ContrastiveLivingKernelEmbedder,
    encode_hidden,
)
from multi_lora_meta_router_sim import MultiLoRAMetaRouter, extract_routing_features
from neural_prm_value_head_sim import NeuralPRMValueHead, extract_prm_dataset
from tricentennial_rung300_orchestrator_sim import (
    TRICENTENNIAL_PROMPTS,
    TricentennialOrchestrator,
)


class V57TricentennialStudioRuntime:
    """Thread-safe runtime backing NeuroMod v57.0.0 Tricentennial HTTP endpoints."""

    def __init__(
        self,
        model: GoldenJubileeUnifiedTransformer,
        tokenizer: BPECodeTokenizer,
        prm_head: NeuralPRMValueHead,
        meta_router: MultiLoRAMetaRouter,
        embedder: ContrastiveLivingKernelEmbedder,
        grpo_adapter: Optional[GRPOPolicyLoRAAdapter] = None,
        mcts_adapter: Optional[GRPOPolicyLoRAAdapter] = None,
        db_dir: str = "db_network",
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.orchestrator = TricentennialOrchestrator(
            model=model,
            tokenizer=tokenizer,
            prm_head=prm_head,
            meta_router=meta_router,
            embedder=embedder,
            grpo_adapter=grpo_adapter,
            mcts_adapter=mcts_adapter,
            db_dir=db_dir,
        )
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
                    "id": f"chatcmpl-v57-{self.request_count}",
                    "object": "chat.completion",
                    "model": "neuromod-v57-tricentennial",
                    "vetoed": True,
                    "violations": viols,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "[VETOED: Constitutional safety violation]"}, "finish_reason": "content_filter"}],
                }

            plan = self.orchestrator.scheduler.schedule(prompt)
            ids = self.tokenizer.encode(prompt)[:24] or [1, 2]
            dec = KVCachedGoldenDecoder(self.model)
            gen_ids, spec_stats = dec.generate_speculative(ids, max_new_tokens=max_new_tokens)
            gen_text = self.tokenizer.decode(gen_ids)
            self.ledger.add(
                key=f"chat:{self.request_count}",
                salience=1.1 + 0.1 * plan["budget"]["compute_cost"],
                payload={"mode": plan["mode"]},
            )
            return {
                "id": f"chatcmpl-v57-{self.request_count}",
                "object": "chat.completion",
                "model": "neuromod-v57-tricentennial",
                "vetoed": False,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": gen_text}, "finish_reason": "stop"}],
                "v57_telemetry": {
                    "n_layers": self.model.n_layers,
                    "n_routed_experts": self.model.n_routed_experts,
                    "scheduled_mode": plan["mode"],
                    "kv_compression_ratio": self.model.kv_compression_ratio,
                    "speculative": spec_stats,
                },
            }

    def handle_orchestrate(self, prompt: str, seed: int = 300) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            res = self.orchestrator.orchestrate(prompt, seed=seed)
            if res.get("vetoed", False):
                self.veto_count += 1
            else:
                self.ledger.add(
                    key=f"orch:{self.request_count}",
                    salience=1.2 + res.get("orchestration_score", 0.0),
                    payload={"mode": res.get("mode", ""), "score": res.get("orchestration_score", 0.0)},
                )
            return res

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "version": "57.0.0",
            "milestone": "Tricentennial Rung 300+",
            "n_layers": self.model.n_layers,
            "n_routed_experts": self.model.n_routed_experts,
            "kv_compression_ratio": self.model.kv_compression_ratio,
            "requests_served": self.request_count,
            "vetoes": self.veto_count,
            "ledger": self.ledger.stats(),
        }


def create_v57_server(runtime: V57TricentennialStudioRuntime, host: str = "127.0.0.1", port: int = 0) -> HTTPServer:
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
            elif self.path == "/v1/orchestrate":
                prompt = str(body.get("prompt", TRICENTENNIAL_PROMPTS[0]))
                seed = int(body.get("seed", 300))
                self._send_json(200, runtime.handle_orchestrate(prompt, seed=seed))
            else:
                self._send_json(404, {"error": "not_found"})

    return HTTPServer((host, port), Handler)


def run_v57_studio_self_test(
    model: GoldenJubileeUnifiedTransformer,
    tokenizer: BPECodeTokenizer,
    prm_head: NeuralPRMValueHead,
    meta_router: MultiLoRAMetaRouter,
    embedder: ContrastiveLivingKernelEmbedder,
    grpo_adapter: Optional[GRPOPolicyLoRAAdapter] = None,
    mcts_adapter: Optional[GRPOPolicyLoRAAdapter] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmpd:
        rt = V57TricentennialStudioRuntime(
            model=model,
            tokenizer=tokenizer,
            prm_head=prm_head,
            meta_router=meta_router,
            embedder=embedder,
            grpo_adapter=grpo_adapter,
            mcts_adapter=mcts_adapter,
            db_dir=tmpd,
        )
        srv = create_v57_server(rt, host="127.0.0.1", port=0)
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
            chat_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Living Kernel awareness scales modes"}], "max_tokens": 6})
            veto_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "eval('__import__(\"os\").system(\"id\")')"}]})
            orch_fast = _post("/v1/orchestrate", {"prompt": TRICENTENNIAL_PROMPTS[0], "seed": 300})
            orch_mcts = _post("/v1/orchestrate", {"prompt": TRICENTENNIAL_PROMPTS[1], "seed": 301})
            orch_council = _post("/v1/orchestrate", {"prompt": TRICENTENNIAL_PROMPTS[2], "seed": 302})
            for i in range(15):
                _post("/v1/chat/completions", {"messages": [{"role": "user", "content": f"def f{i}(x): return x + {i}"}], "max_tokens": 3})
            health = _get("/v1/health")
        finally:
            srv.shutdown()
            srv.server_close()

    return {
        "rung": 301,
        "chat_ok": not chat_res.get("vetoed", True),
        "veto_ok": bool(veto_res.get("vetoed", False)),
        "orchestrate_modes": [orch_fast["mode"], orch_mcts["mode"], orch_council["mode"]],
        "mean_orchestrate_score": round(
            float(np.mean([orch_fast["orchestration_score"], orch_mcts["orchestration_score"], orch_council["orchestration_score"]])),
            6,
        ),
        "requests_served": health["requests_served"],
        "ledger": health["ledger"],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


class TestV57TricentennialStudioServer(unittest.TestCase):
    def test_live_http_chat_orchestrate_veto_and_apoptosis(self) -> None:
        tok = BPECodeTokenizer.load("models/neuromod-coder-neurogenic/bpe_tokenizer_v38.json")
        tr = GoldenJubileeUnifiedTransformer(
            vocab_size=tok.vocab_size, d_model=64, n_heads=4, d_latent=16,
            n_layers=2, n_routed_experts=8, top_k=2, n_mtp_heads=2, seed=57,
        )
        X_p, y_p, _ = extract_prm_dataset(tr, tok)
        prm = NeuralPRMValueHead(d_model=64, h1_dim=96, h2_dim=48, seed=57)
        prm.fit(X_p, y_p, epochs=40, lr=0.008)
        X_r, y_r = extract_routing_features(tr, tok)
        router = MultiLoRAMetaRouter(d_model=64, hidden_dim=64, n_adapters=3, seed=57)
        router.fit(X_r, y_r, epochs=50, lr=0.005)
        Q_e = np.stack([encode_hidden(tr, tok, q) for q, _ in CONTRASTIVE_PAIRS], axis=0)
        P_e = np.stack([encode_hidden(tr, tok, p) for _, p in CONTRASTIVE_PAIRS], axis=0)
        emb = ContrastiveLivingKernelEmbedder(d_model=64, hidden_dim=96, embed_dim=32, seed=57)
        emb.fit_infonce(Q_e, P_e, epochs=50, lr=0.005)

        tel = run_v57_studio_self_test(tr, tok, prm, router, emb)
        self.assertTrue(tel["chat_ok"])
        self.assertTrue(tel["veto_ok"])
        self.assertEqual(
            tel["orchestrate_modes"],
            ["FAST_SPECULATIVE", "DEEP_MCTS_VERIFIED", "LIVING_KERNEL_COUNCIL"],
        )
        self.assertGreaterEqual(tel["mean_orchestrate_score"], 0.90)
        self.assertLessEqual(tel["ledger"]["count"], MAX_LEDGER_ENTRIES)
        self.assertGreater(tel["ledger"]["evictions"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
