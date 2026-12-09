#!/usr/bin/env python3
"""
NeuroMod v62.0.0 — Rung 326: 50M+ Milestone Bit-Packed Kickmix & Neural QEC Studio API Server
==============================================================================================
OpenAI-compatible HTTP server unifying NeuroMod v62.0.0 (50M+ Combined Parameter Milestone):
  - 12-Layer, 13-Routed-Expert (Tredecet! 3.76x sparsity) Golden Unified Transformer
  - /v1/chat/completions   -> OpenAI-compatible chat with Constitutional safety veto
  - /v1/quantum/bitpack    -> Rung 324 64-Way Bit-Packed Kickmix simulator + scalar parity
  - /v1/quantum/qec/decode -> Rung 325 Real-Time Neural Surface-Code QEC decoder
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

from bitpacked_64way_kickmix_sim import _build_ripple_and_circuit
from bpe_subword_tokenizer_sim import BPECodeTokenizer
from constitutional_code_verifier_sim import ConstitutionalCodeVerifier
from golden_jubilee_unified_transformer_sim import (
    GoldenJubileeUnifiedTransformer,
    KVCachedGoldenDecoder,
)
from grpo_verifiable_rl_sim import MAX_LEDGER_ENTRIES, BoundedSalienceLedger
from neural_surface_code_qec_decoder_sim import (
    NeuralSurfaceCodeDecoder,
    sample_surface_code_dataset,
)


class V62BitPackedQECStudioRuntime:
    """Thread-safe runtime backing NeuroMod v62.0.0 50M+ Milestone HTTP endpoints."""

    def __init__(
        self,
        model: GoldenJubileeUnifiedTransformer,
        tokenizer: BPECodeTokenizer,
        qec_decoder: NeuralSurfaceCodeDecoder,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.qec = qec_decoder
        self.bp_sim = _build_ripple_and_circuit()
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
                    "id": f"chatcmpl-v62-{self.request_count}",
                    "object": "chat.completion",
                    "model": "neuromod-v62-50m-milestone",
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
                "id": f"chatcmpl-v62-{self.request_count}",
                "object": "chat.completion",
                "model": "neuromod-v62-50m-milestone",
                "vetoed": False,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": gen_text}, "finish_reason": "stop"}],
                "v62_telemetry": {
                    "n_layers": self.model.n_layers,
                    "n_routed_experts": self.model.n_routed_experts,
                    "kv_compression_ratio": self.model.kv_compression_ratio,
                    "speculative": spec_stats,
                },
            }

    def handle_bitpack(self, seed: int = 62) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            rng = np.random.default_rng(seed)
            init_w = [
                int(rng.integers(0, 1 << 63, dtype=np.uint64)) | (int(rng.integers(0, 2)) << 63)
                for _ in range(4)
            ] + [0, 0]
            pw, ps = self.bp_sim.run_64_bitpacked(init_w, seed=seed)
            sw, ss = self.bp_sim.run_64_scalar(init_w, seed=seed)
            exact = (pw == sw) and (ps == ss) and (pw[4] == 0) and (pw[5] == 0)
            self.ledger.add(key=f"bp:{self.request_count}", salience=1.3 if exact else 0.5, payload={"exact": exact})
            return {"trajectories": 64, "bit_exact_parity": exact, "ancilla_clean": (pw[4] == 0 and pw[5] == 0)}

    def handle_qec_decode(self, syndrome: List[float]) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            arr = np.array(syndrome[:24], dtype=np.float32).reshape(1, -1)
            if arr.shape[1] < 24:
                arr = np.pad(arr, ((0, 0), (0, 24 - arr.shape[1])))
            prob = float(self.qec.forward(arr)[0])
            flip = prob >= 0.5
            self.ledger.add(key=f"qec:{self.request_count}", salience=1.25, payload={"prob": round(prob, 4)})
            return {"logical_flip_prob": round(prob, 6), "predicted_logical_flip": flip}

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "version": "62.0.0",
            "milestone": "50M+ Combined Trained Neural Parameters",
            "n_layers": self.model.n_layers,
            "n_routed_experts": self.model.n_routed_experts,
            "kv_compression_ratio": self.model.kv_compression_ratio,
            "requests_served": self.request_count,
            "vetoes": self.veto_count,
            "ledger": self.ledger.stats(),
        }


def create_v62_server(runtime: V62BitPackedQECStudioRuntime, host: str = "127.0.0.1", port: int = 0) -> HTTPServer:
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
                prompt = msgs[-1]["content"] if msgs else str(body.get("prompt", "50m milestone"))
                self._send_json(200, runtime.handle_chat(prompt, max_new_tokens=int(body.get("max_tokens", 6))))
            elif self.path == "/v1/quantum/bitpack":
                self._send_json(200, runtime.handle_bitpack(int(body.get("seed", 62))))
            elif self.path == "/v1/quantum/qec/decode":
                self._send_json(200, runtime.handle_qec_decode(list(body.get("syndrome", [0.0] * 24))))
            else:
                self._send_json(404, {"error": "not_found"})

    return HTTPServer((host, port), Handler)


def run_v62_studio_self_test(
    model: GoldenJubileeUnifiedTransformer,
    tokenizer: BPECodeTokenizer,
    qec_decoder: NeuralSurfaceCodeDecoder,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rt = V62BitPackedQECStudioRuntime(model=model, tokenizer=tokenizer, qec_decoder=qec_decoder)
    srv = create_v62_server(rt, host="127.0.0.1", port=0)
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
        chat_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "NeuroMod 50M milestone neural QEC"}], "max_tokens": 6})
        veto_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "eval('__import__(\"os\").system(\"id\")')"}]})
        bp_res = _post("/v1/quantum/bitpack", {"seed": 62})
        qec_res = _post("/v1/quantum/qec/decode", {"syndrome": [0.0] * 24})
        for i in range(16):
            _post("/v1/quantum/bitpack", {"seed": 100 + i})
        health = _get("/v1/health")
    finally:
        srv.shutdown()
        srv.server_close()

    return {
        "rung": 326,
        "chat_ok": not chat_res.get("vetoed", True),
        "veto_ok": bool(veto_res.get("vetoed", False)),
        "bitpack_exact": bool(bp_res.get("bit_exact_parity", False)),
        "qec_zero_syndrome_no_flip": not bool(qec_res.get("predicted_logical_flip", True)),
        "requests_served": health["requests_served"],
        "ledger": health["ledger"],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


class TestV62BitPackedQECStudioServer(unittest.TestCase):
    def test_live_http_bitpack_qec_veto_and_apoptosis(self) -> None:
        tok = BPECodeTokenizer.load("models/neuromod-coder-neurogenic/bpe_tokenizer_v38.json")
        tr = GoldenJubileeUnifiedTransformer(
            vocab_size=tok.vocab_size, d_model=64, n_heads=4, d_latent=16,
            n_layers=2, n_routed_experts=13, top_k=2, n_mtp_heads=1, seed=62,
        )
        X_tr, y_tr = sample_surface_code_dataset(n_samples=600, seed=62)
        qec = NeuralSurfaceCodeDecoder(in_dim=24, h1=256, h2=112, seed=62)
        qec.fit(X_tr, y_tr, epochs=30, lr=0.005)
        tel = run_v62_studio_self_test(tr, tok, qec)
        self.assertTrue(tel["chat_ok"])
        self.assertTrue(tel["veto_ok"])
        self.assertTrue(tel["bitpack_exact"])
        self.assertTrue(tel["qec_zero_syndrome_no_flip"])
        self.assertLessEqual(tel["ledger"]["count"], MAX_LEDGER_ENTRIES)
        self.assertGreater(tel["ledger"]["evictions"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
