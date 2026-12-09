#!/usr/bin/env python3
"""
NeuroMod v60.0.0 — Rung 316: Diamond Jubilee 60th Release Unified Quantum Studio API Server
============================================================================================
OpenAI-compatible HTTP server unifying all three Google Quantum AI Competition benchmarks
alongside NeuroMod's 12-Layer, 11-Routed-Expert (Undecet!) Golden Unified Transformer:
  - /v1/chat/completions     -> OpenAI-compatible chat with Constitutional safety veto
  - /v1/quantum/verify       -> Benchmark I (1/sqrt(x) Kickmix + Clopper-Pearson verifier)
  - /v1/quantum/dqi/decode   -> Benchmark II (GF(2^12) Reed-Solomon DQI decoder + MBUC sign)
  - /v1/quantum/dfthc/opt    -> Benchmark III (FeMo-co DFTHC SOSSA batched QROM optimizer)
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
from dfthc_sossa_block_encoding_opt_sim import DFTHCSOSSAOptimizer
from dqi_reed_solomon_gf2_12_decoder_sim import (
    mbuc_phase_sign,
    rs_decode_gf2_12,
    rs_syndrome,
)
from golden_jubilee_unified_transformer_sim import (
    GoldenJubileeUnifiedTransformer,
    KVCachedGoldenDecoder,
)
from grpo_verifiable_rl_sim import MAX_LEDGER_ENTRIES, BoundedSalienceLedger
from kickmix_verifier_oracle_sim import (
    clopper_pearson_zero_failure_bound,
    inv_sqrt_newton_raphson,
)


class V60DiamondJubileeStudioRuntime:
    """Thread-safe runtime backing NeuroMod v60.0.0 Diamond Jubilee HTTP endpoints."""

    def __init__(
        self,
        model: GoldenJubileeUnifiedTransformer,
        tokenizer: BPECodeTokenizer,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.dfthc = DFTHCSOSSAOptimizer()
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
                    "id": f"chatcmpl-v60-{self.request_count}",
                    "object": "chat.completion",
                    "model": "neuromod-v60-diamond-jubilee",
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
                "id": f"chatcmpl-v60-{self.request_count}",
                "object": "chat.completion",
                "model": "neuromod-v60-diamond-jubilee",
                "vetoed": False,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": gen_text}, "finish_reason": "stop"}],
                "v60_telemetry": {
                    "n_layers": self.model.n_layers,
                    "n_routed_experts": self.model.n_routed_experts,
                    "kv_compression_ratio": self.model.kv_compression_ratio,
                    "speculative": spec_stats,
                },
            }

    def handle_b1_verify(self, x: int, n_shots: int = 10240) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            y1, s, rel_err = inv_sqrt_newton_raphson(max(1, x))
            ok = rel_err < (2.0 ** -24)
            self.ledger.add(key=f"b1:{self.request_count}", salience=1.25 if ok else 0.7, payload={"ok": ok})
            return {
                "benchmark": "I_inv_sqrt",
                "x": x,
                "inv_sqrt_est": y1,
                "pair_shifts": s,
                "rel_err": rel_err,
                "within_2e_24": ok,
                "clopper_pearson_eps_plus": round(clopper_pearson_zero_failure_bound(n_shots), 6),
            }

    def handle_b2_dqi_decode(self, errors: Dict[int, int], meas_record: Dict[int, int]) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            syn = rs_syndrome(errors, n_syndromes=12)
            dec = rs_decode_gf2_12(syn)
            sign_true = mbuc_phase_sign(errors, meas_record)
            sign_dec = mbuc_phase_sign(dec, meas_record)
            exact = (dec == errors) and (sign_true == sign_dec)
            self.ledger.add(key=f"b2:{self.request_count}", salience=1.35 if exact else 0.6, payload={"exact": exact})
            return {
                "benchmark": "II_dqi_gf2_12",
                "exact_recovery": exact,
                "mbuc_sign": sign_dec,
                "recovered_count": len(dec),
            }

    def handle_b3_dfthc_opt(self, seed: int = 60) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            res = self.dfthc.optimize(seed=seed)
            self.ledger.add(
                key=f"b3:{self.request_count}",
                salience=1.4 + res["reduction_vs_streamed_J1"],
                payload={"best_J": res["best"]["J"], "best_beta": res["best"]["beta_rot"]},
            )
            return {
                "benchmark": "III_dfthc_sossa",
                "best": res["best"],
                "reduction_vs_streamed_J1": res["reduction_vs_streamed_J1"],
                "tree_norm_err": res["tree_norm_err"],
            }

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "version": "60.0.0",
            "milestone": "Diamond Jubilee 60th Release",
            "n_layers": self.model.n_layers,
            "n_routed_experts": self.model.n_routed_experts,
            "kv_compression_ratio": self.model.kv_compression_ratio,
            "requests_served": self.request_count,
            "vetoes": self.veto_count,
            "ledger": self.ledger.stats(),
        }


def create_v60_server(runtime: V60DiamondJubileeStudioRuntime, host: str = "127.0.0.1", port: int = 0) -> HTTPServer:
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
                prompt = msgs[-1]["content"] if msgs else str(body.get("prompt", "diamond jubilee"))
                self._send_json(200, runtime.handle_chat(prompt, max_new_tokens=int(body.get("max_tokens", 6))))
            elif self.path == "/v1/quantum/verify":
                self._send_json(200, runtime.handle_b1_verify(int(body.get("x", 2_588_411)), int(body.get("n_shots", 10240))))
            elif self.path == "/v1/quantum/dqi/decode":
                errs = {int(k): int(v) for k, v in body.get("errors", {"10": 123, "500": 999}).items()}
                crec = {int(k): int(v) for k, v in body.get("meas_record", {"10": 45, "500": 77}).items()}
                self._send_json(200, runtime.handle_b2_dqi_decode(errs, crec))
            elif self.path == "/v1/quantum/dfthc/opt":
                self._send_json(200, runtime.handle_b3_dfthc_opt(int(body.get("seed", 60))))
            else:
                self._send_json(404, {"error": "not_found"})

    return HTTPServer((host, port), Handler)


def run_v60_studio_self_test(
    model: GoldenJubileeUnifiedTransformer,
    tokenizer: BPECodeTokenizer,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rt = V60DiamondJubileeStudioRuntime(model=model, tokenizer=tokenizer)
    srv = create_v60_server(rt, host="127.0.0.1", port=0)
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
        chat_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Diamond Jubilee 60th release quantum compilation"}], "max_tokens": 6})
        veto_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "eval('__import__(\"os\").system(\"id\")')"}]})
        b1_res = _post("/v1/quantum/verify", {"x": 2_588_411, "n_shots": 10240})
        b2_res = _post("/v1/quantum/dqi/decode", {"errors": {"17": 513, "1024": 2718, "3999": 4001}, "meas_record": {"17": 88, "1024": 1023, "3999": 7}})
        b3_res = _post("/v1/quantum/dfthc/opt", {"seed": 60})
        for i in range(15):
            _post("/v1/quantum/verify", {"x": 500 + i * 3571, "n_shots": 10240})
        health = _get("/v1/health")
    finally:
        srv.shutdown()
        srv.server_close()

    return {
        "rung": 316,
        "chat_ok": not chat_res.get("vetoed", True),
        "veto_ok": bool(veto_res.get("vetoed", False)),
        "b1_verify_ok": bool(b1_res.get("within_2e_24", False)),
        "b2_dqi_exact": bool(b2_res.get("exact_recovery", False)),
        "b3_dfthc_reduction": b3_res["reduction_vs_streamed_J1"],
        "requests_served": health["requests_served"],
        "ledger": health["ledger"],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


class TestV60DiamondJubileeStudioServer(unittest.TestCase):
    def test_live_http_all_three_quantum_benchmarks_and_apoptosis(self) -> None:
        tok = BPECodeTokenizer.load("models/neuromod-coder-neurogenic/bpe_tokenizer_v38.json")
        tr = GoldenJubileeUnifiedTransformer(
            vocab_size=tok.vocab_size, d_model=64, n_heads=4, d_latent=16,
            n_layers=2, n_routed_experts=11, top_k=2, n_mtp_heads=1, seed=60,
        )
        tel = run_v60_studio_self_test(tr, tok)
        self.assertTrue(tel["chat_ok"])
        self.assertTrue(tel["veto_ok"])
        self.assertTrue(tel["b1_verify_ok"])
        self.assertTrue(tel["b2_dqi_exact"])
        self.assertGreater(tel["b3_dfthc_reduction"], 0.45)
        self.assertLessEqual(tel["ledger"]["count"], MAX_LEDGER_ENTRIES)
        self.assertGreater(tel["ledger"]["evictions"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
