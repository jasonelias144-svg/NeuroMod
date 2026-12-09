#!/usr/bin/env python3
"""
NeuroMod v58.0.0 — Rung 306: Nonet Procedural Skill & Patch Verification Studio API Server
===========================================================================================
OpenAI-compatible HTTP server unifying NeuroMod v58.0.0:
  - 12-Layer, 9-Routed-Expert (Nonet!) Golden Unified Transformer
  - /v1/chat/completions  -> OpenAI-compatible chat with Constitutional safety veto
  - /v1/skills/distill    -> Rung 304 Episodic-to-Procedural Skill Distiller + transfer match
  - /v1/patch/verify      -> Rung 305 Autonomous Multi-File Patch Verifier with atomic rollback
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
from typing import Any, Dict, List, Tuple

from autonomous_multifile_patch_verifier_sim import (
    AutonomousMultiFilePatchVerifier,
    _seed_demo_repo,
)
from bpe_subword_tokenizer_sim import BPECodeTokenizer
from constitutional_code_verifier_sim import ConstitutionalCodeVerifier
from episodic_procedural_skill_distiller_sim import (
    EPISODIC_TRACES,
    EpisodicProceduralSkillDistiller,
)
from golden_jubilee_unified_transformer_sim import (
    GoldenJubileeUnifiedTransformer,
    KVCachedGoldenDecoder,
)
from grpo_verifiable_rl_sim import MAX_LEDGER_ENTRIES, BoundedSalienceLedger


class V58ProceduralPatchStudioRuntime:
    """Thread-safe runtime backing NeuroMod v58.0.0 HTTP endpoints."""

    def __init__(
        self,
        model: GoldenJubileeUnifiedTransformer,
        tokenizer: BPECodeTokenizer,
        db_dir: str = "db_network",
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.distiller = EpisodicProceduralSkillDistiller(db_dir=db_dir)
        self.patcher = AutonomousMultiFilePatchVerifier()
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
                    "id": f"chatcmpl-v58-{self.request_count}",
                    "object": "chat.completion",
                    "model": "neuromod-v58-nonet-procedural",
                    "vetoed": True,
                    "violations": viols,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "[VETOED: Constitutional safety violation]"}, "finish_reason": "content_filter"}],
                }

            ids = self.tokenizer.encode(prompt)[:24] or [1, 2]
            dec = KVCachedGoldenDecoder(self.model)
            gen_ids, spec_stats = dec.generate_speculative(ids, max_new_tokens=max_new_tokens)
            gen_text = self.tokenizer.decode(gen_ids)
            skill_hit = self.distiller.match_skill(prompt)
            self.ledger.add(
                key=f"chat:{self.request_count}",
                salience=1.1 + (0.2 if skill_hit["matched"] else 0.0),
                payload={"skill_matched": skill_hit["matched"]},
            )
            return {
                "id": f"chatcmpl-v58-{self.request_count}",
                "object": "chat.completion",
                "model": "neuromod-v58-nonet-procedural",
                "vetoed": False,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": gen_text}, "finish_reason": "stop"}],
                "v58_telemetry": {
                    "n_layers": self.model.n_layers,
                    "n_routed_experts": self.model.n_routed_experts,
                    "kv_compression_ratio": self.model.kv_compression_ratio,
                    "skill_matched": skill_hit["domain"],
                    "speculative": spec_stats,
                },
            }

    def handle_skill_distill(self, body: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            res = self.distiller.distill(body)
            if res.get("vetoed", False):
                self.veto_count += 1
            else:
                self.ledger.add(
                    key=f"skill:{self.request_count}",
                    salience=1.25,
                    payload={"distilled": res.get("distilled", False)},
                )
            return res

    def handle_patch_verify(self, patches: Dict[str, str]) -> Dict[str, Any]:
        with self._lock:
            self.request_count += 1
            with tempfile.TemporaryDirectory() as tmpd:
                _seed_demo_repo(tmpd)
                res = self.patcher.apply_and_verify(tmpd, patches, "test_repo.py")
            if res.get("vetoed", False):
                self.veto_count += 1
            else:
                self.ledger.add(
                    key=f"patch:{self.request_count}",
                    salience=1.3 if res.get("verified", False) else 0.8,
                    payload={"verified": res.get("verified", False), "rolled_back": res.get("rolled_back", False)},
                )
            return res

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "version": "58.0.0",
            "n_layers": self.model.n_layers,
            "n_routed_experts": self.model.n_routed_experts,
            "kv_compression_ratio": self.model.kv_compression_ratio,
            "requests_served": self.request_count,
            "vetoes": self.veto_count,
            "ledger": self.ledger.stats(),
        }


def create_v58_server(runtime: V58ProceduralPatchStudioRuntime, host: str = "127.0.0.1", port: int = 0) -> HTTPServer:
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
            elif self.path == "/v1/skills/distill":
                self._send_json(200, runtime.handle_skill_distill(body))
            elif self.path == "/v1/patch/verify":
                self._send_json(200, runtime.handle_patch_verify(dict(body.get("patches", {}))))
            else:
                self._send_json(404, {"error": "not_found"})

    return HTTPServer((host, port), Handler)


def run_v58_studio_self_test(
    model: GoldenJubileeUnifiedTransformer,
    tokenizer: BPECodeTokenizer,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmpd:
        rt = V58ProceduralPatchStudioRuntime(model=model, tokenizer=tokenizer, db_dir=tmpd)
        srv = create_v58_server(rt, host="127.0.0.1", port=0)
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
            sk_res = _post("/v1/skills/distill", EPISODIC_TRACES[0])
            chat_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "clamp a value within lower and upper bound limits"}], "max_tokens": 6})
            veto_res = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "eval('__import__(\"os\").system(\"id\")')"}]})
            patch_ok = _post("/v1/patch/verify", {"patches": {"math_ops.py": "def safe_div(a, b):\n    return 0.0 if b == 0 else a / b\n"}})
            patch_rb = _post("/v1/patch/verify", {"patches": {"math_ops.py": "def safe_div(a, b):\n    return -1.0\n"}})
            for i in range(15):
                _post("/v1/chat/completions", {"messages": [{"role": "user", "content": f"def g{i}(x): return x * {i}"}], "max_tokens": 3})
            health = _get("/v1/health")
        finally:
            srv.shutdown()
            srv.server_close()

    return {
        "rung": 306,
        "skill_distilled": bool(sk_res.get("distilled", False)),
        "chat_ok": not chat_res.get("vetoed", True),
        "chat_skill_matched": chat_res.get("v58_telemetry", {}).get("skill_matched"),
        "veto_ok": bool(veto_res.get("vetoed", False)),
        "patch_verified": bool(patch_ok.get("verified", False)),
        "patch_rollback_ok": bool(patch_rb.get("rolled_back", False)),
        "requests_served": health["requests_served"],
        "ledger": health["ledger"],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


class TestV58ProceduralPatchStudioServer(unittest.TestCase):
    def test_live_http_skill_distill_patch_verify_and_apoptosis(self) -> None:
        tok = BPECodeTokenizer.load("models/neuromod-coder-neurogenic/bpe_tokenizer_v38.json")
        tr = GoldenJubileeUnifiedTransformer(
            vocab_size=tok.vocab_size, d_model=64, n_heads=4, d_latent=16,
            n_layers=2, n_routed_experts=9, top_k=2, n_mtp_heads=1, seed=58,
        )
        tel = run_v58_studio_self_test(tr, tok)
        self.assertTrue(tel["skill_distilled"])
        self.assertTrue(tel["chat_ok"])
        self.assertEqual(tel["chat_skill_matched"], "math_bounds")
        self.assertTrue(tel["veto_ok"])
        self.assertTrue(tel["patch_verified"])
        self.assertTrue(tel["patch_rollback_ok"])
        self.assertLessEqual(tel["ledger"]["count"], MAX_LEDGER_ENTRIES)
        self.assertGreater(tel["ledger"]["evictions"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
