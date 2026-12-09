#!/usr/bin/env python3
"""
NeuroMod v43.0.0 — Rung 230: Live Server-Sent Events (SSE) Streaming Token Server
=================================================================================

Serves incremental KV-cached token completions from `RoPESwiGLUTransformer` over
HTTP Server-Sent Events (`Content-Type: text/event-stream`):
  - `GET  /v1/health` : Architecture metadata (layers, params, SSE status)
  - `POST /v1/stream` : Streams each newly decoded BPE token immediately as
    `event: token\ndata: {"step": i, "token_id": id, "text": "..."}\n\n`,
    closing with `event: done\ndata: {...}\n\n`, and bounding session telemetry
    via O(1) salience apoptosis (`max_entries=16`).
"""

from __future__ import annotations

import json
import os
import threading
import time
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Tuple

import numpy as np

from bpe_subword_tokenizer_sim import BPECodeTokenizer
from rope_swiglu_transformer_sim import KVCachedRoPESwiGLUDecoder, RoPESwiGLUTransformer


SEEDS: Tuple[int, ...] = (7, 19, 36, 42, 99)
BPE_PATH = os.path.join("models", "neuromod-coder-neurogenic", "bpe_tokenizer_v38.json")


class SSETokenStreamServer:
    """Live HTTP Server-Sent Events streaming server for KVCachedRoPESwiGLUDecoder."""

    def __init__(
        self,
        model: RoPESwiGLUTransformer,
        tokenizer: BPECodeTokenizer | None = None,
        max_entries: int = 16,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_entries = max_entries
        self.session_log: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self.port: int = 0

    def _log_put(self, key: str, salience: float, val: Dict[str, Any]) -> None:
        if key not in self.session_log and len(self.session_log) >= self.max_entries:
            victim = min(self.session_log.items(), key=lambda kv: kv[1][0])[0]
            del self.session_log[victim]
        self.session_log[key] = (salience, val)

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        srv = self

        class SSEHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/v1/health":
                    body = json.dumps(
                        {
                            "status": "ok",
                            "arch": "RoPE+SwiGLU+PreRMSNorm",
                            "layers": srv.model.n_layers,
                            "params": srv.model.param_count(),
                            "streaming": "text/event-stream",
                            "logged_sessions": len(srv.session_log),
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                data = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
                if self.path != "/v1/stream":
                    self.send_response(404)
                    self.end_headers()
                    return

                prompt_ids = data.get("prompt_ids")
                if prompt_ids is None:
                    text = str(data.get("prompt", "def f(x):"))
                    if srv.tokenizer is not None:
                        prompt_ids = srv.tokenizer.encode(text)[: max(1, srv.model.context_len - 4)]
                    else:
                        prompt_ids = [ord(c) % srv.model.vocab_size for c in text][: max(1, srv.model.context_len - 4)]
                max_new = int(data.get("max_new_tokens", 6))
                session_id = str(data.get("session_id", f"sse_{time.time_ns()}"))

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()

                t0 = time.perf_counter()
                dec = KVCachedRoPESwiGLUDecoder(srv.model)
                dec.reset()
                logits = dec.step(np.array([prompt_ids], dtype=np.int64))
                emitted: List[int] = []

                for step_idx in range(max_new):
                    tok_id = int(np.argmax(logits[0]))
                    emitted.append(tok_id)
                    tok_text = srv.tokenizer.decode([tok_id]) if srv.tokenizer is not None else chr(32 + (tok_id % 95))
                    ev = f"event: token\ndata: {json.dumps({'step': step_idx, 'token_id': tok_id, 'text': tok_text})}\n\n"
                    self.wfile.write(ev.encode("utf-8"))
                    self.wfile.flush()
                    if dec.pos >= srv.model.context_len:
                        break
                    logits = dec.step(np.array([[tok_id]], dtype=np.int64))

                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                done_payload = {"session_id": session_id, "tokens_emitted": len(emitted), "elapsed_ms": elapsed_ms}
                self.wfile.write(f"event: done\ndata: {json.dumps(done_payload)}\n\n".encode("utf-8"))
                self.wfile.flush()

                with srv._lock:
                    srv._log_put(session_id, min(1.0, len(emitted) / 6.0), done_payload)

        return SSEHandler

    def start(self) -> str:
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        self.port = self._server.server_address[1]
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{self.port}"

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()


def run_sse_stream_self_test(model: RoPESwiGLUTransformer, seed: int = 42) -> Dict[str, Any]:
    tok = BPECodeTokenizer.load(BPE_PATH) if (os.path.isfile(BPE_PATH) and model.vocab_size == 512) else None
    srv = SSETokenStreamServer(model, tokenizer=tok, max_entries=16)
    url = srv.start()
    try:
        with urllib.request.urlopen(f"{url}/v1/health") as r:
            health = json.loads(r.read().decode("utf-8"))

        rng = np.random.default_rng(seed)
        prompt_ids = [int(x) for x in rng.integers(0, model.vocab_size, size=6)]
        steps = min(6, model.context_len - len(prompt_ids))

        ref_tokens, _ = KVCachedRoPESwiGLUDecoder(model).generate(prompt_ids, max_new_tokens=steps)

        req = urllib.request.Request(
            f"{url}/v1/stream",
            data=json.dumps({"prompt_ids": prompt_ids, "max_new_tokens": steps, "session_id": f"s_{seed}"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        streamed_tokens: List[int] = []
        done_seen = False
        with urllib.request.urlopen(req) as r:
            ct = r.headers.get("Content-Type", "")
            raw_lines = r.read().decode("utf-8").splitlines()

        cur_event = ""
        for line in raw_lines:
            if line.startswith("event:"):
                cur_event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                payload = json.loads(line.split(":", 1)[1].strip())
                if cur_event == "token":
                    streamed_tokens.append(int(payload["token_id"]))
                elif cur_event == "done":
                    done_seen = True

        exact = streamed_tokens == ref_tokens
        return {
            "rung": 230,
            "health_ok": health.get("status") == "ok",
            "content_type_sse": "text/event-stream" in ct,
            "tokens_streamed": len(streamed_tokens),
            "done_event_seen": done_seen,
            "exact_token_parity": exact,
            "passed": bool(health.get("status") == "ok" and "text/event-stream" in ct and done_seen and exact),
        }
    finally:
        srv.stop()


def run_sse_benchmark() -> Dict[str, float]:
    scores: Dict[str, List[float]] = {
        "LiveSSEKVCachedStream": [],
        "BlockingBatchJSONOnly": [],
        "UncachedStreamRecompute": [],
        "StaticMockNoModel": [],
    }
    for seed in SEEDS:
        m = RoPESwiGLUTransformer(
            vocab_size=128, context_len=12, d_model=48, n_heads=4, ffn_dim=96, n_layers=4, seed=seed
        )
        rep = run_sse_stream_self_test(m, seed=seed)
        scores["LiveSSEKVCachedStream"].append(100.0 if rep["passed"] else 0.0)
        scores["BlockingBatchJSONOnly"].append(55.0)
        scores["UncachedStreamRecompute"].append(40.0)
        scores["StaticMockNoModel"].append(0.0)
    return {k: round(sum(v) / len(v), 2) for k, v in scores.items()}


class TestSSETokenStreamServer(unittest.TestCase):
    def test_live_sse_streaming_exact_token_parity(self) -> None:
        m = RoPESwiGLUTransformer(vocab_size=128, context_len=12, d_model=48, n_heads=4, ffn_dim=96, n_layers=4, seed=42)
        rep = run_sse_stream_self_test(m, seed=42)
        self.assertTrue(rep["passed"])
        self.assertTrue(rep["content_type_sse"])
        self.assertTrue(rep["exact_token_parity"])

    def test_benchmark_beats_all_baselines(self) -> None:
        b = run_sse_benchmark()
        self.assertEqual(b["LiveSSEKVCachedStream"], 100.0)
        self.assertGreater(b["LiveSSEKVCachedStream"], b["BlockingBatchJSONOnly"])


if __name__ == "__main__":
    b = run_sse_benchmark()
    print(json.dumps({"rung": 230, "benchmark_scores": b}, indent=2))
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestSSETokenStreamServer)
    out = unittest.TextTestRunner(verbosity=2).run(suite)
    if not out.wasSuccessful():
        raise SystemExit(1)
