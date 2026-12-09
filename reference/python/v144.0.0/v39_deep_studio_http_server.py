#!/usr/bin/env python3
"""
NeuroMod v39.0.0 — Rung 211: Live Deep Transformer & Council Web Coding Studio
==============================================================================

Zero-dependency localhost HTTP studio (`ThreadingHTTPServer`) unifying:
  - `GET /`                            : Interactive Dual-Core Studio UI
  - `GET /api/v39/status`              : Live Dual-Core metrics (3-Layer Deep
                                         Transformer FP32/Int8 + H=1536 MLP + 4-tier SQLite)
  - `POST /api/v39/transformer-complete`: Live 3-Layer Int8 Deep Transformer BPE completion
  - `POST /api/v39/council-review`     : 4-specialist council deliberation + unified diff
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict

from bpe_transformer_autoregressive_studio_sim import DeepTransformerBPECompleter
from council_transactional_pr_patcher_sim import (
    CouncilTransactionalPRPatcher,
    build_unified_diff,
)
from multi_agent_coding_council_sim import CouncilProposal
from sqlite_memory_network import SQLiteMemoryNetwork


STUDIO_V39_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>NeuroMod v39.0.0 — Deep Transformer & Council Studio</title>
<style>
  body { margin:0; font-family:ui-sans-serif,system-ui,sans-serif; background:#0d1117; color:#e6edf3; }
  header { padding:16px 24px; border-bottom:1px solid #30363d; display:flex; justify-content:space-between; }
  main { display:grid; grid-template-columns:repeat(auto-fit,minmax(340px,1fr)); gap:16px; padding:20px 24px; }
  section { background:#161b22; border:1px solid #30363d; border-radius:10px; padding:16px; }
  textarea { width:100%; background:#0d1117; color:#e6edf3; border:1px solid #30363d; border-radius:6px; padding:8px; font-family:monospace; }
  button { margin-top:8px; background:#238636; color:#fff; border:none; border-radius:6px; padding:8px 14px; cursor:pointer; }
  pre { background:#0d1117; border:1px solid #30363d; border-radius:6px; padding:10px; overflow:auto; max-height:240px; font-size:0.8rem; }
</style>
</head>
<body>
<header>
  <strong>NeuroMod v39.0.0 — 3-Layer Deep Transformer (Int8 BPE) &amp; Council Studio</strong>
  <span id="badge">Loading...</span>
</header>
<main>
  <section>
    <h3>1. 3-Layer Deep Transformer (Int8 BPE) Completer</h3>
    <textarea id="p" rows="3">def safe_ratio(a: float, b: float) -> float:</textarea>
    <button onclick="runTr()">Complete (3L Int8 Transformer)</button>
    <pre id="tr-out">Ready...</pre>
  </section>
  <section>
    <h3>2. Dual-Core &amp; SQLite Telemetry</h3>
    <pre id="st-out">Loading /api/v39/status ...</pre>
  </section>
</main>
<script>
async function loadStatus(){
  const d = await (await fetch('/api/v39/status')).json();
  document.getElementById('badge').textContent = `Combined ${(d.combined_params/1e6).toFixed(2)}M params | 3L Int8 ${(d.deep_tr_int8_bytes/1e6).toFixed(2)} MB`;
  document.getElementById('st-out').textContent = JSON.stringify(d, null, 2);
}
async function runTr(){
  const prompt = document.getElementById('p').value;
  const r = await fetch('/api/v39/transformer-complete',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({prompt,max_new_tokens:8})});
  document.getElementById('tr-out').textContent = JSON.stringify(await r.json(), null, 2);
}
loadStatus();
</script>
</body>
</html>
"""


def make_v39_handler(base_dir: str = ".") -> type[BaseHTTPRequestHandler]:
    model_dir = os.path.join(base_dir, "models", "neuromod-coder-neurogenic")
    tr_completer = DeepTransformerBPECompleter(
        onnx_path=os.path.join(model_dir, "neuromod_deep_transformer_v39_int8.onnx"),
        bpe_path=os.path.join(model_dir, "bpe_tokenizer_v38.json"),
    )
    pr_engine = CouncilTransactionalPRPatcher(max_entries=16)

    class V39Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> Dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            if self.path == "/":
                body = STUDIO_V39_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/api/v39/status":
                cfg_p = os.path.join(model_dir, "model_config.json")
                cfg = json.load(open(cfg_p, "r", encoding="utf-8")) if os.path.isfile(cfg_p) else {}
                db_sum = SQLiteMemoryNetwork(root_dir=os.path.join(base_dir, "db_network")).summary()
                rep_p = os.path.join(base_dir, "sandbox_env", "v39_deep_transformer_report.json")
                rep = json.load(open(rep_p, "r", encoding="utf-8")) if os.path.isfile(rep_p) else {}
                payload = {
                    "release": "NeuroMod v39.0.0",
                    "mlp_hidden_dim": cfg.get("hidden_dim", 0),
                    "mlp_params": cfg.get("param_count", 0),
                    "deep_tr_params": rep.get("deep_transformer_param_count", 1236160),
                    "combined_params": cfg.get("param_count", 0) + rep.get("deep_transformer_param_count", 1236160),
                    "deep_tr_fp32_bytes": os.path.getsize(os.path.join(model_dir, "neuromod_deep_transformer_v39.onnx")),
                    "deep_tr_int8_bytes": os.path.getsize(os.path.join(model_dir, "neuromod_deep_transformer_v39_int8.onnx")),
                    "sqlite_total_nodes": sum(v.get("knowledge_nodes", 0) for v in db_sum.get("tiers", {}).values()),
                }
                self._send_json(200, payload)
                return

            self._send_json(404, {"error": f"Unknown GET: {self.path}"})

        def do_POST(self) -> None:
            data = self._read_json()
            if self.path == "/api/v39/transformer-complete":
                prompt = str(data.get("prompt", "def f(x):"))
                n_tok = min(max(int(data.get("max_new_tokens", 6)), 1), 32)
                self._send_json(200, tr_completer.complete(prompt, max_new_tokens=n_tok, top_k=3))
                return

            if self.path == "/api/v39/council-review":
                prop = CouncilProposal(
                    task_id=str(data.get("task_id", "v39_council")),
                    title="v39 Council Review",
                    initial_code=str(data.get("initial_code", "")),
                    repaired_code=str(data.get("repaired_code", "")),
                    test_harness=str(data.get("test_harness", "assert True\n")),
                )
                v = pr_engine.council.deliberate(prop, max_rounds=2)
                diff = build_unified_diff(str(data.get("filename", "mod.py")), str(data.get("old_code", "")), v.final_code)
                self._send_json(200, {"ratified": v.ratified, "vetoed_initially": v.vetoed_initially, "unified_diff": diff})
                return

            self._send_json(404, {"error": f"Unknown POST: {self.path}"})

    return V39Handler


def run_v39_http_self_test(base_dir: str = ".") -> Dict[str, Any]:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_v39_handler(base_dir))
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base_url = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base_url}/") as r:
            html_ok = r.status == 200 and b"NeuroMod v39.0.0" in r.read()
        with urllib.request.urlopen(f"{base_url}/api/v39/status") as r:
            st = json.loads(r.read().decode("utf-8"))
            st_ok = r.status == 200 and st["deep_tr_int8_bytes"] > 500_000

        req_t = urllib.request.Request(
            f"{base_url}/api/v39/transformer-complete",
            data=json.dumps({"prompt": "def bsearch(arr, target):", "max_new_tokens": 6}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_t) as r:
            tr_d = json.loads(r.read().decode("utf-8"))
            tr_ok = r.status == 200 and len(tr_d["generated_token_ids"]) == 6

        req_c = urllib.request.Request(
            f"{base_url}/api/v39/council-review",
            data=json.dumps(
                {
                    "filename": "guard.py",
                    "old_code": "def f(x):\n    return x\n",
                    "initial_code": "def f(x):\n    return eval(str(x))\n",
                    "repaired_code": "def f(x: int) -> int:\n    return int(x)\n",
                    "test_harness": "assert f(7) == 7\n",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_c) as r:
            c_d = json.loads(r.read().decode("utf-8"))
            c_ok = r.status == 200 and c_d["ratified"] and c_d["vetoed_initially"] and "@@" in c_d["unified_diff"]

        return {
            "rung": 211,
            "endpoints": {
                "GET /": html_ok,
                "GET /api/v39/status": st_ok,
                "POST /api/v39/transformer-complete": tr_ok,
                "POST /api/v39/council-review": c_ok,
            },
            "deep_tr_int8_complete_ms": tr_d.get("latency_ms", 0.0),
            "all_endpoints_passed": bool(html_ok and st_ok and tr_ok and c_ok),
        }
    finally:
        srv.shutdown()
        srv.server_close()


class TestV39DeepStudioServer(unittest.TestCase):
    def test_all_four_v39_endpoints_live(self) -> None:
        rep = run_v39_http_self_test(".")
        self.assertTrue(rep["all_endpoints_passed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NeuroMod v39.0.0 Deep Transformer Studio Server")
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.serve:
        srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_v39_handler("."))
        print(f"NeuroMod v39.0.0 Deep Transformer Studio running at http://127.0.0.1:{args.port}/")
        srv.serve_forever()
    else:
        rep = run_v39_http_self_test(".")
        print(json.dumps(rep, indent=2))
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestV39DeepStudioServer)
        out = unittest.TextTestRunner(verbosity=2).run(suite)
        if not out.wasSuccessful():
            raise SystemExit(1)
