#!/usr/bin/env python3
"""
NeuroMod v40.0.0 — Rung 215: Grand Unified MoE & Council Web Coding Studio
==========================================================================

Zero-dependency localhost HTTP studio (`ThreadingHTTPServer`) for NeuroMod v40:
  - `GET /`                 : Grand Unified Interactive Studio UI (MoE Auto-Router
                              + Council Diff Reviewer + 6.8M Dual-Core Telemetry)
  - `GET /api/v40/status`   : Full system telemetry (4-Layer Transformer + H=1600
                              MLP + 4-tier SQLite DBs)
  - `POST /api/v40/moe-complete`: Live salience-gated MoE routing & Int8 ONNX inference
  - `POST /api/v40/council-pr`  : Live 4-specialist council review + transactional PR commit
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict

from council_transactional_pr_patcher_sim import CouncilTransactionalPRPatcher
from moe_dual_core_router_sim import MoEDualCoreRouter
from multi_agent_coding_council_sim import CouncilProposal
from sqlite_memory_network import SQLiteMemoryNetwork


STUDIO_V40_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>NeuroMod v40.0.0 — Grand Unified MoE & Council Studio</title>
<style>
  body { margin:0; font-family:ui-sans-serif,system-ui,sans-serif; background:#0d1117; color:#e6edf3; }
  header { padding:18px 26px; border-bottom:1px solid #30363d; display:flex; justify-content:space-between; align-items:center; }
  .pill { background:#23863633; color:#3fb950; border:1px solid #238636; padding:4px 12px; border-radius:999px; font-size:0.82rem; }
  main { display:grid; grid-template-columns:repeat(auto-fit,minmax(340px,1fr)); gap:18px; padding:22px 26px; }
  section { background:#161b22; border:1px solid #30363d; border-radius:10px; padding:16px; }
  textarea, select { width:100%; box-sizing:border-box; background:#0d1117; color:#e6edf3; border:1px solid #30363d; border-radius:6px; padding:8px; font-family:monospace; margin-bottom:8px; }
  button { background:#1f6feb; color:#fff; border:none; border-radius:6px; padding:8px 14px; font-weight:600; cursor:pointer; }
  pre { background:#0d1117; border:1px solid #30363d; border-radius:6px; padding:10px; overflow:auto; max-height:240px; font-size:0.8rem; }
</style>
</head>
<body>
<header>
  <strong>NeuroMod v40.0.0 — Grand Unified Edition (MoE Dual-Core + Council Studio)</strong>
  <span class="pill" id="badge">Loading v40 telemetry...</span>
</header>
<main>
  <section>
    <h3>1. Salience-Gated MoE Dual-Core Completer</h3>
    <textarea id="prompt" rows="3">class SwarmRouter:
    def dispatch(self, task: str) -> str:</textarea>
    <select id="mode">
      <option value="auto">Auto (Salience-Gated MoE)</option>
      <option value="transformer">Force 4L Deep Transformer (Int8 BPE)</option>
      <option value="mlp">Force H=1600 Flagship MLP (Int8)</option>
      <option value="consensus">Dual-Core Consensus (Both Experts)</option>
    </select>
    <button onclick="runMoE()">Run MoE Inference</button>
    <pre id="moe-out">Ready...</pre>
  </section>
  <section>
    <h3>2. Grand Unified System Telemetry</h3>
    <pre id="st-out">Loading /api/v40/status ...</pre>
  </section>
</main>
<script>
async function init(){
  const d = await (await fetch('/api/v40/status')).json();
  document.getElementById('badge').textContent = `6.8M+ Dual-Core | ${(d.combined_params/1e6).toFixed(2)}M params | ${d.sqlite_total_nodes} SQLite nodes`;
  document.getElementById('st-out').textContent = JSON.stringify(d, null, 2);
}
async function runMoE(){
  const prompt = document.getElementById('prompt').value;
  const mode = document.getElementById('mode').value;
  const r = await fetch('/api/v40/moe-complete',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({prompt,mode,max_new_tokens:8})});
  document.getElementById('moe-out').textContent = JSON.stringify(await r.json(), null, 2);
}
init();
</script>
</body>
</html>
"""


def make_v40_handler(base_dir: str = ".") -> type[BaseHTTPRequestHandler]:
    model_dir = os.path.join(base_dir, "models", "neuromod-coder-neurogenic")
    router = MoEDualCoreRouter(base_dir=base_dir, max_entries=16)
    pr_engine = CouncilTransactionalPRPatcher(max_entries=16)

    class V40Handler(BaseHTTPRequestHandler):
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
                body = STUDIO_V40_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/api/v40/status":
                cfg_p = os.path.join(model_dir, "model_config.json")
                cfg = json.load(open(cfg_p, "r", encoding="utf-8")) if os.path.isfile(cfg_p) else {}
                rep_p = os.path.join(base_dir, "sandbox_env", "v40_grand_unified_report.json")
                rep = json.load(open(rep_p, "r", encoding="utf-8")) if os.path.isfile(rep_p) else {}
                db_sum = SQLiteMemoryNetwork(root_dir=os.path.join(base_dir, "db_network")).summary()
                tr_p = os.path.join(model_dir, "neuromod_deep_transformer_v40_int8.onnx")
                if not os.path.isfile(tr_p):
                    tr_p = os.path.join(model_dir, "neuromod_deep_transformer_v39_int8.onnx")
                payload = {
                    "release": "NeuroMod v40.0.0 Grand Unified Edition",
                    "mlp_hidden_dim": cfg.get("hidden_dim", 0),
                    "mlp_params": cfg.get("param_count", 0),
                    "deep_tr_layers": rep.get("deep_transformer_layers", 4),
                    "deep_tr_params": rep.get("deep_transformer_param_count", 1579264),
                    "combined_params": cfg.get("param_count", 0) + rep.get("deep_transformer_param_count", 1579264),
                    "deep_tr_int8_bytes": os.path.getsize(tr_p),
                    "mlp_int8_bytes": os.path.getsize(os.path.join(model_dir, "neuromod_coder_judan_int8.onnx")),
                    "sqlite_total_nodes": sum(v.get("knowledge_nodes", 0) for v in db_sum.get("tiers", {}).values()),
                }
                self._send_json(200, payload)
                return

            self._send_json(404, {"error": f"Unknown GET: {self.path}"})

        def do_POST(self) -> None:
            data = self._read_json()
            if self.path == "/api/v40/moe-complete":
                prompt = str(data.get("prompt", "def f(x):"))
                mode = str(data.get("mode", "auto"))
                n_tok = min(max(int(data.get("max_new_tokens", 6)), 1), 32)
                self._send_json(200, router.route_and_complete(prompt, max_new_tokens=n_tok, mode=mode))
                return

            if self.path == "/api/v40/council-pr":
                with tempfile.TemporaryDirectory() as tmp:
                    target = str(data.get("filename", "mod.py"))
                    with open(os.path.join(tmp, target), "w", encoding="utf-8") as f:
                        f.write(str(data.get("old_code", "")))
                    if data.get("test_file") and data.get("test_file_content"):
                        with open(os.path.join(tmp, str(data["test_file"])), "w", encoding="utf-8") as f:
                            f.write(str(data["test_file_content"]))
                    prop = CouncilProposal(
                        task_id=str(data.get("task_id", "v40_pr")),
                        title="v40 Council PR",
                        initial_code=str(data.get("initial_code", "")),
                        repaired_code=str(data.get("repaired_code", "")),
                        test_harness=str(data.get("test_harness", "assert True\n")),
                    )
                    self._send_json(200, pr_engine.review_and_apply_pr(tmp, target, prop, max_rounds=2))
                return

            self._send_json(404, {"error": f"Unknown POST: {self.path}"})

    return V40Handler


def run_v40_http_self_test(base_dir: str = ".") -> Dict[str, Any]:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_v40_handler(base_dir))
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base_url = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base_url}/") as r:
            html_ok = r.status == 200 and b"NeuroMod v40.0.0" in r.read()
        with urllib.request.urlopen(f"{base_url}/api/v40/status") as r:
            st = json.loads(r.read().decode("utf-8"))
            st_ok = r.status == 200 and st["combined_params"] > 6_000_000

        req_m = urllib.request.Request(
            f"{base_url}/api/v40/moe-complete",
            data=json.dumps(
                {"prompt": "class Node:\n    def ping(self) -> bool:\n        return True", "mode": "auto", "max_new_tokens": 6}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_m) as r:
            m_d = json.loads(r.read().decode("utf-8"))
            moe_ok = r.status == 200 and m_d["selected_expert"] == "deep_transformer_int8"

        req_p = urllib.request.Request(
            f"{base_url}/api/v40/council-pr",
            data=json.dumps(
                {
                    "task_id": "v40_http_pr",
                    "filename": "ops.py",
                    "old_code": "def sq(x):\n    return 0\n",
                    "initial_code": "def sq(x):\n    return eval(f'{x}*{x}')\n",
                    "repaired_code": "def sq(x: int) -> int:\n    return int(x) * int(x)\n",
                    "test_harness": "assert sq(5) == 25\n",
                    "test_file": "test_ops.py",
                    "test_file_content": (
                        "import unittest\nfrom ops import sq\n"
                        "class T(unittest.TestCase):\n"
                        "    def test_s(self): self.assertEqual(sq(5), 25)\n"
                        "if __name__ == '__main__': unittest.main()\n"
                    ),
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_p) as r:
            p_d = json.loads(r.read().decode("utf-8"))
            pr_ok = r.status == 200 and p_d["ratified"] and p_d["tx_committed"]

        return {
            "rung": 215,
            "endpoints": {
                "GET /": html_ok,
                "GET /api/v40/status": st_ok,
                "POST /api/v40/moe-complete": moe_ok,
                "POST /api/v40/council-pr": pr_ok,
            },
            "moe_routed_expert": m_d.get("selected_expert", ""),
            "moe_latency_ms": m_d.get("result", {}).get("latency_ms", 0.0),
            "all_endpoints_passed": bool(html_ok and st_ok and moe_ok and pr_ok),
        }
    finally:
        srv.shutdown()
        srv.server_close()


class TestV40GrandUnifiedStudio(unittest.TestCase):
    def test_all_four_v40_endpoints_live(self) -> None:
        rep = run_v40_http_self_test(".")
        self.assertTrue(rep["all_endpoints_passed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NeuroMod v40.0.0 Grand Unified Studio")
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.serve:
        srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_v40_handler("."))
        print(f"NeuroMod v40.0.0 Grand Unified Studio running at http://127.0.0.1:{args.port}/")
        srv.serve_forever()
    else:
        rep = run_v40_http_self_test(".")
        print(json.dumps(rep, indent=2))
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestV40GrandUnifiedStudio)
        out = unittest.TextTestRunner(verbosity=2).run(suite)
        if not out.wasSuccessful():
            raise SystemExit(1)
