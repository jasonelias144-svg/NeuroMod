#!/usr/bin/env python3
"""
NeuroMod v33.0.0 — Rung 179: Localhost Web Coding Studio UI & JSON API Server
=============================================================================

Zero-dependency Python `http.server.ThreadingHTTPServer` serving an interactive
browser-based NeuroMod Coding Studio dashboard at `http://127.0.0.1:8765`:

  - `GET  /`            Interactive HTML/CSS/JS NeuroMod Studio Dashboard
  - `GET  /api/status`  Live neural weights, ONNX status, Dan rank & SQLite DB stats
  - `GET  /api/lineage` Full monotonic neurogenesis checkpoint lineage from apex_command.db
  - `POST /api/ask`     Executes a natural-language coding prompt via LiveSessionOrchestrator
  - `POST /api/verify`  Runs 4-language PolyglotSandboxEngine on submitted code

Usage:
  python3 local_studio_web_server.py --serve --port 8765   # Run live local web server
  python3 local_studio_web_server.py                       # Run live ephemeral-port self-test
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Tuple

from live_session_orchestrator_sim import LiveSessionOrchestrator
from neuromod_coder_cli import cmd_status
from polyglot_grammar_logic_sim import PolyglotSandboxEngine
from sqlite_memory_network import SQLiteMemoryNetwork
from studio_telemetry_dashboard_sim import StudioTelemetryReporter


STUDIO_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>NeuroMod v33.0.0 — Dual-Memory Coding Studio</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }
  .wrap { max-width: 980px; margin: 0 auto; }
  h1 { color: #38bdf8; margin-bottom: 4px; }
  .sub { color: #94a3b8; margin-bottom: 20px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 20px; }
  .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px; }
  .k { font-size: 12px; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.05em; }
  .v { font-size: 22px; font-weight: 700; color: #f8fafc; margin-top: 4px; }
  textarea, input { width: 100%; box-sizing: border-box; background: #0f172a; color: #f8fafc; border: 1px solid #475569; border-radius: 8px; padding: 10px; font-family: monospace; }
  button { background: #0284c7; color: #fff; border: none; border-radius: 8px; padding: 10px 16px; font-weight: 600; cursor: pointer; margin-top: 8px; }
  pre { background: #020617; color: #a7f3d0; padding: 12px; border-radius: 8px; overflow-x: auto; font-size: 13px; }
</style>
</head>
<body>
<div class="wrap">
  <h1>NeuroMod v33.0.0 — Dual-Memory Coding Studio</h1>
  <div class="sub">Judan (10th Dan) • Growing Neurogenic Weights (NPZ + ONNX) • 4-Tier SQLite Network • OS-Hardened Sandbox</div>
  <div class="grid" id="metrics"></div>
  <div class="card">
    <div class="k">Ask NeuroMod (NL Prompt -> Sandbox -> SQLite)</div>
    <input id="prompt" value="Write a Python bounded cache with salience eviction" />
    <button onclick="runAsk()">Run in Live Sandbox</button>
    <pre id="out">Ready.</pre>
  </div>
</div>
<script>
async function loadStatus() {
  const r = await fetch('/api/status');
  const d = await r.json();
  document.getElementById('metrics').innerHTML = [
    ['Hidden Neurons', 'H=' + d.neural_hidden_dim],
    ['Neural Params', Number(d.neural_param_count).toLocaleString()],
    ['SQLite Nodes', Number(d.sqlite_total_nodes).toLocaleString()],
    ['ONNX Export', d.onnx_ready ? 'VERIFIED' : 'PENDING']
  ].map(([k, v]) => `<div class="card"><div class="k">${k}</div><div class="v">${v}</div></div>`).join('');
}
async function runAsk() {
  const prompt = document.getElementById('prompt').value;
  const r = await fetch('/api/ask', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({prompt})});
  document.getElementById('out').textContent = JSON.stringify(await r.json(), null, 2);
  loadStatus();
}
loadStatus();
</script>
</body>
</html>
"""


def make_studio_handler(base_dir: str = ".") -> type[BaseHTTPRequestHandler]:
    class StudioHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return  # Quiet logs during automated tests

        def _send_json(self, payload: Dict[str, Any], code: int = 200) -> None:
            body = json.dumps(payload, indent=2).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/":
                body = STUDIO_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/status":
                st = cmd_status(base_dir)
                onnx_path = os.path.join(base_dir, "models", "neuromod-coder-neurogenic", "neuromod_coder_judan.onnx")
                st["onnx_ready"] = os.path.isfile(onnx_path)
                st["onnx_bytes"] = os.path.getsize(onnx_path) if st["onnx_ready"] else 0
                self._send_json(st)
            elif self.path == "/api/lineage":
                rep = StudioTelemetryReporter(base_dir).build_report()
                self._send_json(rep)
            else:
                self._send_json({"error": "not_found"}, code=404)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                data = json.loads(raw.decode("utf-8"))
            except Exception:
                self._send_json({"error": "invalid_json"}, code=400)
                return

            if self.path == "/api/ask":
                prompt = str(data.get("prompt", "Write a Python bounded cache"))
                db_net = SQLiteMemoryNetwork(root_dir=os.path.join(base_dir, "db_network"))
                res = LiveSessionOrchestrator(db_net, root_dir=base_dir).handle_prompt(prompt)
                self._send_json(res)
            elif self.path == "/api/verify":
                lang = str(data.get("language", "python")).lower()
                code = str(data.get("code", ""))
                eng = PolyglotSandboxEngine()
                if lang == "sql":
                    r = eng.check_sql(code)
                elif lang == "c":
                    r = eng.check_c(code)
                elif lang in ("js", "javascript"):
                    r = eng.check_js(code)
                else:
                    r = eng.check_python(code)
                self._send_json({"language": r.language, "passed": r.passed, "errors": r.errors, "output": r.output})
            else:
                self._send_json({"error": "not_found"}, code=404)

    return StudioHandler


def run_live_http_self_test(base_dir: str = ".") -> Dict[str, Any]:
    """Bind an ephemeral localhost port, exercise all GET/POST endpoints live, and shut down cleanly."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_studio_handler(base_dir))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/") as r:
            html_ok = (r.status == 200 and b"NeuroMod v33.0.0" in r.read())
        with urllib.request.urlopen(f"{base}/api/status") as r:
            st = json.loads(r.read().decode("utf-8"))
        with urllib.request.urlopen(f"{base}/api/lineage") as r:
            lin = json.loads(r.read().decode("utf-8"))

        req_ask = urllib.request.Request(
            f"{base}/api/ask",
            data=json.dumps({"prompt": "Write a Python bounded cache"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_ask) as r:
            ask_res = json.loads(r.read().decode("utf-8"))

        req_ver = urllib.request.Request(
            f"{base}/api/verify",
            data=json.dumps({"language": "sql", "code": "CREATE TABLE x (id INT);"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_ver) as r:
            ver_res = json.loads(r.read().decode("utf-8"))

        return {
            "rung": 179,
            "html_ui_served": html_ok,
            "api_status_ok": st.get("neural_param_count", 0) > 2_000_000,
            "api_lineage_checkpoints": lin.get("checkpoints_recorded", 0),
            "api_ask_passed": bool(ask_res.get("passed", False)),
            "api_verify_sql_passed": bool(ver_res.get("passed", False)),
            "all_endpoints_passed": html_ok and bool(ask_res.get("passed")) and bool(ver_res.get("passed")),
        }
    finally:
        server.shutdown()
        server.server_close()


class TestLocalStudioWebServer(unittest.TestCase):
    def test_all_localhost_ui_and_api_endpoints(self) -> None:
        rep = run_live_http_self_test(".")
        self.assertTrue(rep["all_endpoints_passed"])
        self.assertTrue(rep["api_status_ok"])
        self.assertGreaterEqual(rep["api_lineage_checkpoints"], 10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NeuroMod v33.0.0 Local Web Studio Server")
    parser.add_argument("--serve", action="store_true", help="Run persistent localhost web studio server")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    if args.serve:
        srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_studio_handler("."))
        print(f"NeuroMod v33.0.0 Web Studio listening at http://127.0.0.1:{args.port}")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            srv.shutdown()
    else:
        rep = run_live_http_self_test(".")
        print(json.dumps(rep, indent=2))
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestLocalStudioWebServer)
        out = unittest.TextTestRunner(verbosity=2).run(suite)
        if not out.wasSuccessful():
            raise SystemExit(1)
