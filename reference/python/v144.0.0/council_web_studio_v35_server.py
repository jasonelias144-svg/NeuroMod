#!/usr/bin/env python3
"""
NeuroMod v35.0.0 — Rung 190: Interactive Council & Int8 ONNX Web Coding Studio
==============================================================================

Zero-dependency `ThreadingHTTPServer` localhost Web Coding Studio wiring:
  - `GET /`                      : Interactive HTML/CSS/JS Studio UI (Int8 ONNX
                                   Completer + Multi-Agent Council Diff Reviewer
                                   + Transactional PR Patcher)
  - `GET /api/v35/status`        : Live model precision sizes (NPZ/FP32/FP16/Int8),
                                   hidden dim, param count, and 4-tier SQLite stats
  - `POST /api/v35/complete`     : Live Int8 ONNX token completion (`Int8ONNXCodeCompleter`)
  - `POST /api/v35/council-review`: 4-specialist council deliberation + unified diff
  - `POST /api/v35/apply-pr`     : Sandboxed transactional PR commit / SHA-256 rollback

Run interactively:
  python3 council_web_studio_v35_server.py --serve --port 8765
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
from typing import Any, Dict, Tuple

from council_transactional_pr_patcher_sim import (
    CouncilTransactionalPRPatcher,
    build_unified_diff,
)
from int8_onnx_token_completer_sim import Int8ONNXCodeCompleter
from multi_agent_coding_council_sim import CouncilProposal
from sqlite_memory_network import SQLiteMemoryNetwork


STUDIO_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>NeuroMod v35.0.0 — Council & Int8 ONNX Coding Studio</title>
<style>
  :root { --bg:#0d1117; --card:#161b22; --fg:#e6edf3; --muted:#8b949e; --accent:#58a6ff; --ok:#3fb950; --warn:#f85149; --border:#30363d; }
  body { margin:0; font-family:ui-sans-serif,system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--fg); }
  header { padding:18px 28px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; }
  header h1 { margin:0; font-size:1.15rem; }
  .badge { background:#1f6feb33; color:var(--accent); border:1px solid #1f6feb88; padding:4px 10px; border-radius:999px; font-size:0.8rem; }
  main { display:grid; grid-template-columns:repeat(auto-fit,minmax(340px,1fr)); gap:18px; padding:22px 28px; }
  section { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; display:flex; flex-direction:column; gap:10px; }
  h2 { margin:0; font-size:0.98rem; color:var(--accent); }
  textarea, input { width:100%; box-sizing:border-box; background:#0d1117; color:var(--fg); border:1px solid var(--border); border-radius:6px; padding:8px; font-family:ui-monospace,monospace; font-size:0.85rem; }
  button { align-self:flex-start; background:#238636; color:#fff; border:none; border-radius:6px; padding:8px 14px; font-weight:600; cursor:pointer; }
  button:hover { background:#2ea043; }
  pre { margin:0; background:#0d1117; border:1px solid var(--border); border-radius:6px; padding:10px; font-size:0.8rem; overflow:auto; max-height:240px; }
</style>
</head>
<body>
<header>
  <h1>NeuroMod v35.0.0 — Live Council &amp; Int8 ONNX Coding Studio</h1>
  <span class="badge" id="status-badge">Loading status...</span>
</header>
<main>
  <section>
    <h2>1. Live Int8 ONNX Code Completer</h2>
    <textarea id="prompt" rows="3">def safe_ratio(a, b):</textarea>
    <button onclick="runComplete()">Complete (Int8 ONNX)</button>
    <pre id="complete-out">Click to run live Int8 ONNX inference...</pre>
  </section>
  <section>
    <h2>2. Multi-Agent Coding Council &amp; Unified Diff</h2>
    <textarea id="code-in" rows="4">def safe_add(a, b):
    return eval(f'{a} + {b}')</textarea>
    <button onclick="runCouncil()">Run 4-Specialist Council</button>
    <pre id="council-out">Submit a patch for Architect + Security + Sandbox review...</pre>
  </section>
  <section>
    <h2>3. Dual-Memory &amp; Edge Precision Telemetry</h2>
    <pre id="telemetry-out">Fetching /api/v35/status ...</pre>
  </section>
</main>
<script>
async function refreshStatus() {
  const r = await fetch('/api/v35/status');
  const d = await r.json();
  document.getElementById('status-badge').textContent =
    `H=${d.hidden_dim} | ${(d.param_count/1e6).toFixed(2)}M params | Int8 ${(d.int8_onnx_bytes/1e6).toFixed(2)} MB`;
  document.getElementById('telemetry-out').textContent = JSON.stringify(d, null, 2);
}
async function runComplete() {
  const prompt = document.getElementById('prompt').value;
  const r = await fetch('/api/v35/complete', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({prompt, max_new_tokens: 8})
  });
  document.getElementById('complete-out').textContent = JSON.stringify(await r.json(), null, 2);
}
async function runCouncil() {
  const initial_code = document.getElementById('code-in').value;
  const r = await fetch('/api/v35/council-review', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({
      task_id: 'ui_patch',
      filename: 'patch.py',
      old_code: '',
      initial_code,
      repaired_code: 'def safe_add(a: int, b: int) -> int:\\n    return int(a) + int(b)\\n',
      test_harness: 'assert safe_add(3, 4) == 7\\n'
    })
  });
  document.getElementById('council-out').textContent = JSON.stringify(await r.json(), null, 2);
}
refreshStatus();
</script>
</body>
</html>
"""


def make_v35_studio_handler(base_dir: str = ".") -> type[BaseHTTPRequestHandler]:
    model_dir = os.path.join(base_dir, "models", "neuromod-coder-neurogenic")
    completer = Int8ONNXCodeCompleter(
        onnx_path=os.path.join(model_dir, "neuromod_coder_judan_int8.onnx"),
        tokenizer_path=os.path.join(model_dir, "tokenizer.json"),
        precision="int8",
    )
    pr_engine = CouncilTransactionalPRPatcher(max_entries=16)

    class V35StudioHandler(BaseHTTPRequestHandler):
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
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            if self.path == "/":
                body = STUDIO_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/api/v35/status":
                cfg_path = os.path.join(model_dir, "model_config.json")
                cfg = json.load(open(cfg_path, "r", encoding="utf-8")) if os.path.isfile(cfg_path) else {}
                db_sum = SQLiteMemoryNetwork(root_dir=os.path.join(base_dir, "db_network")).summary()
                payload = {
                    "release": "NeuroMod v35.0.0",
                    "hidden_dim": cfg.get("hidden_dim", 0),
                    "param_count": cfg.get("param_count", 0),
                    "npz_bytes": os.path.getsize(os.path.join(model_dir, "weights_judan_10dan.npz")),
                    "fp32_onnx_bytes": os.path.getsize(os.path.join(model_dir, "neuromod_coder_judan.onnx")),
                    "fp16_onnx_bytes": os.path.getsize(os.path.join(model_dir, "neuromod_coder_judan_fp16.onnx")),
                    "int8_onnx_bytes": os.path.getsize(os.path.join(model_dir, "neuromod_coder_judan_int8.onnx")),
                    "sqlite_total_nodes": sum(v.get("knowledge_nodes", 0) for v in db_sum.get("tiers", {}).values()),
                }
                self._send_json(200, payload)
                return

            self._send_json(404, {"error": f"Unknown GET endpoint: {self.path}"})

        def do_POST(self) -> None:
            data = self._read_json()

            if self.path == "/api/v35/complete":
                prompt = str(data.get("prompt", "def f(x):"))
                n_tok = min(max(int(data.get("max_new_tokens", 6)), 1), 32)
                res = completer.complete(prompt, max_new_tokens=n_tok, top_k=3)
                self._send_json(200, res)
                return

            if self.path == "/api/v35/council-review":
                prop = CouncilProposal(
                    task_id=str(data.get("task_id", "api_review")),
                    title=str(data.get("title", "API Patch Review")),
                    initial_code=str(data.get("initial_code", "")),
                    repaired_code=str(data.get("repaired_code", "")),
                    test_harness=str(data.get("test_harness", "assert True\n")),
                )
                verdict = pr_engine.council.deliberate(prop, max_rounds=2)
                diff = build_unified_diff(
                    str(data.get("filename", "candidate.py")),
                    str(data.get("old_code", "")),
                    verdict.final_code,
                )
                self._send_json(
                    200,
                    {
                        "ratified": verdict.ratified,
                        "vetoed_initially": verdict.vetoed_initially,
                        "rounds_used": verdict.rounds_used,
                        "weighted_score": verdict.weighted_score,
                        "unified_diff": diff,
                        "votes": verdict.votes,
                    },
                )
                return

            if self.path == "/api/v35/apply-pr":
                with tempfile.TemporaryDirectory() as tmp:
                    target = str(data.get("filename", "mod.py"))
                    with open(os.path.join(tmp, target), "w", encoding="utf-8") as f:
                        f.write(str(data.get("old_code", "")))
                    if data.get("test_file") and data.get("test_file_content"):
                        with open(os.path.join(tmp, str(data["test_file"])), "w", encoding="utf-8") as f:
                            f.write(str(data["test_file_content"]))
                    prop = CouncilProposal(
                        task_id=str(data.get("task_id", "api_pr")),
                        title=str(data.get("title", "API Transactional PR")),
                        initial_code=str(data.get("initial_code", "")),
                        repaired_code=str(data.get("repaired_code", "")),
                        test_harness=str(data.get("test_harness", "assert True\n")),
                    )
                    pr_res = pr_engine.review_and_apply_pr(tmp, target, prop, max_rounds=2)
                self._send_json(200, pr_res)
                return

            self._send_json(404, {"error": f"Unknown POST endpoint: {self.path}"})

    return V35StudioHandler


def run_v35_http_self_test(base_dir: str = ".") -> Dict[str, Any]:
    handler = make_v35_studio_handler(base_dir)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    base_url = f"http://127.0.0.1:{port}"
    try:
        # 1. GET /
        with urllib.request.urlopen(f"{base_url}/") as r:
            html_ok = r.status == 200 and b"NeuroMod v35.0.0" in r.read()

        # 2. GET /api/v35/status
        with urllib.request.urlopen(f"{base_url}/api/v35/status") as r:
            status_data = json.loads(r.read().decode("utf-8"))
            status_ok = r.status == 200 and status_data["int8_onnx_bytes"] > 1_000_000

        # 3. POST /api/v35/complete
        req_c = urllib.request.Request(
            f"{base_url}/api/v35/complete",
            data=json.dumps({"prompt": "def bsearch(arr, target):", "max_new_tokens": 6}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_c) as r:
            comp_data = json.loads(r.read().decode("utf-8"))
            comp_ok = r.status == 200 and len(comp_data["generated_token_ids"]) == 6

        # 4. POST /api/v35/council-review
        req_r = urllib.request.Request(
            f"{base_url}/api/v35/council-review",
            data=json.dumps(
                {
                    "task_id": "http_council_test",
                    "filename": "ops.py",
                    "old_code": "def add(a, b):\n    return 0\n",
                    "initial_code": "def add(a, b):\n    return eval(f'{a}+{b}')\n",
                    "repaired_code": "def add(a: int, b: int) -> int:\n    return int(a) + int(b)\n",
                    "test_harness": "assert add(2, 3) == 5\n",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_r) as r:
            rev_data = json.loads(r.read().decode("utf-8"))
            rev_ok = r.status == 200 and rev_data["ratified"] and rev_data["vetoed_initially"] and "@@" in rev_data["unified_diff"]

        # 5. POST /api/v35/apply-pr
        req_p = urllib.request.Request(
            f"{base_url}/api/v35/apply-pr",
            data=json.dumps(
                {
                    "task_id": "http_pr_test",
                    "filename": "ops.py",
                    "old_code": "def mul(a, b):\n    return 0\n",
                    "initial_code": "def mul(a, b):\n    return eval(f'{a}*{b}')\n",
                    "repaired_code": "def mul(a: int, b: int) -> int:\n    return int(a) * int(b)\n",
                    "test_harness": "assert mul(6, 7) == 42\n",
                    "test_file": "test_ops.py",
                    "test_file_content": (
                        "import unittest\nfrom ops import mul\n"
                        "class T(unittest.TestCase):\n"
                        "    def test_m(self): self.assertEqual(mul(6, 7), 42)\n"
                        "if __name__ == '__main__': unittest.main()\n"
                    ),
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_p) as r:
            pr_data = json.loads(r.read().decode("utf-8"))
            pr_ok = r.status == 200 and pr_data["ratified"] and pr_data["tx_committed"]

        return {
            "rung": 190,
            "endpoints": {
                "GET /": html_ok,
                "GET /api/v35/status": status_ok,
                "POST /api/v35/complete": comp_ok,
                "POST /api/v35/council-review": rev_ok,
                "POST /api/v35/apply-pr": pr_ok,
            },
            "int8_complete_latency_ms": comp_data.get("latency_ms", 0.0),
            "all_endpoints_passed": bool(html_ok and status_ok and comp_ok and rev_ok and pr_ok),
        }
    finally:
        server.shutdown()
        server.server_close()


class TestV35CouncilWebStudio(unittest.TestCase):
    def test_all_five_v35_endpoints_live(self) -> None:
        rep = run_v35_http_self_test(".")
        self.assertTrue(rep["all_endpoints_passed"])
        for ep, ok in rep["endpoints"].items():
            self.assertTrue(ok, f"Endpoint failed: {ep}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NeuroMod v35.0.0 Council & Int8 ONNX Web Studio")
    parser.add_argument("--serve", action="store_true", help="Start live localhost HTTP server")
    parser.add_argument("--port", type=int, default=8765, help="Port to bind when --serve is set")
    args = parser.parse_args()

    if args.serve:
        srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_v35_studio_handler("."))
        print(f"NeuroMod v35.0.0 Council Web Studio running at http://127.0.0.1:{args.port}/")
        srv.serve_forever()
    else:
        rep = run_v35_http_self_test(".")
        print(json.dumps(rep, indent=2))
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestV35CouncilWebStudio)
        out = unittest.TextTestRunner(verbosity=2).run(suite)
        if not out.wasSuccessful():
            raise SystemExit(1)
