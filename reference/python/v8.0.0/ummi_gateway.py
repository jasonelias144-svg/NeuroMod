from __future__ import annotations

import json
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Type

from fractal_ummi_v2 import (
    Assumption,
    Budget,
    DownwardPriors,
    Manifest,
    Order2PlasticCascade,
    Order3AdaptiveMetaAgent,
    PlasticTrustMatrix,
    Request,
    Scratchpad,
    UMMIModule,
    UpwardErrorSignals,
)
from order1_substrate import (
    BackendProfile,
    BackendResult,
    CallableBackend,
    OpenAICompatibleBackend,
    SwappableOrder1Module,
)


# =============================================================================
# 1. OUTER BLACK-BOX FACADE: OpenAI-Compatible HTTP Gateway for ANY Order-N
# =============================================================================

def make_gateway_handler(root_module: UMMIModule, scratchpad: Scratchpad) -> Type[BaseHTTPRequestHandler]:
    class UMMIGatewayHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:
            pass  # Silence default stderr access logs during clean demo runs

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                m = root_module.manifest
                self._send_json(200, {
                    "object": "list",
                    "data": [{
                        "id": m.id,
                        "object": "model",
                        "owned_by": f"fractal-ummi-order-{m.order}",
                        "ummi_manifest": {
                            "order": m.order,
                            "capabilities": m.capabilities,
                            "median_ms": m.median_ms,
                            "relative_cost": m.relative_cost,
                        },
                    }],
                })
                return
            self._send_json(404, {"error": f"Unknown route: {self.path}"})

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": f"Unknown route: {self.path}"})
                return

            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            messages = body.get("messages", [])
            user_text = next(
                (m["content"] for m in reversed(messages) if m.get("role") == "user"),
                "",
            )

            # Optional UMMI pass-through headers/fields for Order-(N+1) callers
            ummi_meta = body.get("ummi", {})
            risk_posture = ummi_meta.get("risk_posture", "balanced")
            max_tokens = int(body.get("max_tokens", 1024))
            temp = float(body.get("temperature", 0.15))

            ref = scratchpad.create({"db_schema": ["id", "status_code", "created_at"]})
            req = Request(
                task=user_text,
                payload={"messages": messages},
                scratchpad_ref=ref,
                budget=Budget(
                    remaining_depth=root_module.manifest.order,
                    max_latency_ms=10_000,
                    max_tokens=max_tokens,
                ),
                priors=DownwardPriors(
                    risk_posture=risk_posture,
                    min_confidence=0.85,
                    assumptions=[Assumption("active users have status_code = 1", 1.0, root_module.manifest.order)],
                    exploration_temp=temp,
                ),
            )

            res = root_module.invoke(req)

            # Wrap UMMI Response in standard OpenAI /v1/chat/completions format
            content_json = json.dumps({**res.output, "confidence": res.confidence})
            self._send_json(200, {
                "id": f"chatcmpl-ummi-{int(time.time() * 1000)}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": root_module.manifest.id,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": content_json},
                    "finish_reason": "stop",
                }],
                "usage": {
                    "prompt_tokens": 0,
                    "completion_tokens": res.tokens_used,
                    "total_tokens": res.tokens_used,
                },
                "ummi_trace": {
                    "order": root_module.manifest.order,
                    "status": res.status,
                    "confidence": res.confidence,
                    "trace_summary": res.trace_summary,
                },
            })

    return UMMIGatewayHandler


# =============================================================================
# 2. END-TO-END SELF-TEST: FRACTAL CLOSURE OVER LIVE LOCALHOST HTTP
# =============================================================================

def run_gateway_demo() -> None:
    sb = Scratchpad()

    # Build an Order-3 black-box system from Swappable Order-1 modules
    sql_local = SwappableOrder1Module(
        "sql-3b", ["sql"], sb,
        CallableBackend(
            BackendProfile("ollama-local", "qwen2.5:3b", "lightweight", 140, 1.0),
            lambda req, _: BackendResult({"sql": "SELECT id FROM users WHERE status_code = 1;"}, 0.92, 115),
        ),
    )
    verifier = SwappableOrder1Module(
        "verify-1b", ["verify"], sb,
        CallableBackend(
            BackendProfile("symbolic-tool", "sql-check-v1", "deterministic", 5, 0.01),
            lambda req, s: BackendResult({"passed": True}, 0.99, 0),
        ),
    )
    lookup = SwappableOrder1Module(
        "schema-1b", ["schema"], sb,
        CallableBackend(
            BackendProfile("symbolic-tool", "schema-db", "deterministic", 5, 0.01),
            lambda req, _: BackendResult({"verified_rule": "active users have status_code = 1"}, 0.99, 0),
        ),
    )

    order2 = Order2PlasticCascade(
        Manifest("sql-domain-o2", 2, ["sql"], 200, 1.2),
        sb,
        specialists={"sql-3b": sql_local},
        verifier=verifier,
        trust_matrix=PlasticTrustMatrix({"sql-3b": 0.92}),
    )
    order3 = Order3AdaptiveMetaAgent(
        Manifest("fractal-meta-o3", 3, ["sql", "end_to_end"], 400, 2.0),
        sb,
        domain_solver=order2,
        schema_lookup=lookup,
    )

    # Launch the HTTP gateway on an ephemeral local port
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_gateway_handler(order3, sb))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        # Test 1: Standard client discovers the Order-3 black box via GET /v1/models
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models") as resp:
            models_data = json.loads(resp.read().decode("utf-8"))
        print("=== 1. GET /v1/models (Black-Box Discovery) ===")
        print(json.dumps(models_data["data"][0], indent=2))

        # Test 2: Fractal Closure! Plug the remote Order-3 HTTP server into an Order-4
        # machine as a single OpenAICompatibleBackend socket!
        remote_o3_as_socket = OpenAICompatibleBackend(
            BackendProfile("ummi-http", "fractal-meta-o3", "frontier", median_ms=400, relative_cost=2.0),
            endpoint_url=f"http://127.0.0.1:{port}/v1/chat/completions",
            api_key="local-none",
            system_prompt="Return structured JSON.",
        )
        sb_outer = Scratchpad()
        outer_ref = sb_outer.create()
        o4_node = SwappableOrder1Module("remote-o3-node", ["sql"], sb_outer, remote_o3_as_socket)
        res = o4_node.invoke(
            Request("Fetch active user IDs", {}, outer_ref, Budget(4, 5000, 1000))
        )
        print("\n=== 2. FRACTAL CLOSURE (Order-4 calling Order-3 over HTTP /v1/chat/completions) ===")
        print(f"Status: {res.status} | Confidence: {res.confidence} | Tokens: {res.tokens_used}")
        print(f"Output: {res.output}")
        print(f"Outer Trace: {res.trace_summary}")
    finally:
        server.shutdown()


if __name__ == "__main__":
    run_gateway_demo()
