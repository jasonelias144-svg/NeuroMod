from __future__ import annotations

import ast
import json
import os
import re
import sqlite3
import tempfile
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from typing import Any, Callable, Dict, Optional, Tuple

from fractal_hardened import ResilientOpenAIBackend, ThreadSafeScratchpad
from fractal_package import PackageMetadata, SubstrateSpec, export_package, load_package
from neurogenic_colony import load_neurogenic_package
from neurogenic_kernel import MicroPerceptronBackend, StemCellFactory
from order1_substrate import BackendProfile, BackendResult, CallableBackend, ModelBackend
from ummi_gateway import make_gateway_handler


# =============================================================================
# 1. BUILT-IN SYMBOLIC VERIFIER BACKENDS (Deterministic Order-1 Tools)
# =============================================================================

def _symbolic_sql_verifier(req: Any, _sb: Any) -> BackendResult:
    sql = str(req.payload.get("sql", req.task)).strip()
    try:
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE TABLE users (id INTEGER, status_code INTEGER);")
        conn.execute("INSERT INTO users VALUES (1, 1), (2, 0), (3, 1);")
        rows = conn.execute(sql).fetchall()
        conn.close()
        return BackendResult({"verified": True, "rows": rows, "sql": sql}, 0.99, 1)
    except Exception as exc:
        return BackendResult({"verified": False, "error": str(exc), "sql": sql}, 0.10, 1)


def _symbolic_python_ast_verifier(req: Any, _sb: Any) -> BackendResult:
    code = str(req.payload.get("code", req.task))
    try:
        ast.parse(code)
        return BackendResult({"verified": True, "code": code}, 0.99, 1)
    except SyntaxError as exc:
        return BackendResult({"verified": False, "error": str(exc), "code": code}, 0.10, 1)


def _symbolic_regex_verifier(req: Any, _sb: Any) -> BackendResult:
    pattern = str(req.payload.get("pattern", req.task))
    try:
        re.compile(pattern)
        return BackendResult({"verified": True, "pattern": pattern}, 0.99, 1)
    except re.error as exc:
        return BackendResult({"verified": False, "error": str(exc), "pattern": pattern}, 0.10, 1)


SYMBOLIC_TOOLS: Dict[str, Callable[[Any, Any], BackendResult]] = {
    "sql_verifier": _symbolic_sql_verifier,
    "python_ast_verifier": _symbolic_python_ast_verifier,
    "regex_verifier": _symbolic_regex_verifier,
}


# =============================================================================
# 2. STANDARD PLUGGABLE SUBSTRATE RESOLVER
# =============================================================================

class StandardBackendResolver:
    """
    Maps portable SubstrateSpec entries from an open-source Fractal Package
    to live ModelBackend instances:
      - "ollama"            -> ResilientOpenAIBackend (local Ollama endpoint)
      - "openai_compatible" -> ResilientOpenAIBackend (vLLM / llama.cpp / TGI / API)
      - "huggingface"       -> ResilientOpenAIBackend (TGI / vLLM / Inference Endpoint)
      - "micro_nn"          -> MicroPerceptronBackend (online trainable Order-1 NN)
      - "symbolic"          -> Deterministic Python verifier tool
      - "mock"              -> Deterministic offline stub for CI / quick testing

    Third-party developers can register custom providers (PyTorch, MLX, ONNX,
    custom neurogenic nets) via `register_provider(name, fn)`.
    """

    def __init__(
        self,
        ollama_url: str = "http://localhost:11434/v1/chat/completions",
        openai_url: Optional[str] = None,
        api_key: Optional[str] = None,
        offline_mock: bool = False,
    ) -> None:
        self.ollama_url = ollama_url
        self.openai_url = openai_url or os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1/chat/completions")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "local")
        self.offline_mock = offline_mock
        self._custom_providers: Dict[str, Callable[[SubstrateSpec], ModelBackend]] = {}

    def register_provider(self, provider_name: str, factory: Callable[[SubstrateSpec], ModelBackend]) -> None:
        self._custom_providers[provider_name] = factory

    def _default_system_prompt(self, spec: SubstrateSpec) -> str:
        caps = ", ".join(spec.capabilities) if spec.capabilities else "general"
        return (
            f"You are Order-1 UMMI module '{spec.module_id}' specialized in [{caps}]. "
            "Respond with strict JSON containing your output fields and a numeric 'confidence' (0.0-1.0)."
        )

    def __call__(self, spec: SubstrateSpec) -> ModelBackend:
        if spec.provider in self._custom_providers:
            return self._custom_providers[spec.provider](spec)

        profile = BackendProfile(spec.provider, spec.model_ref, spec.tier, spec.median_ms, spec.relative_cost)

        if spec.provider == "micro_nn":
            return MicroPerceptronBackend(spec.model_ref)

        if spec.provider == "symbolic":
            fn = SYMBOLIC_TOOLS.get(spec.model_ref)
            if fn is None:
                raise ValueError(
                    f"Unknown symbolic tool {spec.model_ref!r}; available: {sorted(SYMBOLIC_TOOLS)}"
                )
            return CallableBackend(profile, fn)

        if spec.provider == "mock" or self.offline_mock:
            return CallableBackend(
                profile,
                lambda req, _sb, s=spec: BackendResult(
                    {"text": f"[{s.module_id}] {req.task}", "model": s.model_ref}, 0.90, 20
                ),
            )

        if spec.provider == "ollama":
            return ResilientOpenAIBackend(
                profile=profile,
                endpoint_url=self.ollama_url,
                api_key="ollama",
                system_prompt=self._default_system_prompt(spec),
            )

        if spec.provider in ("openai_compatible", "huggingface"):
            return ResilientOpenAIBackend(
                profile=profile,
                endpoint_url=self.openai_url,
                api_key=self.api_key,
                system_prompt=self._default_system_prompt(spec),
            )

        raise ValueError(f"Unsupported substrate provider: {spec.provider!r}")


# =============================================================================
# 3. ONE-LINE HTTP PACKAGE SERVER (Load Verified HF Package -> Serve OpenAI API)
# =============================================================================

def serve_package_http(
    package_dir: str,
    host: str = "127.0.0.1",
    port: int = 8080,
    resolver: Optional[StandardBackendResolver] = None,
    cache_dir: Optional[str] = None,
    verify_checksums: bool = True,
) -> Tuple[ThreadingHTTPServer, Any, Dict[str, Any]]:
    """
    Loads a checksum-verified Fractal Package (standard or neurogenic) and
    returns a ready-to-run OpenAI-compatible ThreadingHTTPServer.
    """
    sb = ThreadSafeScratchpad()
    res = resolver or StandardBackendResolver()

    with open(os.path.join(package_dir, "blueprint.json"), "r", encoding="utf-8") as f:
        bp_text = f.read()

    if '"neurogenic_pool"' in bp_text:
        default_stem = StemCellFactory(
            lambda cid, dom, _sb: res(SubstrateSpec(cid, [dom], "mock", f"{dom}-cell"))
        )
        root, manifest = load_neurogenic_package(
            package_dir,
            backend_resolver=res,
            stem_factory_resolver=lambda _: default_stem,
            scratchpad=sb,
            cache_dir=cache_dir,
            verify_checksums=verify_checksums,
        )
    else:
        root, manifest = load_package(
            package_dir,
            backend_resolver=res,
            scratchpad=sb,
            cache_dir=cache_dir,
            verify_checksums=verify_checksums,
        )

    server = ThreadingHTTPServer((host, port), make_gateway_handler(root, sb))
    return server, root, manifest


# =============================================================================
# 4. UNIT TESTS: RESOLVER DISPATCH, CUSTOM PROVIDERS, AND LIVE HTTP SERVING
# =============================================================================

class TestSubstrateResolvers(unittest.TestCase):
    def test_resolves_ollama_openai_micro_nn_and_symbolic_providers(self) -> None:
        resolver = StandardBackendResolver()
        sb = ThreadSafeScratchpad()

        b_ollama = resolver(SubstrateSpec("m1", ["qa"], "ollama", "qwen2.5:1.5b"))
        self.assertIsInstance(b_ollama, ResilientOpenAIBackend)
        self.assertIn("11434", b_ollama.endpoint_url)

        b_hf = resolver(SubstrateSpec("m2", ["code"], "huggingface", "Qwen/Qwen2.5-3B-Instruct"))
        self.assertIsInstance(b_hf, ResilientOpenAIBackend)

        b_nn = resolver(SubstrateSpec("m3", ["signal"], "micro_nn", "micro-1"))
        self.assertIsInstance(b_nn, MicroPerceptronBackend)

        b_sym = resolver(SubstrateSpec("m4", ["sql_verify"], "symbolic", "sql_verifier"))
        from fractal_ummi_v2 import Budget, Request
        ok_res = b_sym.generate(Request("SELECT COUNT(*) FROM users WHERE status_code = 1;", {}, sb.create(), Budget(1, 500, 50)), sb)
        self.assertTrue(ok_res.output["verified"])
        self.assertEqual(ok_res.output["rows"], [(2,)])

    def test_custom_provider_extension_hook(self) -> None:
        resolver = StandardBackendResolver()
        resolver.register_provider(
            "pytorch_neurogenic",
            lambda spec: CallableBackend(
                BackendProfile(spec.provider, spec.model_ref, spec.tier, spec.median_ms, spec.relative_cost),
                lambda req, _sb: BackendResult({"text": f"pt:{spec.model_ref}:{req.task}"}, 0.95, 10),
            ),
        )
        backend = resolver(SubstrateSpec("pt-0", ["vision"], "pytorch_neurogenic", "neuro-stem-v1"))
        from fractal_ummi_v2 import Budget, Request
        res = backend.generate(Request("scan", {}, "ref", Budget(1, 500, 50)), ThreadSafeScratchpad())
        self.assertEqual(res.output["text"], "pt:neuro-stem-v1:scan")

    def test_serve_package_http_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pkg_dir = os.path.join(tmpdir, "open-fractal-demo")
            bp = {
                "type": "promoted",
                "id": "open-fractal-o2",
                "kernel": "pipeline",
                "capabilities": ["qa"],
                "children": [{"type": "ref", "module_id": "worker-1"}],
            }
            subs = [SubstrateSpec("worker-1", ["qa"], "mock", "demo-3b")]
            export_package(pkg_dir, PackageMetadata("open-fractal-demo", "0.1.0", "HTTP serve test"), bp, subs)

            server, root, manifest = serve_package_http(pkg_dir, host="127.0.0.1", port=0)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5) as r_mod:
                    models = json.loads(r_mod.read().decode("utf-8"))
                self.assertEqual(models["data"][0]["id"], "open-fractal-o2")

                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=json.dumps({
                        "model": "open-fractal-o2",
                        "messages": [{"role": "user", "content": "ping open source"}],
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                parsed = json.loads(body["choices"][0]["message"]["content"])
                self.assertEqual(parsed["text"], "[worker-1] ping open source")
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
