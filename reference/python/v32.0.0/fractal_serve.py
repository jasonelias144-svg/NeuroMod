from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from typing import Any, Dict, List, Optional

from fractal_blueprint import SAMPLE_BLUEPRINT_JSON
from fractal_package import PackageMetadata, SubstrateSpec, export_package, load_package
from substrate_resolvers import StandardBackendResolver, serve_package_http


# =============================================================================
# 1. SUBCOMMAND HANDLERS (init-demo | verify | inspect | serve)
# =============================================================================

def cmd_init_demo(out_dir: str) -> int:
    bp = json.loads(SAMPLE_BLUEPRINT_JSON)
    substrates = [
        SubstrateSpec("reflex-1b", ["qa"], "mock", "qwen2.5:1.5b", "lightweight", 20, 0.2),
        SubstrateSpec("draft-3b", ["draft"], "mock", "Qwen/Qwen2.5-3B-Instruct", "lightweight", 60, 1.0),
        SubstrateSpec("polish-3b", ["polish"], "mock", "Qwen/Qwen2.5-3B-Instruct", "lightweight", 50, 1.0),
    ]
    meta = PackageMetadata(
        name=os.path.basename(os.path.abspath(out_dir)),
        version="0.1.0",
        description="Reference Order-3 Fractal Model (Subsumption -> Pipeline) ready for OpenAI-compatible serving.",
        eval_metrics={"accuracy": 0.94, "avg_latency_ms": 38.0},
    )
    manifest = export_package(out_dir, meta, bp, substrates)
    print(f"Exported demo Fractal Model package to: {out_dir}")
    print(f"Files ({len(manifest['files'])}): {', '.join(manifest['files'])}")
    return 0


def cmd_verify(package_dir: str) -> int:
    resolver = StandardBackendResolver(offline_mock=True)
    try:
        root, manifest = load_package(package_dir, backend_resolver=resolver, verify_checksums=True)
        if getattr(root, "_l1_cache", None) is not None:
            root._l1_cache.close()
        meta = manifest["metadata"]
        print(
            f"VERIFIED OK: {meta['name']} v{meta['version']} "
            f"(root={root.manifest.id}, order={root.manifest.order}, files={len(manifest['sha256'])})"
        )
        return 0
    except Exception as exc:
        print(f"VERIFICATION FAILED: {exc}")
        return 1


def _format_tree(node: Dict[str, Any], indent: int = 0) -> List[str]:
    pad = "  " * indent
    if node.get("type") == "ref":
        return [f"{pad}- [O1 ref] {node['module_id']}"]
    lines = [
        f"{pad}- [{node.get('kernel', 'promoted')}] {node['id']} "
        f"(l1_cache={bool(node.get('l1_cache'))}, caps={node.get('capabilities', [])})"
    ]
    for child in node.get("children", []):
        lines.extend(_format_tree(child, indent + 1))
    return lines


def cmd_inspect(package_dir: str) -> int:
    with open(os.path.join(package_dir, "fractal_model.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)
    with open(os.path.join(package_dir, "blueprint.json"), "r", encoding="utf-8") as f:
        bp = json.load(f)
    with open(os.path.join(package_dir, "substrates.json"), "r", encoding="utf-8") as f:
        subs = json.load(f)

    meta = manifest["metadata"]
    print(f"Package : {meta['name']} v{meta['version']} ({meta.get('license', 'unknown')})")
    print(f"Schema  : {manifest['schema_version']}")
    print("Topology:")
    for line in _format_tree(bp, indent=1):
        print(line)
    print("Substrates:")
    for s in subs:
        print(f"  - {s['module_id']}: provider={s['provider']} model={s['model_ref']} caps={s['capabilities']}")
    return 0


def cmd_serve(
    package_dir: str,
    host: str,
    port: int,
    ollama_url: str,
    openai_url: Optional[str],
    offline_mock: bool,
    cache_dir: Optional[str],
) -> int:
    resolver = StandardBackendResolver(
        ollama_url=ollama_url,
        openai_url=openai_url,
        offline_mock=offline_mock,
    )
    server, root, manifest = serve_package_http(
        package_dir=package_dir,
        host=host,
        port=port,
        resolver=resolver,
        cache_dir=cache_dir,
        verify_checksums=True,
    )
    meta = manifest["metadata"]
    print(
        f"Serving {meta['name']} v{meta['version']} (id={root.manifest.id}, order={root.manifest.order}) "
        f"on http://{host}:{port}/v1/chat/completions"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Fractal HTTP Gateway.")
    finally:
        server.server_close()
        if getattr(root, "_l1_cache", None) is not None:
            root._l1_cache.close()
    return 0


# =============================================================================
# 2. CLI ARGUMENT PARSER
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fractal_serve.py",
        description="Package, verify, inspect, and serve Open-Source Fractal Models.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init-demo", help="Export a runnable Order-3 demo Fractal Package.")
    p_init.add_argument("--out", required=True, help="Output directory for the demo package.")

    p_ver = sub.add_parser("verify", help="Verify SHA-256 checksums and compile a Fractal Package.")
    p_ver.add_argument("--package", required=True, help="Path to Fractal Package directory.")

    p_ins = sub.add_parser("inspect", help="Display topology tree and Order-1 substrate lockfile.")
    p_ins.add_argument("--package", required=True, help="Path to Fractal Package directory.")

    p_srv = sub.add_parser("serve", help="Serve a verified Fractal Package over OpenAI-compatible HTTP.")
    p_srv.add_argument("--package", required=True, help="Path to Fractal Package directory.")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8080)
    p_srv.add_argument("--ollama-url", default="http://localhost:11434/v1/chat/completions")
    p_srv.add_argument("--openai-url", default=None)
    p_srv.add_argument("--offline-mock", action="store_true", help="Bind all remote substrates to offline mocks.")
    p_srv.add_argument("--cache-dir", default=None, help="Directory for per-order SQLite L1 caches.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "init-demo":
        return cmd_init_demo(args.out)
    if args.command == "verify":
        return cmd_verify(args.package)
    if args.command == "inspect":
        return cmd_inspect(args.package)
    if args.command == "serve":
        return cmd_serve(
            args.package,
            args.host,
            args.port,
            args.ollama_url,
            args.openai_url,
            args.offline_mock,
            args.cache_dir,
        )
    return 1


# =============================================================================
# 3. UNIT TESTS: CLI WORKFLOW (init-demo -> verify -> inspect -> tamper check)
# =============================================================================

class TestFractalServeCLI(unittest.TestCase):
    def test_cli_init_verify_and_inspect_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pkg_dir = os.path.join(tmpdir, "demo-o3")
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(main(["init-demo", "--out", pkg_dir]), 0)
                self.assertEqual(main(["verify", "--package", pkg_dir]), 0)
                self.assertEqual(main(["inspect", "--package", pkg_dir]), 0)

            out = buf.getvalue()
            self.assertIn("VERIFIED OK: demo-o3", out)
            self.assertIn("[subsumption] fractal-system-o3", out)
            self.assertIn("reflex-1b: provider=mock", out)

    def test_cli_verify_catches_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pkg_dir = os.path.join(tmpdir, "bad-o3")
            with redirect_stdout(io.StringIO()):
                main(["init-demo", "--out", pkg_dir])

            with open(os.path.join(pkg_dir, "substrates.json"), "a", encoding="utf-8") as f:
                f.write(" ")

            buf = io.StringIO()
            with redirect_stdout(buf):
                code = main(["verify", "--package", pkg_dir])
            self.assertEqual(code, 1)
            self.assertIn("VERIFICATION FAILED", buf.getvalue())


if __name__ == "__main__":
    sys.exit(main())
