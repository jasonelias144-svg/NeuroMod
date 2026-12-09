from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional

from fractal_blueprint import SAMPLE_BLUEPRINT_JSON, compile_blueprint
from fractal_hardened import ThreadSafeScratchpad
from fractal_registry import ModuleRegistry
from fractal_ummi_v2 import Budget, Request, UMMIModule
from order1_substrate import BackendProfile, BackendResult, CallableBackend, ModelBackend, SwappableOrder1Module


# =============================================================================
# 1. PORTABLE ORDER-1 SUBSTRATE SPEC & PACKAGE MANIFEST (HF-Ready Open Format)
# =============================================================================

SCHEMA_VERSION = "0.1.0"


@dataclass(frozen=True)
class SubstrateSpec:
    """
    Portable, open-source descriptor for an Order-1 leaf module so anyone
    downloading the package can bind it to local Ollama, vLLM, Hugging Face
    weights, LoRA adapters, or a custom callable backend.
    """
    module_id: str
    capabilities: List[str]
    provider: str  # e.g. "ollama" | "huggingface" | "openai_compatible" | "symbolic"
    model_ref: str  # e.g. "qwen2.5-coder:3b" or "Qwen/Qwen2.5-3B-Instruct"
    tier: str = "lightweight"
    median_ms: int = 100
    relative_cost: float = 1.0
    lora_adapter: Optional[str] = None
    license: str = "apache-2.0"


@dataclass(frozen=True)
class PackageMetadata:
    name: str
    version: str
    description: str
    license: str = "apache-2.0"
    authors: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=lambda: ["fractal-ummi", "modular-ai", "open-source"])
    eval_metrics: Dict[str, Any] = field(default_factory=dict)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _render_hf_model_card(
    meta: PackageMetadata,
    substrates: List[SubstrateSpec],
    blueprint: Dict[str, Any],
) -> str:
    """Generates a Hugging Face compatible README.md with YAML frontmatter."""
    base_models = sorted({s.model_ref for s in substrates if s.provider in ("huggingface", "ollama")})
    yaml_lines = [
        "---",
        f"license: {meta.license}",
        "library_name: fractal-ummi",
        "tags:",
    ]
    for tag in meta.tags:
        yaml_lines.append(f"  - {tag}")
    if base_models:
        yaml_lines.append("base_model:")
        for bm in base_models:
            yaml_lines.append(f"  - {bm}")
    yaml_lines.append("---")

    substrate_rows = "\n".join(
        f"| `{s.module_id}` | `{s.provider}` | `{s.model_ref}` | {', '.join(s.capabilities)} | {s.lora_adapter or 'none'} |"
        for s in substrates
    )
    metrics_block = (
        "\n".join(f"- **{k}**: `{v}`" for k, v in meta.eval_metrics.items())
        if meta.eval_metrics
        else "- Pending benchmark evaluation."
    )

    body = f"""
# {meta.name} (v{meta.version})

{meta.description}

## Architecture Overview

- **Root Module ID**: `{blueprint.get("id", blueprint.get("module_id"))}`
- **Root Kernel**: `{blueprint.get("kernel", "order-1-leaf")}`
- **Schema Version**: `{SCHEMA_VERSION}`

## Order-1 Substrates

| Module ID | Provider | Model Reference | Capabilities | LoRA Adapter |
| :--- | :--- | :--- | :--- | :--- |
{substrate_rows}

## Evaluation Metrics

{metrics_block}

## Quickstart

```python
from fractal_package import load_package

module, manifest = load_package("./{meta.name}", backend_resolver=your_resolver)
```
"""
    return "\n".join(yaml_lines) + "\n" + body.lstrip()


# =============================================================================
# 2. EXPORT & VERIFIED LOAD (Portable Open-Source Artifact Directory)
# =============================================================================

def export_package(
    output_dir: str,
    metadata: PackageMetadata,
    blueprint: Dict[str, Any],
    substrates: List[SubstrateSpec],
    trust_snapshot: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Exports a complete, self-describing Fractal Model package directory:
      - blueprint.json       (Order-1 -> Order-N declarative topology)
      - substrates.json      (Portable Order-1 backend lockfile)
      - trust_snapshot.json  (Optional learned routing weights)
      - README.md            (Hugging Face YAML Model Card)
      - fractal_model.json   (Top-level manifest + SHA-256 integrity checksums)
    """
    os.makedirs(output_dir, exist_ok=True)
    files_to_hash: List[str] = []

    bp_path = os.path.join(output_dir, "blueprint.json")
    with open(bp_path, "w", encoding="utf-8") as f:
        json.dump(blueprint, f, indent=2)
    files_to_hash.append("blueprint.json")

    sub_path = os.path.join(output_dir, "substrates.json")
    with open(sub_path, "w", encoding="utf-8") as f:
        json.dump([asdict(s) for s in substrates], f, indent=2)
    files_to_hash.append("substrates.json")

    if trust_snapshot is not None:
        trust_path = os.path.join(output_dir, "trust_snapshot.json")
        with open(trust_path, "w", encoding="utf-8") as f:
            json.dump(trust_snapshot, f, indent=2)
        files_to_hash.append("trust_snapshot.json")

    readme_path = os.path.join(output_dir, "README.md")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(_render_hf_model_card(metadata, substrates, blueprint))
    files_to_hash.append("README.md")

    checksums = {fname: _sha256_file(os.path.join(output_dir, fname)) for fname in files_to_hash}
    manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "metadata": asdict(metadata),
        "files": files_to_hash,
        "sha256": checksums,
    }
    manifest_path = os.path.join(output_dir, "fractal_model.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


def load_package(
    package_dir: str,
    backend_resolver: Callable[[SubstrateSpec], ModelBackend],
    scratchpad: Optional[ThreadSafeScratchpad] = None,
    cache_dir: Optional[str] = None,
    verify_checksums: bool = True,
) -> tuple[UMMIModule, Dict[str, Any]]:
    """
    Verifies checksums, resolves all Order-1 substrates via `backend_resolver`,
    compiles the Order-N topology via `compile_blueprint()`, and returns the
    live root UMMIModule plus its parsed package manifest.
    """
    manifest_path = os.path.join(package_dir, "fractal_model.json")
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    if verify_checksums:
        for fname, expected_hash in manifest.get("sha256", {}).items():
            fpath = os.path.join(package_dir, fname)
            if not os.path.exists(fpath):
                raise ValueError(f"Missing packaged file: {fname!r}")
            actual_hash = _sha256_file(fpath)
            if actual_hash != expected_hash:
                raise ValueError(
                    f"Checksum mismatch for {fname!r}: expected {expected_hash[:12]}..., got {actual_hash[:12]}..."
                )

    with open(os.path.join(package_dir, "substrates.json"), "r", encoding="utf-8") as f:
        raw_subs = json.load(f)
    with open(os.path.join(package_dir, "blueprint.json"), "r", encoding="utf-8") as f:
        blueprint = json.load(f)

    sb = scratchpad or ThreadSafeScratchpad()
    registry = ModuleRegistry()
    for item in raw_subs:
        spec = SubstrateSpec(**item)
        backend = backend_resolver(spec)
        registry.register(SwappableOrder1Module(spec.module_id, spec.capabilities, sb, backend))

    root = compile_blueprint(blueprint, registry, sb, cache_dir=cache_dir)
    return root, manifest


# =============================================================================
# 3. UNIT TESTS: EXPORT, CHECKSUM VERIFICATION, MODEL CARD, AND RELOAD
# =============================================================================

class TestFractalPackage(unittest.TestCase):
    def _sample_substrates(self) -> List[SubstrateSpec]:
        return [
            SubstrateSpec("reflex-1b", ["qa"], "ollama", "qwen2.5:1.5b", "lightweight", 20, 0.2),
            SubstrateSpec("draft-3b", ["draft"], "huggingface", "Qwen/Qwen2.5-3B-Instruct", "lightweight", 60, 1.0),
            SubstrateSpec("polish-3b", ["polish"], "huggingface", "Qwen/Qwen2.5-3B-Instruct", "lightweight", 50, 1.0, lora_adapter="adapters/polish-lora.safetensors"),
        ]

    def _mock_resolver(self, spec: SubstrateSpec) -> ModelBackend:
        profile = BackendProfile(spec.provider, spec.model_ref, spec.tier, spec.median_ms, spec.relative_cost)
        if spec.module_id == "reflex-1b":
            return CallableBackend(
                profile,
                lambda r, _: BackendResult({"text": "quick reflex"}, 0.92 if "easy" in r.task.lower() else 0.40, 20),
            )
        if spec.module_id == "draft-3b":
            return CallableBackend(profile, lambda r, _: BackendResult({"text": "deep draft"}, 0.94, 70))
        return CallableBackend(
            profile,
            lambda r, _: BackendResult({"text": r.payload["text"] + " + polished"}, 0.96, 55),
        )

    def test_export_verify_and_reload_portable_fractal_package(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pkg_dir = os.path.join(tmpdir, "fractal-author-o3")
            bp = json.loads(SAMPLE_BLUEPRINT_JSON)
            meta = PackageMetadata(
                name="fractal-author-o3",
                version="0.1.0",
                description="Order-3 subsumption + pipeline authoring model.",
                authors=["Fractal Architecture Lab"],
                eval_metrics={"accuracy": 0.94, "avg_latency_ms": 42.5},
            )
            exported = export_package(
                pkg_dir, meta, bp, self._sample_substrates(), trust_snapshot={"qa": {"reflex-1b": 0.91}}
            )
            self.assertEqual(exported["schema_version"], SCHEMA_VERSION)
            self.assertIn("trust_snapshot.json", exported["sha256"])

            sb = ThreadSafeScratchpad()
            root, loaded_manifest = load_package(
                pkg_dir, self._mock_resolver, scratchpad=sb, cache_dir=os.path.join(tmpdir, "cache")
            )
            self.assertEqual(loaded_manifest["metadata"]["name"], "fractal-author-o3")
            self.assertEqual(root.manifest.order, 3)

            r_easy = root.invoke(Request("Easy prompt", {}, sb.create(), Budget(3, 3000, 500)))
            self.assertEqual(r_easy.output["text"], "quick reflex")

            r_hard = root.invoke(Request("Hard essay", {}, sb.create(), Budget(3, 3000, 500)))
            self.assertEqual(r_hard.output["text"], "deep draft + polished")

            if getattr(root, "_l1_cache", None) is not None:
                root._l1_cache.close()

    def test_tampered_package_fails_integrity_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pkg_dir = os.path.join(tmpdir, "tampered-pkg")
            bp = json.loads(SAMPLE_BLUEPRINT_JSON)
            meta = PackageMetadata("tampered-pkg", "0.1.0", "Integrity test.")
            export_package(pkg_dir, meta, bp, self._sample_substrates())

            # Tamper with blueprint.json after export
            with open(os.path.join(pkg_dir, "blueprint.json"), "a", encoding="utf-8") as f:
                f.write("\n")

            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                load_package(pkg_dir, self._mock_resolver, verify_checksums=True)

    def test_exported_model_card_has_huggingface_yaml_frontmatter(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pkg_dir = os.path.join(tmpdir, "card-pkg")
            bp = json.loads(SAMPLE_BLUEPRINT_JSON)
            meta = PackageMetadata("card-pkg", "0.2.0", "HF Model Card check.", license="mit")
            export_package(pkg_dir, meta, bp, self._sample_substrates())

            with open(os.path.join(pkg_dir, "README.md"), "r", encoding="utf-8") as f:
                card = f.read()
            self.assertTrue(card.startswith("---\n"))
            self.assertIn("license: mit", card)
            self.assertIn("library_name: fractal-ummi", card)
            self.assertIn("Qwen/Qwen2.5-3B-Instruct", card)
            self.assertIn("adapters/polish-lora.safetensors", card)


if __name__ == "__main__":
    unittest.main(verbosity=2)
