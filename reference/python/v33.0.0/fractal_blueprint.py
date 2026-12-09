from __future__ import annotations

import json
import os
import tempfile
import unittest
from typing import Any, Callable, Dict, List

from fractal_hardened import ThreadSafeScratchpad
from fractal_registry import ModuleRegistry
from fractal_ummi_v2 import Budget, DownwardPriors, Request, UMMIModule
from order1_substrate import BackendProfile, BackendResult, CallableBackend, SwappableOrder1Module
from order_promotion import (
    FallbackCascadeKernel,
    OrderL1Cache,
    PipelineKernel,
    TopologyKernel,
    promote_order,
)
from subsumption_kernel import SubsumptionKernel


# =============================================================================
# 1. KERNEL FACTORY REGISTRY (Maps JSON kernel names -> TopologyKernel)
# =============================================================================

KERNEL_FACTORIES: Dict[str, Callable[[Dict[str, Any]], TopologyKernel]] = {
    "pipeline": lambda cfg: PipelineKernel(),
    "fallback_cascade": lambda cfg: FallbackCascadeKernel(),
    "subsumption": lambda cfg: SubsumptionKernel(reflex_threshold=float(cfg.get("reflex_threshold", 0.88))),
}


# =============================================================================
# 2. DECLARATIVE FRACTAL COMPILER (JSON Blueprint -> Live Order-N UMMIModule)
# =============================================================================

def compile_blueprint(
    spec: Dict[str, Any],
    registry: ModuleRegistry,
    scratchpad: ThreadSafeScratchpad,
    cache_dir: str | None = None,
) -> UMMIModule:
    """
    Recursively compiles a declarative JSON architecture blueprint into a live
    Order-N UMMIModule hierarchy using promote_order().
    """
    node_type = spec.get("type")

    if node_type == "ref":
        ref_id = spec["module_id"]
        mod = registry.get(ref_id)
        if mod is None:
            raise ValueError(f"Blueprint references unregistered module_id: {ref_id!r}")
        return mod

    if node_type == "promoted":
        mod_id = spec["id"]
        kernel_name = spec["kernel"]
        if kernel_name not in KERNEL_FACTORIES:
            raise ValueError(f"Unknown kernel {kernel_name!r}; expected one of {sorted(KERNEL_FACTORIES)}")

        raw_children = spec.get("children", [])
        if not raw_children:
            raise ValueError(f"Promoted node {mod_id!r} must declare at least one child.")

        children: List[UMMIModule] = [
            compile_blueprint(child_spec, registry, scratchpad, cache_dir=cache_dir)
            for child_spec in raw_children
        ]
        kernel = KERNEL_FACTORIES[kernel_name](spec.get("kernel_config", {}))

        l1_cache = None
        if spec.get("l1_cache") and cache_dir is not None:
            os.makedirs(cache_dir, exist_ok=True)
            l1_cache = OrderL1Cache(
                os.path.join(cache_dir, f"{mod_id}_l1.db"),
                ttl_seconds=float(spec.get("l1_ttl_seconds", 3600.0)),
            )

        promoted = promote_order(
            module_id=mod_id,
            children=children,
            kernel=kernel,
            scratchpad=scratchpad,
            emergent_capabilities=spec.get("capabilities"),
            l1_cache=l1_cache,
        )
        registry.register(promoted)
        return promoted

    raise ValueError(f"Unknown blueprint node type: {node_type!r}")


# =============================================================================
# 3. UNIT TESTS: COMPILING A HETEROGENEOUS 3-ORDER BLUEPRINT FROM JSON
# =============================================================================

SAMPLE_BLUEPRINT_JSON = """
{
  "type": "promoted",
  "id": "fractal-system-o3",
  "kernel": "subsumption",
  "kernel_config": { "reflex_threshold": 0.85 },
  "l1_cache": true,
  "capabilities": ["end_to_end_authoring"],
  "children": [
    {
      "type": "ref",
      "module_id": "reflex-1b"
    },
    {
      "type": "promoted",
      "id": "deliberative-pipe-o2",
      "kernel": "pipeline",
      "capabilities": ["verified_drafting"],
      "children": [
        { "type": "ref", "module_id": "draft-3b" },
        { "type": "ref", "module_id": "polish-3b" }
      ]
    }
  ]
}
"""


class TestFractalBlueprintCompiler(unittest.TestCase):
    def test_compile_and_execute_3_order_json_blueprint(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            sb = ThreadSafeScratchpad()
            reg = ModuleRegistry()

            # Register Order-1 leaves
            reg.register(SwappableOrder1Module(
                "reflex-1b", ["qa"], sb,
                CallableBackend(
                    BackendProfile("local", "1b", "lightweight", 20, 0.2),
                    lambda r, _: BackendResult(
                        {"text": "quick reflex"}, 0.92 if "easy" in r.task.lower() else 0.45, 25
                    ),
                ),
            ))
            reg.register(SwappableOrder1Module(
                "draft-3b", ["draft"], sb,
                CallableBackend(
                    BackendProfile("local", "3b", "lightweight", 60, 1.0),
                    lambda r, _: BackendResult({"text": "deep draft"}, 0.94, 80),
                ),
            ))
            reg.register(SwappableOrder1Module(
                "polish-3b", ["polish"], sb,
                CallableBackend(
                    BackendProfile("local", "3b", "lightweight", 50, 1.0),
                    lambda r, _: BackendResult({"text": r.payload["text"] + " + polished"}, 0.95, 60),
                ),
            ))

            spec = json.loads(SAMPLE_BLUEPRINT_JSON)
            root = compile_blueprint(spec, reg, sb, cache_dir=tmpdir)

            self.assertEqual(root.manifest.id, "fractal-system-o3")
            self.assertEqual(root.manifest.order, 3)
            self.assertIsNotNone(reg.get("deliberative-pipe-o2"))

            # Easy prompt -> reflex wins & inhibits Order-2 pipeline
            r_easy = root.invoke(Request("Easy question", {}, sb.create(), Budget(3, 3000, 500)))
            self.assertEqual(r_easy.output["text"], "quick reflex")

            # Hard prompt -> Order-2 pipeline subsumes reflex
            r_hard = root.invoke(Request("Hard architecture question", {}, sb.create(), Budget(3, 3000, 500)))
            self.assertEqual(r_hard.output["text"], "deep draft + polished")

            # Repeat hard prompt -> Order-3 L1 cache hit with 0 tokens!
            r_cached = root.invoke(Request("hard architecture question", {}, sb.create(), Budget(3, 3000, 500)))
            self.assertEqual(r_cached.tokens_used, 0)
            self.assertIn("L1_cache_hit", r_cached.trace_summary)

            if root._l1_cache is not None:
                root._l1_cache.close()

    def test_invalid_blueprint_fails_fast(self) -> None:
        sb = ThreadSafeScratchpad()
        reg = ModuleRegistry()
        with self.assertRaises(ValueError):
            compile_blueprint({"type": "ref", "module_id": "missing"}, reg, sb)
        with self.assertRaises(ValueError):
            compile_blueprint({"type": "promoted", "id": "bad", "kernel": "unknown", "children": []}, reg, sb)


if __name__ == "__main__":
    unittest.main(verbosity=2)
