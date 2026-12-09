from __future__ import annotations

import json
import os
import tempfile
import unittest
from dataclasses import asdict
from typing import Any, Callable, Dict, List, Optional, Tuple

from fractal_blueprint import KERNEL_FACTORIES, compile_blueprint
from fractal_hardened import ThreadSafeScratchpad
from fractal_package import PackageMetadata, SubstrateSpec, export_package, load_package
from fractal_registry import ModuleRegistry
from fractal_ummi_v2 import Budget, Request, UMMIModule
from neurogenic_kernel import MicroPerceptronBackend, NeurogenicPoolKernel, StemCellFactory, SynapseState
from order1_substrate import BackendProfile, BackendResult, CallableBackend, ModelBackend, SwappableOrder1Module
from order_promotion import PromotedOrderModule, promote_order


# =============================================================================
# 1. ORDER-AGNOSTIC STEM FACTORY (Spawns Order-1 Leaves OR Order-K Colonies)
# =============================================================================

class HigherOrderStemFactory:
    """
    Generalized pluripotent progenitor for Order-N NeurogenicPoolKernels.
    Instead of only spawning Order-1 leaves, `spawn_module_fn` can differentiate
    an entire Order-(N-1) sub-colony (e.g., an Order-2 NeurogenicPool or Pipeline).
    """

    def __init__(
        self,
        spawn_module_fn: Callable[[str, str, ThreadSafeScratchpad, Optional[ModuleRegistry]], UMMIModule],
        id_prefix: str = "colony",
    ) -> None:
        self._spawn_module_fn = spawn_module_fn
        self._id_prefix = id_prefix
        self._counter = 0

    def differentiate(
        self,
        domain: str,
        scratchpad: ThreadSafeScratchpad,
        registry: Optional[ModuleRegistry] = None,
    ) -> UMMIModule:
        self._counter += 1
        mod_id = f"{self._id_prefix}-{domain}-{self._counter}"
        mod = self._spawn_module_fn(mod_id, domain, scratchpad, registry)
        if registry is not None:
            registry.register(mod)
        return mod


# =============================================================================
# 2. RECURSIVE LIVING COLONY SNAPSHOTTER (Topology + Synapses + Micro-NN Weights)
# =============================================================================

def snapshot_colony(
    root: UMMIModule,
    provider_overrides: Optional[Dict[str, Tuple[str, str]]] = None,
) -> Tuple[Dict[str, Any], List[SubstrateSpec], Dict[str, Any]]:
    """
    Recursively walks a living Order-N fractal hierarchy and captures:
      1. `blueprint`: the exact current topology (including newly differentiated
         and excluding pruned children at every order).
      2. `substrates`: portable Order-1 SubstrateSpecs for every surviving leaf.
      3. `colony_state`: per-node synaptic Q-values / step counters + serialized
         weights for any MicroPerceptronBackend leaves.
    """
    substrates_by_id: Dict[str, SubstrateSpec] = {}
    synapses_by_node: Dict[str, Dict[str, Any]] = {}
    micro_nn_weights: Dict[str, Dict[str, Any]] = {}
    overrides = provider_overrides or {}

    def _walk(node: UMMIModule) -> Dict[str, Any]:
        if isinstance(node, PromotedOrderModule):
            kernel = node._kernel
            k_cfg: Dict[str, Any] = {}
            if isinstance(kernel, NeurogenicPoolKernel):
                k_cfg = {
                    "spawn_threshold": kernel.spawn_threshold,
                    "prune_q_threshold": kernel.prune_q_threshold,
                    "min_population": kernel.min_population,
                    "max_population": kernel.max_population,
                    "min_age_steps": kernel.min_age_steps,
                    "alpha": kernel.alpha,
                }
                synapses_by_node[node.manifest.id] = {
                    "step": kernel._step,
                    "synapses": {mid: asdict(st) for mid, st in kernel._synapses.items()},
                }

            return {
                "type": "promoted",
                "id": node.manifest.id,
                "kernel": kernel.name,
                "kernel_config": k_cfg,
                "l1_cache": node._l1_cache is not None,
                "capabilities": list(node.manifest.capabilities),
                "children": [_walk(c) for c in node._children],
            }

        # Order-1 leaf
        mid = node.manifest.id
        if mid not in substrates_by_id:
            backend = getattr(node, "_backend", None)
            profile = getattr(backend, "profile", None)
            default_prov = profile.provider if profile else "local"
            default_ref = profile.model_name if profile else mid
            prov, mref = overrides.get(mid, (default_prov, default_ref))
            substrates_by_id[mid] = SubstrateSpec(
                module_id=mid,
                capabilities=list(node.manifest.capabilities),
                provider=prov,
                model_ref=mref,
                tier=profile.tier if profile else "lightweight",
                median_ms=node.manifest.median_ms,
                relative_cost=node.manifest.relative_cost,
            )
            if isinstance(backend, MicroPerceptronBackend):
                micro_nn_weights[mid] = {
                    "weights": list(backend.weights),
                    "bias": float(backend.bias),
                    "lr": float(backend.lr),
                }
        return {"type": "ref", "module_id": mid}

    blueprint = _walk(root)
    colony_state = {
        "synapses_by_node": synapses_by_node,
        "micro_nn_weights": micro_nn_weights,
    }
    return blueprint, list(substrates_by_id.values()), colony_state


# =============================================================================
# 3. EXPORT & HYDRATED RESUME AS HUGGING FACE READY FRACTAL PACKAGE
# =============================================================================

def export_neurogenic_package(
    output_dir: str,
    metadata: PackageMetadata,
    root: UMMIModule,
    provider_overrides: Optional[Dict[str, Tuple[str, str]]] = None,
) -> Dict[str, Any]:
    """Snapshots a living multi-order neurogenic colony into a verified HF package."""
    bp, substrates, colony_state = snapshot_colony(root, provider_overrides=provider_overrides)
    return export_package(
        output_dir=output_dir,
        metadata=metadata,
        blueprint=bp,
        substrates=substrates,
        trust_snapshot=colony_state,
    )


def load_neurogenic_package(
    package_dir: str,
    backend_resolver: Callable[[SubstrateSpec], ModelBackend],
    stem_factory_resolver: Callable[[str], Any],
    scratchpad: Optional[ThreadSafeScratchpad] = None,
    cache_dir: Optional[str] = None,
    verify_checksums: bool = True,
) -> Tuple[UMMIModule, Dict[str, Any]]:
    """
    Verifies SHA-256 checksums, restores trained MicroPerceptronBackend weights,
    recompiles all Order-N NeurogenicPoolKernels, and hydrates exact synaptic
    Q-values so the colony resumes right where it left off.
    """
    sb = scratchpad or ThreadSafeScratchpad()
    registry = ModuleRegistry()

    # Load saved colony state first so MicroPerceptronBackend weights can be hydrated
    trust_path = os.path.join(package_dir, "trust_snapshot.json")
    colony_state: Dict[str, Any] = {}
    if os.path.exists(trust_path):
        with open(trust_path, "r", encoding="utf-8") as f:
            colony_state = json.load(f)

    nn_weights = colony_state.get("micro_nn_weights", {})
    synapses_by_node = colony_state.get("synapses_by_node", {})

    def _hydrating_backend_resolver(spec: SubstrateSpec) -> ModelBackend:
        backend = backend_resolver(spec)
        if isinstance(backend, MicroPerceptronBackend) and spec.module_id in nn_weights:
            saved = nn_weights[spec.module_id]
            backend.weights = list(saved["weights"])
            backend.bias = float(saved["bias"])
            backend.lr = float(saved["lr"])
        return backend

    # Temporarily register a neurogenic_pool factory in KERNEL_FACTORIES for compile_blueprint
    prev_factory = KERNEL_FACTORIES.get("neurogenic_pool")

    def _neurogenic_factory(cfg: Dict[str, Any]) -> NeurogenicPoolKernel:
        node_hint = str(cfg.get("_node_id", "default"))
        return NeurogenicPoolKernel(
            stem_factory=stem_factory_resolver(node_hint),
            registry=registry,
            spawn_threshold=float(cfg.get("spawn_threshold", 0.70)),
            prune_q_threshold=float(cfg.get("prune_q_threshold", 0.35)),
            min_population=int(cfg.get("min_population", 1)),
            max_population=int(cfg.get("max_population", 8)),
            min_age_steps=int(cfg.get("min_age_steps", 3)),
            alpha=float(cfg.get("alpha", 0.35)),
        )

    KERNEL_FACTORIES["neurogenic_pool"] = _neurogenic_factory
    try:
        root, manifest = load_package(
            package_dir,
            backend_resolver=_hydrating_backend_resolver,
            scratchpad=sb,
            cache_dir=cache_dir,
            verify_checksums=verify_checksums,
        )
    finally:
        if prev_factory is None:
            KERNEL_FACTORIES.pop("neurogenic_pool", None)
        else:
            KERNEL_FACTORIES["neurogenic_pool"] = prev_factory

    # Hydrate synaptic Q-values across every order in the compiled hierarchy
    def _hydrate_synapses(node: UMMIModule) -> None:
        if isinstance(node, PromotedOrderModule):
            if isinstance(node._kernel, NeurogenicPoolKernel) and node.manifest.id in synapses_by_node:
                saved_node = synapses_by_node[node.manifest.id]
                node._kernel._step = int(saved_node.get("step", 0))
                node._kernel._synapses = {
                    mid: SynapseState(**sdict) for mid, sdict in saved_node.get("synapses", {}).items()
                }
            for child in node._children:
                _hydrate_synapses(child)

    _hydrate_synapses(root)
    return root, manifest


# =============================================================================
# 4. UNIT TESTS: MULTI-ORDER NEUROGENESIS + EXPORT/RESUME HF SNAPSHOT
# =============================================================================

class TestNeurogenicColony(unittest.TestCase):
    def _build_multi_order_colony(self, sb: ThreadSafeScratchpad, reg: ModuleRegistry) -> PromotedOrderModule:
        # Order-1 seed leaves: a generalist + a trainable MicroPerceptronBackend
        gen_leaf = SwappableOrder1Module(
            "gen-o1", ["general"], sb,
            CallableBackend(
                BackendProfile("local", "qwen2.5:1.5b", "lightweight", 15, 0.2),
                lambda r, _: BackendResult({"text": "generic guess"}, 0.40, 20),
            ),
        )
        signal_leaf = SwappableOrder1Module("signal-nn-o1", ["signal"], sb, MicroPerceptronBackend("signal-nn", lr=0.9))
        reg.register(gen_leaf)
        reg.register(signal_leaf)

        def make_o1_specialist(cell_id: str, domain: str, _sb: ThreadSafeScratchpad) -> ModelBackend:
            return CallableBackend(
                BackendProfile("ollama", f"{domain}-3b", "lightweight", 25, 0.5),
                lambda r, _sb, d=domain: BackendResult(
                    {"text": f"[{d}] specialist solved: {r.task}"},
                    0.94 if r.payload.get("domain") == d else 0.35,
                    30,
                ),
            )

        o1_stem = StemCellFactory(make_o1_specialist, id_prefix="leaf")

        # Initial Order-2 generalist colony
        o2_general = promote_order(
            "colony-general-o2",
            [gen_leaf, signal_leaf],
            NeurogenicPoolKernel(stem_factory=o1_stem, registry=reg, spawn_threshold=0.70, max_population=4),
            sb,
            emergent_capabilities=["general", "signal"],
        )
        reg.register(o2_general)

        # Order-3 stem factory spawns entire Order-2 neurogenic sub-colonies for novel domains!
        def spawn_o2_colony(
            col_id: str, domain: str, _sb: ThreadSafeScratchpad, _reg: Optional[ModuleRegistry]
        ) -> UMMIModule:
            seed = o1_stem.differentiate(domain, _sb, registry=_reg)
            return promote_order(
                col_id,
                [seed],
                NeurogenicPoolKernel(stem_factory=o1_stem, registry=_reg, spawn_threshold=0.70, max_population=4),
                _sb,
                emergent_capabilities=[domain],
            )

        o3_root = promote_order(
            "macro-colony-o3",
            [o2_general],
            NeurogenicPoolKernel(
                stem_factory=HigherOrderStemFactory(spawn_o2_colony, id_prefix="o2-sub"),
                registry=reg,
                spawn_threshold=0.75,
                max_population=4,
            ),
            sb,
            emergent_capabilities=["hierarchical_neurogenesis"],
        )
        reg.register(o3_root)
        return o3_root

    def test_multi_order_neurogenesis_order3_spawns_and_prunes_order2_colonies(self) -> None:
        sb = ThreadSafeScratchpad()
        reg = ModuleRegistry()
        o3 = self._build_multi_order_colony(sb, reg)
        self.assertEqual(o3.manifest.order, 3)
        self.assertEqual(len(o3._children), 1)

        # Novel domain triggers Order-3 to spawn a new Order-2 sub-colony (with its own Order-1 specialist)
        # Note: o2_general will also differentiate on first try, so to test O3 spawning directly,
        # lower o2_general's max_population to its current size so O2 cannot handle the novel domain alone.
        o3._children[0]._kernel.max_population = len(o3._children[0]._children)

        res = o3.invoke(Request("Analyze fugue voice leading", {"domain": "music_harmony"}, sb.create(), Budget(3, 3000, 500)))
        self.assertEqual(res.confidence, 0.94)
        self.assertIn("[music_harmony]", res.output["text"])
        self.assertEqual(len(o3._children), 2)
        self.assertEqual(o3._children[1].manifest.order, 2)
        self.assertEqual(o3._kernel.events[0].event_type, "differentiated")

    def test_export_and_resume_grown_multi_order_colony_as_hf_package(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            sb1 = ThreadSafeScratchpad()
            reg1 = ModuleRegistry()
            o3 = self._build_multi_order_colony(sb1, reg1)
            o3._children[0]._kernel.max_population = len(o3._children[0]._children)

            # 1. Train the Order-1 micro neural net online + grow an Order-2 music_harmony colony
            for _ in range(5):
                o3.invoke(
                    Request("train", {"domain": "signal", "features": [1.0, 1.0, 0.5], "target": 1.0}, sb1.create(), Budget(3, 3000, 500))
                )
            o3.invoke(Request("Counterpoint check", {"domain": "music_harmony"}, sb1.create(), Budget(3, 3000, 500)))

            trained_weights = list(reg1.get("signal-nn-o1")._backend.weights)
            saved_o3_synapses = dict(o3._kernel.synapses)

            # 2. Export grown multi-order colony as Hugging Face package
            pkg_dir = os.path.join(tmpdir, "grown-neuro-colony-o3")
            meta = PackageMetadata(
                name="grown-neuro-colony-o3",
                version="0.1.0",
                description="Multi-order neurogenic colony snapshot with hydrated synapses and micro-NN weights.",
            )
            export_neurogenic_package(pkg_dir, meta, o3)

            # 3. Resume on a clean scratchpad & verify topology, synapses, and trained weights
            def resolver(spec: SubstrateSpec) -> ModelBackend:
                if spec.provider == "micro_nn":
                    return MicroPerceptronBackend(spec.model_ref)
                domain = spec.capabilities[0] if spec.capabilities else "general"
                return CallableBackend(
                    BackendProfile(spec.provider, spec.model_ref, spec.tier, spec.median_ms, spec.relative_cost),
                    lambda r, _sb, d=domain: BackendResult(
                        {"text": f"[{d}] resumed: {r.task}"},
                        0.94 if r.payload.get("domain") == d else 0.35,
                        25,
                    ),
                )

            dummy_stem = StemCellFactory(
                lambda cid, dom, _sb: CallableBackend(
                    BackendProfile("local", cid, "lightweight", 20, 0.5),
                    lambda r, _: BackendResult({"text": "new"}, 0.90, 20),
                )
            )
            sb2 = ThreadSafeScratchpad()
            resumed, manifest = load_neurogenic_package(
                pkg_dir, backend_resolver=resolver, stem_factory_resolver=lambda _: dummy_stem, scratchpad=sb2
            )

            self.assertEqual(manifest["metadata"]["name"], "grown-neuro-colony-o3")
            self.assertEqual(resumed.manifest.order, 3)
            self.assertEqual(len(resumed._children), len(o3._children))
            # Verify Order-3 synaptic Q-values hydrated identically
            for mid, syn in saved_o3_synapses.items():
                self.assertAlmostEqual(resumed._kernel.synapses[mid].q_value, syn.q_value, places=4)
            # Verify MicroPerceptronBackend weights hydrated identically
            resumed_nn = resumed._children[0]._children[1]._backend
            self.assertEqual(resumed_nn.weights, trained_weights)

            # Verify resumed colony handles music_harmony directly with 0 new spawns
            r_music = resumed.invoke(Request("Cadence check", {"domain": "music_harmony"}, sb2.create(), Budget(3, 3000, 500)))
            self.assertIn("[music_harmony] resumed", r_music.output["text"])
            self.assertEqual(len(resumed._children), len(o3._children))

    def test_tampered_colony_snapshot_rejected_on_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            sb = ThreadSafeScratchpad()
            reg = ModuleRegistry()
            o3 = self._build_multi_order_colony(sb, reg)
            pkg_dir = os.path.join(tmpdir, "tampered-colony")
            export_neurogenic_package(pkg_dir, PackageMetadata("tampered", "0.1.0", "test"), o3)

            with open(os.path.join(pkg_dir, "trust_snapshot.json"), "a", encoding="utf-8") as f:
                f.write(" ")

            dummy_stem = StemCellFactory(
                lambda cid, dom, _sb: CallableBackend(BackendProfile("local", cid, "lightweight", 10, 0.5), lambda r, _: BackendResult({}, 0.9, 10))
            )
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                load_neurogenic_package(
                    pkg_dir,
                    backend_resolver=lambda s: CallableBackend(BackendProfile("local", s.model_ref, "lightweight", 10, 0.5), lambda r, _: BackendResult({}, 0.9, 10)),
                    stem_factory_resolver=lambda _: dummy_stem,
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
