from __future__ import annotations

import math
import os
import tempfile
import unittest
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from fractal_hardened import ThreadSafeScratchpad
from fractal_registry import ModuleRegistry
from fractal_ummi_v2 import Budget, DownwardPriors, Request, Response, UMMIModule, UpwardErrorSignals
from order1_substrate import BackendProfile, BackendResult, CallableBackend, ModelBackend, SwappableOrder1Module
from order_promotion import TopologyKernel, promote_order


# =============================================================================
# 1. NEURAL STEM CELL FACTORY (Pluripotent Progenitor -> Differentiated O1)
# =============================================================================

class StemCellFactory:
    """
    Pluripotent Order-1 progenitor. When the NeurogenicPoolKernel encounters
    unmet novelty or persistent low confidence for a domain, this factory
    differentiates a new Order-1 specialist (which can be an SLM + fresh
    episodic DB, a LoRA slot, or a small trainable neural network).
    """

    def __init__(
        self,
        differentiate_fn: Callable[[str, str, ThreadSafeScratchpad], ModelBackend],
        id_prefix: str = "cell",
    ) -> None:
        self._differentiate_fn = differentiate_fn
        self._id_prefix = id_prefix
        self._counter = 0

    def differentiate(
        self,
        domain: str,
        scratchpad: ThreadSafeScratchpad,
        registry: Optional[ModuleRegistry] = None,
    ) -> SwappableOrder1Module:
        self._counter += 1
        cell_id = f"{self._id_prefix}-{domain}-{self._counter}"
        backend = self._differentiate_fn(cell_id, domain, scratchpad)
        cell = SwappableOrder1Module(cell_id, [domain], scratchpad, backend)
        if registry is not None:
            registry.register(cell)
        return cell


# =============================================================================
# 2. SYNAPSE STATE & INTERNAL RL HOMEOSTASIS ENGINE
# =============================================================================

@dataclass
class SynapseState:
    module_id: str
    domain: str
    q_value: float = 0.65
    activations: int = 0
    born_step: int = 0
    last_used_step: int = 0


@dataclass(frozen=True)
class NeurogenicEvent:
    step: int
    event_type: str  # "differentiated" | "pruned"
    module_id: str
    domain: str
    reason: str


# =============================================================================
# 3. NEUROGENIC POOL KERNEL (Grow, Differentiate, RL-Route, and Prune)
# =============================================================================

class NeurogenicPoolKernel(TopologyKernel):
    """
    TopologyKernel driven by an internal reinforcement learning engine:
      - Routes requests to the highest-value compatible specialist (Q-value).
      - Neurogenesis (Differentiation): If best specialist confidence falls
        below `spawn_threshold`, spawns a new differentiated Order-1 specialist
        from `StemCellFactory` (up to `max_population`) and wires it in.
      - Synaptic Plasticity: Updates Q(m) <- Q(m) + alpha * (reward - Q(m))
        where reward = confidence - cost_penalty - latency_penalty.
      - Apoptosis (Pruning): Prunes chronic low-Q or idle specialists once
        they pass `min_age_steps`, preserving at least `min_population`.
    """

    name = "neurogenic_pool"

    def __init__(
        self,
        stem_factory: StemCellFactory,
        registry: Optional[ModuleRegistry] = None,
        spawn_threshold: float = 0.70,
        prune_q_threshold: float = 0.35,
        min_population: int = 1,
        max_population: int = 8,
        min_age_steps: int = 3,
        max_idle_steps: int = 20,
        alpha: float = 0.35,
        cost_weight: float = 0.02,
        latency_weight: float = 0.0005,
    ) -> None:
        self._stem_factory = stem_factory
        self._registry = registry
        self.spawn_threshold = spawn_threshold
        self.prune_q_threshold = prune_q_threshold
        self.min_population = max(1, min_population)
        self.max_population = max(self.min_population, max_population)
        self.min_age_steps = min_age_steps
        self.max_idle_steps = max_idle_steps
        self.alpha = alpha
        self.cost_weight = cost_weight
        self.latency_weight = latency_weight

        self._step = 0
        self._synapses: Dict[str, SynapseState] = {}
        self._events: List[NeurogenicEvent] = []

    @property
    def synapses(self) -> Dict[str, SynapseState]:
        return dict(self._synapses)

    @property
    def events(self) -> List[NeurogenicEvent]:
        return list(self._events)

    def _ensure_synapses(self, children: List[UMMIModule]) -> None:
        for c in children:
            if c.manifest.id not in self._synapses:
                dom = c.manifest.capabilities[0] if c.manifest.capabilities else "general"
                self._synapses[c.manifest.id] = SynapseState(
                    module_id=c.manifest.id,
                    domain=dom,
                    born_step=self._step,
                    last_used_step=self._step,
                )

    def _select_specialist(self, children: List[UMMIModule], domain: str) -> UMMIModule:
        domain_matches = [c for c in children if domain in c.manifest.capabilities]
        pool = domain_matches if domain_matches else children
        return max(pool, key=lambda c: self._synapses[c.manifest.id].q_value)

    def _compute_reward(self, mod: UMMIModule, res: Response) -> float:
        if res.status != "ok":
            return 0.0
        penalty = self.cost_weight * mod.manifest.relative_cost + self.latency_weight * res.latency_ms
        return max(0.0, min(1.0, res.confidence - penalty))

    def _prune(self, children: List[UMMIModule]) -> None:
        if len(children) <= self.min_population:
            return

        to_remove: List[UMMIModule] = []
        for c in list(children):
            if len(children) - len(to_remove) <= self.min_population:
                break
            syn = self._synapses[c.manifest.id]
            age = self._step - syn.born_step
            idle = self._step - syn.last_used_step
            if age < self.min_age_steps:
                continue
            if syn.activations >= 2 and syn.q_value < self.prune_q_threshold:
                to_remove.append(c)
                self._events.append(
                    NeurogenicEvent(
                        step=self._step,
                        event_type="pruned",
                        module_id=c.manifest.id,
                        domain=syn.domain,
                        reason=f"Low synaptic value (Q={syn.q_value:.3f} < {self.prune_q_threshold}).",
                    )
                )
            elif idle >= self.max_idle_steps:
                to_remove.append(c)
                self._events.append(
                    NeurogenicEvent(
                        step=self._step,
                        event_type="pruned",
                        module_id=c.manifest.id,
                        domain=syn.domain,
                        reason=f"Idle apoptosis (unused for {idle} steps).",
                    )
                )

        for dead in to_remove:
            children.remove(dead)
            self._synapses.pop(dead.manifest.id, None)
            if self._registry is not None:
                self._registry.unregister(dead.manifest.id)

    def execute(self, children, req, scratchpad):
        self._step += 1
        self._ensure_synapses(children)

        domain = str(req.payload.get("domain", "general"))
        child_budget = req.budget.slice_for_child(0.6)
        child_priors = req.priors.for_child()

        chosen = self._select_specialist(children, domain)
        res = chosen.invoke(Request(req.task, req.payload, req.scratchpad_ref, child_budget, child_priors))
        total_tokens = res.tokens_used
        traces = [res.trace_summary]
        child_errors = [res.error_signals]

        # Update synaptic RL value for chosen specialist
        syn = self._synapses[chosen.manifest.id]
        reward = self._compute_reward(chosen, res)
        syn.q_value = round(syn.q_value + self.alpha * (reward - syn.q_value), 4)
        syn.activations += 1
        syn.last_used_step = self._step

        # Neurogenesis: if confidence is below threshold and we have capacity, differentiate a new specialist
        if res.confidence < self.spawn_threshold and len(children) < self.max_population:
            new_cell = self._stem_factory.differentiate(domain, scratchpad, registry=self._registry)
            children.append(new_cell)
            self._synapses[new_cell.manifest.id] = SynapseState(
                module_id=new_cell.manifest.id,
                domain=domain,
                q_value=0.75,
                born_step=self._step,
                last_used_step=self._step,
            )
            self._events.append(
                NeurogenicEvent(
                    step=self._step,
                    event_type="differentiated",
                    module_id=new_cell.manifest.id,
                    domain=domain,
                    reason=f"Unmet novelty/low confidence ({res.confidence:.2f} < {self.spawn_threshold}).",
                )
            )
            # Route immediately to the newly differentiated specialist
            res2 = new_cell.invoke(
                Request(req.task, req.payload, req.scratchpad_ref, req.budget.slice_for_child(0.4), child_priors)
            )
            total_tokens += res2.tokens_used
            traces.append(f"spawn->{res2.trace_summary}")
            child_errors.append(res2.error_signals)

            new_syn = self._synapses[new_cell.manifest.id]
            r2 = self._compute_reward(new_cell, res2)
            new_syn.q_value = round(new_syn.q_value + self.alpha * (r2 - new_syn.q_value), 4)
            new_syn.activations += 1
            new_syn.last_used_step = self._step

            if res2.confidence >= res.confidence:
                res = res2

        # Homeostatic apoptosis (pruning)
        self._prune(children)

        return res.status, res.output, res.confidence, total_tokens, child_errors, " | ".join(traces)


# =============================================================================
# 4. MICRO NEURAL NETWORK ORDER-1 BACKEND (Bridges Custom NN <-> UMMI)
# =============================================================================

class MicroPerceptronBackend(ModelBackend):
    """
    Tiny zero-dependency trainable Order-1 neural network (online logistic neuron)
    proving that Order-1 leaves can be raw neural nets, not just LLMs.
    """

    def __init__(self, name: str, lr: float = 0.4) -> None:
        self.profile = BackendProfile("micro_nn", name, "lightweight", median_ms=1, relative_cost=0.01)
        self.weights: List[float] = [0.0, 0.0, 0.0]
        self.bias: float = 0.0
        self.lr = lr

    def _sigmoid(self, z: float) -> float:
        return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))

    def train_step(self, features: List[float], target: float) -> float:
        pred = self._sigmoid(sum(w * x for w, x in zip(self.weights, features)) + self.bias)
        err = target - pred
        for i in range(len(self.weights)):
            self.weights[i] += self.lr * err * features[i]
        self.bias += self.lr * err
        return pred

    def generate(self, req: Request, scratchpad: Any) -> BackendResult:
        feats = [float(x) for x in req.payload.get("features", [0.0, 0.0, 0.0])]
        prob = self._sigmoid(sum(w * x for w, x in zip(self.weights, feats)) + self.bias)
        if "target" in req.payload:
            self.train_step(feats, float(req.payload["target"]))
        conf = round(max(prob, 1.0 - prob), 3)
        return BackendResult({"score": round(prob, 4), "label": int(prob >= 0.5)}, conf, 1)


# =============================================================================
# 5. UNIT TESTS: DIFFERENTIATION, RL APOPTOSIS, AND MICRO-NN ORDER-1 LEAF
# =============================================================================

class TestNeurogenicKernel(unittest.TestCase):
    def test_novel_domain_triggers_stem_cell_differentiation_and_growth(self) -> None:
        sb = ThreadSafeScratchpad()
        reg = ModuleRegistry()

        # Start with 1 pluripotent cell that struggles on SQL
        stem_seed = SwappableOrder1Module(
            "pluripotent-0", ["general"], sb,
            CallableBackend(
                BackendProfile("local", "stem-1b", "lightweight", 15, 0.2),
                lambda r, _: BackendResult({"text": "unsure"}, 0.40, 20),
            ),
        )
        reg.register(stem_seed)

        def differentiate(cell_id: str, domain: str, _sb: ThreadSafeScratchpad) -> ModelBackend:
            return CallableBackend(
                BackendProfile("local", f"{domain}-specialist", "lightweight", 25, 0.5),
                lambda r, _: BackendResult({"text": f"[{domain}] solved: {r.task}"}, 0.94, 30),
            )

        kernel = NeurogenicPoolKernel(
            stem_factory=StemCellFactory(differentiate),
            registry=reg,
            spawn_threshold=0.70,
            max_population=4,
        )
        pool = promote_order("neuro-pool-o2", [stem_seed], kernel, sb, emergent_capabilities=["neurogenesis"])

        # First SQL prompt triggers stem-cell differentiation
        r1 = pool.invoke(Request("Count active users", {"domain": "sql"}, sb.create(), Budget(2, 2000, 300)))
        self.assertEqual(r1.confidence, 0.94)
        self.assertIn("[sql] solved", r1.output["text"])
        self.assertEqual(len(pool._children), 2)
        self.assertEqual(kernel.events[0].event_type, "differentiated")
        self.assertIsNotNone(reg.get(kernel.events[0].module_id))

        # Second SQL prompt routes directly to the newly differentiated specialist (no extra spawn)
        r2 = pool.invoke(Request("Sum orders", {"domain": "sql"}, sb.create(), Budget(2, 2000, 300)))
        self.assertEqual(r2.confidence, 0.94)
        self.assertEqual(len(pool._children), 2)

    def test_chronic_underperformer_is_pruned_by_rl_apoptosis(self) -> None:
        sb = ThreadSafeScratchpad()
        reg = ModuleRegistry()

        # Failing cell starts with higher initial Q so it gets picked first, then decays and gets pruned
        bad_cell = SwappableOrder1Module(
            "bad-sql", ["sql"], sb,
            CallableBackend(
                BackendProfile("local", "bad", "lightweight", 20, 0.5),
                lambda r, _: BackendResult({"text": "broken"}, 0.10, 20),
            ),
        )
        good_cell = SwappableOrder1Module(
            "good-sql", ["sql"], sb,
            CallableBackend(
                BackendProfile("local", "good", "lightweight", 20, 0.5),
                lambda r, _: BackendResult({"text": "valid SQL"}, 0.95, 25),
            ),
        )
        reg.register(bad_cell)
        reg.register(good_cell)

        kernel = NeurogenicPoolKernel(
            stem_factory=StemCellFactory(lambda cid, dom, _sb: bad_cell._backend),
            registry=reg,
            spawn_threshold=0.0,  # Disable spawning to isolate RL pruning
            prune_q_threshold=0.40,
            min_population=1,
            min_age_steps=3,
            alpha=0.50,
        )
        # Seed bad_cell slightly ahead so it receives early traffic and earns negative RL feedback
        kernel._synapses["bad-sql"] = SynapseState("bad-sql", "sql", q_value=0.80, born_step=0, last_used_step=0)
        kernel._synapses["good-sql"] = SynapseState("good-sql", "sql", q_value=0.40, born_step=0, last_used_step=0)

        pool = promote_order("prune-pool-o2", [bad_cell, good_cell], kernel, sb)
        for i in range(6):
            pool.invoke(Request(f"SQL {i}", {"domain": "sql"}, sb.create(), Budget(2, 2000, 300)))

        remaining_ids = [c.manifest.id for c in pool._children]
        self.assertEqual(remaining_ids, ["good-sql"])
        self.assertIsNone(reg.get("bad-sql"))
        self.assertTrue(any(e.event_type == "pruned" and e.module_id == "bad-sql" for e in kernel.events))

    def test_composes_with_promote_order_and_neural_net_order1_leaf(self) -> None:
        sb = ThreadSafeScratchpad()
        nn_backend = MicroPerceptronBackend("micro-classifier-nn", lr=0.8)
        nn_leaf = SwappableOrder1Module("nn-leaf-0", ["signal"], sb, nn_backend)

        kernel = NeurogenicPoolKernel(
            stem_factory=StemCellFactory(lambda cid, dom, _sb: MicroPerceptronBackend(cid)),
            spawn_threshold=0.0,
        )
        o2_net = promote_order("nn-pool-o2", [nn_leaf], kernel, sb, emergent_capabilities=["adaptive_signal"])
        self.assertEqual(o2_net.manifest.order, 2)

        # Online learning across 6 steps moves the Order-1 neural net from 0.50 confidence to > 0.80
        for _ in range(6):
            res = o2_net.invoke(
                Request("classify", {"domain": "signal", "features": [1.0, 1.0, 0.5], "target": 1.0}, sb.create(), Budget(2, 1000, 100))
            )
        self.assertEqual(res.output["label"], 1)
        self.assertGreater(res.confidence, 0.80)


if __name__ == "__main__":
    unittest.main(verbosity=2)
