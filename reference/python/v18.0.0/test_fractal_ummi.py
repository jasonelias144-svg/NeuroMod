from __future__ import annotations

import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


# =============================================================================
# 1. UNIVERSAL MODEL-MODULE INTERFACE (UMMI) — Invariant across all Orders
# =============================================================================

@dataclass(frozen=True)
class Manifest:
    id: str
    order: int
    capabilities: List[str]
    median_ms: int
    relative_cost: float


@dataclass
class Budget:
    remaining_depth: int
    max_latency_ms: int
    max_tokens: int

    def slice_for_child(self, fraction: float = 0.6) -> Budget:
        """Enforces Law 1: Monotonic Budget Decay across every order boundary."""
        return Budget(
            remaining_depth=max(0, self.remaining_depth - 1),
            max_latency_ms=max(100, int(self.max_latency_ms * fraction)),
            max_tokens=max(64, int(self.max_tokens * fraction)),
        )


@dataclass
class Request:
    task: str
    payload: Dict[str, Any]
    scratchpad_ref: str
    budget: Budget


@dataclass
class Response:
    status: str  # "ok" | "budget_exhausted" | "error"
    output: Dict[str, Any]
    confidence: float
    latency_ms: int
    tokens_used: int
    trace_summary: str


class Scratchpad:
    """Enforces Law 3: Pass-by-reference shared state across orders."""

    def __init__(self) -> None:
        self._store: Dict[str, Dict[str, Any]] = {}

    def create(self, initial: Optional[Dict[str, Any]] = None) -> str:
        ref = f"sb://{uuid.uuid4().hex[:8]}"
        self._store[ref] = dict(initial or {})
        return ref

    def read(self, ref: str, key: Optional[str] = None) -> Any:
        board = self._store.setdefault(ref, {})
        return board if key is None else board.get(key)

    def write(self, ref: str, key: str, value: Any) -> None:
        self._store.setdefault(ref, {})[key] = value


class UMMIModule(ABC):
    """Base black-box contract. Order-1, Order-2, and Order-N all inherit this."""

    def __init__(self, manifest: Manifest, scratchpad: Scratchpad) -> None:
        self.manifest = manifest
        self.scratchpad = scratchpad

    @abstractmethod
    def invoke(self, req: Request) -> Response:
        ...


# =============================================================================
# 2. ORDER-1: ATOMIC LIGHTWEIGHT MODULE (Local SLM or Tool wrapped in UMMI)
# =============================================================================

class Order1Module(UMMIModule):
    """Wraps a single lightweight local model (or deterministic tool) in UMMI."""

    def __init__(
        self,
        manifest: Manifest,
        scratchpad: Scratchpad,
        backend_fn: Callable[[Request, Scratchpad], tuple[Dict[str, Any], float, int]],
    ) -> None:
        assert manifest.order == 1, "Atomic modules must declare order=1"
        super().__init__(manifest, scratchpad)
        self._backend_fn = backend_fn

    def invoke(self, req: Request) -> Response:
        t0 = time.perf_counter()
        output, confidence, tokens = self._backend_fn(req, self.scratchpad)
        elapsed_ms = max(1, int((time.perf_counter() - t0) * 1000))
        return Response(
            status="ok",
            output=output,
            confidence=confidence,
            latency_ms=elapsed_ms,
            tokens_used=tokens,
            trace_summary=f"[{self.manifest.id}|O1] conf={confidence:.2f}",
        )


# =============================================================================
# 3. ORDER-2: SPECULATIVE CASCADE (Hub-and-Spoke + Confidence-Gated Ensemble)
# =============================================================================

class Order2SpeculativeCascade(UMMIModule):
    """
    Combines Order-1 modules into a single black-box Order-2 model:
      Router -> Primary Specialist -> Confidence Gate -> (optional) Peer Ensemble
    """

    def __init__(
        self,
        manifest: Manifest,
        scratchpad: Scratchpad,
        router: UMMIModule,
        specialists: Dict[str, UMMIModule],
        aggregator: UMMIModule,
        confidence_threshold: float = 0.80,
    ) -> None:
        super().__init__(manifest, scratchpad)
        self.router = router
        self.specialists = specialists
        self.aggregator = aggregator
        self.confidence_threshold = confidence_threshold

    def invoke(self, req: Request) -> Response:
        t0 = time.perf_counter()
        total_tokens = 0
        traces: List[str] = []

        # 1. Fast route via lightweight Command Module
        route_res = self.router.invoke(
            Request(
                task=req.task,
                payload={"candidates": list(self.specialists.keys())},
                scratchpad_ref=req.scratchpad_ref,
                budget=req.budget.slice_for_child(0.2),
            )
        )
        total_tokens += route_res.tokens_used
        traces.append(route_res.trace_summary)
        primary_id = route_res.output["selected"]

        # 2. Single-pass attempt on the chosen primary specialist
        child_budget = req.budget.slice_for_child(0.5)
        primary_res = self.specialists[primary_id].invoke(
            Request(
                task=req.task,
                payload=req.payload,
                scratchpad_ref=req.scratchpad_ref,
                budget=child_budget,
            )
        )
        total_tokens += primary_res.tokens_used
        traces.append(primary_res.trace_summary)

        # 3. Confidence Gate: return fast OR escalate to peer ensemble if budget allows
        if primary_res.confidence >= self.confidence_threshold or req.budget.remaining_depth <= 0:
            elapsed_ms = max(1, int((time.perf_counter() - t0) * 1000))
            return Response(
                status="ok",
                output=primary_res.output,
                confidence=primary_res.confidence,
                latency_ms=elapsed_ms,
                tokens_used=total_tokens,
                trace_summary=f"[{self.manifest.id}|O2:fast] " + " -> ".join(traces),
            )

        # 4. Escalation: fan out to remaining peer specialists and synthesize
        drafts = [primary_res.output]
        for spec_id, module in self.specialists.items():
            if spec_id == primary_id:
                continue
            peer_res = module.invoke(
                Request(
                    task=req.task,
                    payload=req.payload,
                    scratchpad_ref=req.scratchpad_ref,
                    budget=req.budget.slice_for_child(0.4),
                )
            )
            total_tokens += peer_res.tokens_used
            traces.append(peer_res.trace_summary)
            drafts.append(peer_res.output)

        agg_res = self.aggregator.invoke(
            Request(
                task=req.task,
                payload={"drafts": drafts},
                scratchpad_ref=req.scratchpad_ref,
                budget=req.budget.slice_for_child(0.3),
            )
        )
        total_tokens += agg_res.tokens_used
        traces.append(agg_res.trace_summary)
        elapsed_ms = max(1, int((time.perf_counter() - t0) * 1000))

        return Response(
            status="ok",
            output=agg_res.output,
            confidence=agg_res.confidence,
            latency_ms=elapsed_ms,
            tokens_used=total_tokens,
            trace_summary=f"[{self.manifest.id}|O2:escalated] " + " -> ".join(traces),
        )


# =============================================================================
# 4. ORDER-3: SUPERVISED BLACKBOARD (Reuses Order-2 & Order-1 identically!)
# =============================================================================

class Order3SupervisedSystem(UMMIModule):
    """
    Treats an Order-2 model and an Order-1 verifier identically through UMMI.
    Enforces Law 2 (Boundary Verification) with a bounded self-healing loop.
    """

    def __init__(
        self,
        manifest: Manifest,
        scratchpad: Scratchpad,
        solver: UMMIModule,
        verifier: UMMIModule,
        max_retries: int = 2,
    ) -> None:
        super().__init__(manifest, scratchpad)
        self.solver = solver
        self.verifier = verifier
        self.max_retries = max_retries

    def invoke(self, req: Request) -> Response:
        t0 = time.perf_counter()
        total_tokens = 0
        traces: List[str] = []
        current_budget = req.budget

        for attempt in range(1, self.max_retries + 1):
            solve_res = self.solver.invoke(
                Request(
                    task=req.task,
                    payload={**req.payload, "attempt": attempt},
                    scratchpad_ref=req.scratchpad_ref,
                    budget=current_budget.slice_for_child(0.65),
                )
            )
            total_tokens += solve_res.tokens_used
            traces.append(solve_res.trace_summary)

            # Write candidate artifact to shared scratchpad by reference
            self.scratchpad.write(req.scratchpad_ref, "latest_draft", solve_res.output)

            verify_res = self.verifier.invoke(
                Request(
                    task=f"Verify solution for: {req.task}",
                    payload={"artifact_key": "latest_draft"},
                    scratchpad_ref=req.scratchpad_ref,
                    budget=current_budget.slice_for_child(0.25),
                )
            )
            total_tokens += verify_res.tokens_used
            traces.append(verify_res.trace_summary)

            if verify_res.output.get("passed"):
                elapsed_ms = max(1, int((time.perf_counter() - t0) * 1000))
                return Response(
                    status="ok",
                    output=solve_res.output,
                    confidence=min(solve_res.confidence, verify_res.confidence),
                    latency_ms=elapsed_ms,
                    tokens_used=total_tokens,
                    trace_summary=f"[{self.manifest.id}|O3:pass@{attempt}] " + " | ".join(traces),
                )

            # Record verifier critique on scratchpad for the next retry
            self.scratchpad.write(req.scratchpad_ref, "critique", verify_res.output.get("reason"))
            current_budget = current_budget.slice_for_child(0.5)

        elapsed_ms = max(1, int((time.perf_counter() - t0) * 1000))
        return Response(
            status="budget_exhausted",
            output=self.scratchpad.read(req.scratchpad_ref, "latest_draft") or {},
            confidence=0.40,
            latency_ms=elapsed_ms,
            tokens_used=total_tokens,
            trace_summary=f"[{self.manifest.id}|O3:exhausted] " + " | ".join(traces),
        )


# =============================================================================
# 5. RUNNABLE LOCAL DEMO (Zero external dependencies; swap in Ollama/vLLM later)
# =============================================================================

def run_demo() -> None:
    sb = Scratchpad()

    # Order-1 Atomic Modules (mocking local SLMs; replace backend_fn with Ollama/vLLM HTTP calls)
    router_o1 = Order1Module(
        Manifest("router-1b", order=1, capabilities=["route"], median_ms=40, relative_cost=0.5),
        sb,
        lambda req, _: (
            {"selected": "code-3b" if "sql" in req.task.lower() or "code" in req.task.lower() else "prose-3b"},
            0.95,
            35,
        ),
    )

    code_o1 = Order1Module(
        Manifest("code-3b", order=1, capabilities=["code"], median_ms=180, relative_cost=1.0),
        sb,
        lambda req, s: (
            {"answer": f"SELECT * FROM events WHERE ambiguous={('ambiguous' in req.task.lower())};"},
            0.55 if "ambiguous" in req.task.lower() else 0.92,
            140,
        ),
    )

    prose_o1 = Order1Module(
        Manifest("prose-3b", order=1, capabilities=["reasoning"], median_ms=160, relative_cost=1.0),
        sb,
        lambda req, s: (
            {"answer": f"Structured analysis for: {req.task}"},
            0.88,
            120,
        ),
    )

    aggregator_o1 = Order1Module(
        Manifest("synth-3b", order=1, capabilities=["aggregate"], median_ms=200, relative_cost=1.2),
        sb,
        lambda req, s: (
            {"answer": f"Consensus synthesis over {len(req.payload['drafts'])} peer drafts."},
            0.91,
            190,
        ),
    )

    verifier_o1 = Order1Module(
        Manifest("verify-1b", order=1, capabilities=["verify"], median_ms=60, relative_cost=0.6),
        sb,
        lambda req, s: (
            {"passed": True, "reason": "Schema and constraints satisfied."},
            0.94,
            50,
        ),
    )

    # Order-2 Black Box (Speculative Cascade)
    solver_o2 = Order2SpeculativeCascade(
        Manifest("domain-solver-o2", order=2, capabilities=["code", "reasoning"], median_ms=600, relative_cost=2.5),
        sb,
        router=router_o1,
        specialists={"code-3b": code_o1, "prose-3b": prose_o1},
        aggregator=aggregator_o1,
        confidence_threshold=0.80,
    )

    # Order-3 Black Box (Supervised System wrapping Order-2 + Order-1 identically)
    meta_o3 = Order3SupervisedSystem(
        Manifest("meta-agent-o3", order=3, capabilities=["end_to_end"], median_ms=1500, relative_cost=5.0),
        sb,
        solver=solver_o2,
        verifier=verifier_o1,
    )

    # Test 1: Routine task -> takes the fast single-specialist path inside Order-2
    ref1 = sb.create({"user_goal": "Simple SQL query"})
    res1 = meta_o3.invoke(
        Request(
            task="Write a clean SQL query for active users",
            payload={},
            scratchpad_ref=ref1,
            budget=Budget(remaining_depth=3, max_latency_ms=5000, max_tokens=2000),
        )
    )
    print("=== RUN 1 (Routine Task -> Fast Path) ===")
    print("Status:", res1.status, "| Confidence:", res1.confidence, "| Tokens:", res1.tokens_used)
    print("Output:", res1.output)
    print("Trace: ", res1.trace_summary)
    print()

    # Test 2: Ambiguous task -> triggers Confidence Gate & Ensemble Escalation inside Order-2
    ref2 = sb.create({"user_goal": "Ambiguous SQL join"})
    res2 = meta_o3.invoke(
        Request(
            task="Write an ambiguous SQL query with conflicting schemas",
            payload={},
            scratchpad_ref=ref2,
            budget=Budget(remaining_depth=3, max_latency_ms=5000, max_tokens=2000),
        )
    )
    print("=== RUN 2 (Ambiguous Task -> Escalated Ensemble Path) ===")
    print("Status:", res2.status, "| Confidence:", res2.confidence, "| Tokens:", res2.tokens_used)
    print("Output:", res2.output)
    print("Trace: ", res2.trace_summary)


if __name__ == "__main__":
    run_demo()
