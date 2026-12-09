from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional, Protocol

# Reuses the UMMI v2 primitives (Manifest, Budget, DownwardPriors, UpwardErrorSignals, Request, Response, Scratchpad, UMMIModule)
from fractal_ummi_v2 import (
    Budget,
    DownwardPriors,
    Manifest,
    PlasticTrustMatrix,
    Request,
    Response,
    Scratchpad,
    TrustRecord,
    UMMIModule,
    UpwardErrorSignals,
)


# =============================================================================
# 1. UNIVERSAL INNER SOCKET FOR ORDER-1: ModelBackend Protocol
# =============================================================================

@dataclass(frozen=True)
class BackendProfile:
    provider: str           # e.g. "ollama-local", "frontier-api", "symbolic-tool"
    model_name: str         # e.g. "qwen2.5:1.5b", "gemini-2.5-pro", "sql-ast-v1"
    tier: Literal["lightweight", "frontier", "deterministic"]
    median_ms: int
    relative_cost: float    # 0.01 (tool), 1.0 (local 3B), 25.0 (frontier cloud)


@dataclass
class BackendResult:
    output: Dict[str, Any]
    raw_confidence: float
    tokens_used: int
    error_signals: UpwardErrorSignals = field(default_factory=UpwardErrorSignals)


class ModelBackend(Protocol):
    """Universal inner interface: any local SLM, frontier LLM, or tool can plug in here."""
    profile: BackendProfile

    def generate(self, req: Request, scratchpad: Scratchpad) -> BackendResult:
        ...


# =============================================================================
# 2. DROP-IN BACKEND ADAPTERS (Local SLM, Frontier API, Deterministic Tool)
# =============================================================================

class OpenAICompatibleBackend:
    """Connects to ANY OpenAI-compatible endpoint: local vLLM/llama.cpp OR frontier cloud APIs."""

    def __init__(self, profile: BackendProfile, endpoint_url: str, api_key: str, system_prompt: str) -> None:
        self.profile = profile
        self.endpoint_url = endpoint_url
        self.api_key = api_key
        self.system_prompt = system_prompt

    def generate(self, req: Request, scratchpad: Scratchpad) -> BackendResult:
        body = json.dumps({
            "model": self.profile.model_name,
            "temperature": req.priors.exploration_temp,
            "max_tokens": req.budget.max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": json.dumps({
                    "task": req.task,
                    "payload": req.payload,
                    "assumptions": [a.claim for a in req.priors.assumptions],
                    "scratchpad": scratchpad.read(req.scratchpad_ref),
                })},
            ],
        }).encode("utf-8")
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}
        http_req = urllib.request.Request(self.endpoint_url, data=body, headers=headers)
        with urllib.request.urlopen(http_req, timeout=req.budget.max_latency_ms / 1000) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        parsed = json.loads(data["choices"][0]["message"]["content"])
        conf = float(parsed.pop("confidence", 0.80))
        tokens = int(data.get("usage", {}).get("total_tokens", 0))
        return BackendResult(output=parsed, raw_confidence=conf, tokens_used=tokens)


class CallableBackend:
    """Wraps any deterministic Python tool OR mock model for instant local testing."""

    def __init__(
        self,
        profile: BackendProfile,
        fn: Callable[[Request, Scratchpad], BackendResult],
    ) -> None:
        self.profile = profile
        self._fn = fn

    def generate(self, req: Request, scratchpad: Scratchpad) -> BackendResult:
        return self._fn(req, scratchpad)


# =============================================================================
# 3. SWAPPABLE ORDER-1 MODULE (Decouples Module Slot from Underlying Model)
# =============================================================================

class SwappableOrder1Module(UMMIModule):
    """
    Order-1 black box whose underlying model can be hot-swapped between a
    lightweight local SLM, a frontier model, or a deterministic tool at runtime.
    """

    def __init__(
        self,
        module_id: str,
        capabilities: List[str],
        scratchpad: Scratchpad,
        backend: ModelBackend,
    ) -> None:
        self._module_id = module_id
        self._capabilities = capabilities
        self._backend = backend
        super().__init__(self._build_manifest(), scratchpad)

    def _build_manifest(self) -> Manifest:
        return Manifest(
            id=self._module_id,
            order=1,
            capabilities=self._capabilities,
            median_ms=self._backend.profile.median_ms,
            relative_cost=self._backend.profile.relative_cost,
        )

    def swap_backend(self, new_backend: ModelBackend) -> None:
        """Hot-swap lightweight <-> frontier model without touching Order-2/Order-3."""
        self._backend = new_backend
        self.manifest = self._build_manifest()

    def invoke(self, req: Request) -> Response:
        t0 = time.perf_counter()
        res = self._backend.generate(req, self.scratchpad)
        elapsed_ms = max(1, int((time.perf_counter() - t0) * 1000))
        status = "conflict" if res.error_signals.assumption_conflicts else "ok"
        tag = f"{self.manifest.id}:{self._backend.profile.tier}:{self._backend.profile.model_name}"
        return Response(
            status=status,
            output=res.output,
            confidence=res.raw_confidence,
            latency_ms=elapsed_ms,
            tokens_used=res.tokens_used,
            trace_summary=f"[{tag}|O1] conf={res.raw_confidence:.2f}",
            error_signals=res.error_signals,
        )


# =============================================================================
# 4. COST-AWARE PLASTIC ROUTER (Balances Trust vs. Cost across Mixed Substrates)
# =============================================================================

class CostAwareTrustMatrix(PlasticTrustMatrix):
    """Prevents a frontier Order-1 model from monopolizing trivial queries."""

    COST_WEIGHTS = {
        "fast_approximate": 0.18,  # Strongly prefers cheap local SLMs
        "balanced": 0.08,          # Prefers local SLMs unless trust drops
        "strict_verified": 0.005,  # Prioritizes max accuracy (allows frontier first)
    }

    def select_cost_aware(
        self,
        modules: Dict[str, UMMIModule],
        priors: DownwardPriors,
    ) -> str:
        lam = self.COST_WEIGHTS[priors.risk_posture]

        def utility(mid: str) -> float:
            rec = self.records.setdefault(mid, TrustRecord())
            cost = max(0.1, modules[mid].manifest.relative_cost)
            # Logarithmic cost penalty so 25x cost doesn't drown out trust on strict tasks
            import math
            cost_penalty = lam * math.log1p(cost)
            explore_bonus = priors.exploration_temp / (1.0 + rec.calls)
            return rec.trust + explore_bonus - cost_penalty

        return max(modules.keys(), key=utility)


# =============================================================================
# 5. DEMO: MIXING LOCAL 3B + FRONTIER ORDER-1 + HOT-SWAPPING AT RUNTIME
# =============================================================================

def run_substrate_demo() -> None:
    sb = Scratchpad()

    local_3b = CallableBackend(
        BackendProfile("ollama-local", "qwen2.5:3b", "lightweight", median_ms=140, relative_cost=1.0),
        lambda req, _: BackendResult({"answer": "Local 3B fast response"}, raw_confidence=0.90, tokens_used=120),
    )
    frontier_llm = CallableBackend(
        BackendProfile("frontier-api", "frontier-pro", "frontier", median_ms=2200, relative_cost=25.0),
        lambda req, _: BackendResult({"answer": "Frontier deep reasoning response"}, raw_confidence=0.98, tokens_used=480),
    )

    # Two heterogeneous Order-1 slots behind the exact same UMMIModule interface
    slot_a = SwappableOrder1Module("analyst-slot-a", ["reasoning"], sb, local_3b)
    slot_b = SwappableOrder1Module("analyst-slot-b", ["reasoning"], sb, frontier_llm)
    pool: Dict[str, UMMIModule] = {"analyst-slot-a": slot_a, "analyst-slot-b": slot_b}

    router = CostAwareTrustMatrix({"analyst-slot-a": 0.90, "analyst-slot-b": 0.98})
    ref = sb.create()

    for posture in ("fast_approximate", "balanced", "strict_verified"):
        priors = DownwardPriors(risk_posture=posture, exploration_temp=0.0)
        chosen = router.select_cost_aware(pool, priors)
        res = pool[chosen].invoke(Request("Analyze query", {}, ref, Budget(1, 5000, 1000), priors))
        print(f"Posture={posture:<16} -> Selected: {chosen:<15} | {res.trace_summary} (cost={pool[chosen].manifest.relative_cost})")

    # Now hot-swap slot_a from a local 3B model to a frontier model with zero changes to the router!
    print("\n--> Hot-swapping analyst-slot-a from local qwen2.5:3b to frontier-pro...")
    slot_a.swap_backend(frontier_llm)
    res_swapped = slot_a.invoke(Request("Analyze query", {}, ref, Budget(1, 5000, 1000)))
    print(f"After swap: {res_swapped.trace_summary} | Updated manifest cost={slot_a.manifest.relative_cost}")


if __name__ == "__main__":
    run_substrate_demo()
