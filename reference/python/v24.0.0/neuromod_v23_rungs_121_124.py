#!/usr/bin/env python3
"""
NeuroMod v23.0.0 — Zero-Dependency Reference Implementation & Verification Harness
Covers Rungs 121–124:
  - Rung 121: Tri-Modal Hybrid Dispatch (Fast/Cascade/Planner DAG), ResidencyManager (LRU<=3),
              EmbeddingPlanCache (+ _retarget), Failure-Subtree Skipping & Stage-Classified Repair
  - Rung 122: Fractal Composition (SubFacadeSpecialist), Depth-3+ Nesting, Depth Guard & Monotone Confidence
  - Rung 123: Two-Layer Pipeline Eval (Draft vs. Synthesis) & 9-Class Root-Cause Diagnosis + Safe Judge
  - Rung 124: Token-Level Streaming, Recursive Sub-Facade Event Pass-Through, Parity & GeneratorExit Teardown

Standard library only. Designed for independent local verification.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Generator, Iterable, List, Optional, Set, Tuple


# =============================================================================
# Core Typed Contracts (Rung 112 + Rung 121–124 Extensions)
# =============================================================================

@dataclass(frozen=True)
class SpecialistInput:
    request_id: str
    step_id: str
    payload: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SpecialistOutput:
    request_id: str
    step_id: str
    text: str
    confidence: float
    ok: bool = True
    error: Optional[str] = None
    trace: Tuple[str, ...] = ()


@dataclass(frozen=True)
class PlanStep:
    step_id: str
    specialist: str
    task: str
    depends_on: Tuple[str, ...] = ()


@dataclass(frozen=True)
class Plan:
    steps: Tuple[PlanStep, ...]
    needs_plan: bool = True


@dataclass(frozen=True)
class StreamEvent:
    kind: str
    trace_path: Tuple[str, ...]
    seq_idx: int
    payload: Dict[str, Any]


class MaxRecursionDepthError(RuntimeError):
    """Raised when __subfacade_depth__ exceeds max_depth."""


# =============================================================================
# Rung 121: ResidencyManager (LRU Cap), EmbeddingPlanCache & Stage-Classified Repair
# =============================================================================

class ResidencyManager:
    """Thread-safe LRU residency governor enforcing a hard cap on resident specialists."""

    def __init__(self, max_resident: int = 3) -> None:
        self.max_resident = max_resident
        self._lock = threading.Lock()
        self._resident: OrderedDict[str, bool] = OrderedDict()
        self.evictions: int = 0
        self.peak_resident: int = 0

    def access(self, specialist_id: str) -> None:
        with self._lock:
            if specialist_id in self._resident:
                self._resident.move_to_end(specialist_id)
            else:
                if len(self._resident) >= self.max_resident:
                    self._resident.popitem(last=False)
                    self.evictions += 1
                self._resident[specialist_id] = True
            self.peak_resident = max(self.peak_resident, len(self._resident))

    def resident_ids(self) -> List[str]:
        with self._lock:
            return list(self._resident.keys())


class HashingEmbedder:
    """Zero-dependency deterministic bag-of-trigrams hashing embedder."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def embed(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        norm_text = f" {text.lower().strip()} "
        for i in range(max(1, len(norm_text) - 2)):
            gram = norm_text[i : i + 3]
            h = int(hashlib.md5(gram.encode("utf-8")).hexdigest(), 16)
            vec[h % self.dim] += 1.0
        mag = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / mag for v in vec]

    @staticmethod
    def cosine(a: List[float], b: List[float]) -> float:
        return sum(x * y for x, y in zip(a, b))


class EmbeddingPlanCache:
    """Caches verified multi-step Plans by query embedding and retargets entry payload on hit."""

    def __init__(self, threshold: float = 0.80) -> None:
        self.embedder = HashingEmbedder(dim=64)
        self.threshold = threshold
        self._entries: List[Tuple[List[float], Plan]] = []
        self.hits = 0
        self.misses = 0

    def put(self, query: str, plan: Plan) -> None:
        self._entries.append((self.embedder.embed(query), plan))

    def lookup(self, query: str) -> Optional[Plan]:
        qvec = self.embedder.embed(query)
        best_sim = -1.0
        best_plan: Optional[Plan] = None
        for vec, plan in self._entries:
            sim = self.embedder.cosine(qvec, vec)
            if sim > best_sim:
                best_sim = sim
                best_plan = plan
        if best_plan is not None and best_sim >= self.threshold:
            self.hits += 1
            return self._retarget(best_plan, query)
        self.misses += 1
        return None

    @staticmethod
    def _retarget(plan: Plan, new_query: str) -> Plan:
        """Re-bind entry steps (those referencing $request.payload or no deps) to the new query."""
        new_steps = []
        for step in plan.steps:
            if not step.depends_on:
                new_steps.append(
                    PlanStep(
                        step_id=step.step_id,
                        specialist=step.specialist,
                        task=f"$request.payload :: {new_query}",
                        depends_on=step.depends_on,
                    )
                )
            else:
                new_steps.append(step)
        return Plan(steps=tuple(new_steps), needs_plan=plan.needs_plan)


def infer_dependencies(step: PlanStep) -> Tuple[str, ...]:
    """Infer implicit $step_N dependencies from task string and union with explicit deps."""
    found = set(re.findall(r"\$(step_[A-Za-z0-9_]+)", step.task))
    return tuple(sorted(set(step.depends_on) | found))


def validate_and_classify_plan(raw_json: str, known_specialists: Set[str]) -> Tuple[Optional[Plan], str, bool]:
    """
    Returns (plan_or_none, stage, retryable).
    Never retries 'not_needs_plan'.
    """
    try:
        data = json.loads(raw_json)
    except Exception:
        return None, "json_parse", True

    if not isinstance(data, dict) or "needs_plan" not in data:
        return None, "schema_validate", True

    if data["needs_plan"] is False:
        return None, "not_needs_plan", False

    raw_steps = data.get("steps")
    if not isinstance(raw_steps, list):
        return None, "schema_validate", True
    if len(raw_steps) < 2:
        return None, "single_step_plan", True

    steps: List[PlanStep] = []
    step_ids: Set[str] = set()
    for s in raw_steps:
        if not isinstance(s, dict) or not {"step_id", "specialist", "task"}.issubset(s):
            return None, "schema_validate", True
        if s["specialist"] not in known_specialists:
            return None, "unknown_specialist", True
        ps = PlanStep(
            step_id=str(s["step_id"]),
            specialist=str(s["specialist"]),
            task=str(s["task"]),
            depends_on=tuple(s.get("depends_on", ())),
        )
        ps = PlanStep(ps.step_id, ps.specialist, ps.task, infer_dependencies(ps))
        steps.append(ps)
        step_ids.add(ps.step_id)

    # DAG cycle & dangling-ref check via Kahn's algorithm
    indeg = {s.step_id: 0 for s in steps}
    adj: Dict[str, List[str]] = {s.step_id: [] for s in steps}
    for s in steps:
        for dep in s.depends_on:
            if dep not in step_ids or dep == s.step_id:
                return None, "dag_invalid", True
            adj[dep].append(s.step_id)
            indeg[s.step_id] += 1

    q = [sid for sid, d in indeg.items() if d == 0]
    visited = 0
    while q:
        cur = q.pop()
        visited += 1
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                q.append(nxt)
    if visited != len(steps):
        return None, "dag_invalid", True

    return Plan(steps=tuple(steps), needs_plan=True), "ok", False


# =============================================================================
# Specialists, Tri-Modal Facade & SubFacadeSpecialist (Rungs 121, 122, 124)
# =============================================================================

class BaseSpecialist:
    """Base specialist supporting both blocking invoke() and token-level stream()."""

    def __init__(
        self,
        name: str,
        fn: Callable[[SpecialistInput], Tuple[str, float, bool]],
        streamable: bool = True,
    ) -> None:
        self.name = name
        self.fn = fn
        self.streamable = streamable
        self.active_streams = 0

    def invoke(self, inp: SpecialistInput) -> SpecialistOutput:
        text, conf, ok = self.fn(inp)
        return SpecialistOutput(
            request_id=inp.request_id,
            step_id=inp.step_id,
            text=text,
            confidence=conf,
            ok=ok,
            error=None if ok else f"{self.name}_failed",
            trace=(self.name,),
        )

    def stream(
        self, inp: SpecialistInput, trace_path: Tuple[str, ...]
    ) -> Generator[StreamEvent, None, SpecialistOutput]:
        self.active_streams += 1
        seq = 0
        try:
            out = self.invoke(inp)
            if self.streamable and out.ok:
                for tok in out.text.split(" "):
                    yield StreamEvent(
                        kind="token_delta",
                        trace_path=trace_path,
                        seq_idx=seq,
                        payload={"token": tok},
                    )
                    seq += 1
            return out
        finally:
            self.active_streams -= 1


class TriModalFacade:
    """
    Hybrid Tri-Modal Topology:
      - mode='fast': direct specialist call
      - mode='cascade': primary specialist -> escalate to fallback if confidence < cascade_threshold
      - mode='planner': DAG execution (with parallel wave ThreadPoolExecutor + failure-subtree skipping)
    Guarantees generate(req) == _drain(stream_generate(req)).
    """

    def __init__(
        self,
        name: str,
        specialists: Dict[str, Any],
        residency: Optional[ResidencyManager] = None,
        cascade_threshold: float = 0.70,
        max_depth: int = 3,
    ) -> None:
        self.name = name
        self.specialists = specialists
        self.residency = residency or ResidencyManager(max_resident=3)
        self.cascade_threshold = cascade_threshold
        self.max_depth = max_depth
        self.plan_cache = EmbeddingPlanCache(threshold=0.80)
        self.active_streams = 0

    def _check_depth(self, meta: Dict[str, Any]) -> int:
        depth = int(meta.get("__subfacade_depth__", 0))
        if depth > self.max_depth:
            raise MaxRecursionDepthError(
                f"SubFacade depth {depth} exceeds max_depth={self.max_depth} at {self.name}"
            )
        return depth

    def stream_generate(
        self,
        request_id: str,
        query: str,
        mode: str = "fast",
        primary: Optional[str] = None,
        fallback: Optional[str] = None,
        plan: Optional[Plan] = None,
        metadata: Optional[Dict[str, Any]] = None,
        parent_trace: Tuple[str, ...] = (),
    ) -> Generator[StreamEvent, None, SpecialistOutput]:
        meta = dict(metadata or {})
        self._check_depth(meta)
        trace_path = parent_trace + (self.name,)
        seq = 0
        self.active_streams += 1
        try:
            yield StreamEvent("dispatch_selected", trace_path, seq, {"mode": mode})
            seq += 1

            if mode == "fast":
                spec_name = primary or next(iter(self.specialists))
                self.residency.access(spec_name)
                spec = self.specialists[spec_name]
                inp = SpecialistInput(request_id, "step_0", query, meta)
                out = yield from spec.stream(inp, trace_path + ("step_0",))
                yield StreamEvent("final_response", trace_path, seq, {"text": out.text, "confidence": out.confidence})
                return out

            if mode == "cascade":
                p_name = primary or next(iter(self.specialists))
                self.residency.access(p_name)
                inp1 = SpecialistInput(request_id, "step_primary", query, meta)
                out1 = yield from self.specialists[p_name].stream(inp1, trace_path + ("step_primary",))
                if out1.ok and out1.confidence >= self.cascade_threshold:
                    yield StreamEvent("final_response", trace_path, seq, {"text": out1.text, "confidence": out1.confidence})
                    return out1
                f_name = fallback or p_name
                self.residency.access(f_name)
                inp2 = SpecialistInput(request_id, "step_fallback", query, meta)
                out2 = yield from self.specialists[f_name].stream(inp2, trace_path + ("step_fallback",))
                yield StreamEvent("final_response", trace_path, seq, {"text": out2.text, "confidence": out2.confidence})
                return out2

            # mode == "planner" (DAG execution with wave parallelism & failure-subtree skipping)
            active_plan = plan or self.plan_cache.lookup(query)
            if active_plan is None:
                raise ValueError("Planner mode requires a Plan or cached plan")

            results: Dict[str, SpecialistOutput] = {}
            skipped: Set[str] = set()
            remaining = {s.step_id: s for s in active_plan.steps}

            while remaining:
                ready = [
                    s for s in remaining.values()
                    if all((d in results or d in skipped) for d in s.depends_on)
                ]
                # Failure-subtree skipping
                runnable: List[PlanStep] = []
                for s in ready:
                    if any((d in skipped or not results[d].ok) for d in s.depends_on):
                        skipped.add(s.step_id)
                        yield StreamEvent("step_skipped", trace_path, seq, {"step_id": s.step_id})
                        seq += 1
                        del remaining[s.step_id]
                    else:
                        runnable.append(s)

                if not runnable:
                    continue

                # Execute independent wave steps in parallel via ThreadPoolExecutor when >1
                if len(runnable) > 1:
                    def _run_step(st: PlanStep) -> Tuple[str, SpecialistOutput]:
                        self.residency.access(st.specialist)
                        resolved = st.task.replace("$request.payload", query)
                        for dep in st.depends_on:
                            resolved = resolved.replace(f"${dep}", results[dep].text)
                        inp = SpecialistInput(request_id, st.step_id, resolved, meta)
                        return st.step_id, self.specialists[st.specialist].invoke(inp)

                    with ThreadPoolExecutor(max_workers=len(runnable)) as ex:
                        for sid, out in ex.map(_run_step, sorted(runnable, key=lambda x: x.step_id)):
                            results[sid] = out
                            yield StreamEvent("step_completed", trace_path, seq, {"step_id": sid, "ok": out.ok})
                            seq += 1
                            del remaining[sid]
                else:
                    st = runnable[0]
                    self.residency.access(st.specialist)
                    resolved = st.task.replace("$request.payload", query)
                    for dep in st.depends_on:
                        resolved = resolved.replace(f"${dep}", results[dep].text)
                    inp = SpecialistInput(request_id, st.step_id, resolved, meta)
                    out = yield from self.specialists[st.specialist].stream(inp, trace_path + (st.step_id,))
                    results[st.step_id] = out
                    yield StreamEvent("step_completed", trace_path, seq, {"step_id": st.step_id, "ok": out.ok})
                    seq += 1
                    del remaining[st.step_id]

            ok_outputs = [results[s.step_id] for s in active_plan.steps if s.step_id in results and results[s.step_id].ok]
            all_ok = (len(skipped) == 0) and (len(ok_outputs) == len(active_plan.steps))
            final_text = " | ".join(o.text for o in ok_outputs) if ok_outputs else ""
            # Monotone confidence propagation: never exceed minimum contributing confidence
            final_conf = min((o.confidence for o in ok_outputs), default=0.0)
            final_out = SpecialistOutput(
                request_id=request_id,
                step_id="plan_final",
                text=final_text,
                confidence=final_conf,
                ok=all_ok,
                error=None if all_ok else f"skipped:{sorted(skipped)}",
                trace=tuple(s.step_id for s in active_plan.steps if s.step_id in results),
            )
            yield StreamEvent("final_response", trace_path, seq, {"text": final_text, "confidence": final_conf})
            return final_out
        finally:
            self.active_streams -= 1

    def generate(self, **kwargs: Any) -> SpecialistOutput:
        """Exact drain parity: generate() == _drain(stream_generate())."""
        gen = self.stream_generate(**kwargs)
        try:
            while True:
                next(gen)
        except StopIteration as stop:
            return stop.value


class SubFacadeSpecialist:
    """Fractal black-box wrapper turning any TriModalFacade into a callable Specialist."""

    def __init__(self, name: str, facade: TriModalFacade, mode: str = "fast", primary: Optional[str] = None) -> None:
        self.name = name
        self.facade = facade
        self.mode = mode
        self.primary = primary
        self.streamable = True

    def _child_meta(self, inp: SpecialistInput) -> Dict[str, Any]:
        meta = dict(inp.metadata)
        meta["__subfacade_depth__"] = int(meta.get("__subfacade_depth__", 0)) + 1
        return meta

    def invoke(self, inp: SpecialistInput) -> SpecialistOutput:
        return self.facade.generate(
            request_id=inp.request_id,
            query=inp.payload,
            mode=self.mode,
            primary=self.primary,
            metadata=self._child_meta(inp),
        )

    def stream(
        self, inp: SpecialistInput, trace_path: Tuple[str, ...]
    ) -> Generator[StreamEvent, None, SpecialistOutput]:
        child_gen = self.facade.stream_generate(
            request_id=inp.request_id,
            query=inp.payload,
            mode=self.mode,
            primary=self.primary,
            metadata=self._child_meta(inp),
            parent_trace=trace_path,
        )
        seq = 0
        try:
            while True:
                inner_ev = next(child_gen)
                yield StreamEvent(
                    kind="subfacade_event",
                    trace_path=inner_ev.trace_path,
                    seq_idx=seq,
                    payload={"inner_kind": inner_ev.kind, "inner_payload": inner_ev.payload},
                )
                seq += 1
        except StopIteration as stop:
            return stop.value
        finally:
            child_gen.close()


# =============================================================================
# Rung 123: Two-Layer Pipeline Eval & 9-Class Root-Cause Diagnosis + Safe Judge
# =============================================================================

ROOT_CAUSE_CLASSES = (
    "ok",
    "router_misroute",
    "planner_invalid_dag",
    "specialist_low_conf",
    "specialist_runtime_error",
    "draft_quality_fail",
    "synthesis_degradation",
    "residency_thrash",
    "judge_out_of_bounds",
)


def calibrated_judge_score(raw_score: Any) -> Optional[float]:
    """Returns float in [0.0, 1.0] or None on parse failure / out-of-bounds."""
    try:
        val = float(raw_score)
    except (TypeError, ValueError):
        return None
    if math.isnan(val) or val < 0.0 or val > 1.0:
        return None
    return val


def diagnose_pipeline_failure(record: Dict[str, Any]) -> str:
    """Two-layer root-cause classifier separating draft quality from synthesis quality."""
    if not record.get("route_correct", True):
        return "router_misroute"
    if not record.get("plan_valid", True):
        return "planner_invalid_dag"
    if record.get("runtime_error", False):
        return "specialist_runtime_error"
    if record.get("residency_evictions", 0) > record.get("residency_eviction_budget", 5):
        return "residency_thrash"
    if record.get("confidence", 1.0) < 0.50:
        return "specialist_low_conf"

    q_draft = calibrated_judge_score(record.get("answer_quality_from_drafts"))
    q_synth = calibrated_judge_score(record.get("answer_quality_from_synthesis"))
    if q_draft is None or q_synth is None:
        return "judge_out_of_bounds"
    if q_draft < 0.65:
        return "draft_quality_fail"
    if q_synth < q_draft - 0.15:
        return "synthesis_degradation"
    return "ok"


# =============================================================================
# Verification Gates (Rungs 121–124)
# =============================================================================

def verify_rung_121() -> Dict[str, Any]:
    residency = ResidencyManager(max_resident=3)
    specs = {
        "spec_a": BaseSpecialist("spec_a", lambda i: (f"A({i.payload})", 0.92, True)),
        "spec_b": BaseSpecialist("spec_b", lambda i: (f"B({i.payload})", 0.88, True)),
        "spec_c": BaseSpecialist("spec_c", lambda i: (f"C({i.payload})", 0.45, True)),  # triggers cascade
        "spec_d": BaseSpecialist("spec_d", lambda i: (f"D({i.payload})", 0.95, True)),
        "spec_fail": BaseSpecialist("spec_fail", lambda i: ("", 0.0, False)),
    }
    facade = TriModalFacade("root", specs, residency=residency, cascade_threshold=0.70)

    # 1. Cascade escalation check
    casc = facade.generate(request_id="r1", query="hello", mode="cascade", primary="spec_c", fallback="spec_d")
    cascade_escalated = casc.text == "D(hello)" and casc.confidence == 0.95

    # 2. Planner DAG + parallel wave + EmbeddingPlanCache hit + _retarget
    plan_ok = Plan(
        steps=(
            PlanStep("step_1", "spec_a", "$request.payload"),
            PlanStep("step_2", "spec_b", "$request.payload"),
            PlanStep("step_3", "spec_d", "merge:$step_1+$step_2", depends_on=("step_1", "step_2")),
        )
    )
    facade.plan_cache.put("analyze quarterly revenue metrics", plan_ok)
    cached_hit = facade.plan_cache.lookup("analyze quarterly revenue metric")
    retargeted_ok = cached_hit is not None and "analyze quarterly revenue metric" in cached_hit.steps[0].task

    dag_out = facade.generate(request_id="r2", query="q1", mode="planner", plan=plan_ok)
    dag_ok = dag_out.ok and "D(merge:A(q1)+B(q1))" in dag_out.text and dag_out.confidence == 0.88

    # 3. Failure-subtree skipping check
    plan_fail = Plan(
        steps=(
            PlanStep("step_1", "spec_fail", "$request.payload"),
            PlanStep("step_2", "spec_a", "after:$step_1", depends_on=("step_1",)),
        )
    )
    fail_out = facade.generate(request_id="r3", query="q2", mode="planner", plan=plan_fail)
    subtree_skipped = (not fail_out.ok) and ("step_2" in (fail_out.error or ""))

    # 4. Stage-classified repair check (never retry not_needs_plan)
    _, st_noplan, retry_noplan = validate_and_classify_plan('{"needs_plan": false}', set(specs))
    _, st_cycle, retry_cycle = validate_and_classify_plan(
        '{"needs_plan": true, "steps": [{"step_id": "s1", "specialist": "spec_a", "task": "x", "depends_on": ["s2"]}, {"step_id": "s2", "specialist": "spec_b", "task": "y", "depends_on": ["s1"]}]}',
        set(specs),
    )

    passed = (
        cascade_escalated
        and retargeted_ok
        and dag_ok
        and subtree_skipped
        and residency.peak_resident <= 3
        and residency.evictions >= 1
        and st_noplan == "not_needs_plan" and (not retry_noplan)
        and st_cycle == "dag_invalid" and retry_cycle
    )
    return {
        "passed": passed,
        "cascade_escalated": cascade_escalated,
        "plan_cache_retargeted": retargeted_ok,
        "dag_parallel_ok": dag_ok,
        "failure_subtree_skipped": subtree_skipped,
        "residency_peak": residency.peak_resident,
        "residency_evictions": residency.evictions,
    }


def verify_rung_122_and_124() -> Dict[str, Any]:
    # Build true depth-3 subfacade chain: root(0) -> lvl1(1) -> lvl2(2) -> lvl3(3) -> leaf_spec
    leaf_spec = BaseSpecialist("leaf", lambda i: (f"alpha beta gamma {i.payload}", 0.82, True), streamable=True)
    lvl3 = TriModalFacade("lvl3", {"leaf": leaf_spec}, max_depth=3)
    lvl2 = TriModalFacade("lvl2", {"sub3": SubFacadeSpecialist("sub3", lvl3, mode="fast", primary="leaf")}, max_depth=3)
    lvl1 = TriModalFacade("lvl1", {"sub2": SubFacadeSpecialist("sub2", lvl2, mode="fast", primary="sub3")}, max_depth=3)
    root = TriModalFacade("root", {"sub1": SubFacadeSpecialist("sub1", lvl1, mode="fast", primary="sub2")}, max_depth=3)

    # 1. Depth-3 parity: generate() == _drain(stream_generate())
    out_gen = root.generate(request_id="f1", query="omega", mode="fast", primary="sub1")
    events: List[StreamEvent] = []
    stream_gen = root.stream_generate(request_id="f1", query="omega", mode="fast", primary="sub1")
    try:
        while True:
            events.append(next(stream_gen))
    except StopIteration as stop:
        out_stream = stop.value

    parity_ok = (out_gen == out_stream) and (out_gen.confidence == 0.82)
    has_nested_events = any(e.kind == "subfacade_event" and "lvl3" in e.trace_path for e in events)

    # 2. Mid-stream GeneratorExit cancellation across depth-3 nesting
    cancel_gen = root.stream_generate(request_id="f2", query="cancel_me", mode="fast", primary="sub1")
    _ = next(cancel_gen)
    _ = next(cancel_gen)
    cancel_gen.close()  # triggers GeneratorExit down the stack
    zero_leaked_streams = (
        root.active_streams == 0
        and lvl1.active_streams == 0
        and lvl2.active_streams == 0
        and lvl3.active_streams == 0
        and leaf_spec.active_streams == 0
    )

    # 3. Depth-4 recursion guard check
    over_root = TriModalFacade("over_root", {"root_sub": SubFacadeSpecialist("root_sub", root, mode="fast", primary="sub1")}, max_depth=3)
    depth_guard_triggered = False
    try:
        over_root.generate(request_id="f3", query="too_deep", mode="fast", primary="root_sub")
    except MaxRecursionDepthError:
        depth_guard_triggered = True

    passed = parity_ok and has_nested_events and zero_leaked_streams and depth_guard_triggered
    return {
        "passed": passed,
        "depth3_generate_stream_parity": parity_ok,
        "recursive_subfacade_events_seen": has_nested_events,
        "zero_leaked_streams_on_cancel": zero_leaked_streams,
        "depth4_guard_triggered": depth_guard_triggered,
    }


def verify_rung_123() -> Dict[str, Any]:
    cases = [
        ({"answer_quality_from_drafts": 0.90, "answer_quality_from_synthesis": 0.88}, "ok"),
        ({"route_correct": False}, "router_misroute"),
        ({"plan_valid": False}, "planner_invalid_dag"),
        ({"runtime_error": True}, "specialist_runtime_error"),
        ({"residency_evictions": 9, "residency_eviction_budget": 5}, "residency_thrash"),
        ({"confidence": 0.35}, "specialist_low_conf"),
        ({"answer_quality_from_drafts": 0.40, "answer_quality_from_synthesis": 0.40}, "draft_quality_fail"),
        ({"answer_quality_from_drafts": 0.90, "answer_quality_from_synthesis": 0.55}, "synthesis_degradation"),
        ({"answer_quality_from_drafts": 1.45, "answer_quality_from_synthesis": 0.90}, "judge_out_of_bounds"),
    ]
    predicted = [diagnose_pipeline_failure(rec) for rec, _ in cases]
    expected = [exp for _, exp in cases]
    all_9_classes_exact = (predicted == expected) and (set(expected) == set(ROOT_CAUSE_CLASSES))
    safe_judge_none = calibrated_judge_score("bad") is None and calibrated_judge_score(1.2) is None

    passed = all_9_classes_exact and safe_judge_none
    return {
        "passed": passed,
        "all_9_root_cause_classes_verified": all_9_classes_exact,
        "safe_judge_returns_none_on_invalid": safe_judge_none,
    }


def main() -> None:
    report = {
        "Rung_121_TriModal_Residency_Cache_Repair": verify_rung_121(),
        "Rung_122_124_Fractal_Depth3_Streaming_Cancel": verify_rung_122_and_124(),
        "Rung_123_TwoLayer_Eval_and_9Class_Diagnosis": verify_rung_123(),
    }
    all_passed = all(v["passed"] for v in report.values())
    print(json.dumps({"all_passed": all_passed, "gates": report}, indent=2))
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
