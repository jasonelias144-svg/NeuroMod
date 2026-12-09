from __future__ import annotations

import random
import unittest
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from fractal_hardened import ThreadSafeScratchpad
from fractal_ummi_v2 import Budget, DownwardPriors, Manifest, Request, Response, UMMIModule
from hard_challenges import TraceNeurogenicPolicyBackend
from order1_substrate import SwappableOrder1Module


# =============================================================================
# 1. CANONICAL 1-2-AX HIERARCHICAL WORKING-MEMORY BENCHMARK (O'Reilly & Frank)
# =============================================================================

OUTER_CUES = ("1", "2")
INNER_CUES = ("A", "B", "C")
PROBES = ("X", "Y", "Z")
ALL_SYMBOLS = OUTER_CUES + INNER_CUES + PROBES

# Binary actions: 0 = NON_TARGET, 1 = TARGET
ACT_NON_TARGET = 0
ACT_TARGET = 1

# Gate actions: 0 = IGNORE, 1 = LATCH
GATE_IGNORE = 0
GATE_LATCH = 1


class BinaryActionNeurogenicPolicy(TraceNeurogenicPolicyBackend):
    """
    2-action specialization of `TraceNeurogenicPolicyBackend` (NON_TARGET vs TARGET)
    with an explicit `prune_and_flush()` hook for Order-2/Order-3 gate-lock apoptosis.
    """

    def _choose_action(self, state: Any, eps: float) -> Tuple[int, float]:
        neuron = self._get_or_spawn(state)
        neuron.activations += 1
        if self._rng.random() < eps:
            return self._rng.choice([ACT_NON_TARGET, ACT_TARGET]), 0.5
        best_a = ACT_NON_TARGET
        best_score = -1e9
        for a in (ACT_NON_TARGET, ACT_TARGET):
            bonus = self.curiosity_beta / ((neuron.visit_counts[a] + 1) ** 0.5)
            score = neuron.q_weights[a] + bonus
            if score > best_score:
                best_score = score
                best_a = a
        return best_a, max(0.1, min(0.99, 0.5 + 0.5 * neuron.q_weights[best_a]))

    def prune_and_flush(self, min_activations: int = 15) -> int:
        """Apoptosis of low-activity exploratory neurons + softening of stale negative Q-weights."""
        to_remove = [
            s for s, n in self.neurons.items() if not n.is_stem and n.activations < min_activations
        ]
        for s in to_remove:
            del self.neurons[s]
        for n in self.neurons.values():
            n.q_weights = [max(0.0, w * 0.25) for w in n.q_weights]
        return len(to_remove)


class OneTwoAXEnv:
    """
    Canonical 1-2-AX Hierarchical Prefrontal Cortex Working-Memory Benchmark:
      - An episode is a sequence of nested (outer_ctx, inner_pairs...) blocks.
      - Outer context `"1"` activates rule: TARGET iff `"A"` is immediately followed by `"X"`.
      - Outer context `"2"` activates rule: TARGET iff `"B"` is immediately followed by `"Y"`.
      - Balanced distribution of:
          * True targets (`1 ... A->X`, `2 ... B->Y`)
          * Cross-context lures (`1 ... B->Y`, `2 ... A->X`) — breaks inner-only memory
          * Intra-context lures (`1 ... B->X`, `1 ... C->X`, `2 ... A->Y`, `2 ... C->Y`) — breaks outer-only memory
      - Information-theoretically impossible for any flat single-slot working memory.
    """

    def __init__(self, pairs_per_block: int = 4, blocks_per_episode: int = 2, seed: int = 42) -> None:
        self.pairs_per_block = pairs_per_block
        self.blocks_per_episode = blocks_per_episode
        self._rng = random.Random(seed)
        self.stream: List[str] = []
        self.targets: List[int] = []
        self.is_probe: List[bool] = []
        self.is_lure: List[bool] = []
        self.idx = 0

    def _build_episode(self, custom_stream: Optional[List[str]] = None) -> None:
        if custom_stream is not None:
            stream = list(custom_stream)
        else:
            stream = []
            for _ in range(self.blocks_per_episode):
                ctx = self._rng.choice(OUTER_CUES)
                stream.append(ctx)
                for _ in range(self.pairs_per_block):
                    r = self._rng.random()
                    if r < 0.34:
                        cue, probe = ("A", "X") if ctx == "1" else ("B", "Y")
                    elif r < 0.62:
                        cue, probe = ("B", "Y") if ctx == "1" else ("A", "X")
                    elif r < 0.90:
                        if ctx == "1":
                            cue = self._rng.choice(["B", "C"])
                            probe = "X"
                        else:
                            cue = self._rng.choice(["A", "C"])
                            probe = "Y"
                    else:
                        cue = self._rng.choice(INNER_CUES)
                        probe = self._rng.choice(PROBES)
                    stream.extend([cue, probe])

        self.stream = stream
        self.targets = []
        self.is_probe = []
        self.is_lure = []
        cur_outer: Optional[str] = None
        cur_inner: Optional[str] = None
        for sym in stream:
            if sym in OUTER_CUES:
                cur_outer = sym
                self.targets.append(ACT_NON_TARGET)
                self.is_probe.append(False)
                self.is_lure.append(False)
            elif sym in INNER_CUES:
                cur_inner = sym
                self.targets.append(ACT_NON_TARGET)
                self.is_probe.append(False)
                self.is_lure.append(False)
            else:
                is_tgt = (cur_outer == "1" and cur_inner == "A" and sym == "X") or (
                    cur_outer == "2" and cur_inner == "B" and sym == "Y"
                )
                is_cross_lure = (cur_outer == "1" and cur_inner == "B" and sym == "Y") or (
                    cur_outer == "2" and cur_inner == "A" and sym == "X"
                )
                is_intra_lure = (cur_outer == "1" and cur_inner in ("B", "C") and sym == "X") or (
                    cur_outer == "2" and cur_inner in ("A", "C") and sym == "Y"
                )
                self.targets.append(ACT_TARGET if is_tgt else ACT_NON_TARGET)
                self.is_probe.append(True)
                self.is_lure.append(is_cross_lure or is_intra_lure)
        self.idx = 0

    def reset(self, custom_stream: Optional[List[str]] = None) -> Tuple[str]:
        self._build_episode(custom_stream=custom_stream)
        return (self.stream[0],)

    def step(self, action_idx: int) -> Tuple[Tuple[str], float, bool, Dict[str, Any]]:
        expected = self.targets[self.idx]
        probe = self.is_probe[self.idx]
        lure = self.is_lure[self.idx]
        correct = action_idx == expected
        if probe:
            if expected == ACT_TARGET:
                reward = 1.5 if correct else -1.5
            else:
                reward = 0.8 if correct else -1.5
        else:
            reward = 0.1 if correct else -0.5

        info = {
            "correct": correct,
            "expected": expected,
            "is_probe": probe,
            "is_lure": lure,
            "symbol": self.stream[self.idx],
        }
        self.idx += 1
        done = self.idx >= len(self.stream)
        next_obs = ("TERM",) if done else (self.stream[self.idx],)
        return next_obs, reward, done, info


# =============================================================================
# 2. TIER 2: FLAT SINGLE-SLOT ORDER-2 RL-GATED WORKING MEMORY (Information Bottleneck)
# =============================================================================

class FlatSingleSlotOrder2(UMMIModule):
    """
    Order-2 module with ONE RL-gated working-memory slot (`wm_slot`).
    Even with RL gating and pre-step causal writer credit, a single slot
    cannot simultaneously hold the slow outer context ("1"/"2") AND the fast
    inner cue ("A"/"B"/"C").
    """

    def __init__(
        self,
        module_id: str,
        child: UMMIModule,
        scratchpad: ThreadSafeScratchpad,
        gate_alpha: float = 0.12,
        seed: int = 42,
    ) -> None:
        manifest = Manifest(
            id=module_id,
            order=child.manifest.order + 1,
            capabilities=sorted(set(child.manifest.capabilities) | {"single_slot_wm"}),
            median_ms=child.manifest.median_ms + 1,
            relative_cost=child.manifest.relative_cost,
        )
        super().__init__(manifest, scratchpad)
        self._child = child
        self.gate_alpha = gate_alpha
        self._rng = random.Random(seed)
        self.gate_q: Dict[str, List[float]] = {}
        self._writer: Dict[str, Optional[str]] = {}
        self._ignored_since_write: Dict[str, List[str]] = {}
        self._active_snapshot: Dict[str, Tuple[Optional[str], List[str]]] = {}

    def _choose_gate(self, sym: str, eps: float) -> int:
        q = self.gate_q.setdefault(sym, [0.0, 0.0])
        if self._rng.random() < eps or abs(q[1] - q[0]) < 1e-9:
            return self._rng.choice([GATE_IGNORE, GATE_LATCH])
        return GATE_LATCH if q[1] > q[0] else GATE_IGNORE

    def augment_state(self, raw_obs: Tuple[str], ref: str, eps: float = 0.0, record: bool = True) -> Tuple[str, str]:
        sym = raw_obs[0]
        prev_slot = self.scratchpad.read(ref, "wm_slot") or "NONE"
        if record:
            self._active_snapshot[ref] = (
                self._writer.get(ref),
                list(self._ignored_since_write.get(ref, [])),
            )
        if sym != "TERM":
            act = self._choose_gate(sym, eps)
            if act == GATE_LATCH:
                self.scratchpad.write(ref, "wm_slot", sym)
                if record:
                    self._writer[ref] = sym
                    self._ignored_since_write[ref] = []
            elif record:
                self._ignored_since_write.setdefault(ref, []).append(sym)
        return (sym, prev_slot)

    def observe_step_outcome(self, ref: str, reward: float, is_probe: bool) -> None:
        if not is_probe:
            return
        w, ignored = self._active_snapshot.get(ref, (None, []))
        if w is not None:
            q = self.gate_q.setdefault(w, [0.0, 0.0])
            q[GATE_LATCH] += self.gate_alpha * (reward - q[GATE_LATCH])
        for sym in ignored:
            q = self.gate_q.setdefault(sym, [0.0, 0.0])
            q[GATE_IGNORE] += self.gate_alpha * (reward - q[GATE_IGNORE])

    def learned_gate(self) -> Dict[str, str]:
        return {s: ("LATCH" if q[1] > q[0] else "IGNORE") for s, q in sorted(self.gate_q.items())}

    def invoke(self, req: Request) -> Response:
        raw_obs = tuple(req.payload["state"])
        peps = float(req.priors.exploration_temp)
        geps = float(req.payload.get("gate_eps", peps))
        rec = bool(req.payload.get("record_gate", geps > 0.0))
        aug = self.augment_state(raw_obs, req.scratchpad_ref, eps=geps, record=rec)
        cp = {k: v for k, v in req.payload.items() if k not in ("gate_eps", "record_gate")}
        cp["state"] = aug
        res = self._child.invoke(
            Request(req.task, cp, req.scratchpad_ref, req.budget.slice_for_child(0.9), req.priors.for_child())
        )
        res.output["effective_state"] = aug
        return res


# =============================================================================
# 3. TIER 3: ORDER-3 EXECUTIVE CONTEXT GATE + ORDER-2 INNER WM + ORDER-1 POLICY
# =============================================================================

class InnerWorkingMemoryOrder2(UMMIModule):
    """
    Order-2 fast-timescale working-memory layer:
      - Learns an RL gate `gate_q[sym]` for which symbols update `wm_inner`.
      - Uses pre-step causal writer snapshots so probe symbols ("X", "Y", "Z")
        never steal credit from the preceding inner cue ("A", "B", "C").
      - Receives lateral inhibition when Order-3 claims a symbol as outer context.
    """

    def __init__(
        self,
        module_id: str,
        child: UMMIModule,
        scratchpad: ThreadSafeScratchpad,
        gate_alpha: float = 0.12,
        seed: int = 42,
    ) -> None:
        manifest = Manifest(
            id=module_id,
            order=child.manifest.order + 1,
            capabilities=sorted(set(child.manifest.capabilities) | {"inner_wm_gate"}),
            median_ms=child.manifest.median_ms + 1,
            relative_cost=child.manifest.relative_cost,
        )
        super().__init__(manifest, scratchpad)
        self._child = child
        self.gate_alpha = gate_alpha
        self._rng = random.Random(seed)
        self.gate_q: Dict[str, List[float]] = {}
        self._writer: Dict[str, Optional[str]] = {}
        self._ignored_since_write: Dict[str, List[str]] = {}
        self._active_snapshot: Dict[str, Tuple[Optional[str], List[str]]] = {}

    def _choose_gate(self, sym: str, eps: float) -> int:
        q = self.gate_q.setdefault(sym, [0.0, 0.0])
        if self._rng.random() < eps or abs(q[1] - q[0]) < 1e-9:
            return self._rng.choice([GATE_IGNORE, GATE_LATCH])
        return GATE_LATCH if q[1] > q[0] else GATE_IGNORE

    def augment_state(
        self,
        raw_obs: Tuple[str],
        ref: str,
        prev_outer_ctx: str,
        eps: float = 0.0,
        record: bool = True,
        outer_latched_this_step: bool = False,
    ) -> Tuple[str, str, str]:
        sym = raw_obs[0]
        prev_inner = self.scratchpad.read(ref, "wm_inner") or "NONE"
        if record:
            self._active_snapshot[ref] = (
                self._writer.get(ref),
                list(self._ignored_since_write.get(ref, [])),
            )
        if sym != "TERM":
            if outer_latched_this_step:
                act = GATE_IGNORE
            else:
                act = self._choose_gate(sym, eps)
            if act == GATE_LATCH:
                self.scratchpad.write(ref, "wm_inner", sym)
                if record:
                    self._writer[ref] = sym
                    self._ignored_since_write[ref] = []
            elif record and not outer_latched_this_step:
                self._ignored_since_write.setdefault(ref, []).append(sym)
        return (sym, prev_outer_ctx, prev_inner)

    def observe_step_outcome(self, ref: str, reward: float, is_probe: bool) -> None:
        if not is_probe:
            return
        w, ignored = self._active_snapshot.get(ref, (None, []))
        if w is not None:
            q = self.gate_q.setdefault(w, [0.0, 0.0])
            q[GATE_LATCH] += self.gate_alpha * (reward - q[GATE_LATCH])
        for sym in ignored:
            q = self.gate_q.setdefault(sym, [0.0, 0.0])
            q[GATE_IGNORE] += self.gate_alpha * (reward - q[GATE_IGNORE])

    def learned_gate(self) -> Dict[str, str]:
        return {s: ("LATCH" if q[1] > q[0] else "IGNORE") for s, q in sorted(self.gate_q.items())}

    def invoke(self, req: Request) -> Response:
        raw_obs = tuple(req.payload["state"])
        peps = float(req.priors.exploration_temp)
        geps = float(req.payload.get("inner_gate_eps", peps))
        rec = bool(req.payload.get("record_gate", geps > 0.0))
        outer_claimed = bool(req.payload.get("outer_latched", False))
        prev_outer = str(req.payload.get("prev_outer_ctx", "NONE"))
        aug = self.augment_state(
            raw_obs,
            req.scratchpad_ref,
            prev_outer_ctx=prev_outer,
            eps=geps,
            record=rec,
            outer_latched_this_step=outer_claimed,
        )
        cp = {
            k: v
            for k, v in req.payload.items()
            if k not in ("outer_gate_eps", "inner_gate_eps", "record_gate", "outer_latched", "prev_outer_ctx")
        }
        cp["state"] = aug
        res = self._child.invoke(
            Request(req.task, cp, req.scratchpad_ref, req.budget.slice_for_child(0.9), req.priors.for_child())
        )
        res.output["effective_state"] = aug
        return res


class ExecutiveContextOrder3(UMMIModule):
    """
    Order-3 slow-timescale Executive Controller (Prefrontal Outer-Loop Gate):
      - Learns an RL gate `gate_q[sym]` deciding which symbols set the persistent
        outer task context (`wm_outer`) — with ZERO hardcoded symbol identities.
      - Slow-Timescale Persistence Prior: penalizes premature outer-slot churn
        (`probes_served < 2`) and rewards contexts that persist across multiple probes.
      - Combined with staggered three-timescale developmental maturation (Order-3
        stabilizes first, Order-2 second, Order-1 third after apoptosis), all 3 orders
        spontaneously self-organize into the canonical 1-2-AX division of labor.
    """

    def __init__(
        self,
        module_id: str,
        inner_o2: InnerWorkingMemoryOrder2,
        scratchpad: ThreadSafeScratchpad,
        gate_alpha: float = 0.12,
        early_churn_penalty: float = 0.75,
        seed: int = 42,
    ) -> None:
        manifest = Manifest(
            id=module_id,
            order=inner_o2.manifest.order + 1,
            capabilities=sorted(set(inner_o2.manifest.capabilities) | {"order3_executive_context", "hierarchical_12ax"}),
            median_ms=inner_o2.manifest.median_ms + 1,
            relative_cost=inner_o2.manifest.relative_cost,
        )
        super().__init__(manifest, scratchpad)
        self.inner_o2 = inner_o2
        self.gate_alpha = gate_alpha
        self.early_churn_penalty = early_churn_penalty
        self._rng = random.Random(seed)
        self.gate_q: Dict[str, List[float]] = {}
        self._writer: Dict[str, Optional[str]] = {}
        self._probes_served: Dict[str, int] = {}
        self._ignored_since_write: Dict[str, List[str]] = {}
        self._active_snapshot: Dict[str, Tuple[Optional[str], List[str], int]] = {}

    def _choose_gate(self, sym: str, eps: float) -> int:
        q = self.gate_q.setdefault(sym, [0.0, 0.0])
        if self._rng.random() < eps or abs(q[1] - q[0]) < 1e-9:
            return self._rng.choice([GATE_IGNORE, GATE_LATCH])
        return GATE_LATCH if q[1] > q[0] else GATE_IGNORE

    def step_outer_gate(self, raw_obs: Tuple[str], ref: str, eps: float = 0.0, record: bool = True) -> Tuple[str, bool]:
        sym = raw_obs[0]
        prev_outer = self.scratchpad.read(ref, "wm_outer") or "NONE"
        if record:
            self._active_snapshot[ref] = (
                self._writer.get(ref),
                list(self._ignored_since_write.get(ref, [])),
                self._probes_served.get(ref, 0),
            )
        if sym == "TERM":
            return prev_outer, False
        act = self._choose_gate(sym, eps)
        if act == GATE_LATCH:
            if record and self._writer.get(ref) is not None and self._probes_served.get(ref, 0) < 2:
                q = self.gate_q.setdefault(sym, [0.0, 0.0])
                q[GATE_LATCH] += self.gate_alpha * (-self.early_churn_penalty - q[GATE_LATCH])
            self.scratchpad.write(ref, "wm_outer", sym)
            if record:
                self._writer[ref] = sym
                self._probes_served[ref] = 0
                self._ignored_since_write[ref] = []
            return prev_outer, True
        if record:
            self._ignored_since_write.setdefault(ref, []).append(sym)
        return prev_outer, False

    def observe_step_outcome(self, ref: str, reward: float, is_probe: bool) -> None:
        self.inner_o2.observe_step_outcome(ref, reward, is_probe)
        if not is_probe:
            return
        w, ignored, prev_served = self._active_snapshot.get(ref, (None, [], 0))
        if w is not None:
            new_served = prev_served + 1
            self._probes_served[ref] = new_served
            persistence_bonus = 0.30 if (new_served >= 2 and reward > 0.0) else 0.0
            q = self.gate_q.setdefault(w, [0.0, 0.0])
            q[GATE_LATCH] += self.gate_alpha * ((reward + persistence_bonus) - q[GATE_LATCH])
        for sym in ignored:
            q = self.gate_q.setdefault(sym, [0.0, 0.0])
            q[GATE_IGNORE] += self.gate_alpha * (reward - q[GATE_IGNORE])

    def learned_outer_gate(self) -> Dict[str, str]:
        return {s: ("LATCH" if q[1] > q[0] else "IGNORE") for s, q in sorted(self.gate_q.items())}

    def learned_inner_gate(self) -> Dict[str, str]:
        return self.inner_o2.learned_gate()

    def invoke(self, req: Request) -> Response:
        raw_obs = tuple(req.payload["state"])
        peps = float(req.priors.exploration_temp)
        oeps = float(req.payload.get("outer_gate_eps", peps))
        rec = bool(req.payload.get("record_gate", oeps > 0.0))
        prev_outer, latched = self.step_outer_gate(raw_obs, req.scratchpad_ref, eps=oeps, record=rec)
        child_payload = {
            **req.payload,
            "outer_latched": latched,
            "prev_outer_ctx": prev_outer,
        }
        return self.inner_o2.invoke(
            Request(
                req.task,
                child_payload,
                req.scratchpad_ref,
                req.budget.slice_for_child(0.95),
                req.priors.for_child(),
            )
        )


# =============================================================================
# 4. BENCHMARK RUNNER (Stateless O1 vs. Flat O2 vs. Hierarchical O3+O2+O1)
# =============================================================================

@dataclass(frozen=True)
class OneTwoAXReport:
    name: str
    probe_accuracy: float
    target_hit_rate: float
    lure_rejection_rate: float
    adversarial_suite_passed: bool
    outer_gate: Dict[str, str]
    inner_gate: Dict[str, str]
    neurons_grown: int
    neurons_pruned: int


def run_12ax_benchmark(
    name: str,
    agent: UMMIModule,
    policy: BinaryActionNeurogenicPolicy,
    sb: ThreadSafeScratchpad,
    episodes: int = 900,
    seed: int = 42,
) -> OneTwoAXReport:
    env = OneTwoAXEnv(pairs_per_block=4, blocks_per_episode=2, seed=seed)
    is_o3 = isinstance(agent, ExecutiveContextOrder3)
    is_flat = isinstance(agent, FlatSingleSlotOrder2)
    flushed = False
    pruned_count = 0

    probe_hist: List[Tuple[int, int, bool]] = []  # (correct, expected, is_lure)

    for ep in range(episodes):
        obs = env.reset()
        ep_ref = sb.create()
        policy.reset_episode()
        frac = ep / max(1, episodes - 1)

        # Staggered three-timescale developmental maturation:
        #   Order-3 locks at 45% -> Order-2 locks at 65% -> apoptosis -> Order-1 consolidates to 85%
        o3_eps = max(0.02, 0.70 * (1.0 - frac / 0.45)) if frac < 0.45 else 0.02
        o2_eps = max(0.02, 0.70 * (1.0 - frac / 0.65)) if frac < 0.65 else 0.02
        if frac < 0.85:
            policy_eps = 0.60 - (frac / 0.85) * 0.45
        else:
            policy_eps = 0.15 - ((frac - 0.85) / 0.15) * 0.13

        if is_o3 and not flushed and frac >= 0.65:
            flushed = True
            pruned_count = policy.prune_and_flush(min_activations=15)

        done = False
        while not done:
            payload: Dict[str, Any] = {
                "state": obs,
                "gate_eps": o2_eps,
                "outer_gate_eps": o3_eps,
                "inner_gate_eps": o2_eps,
                "record_gate": True,
            }
            res = agent.invoke(
                Request(
                    "choose_action",
                    payload,
                    ep_ref,
                    Budget(agent.manifest.order, 2000, 100),
                    DownwardPriors(exploration_temp=policy_eps),
                )
            )
            eff_state = res.output.get("effective_state", obs)
            a_idx = int(res.output["action_idx"])
            next_obs, reward, done, info = env.step(a_idx)

            policy.observe_transition(eff_state, a_idx, reward, ("TERM",), True)
            if is_o3 or is_flat:
                agent.observe_step_outcome(ep_ref, reward, bool(info["is_probe"]))

            if info["is_probe"]:
                probe_hist.append((1 if info["correct"] else 0, int(info["expected"]), bool(info["is_lure"])))
            obs = next_obs

    tail = probe_hist[-max(80, len(probe_hist) // 5) :]
    probe_acc = sum(c for c, _, _ in tail) / max(1, len(tail))
    tgts = [c for c, exp, _ in tail if exp == ACT_TARGET]
    lures = [c for c, _, is_l in tail if is_l]
    tgt_hit = sum(tgts) / max(1, len(tgts))
    lure_rej = sum(lures) / max(1, len(lures))

    # Strict adversarial deterministic suite (zero exploration):
    # Tests BOTH cross-context lures (1-BY, 2-AX) AND intra-context lures (1-BX, 1-CX, 2-AY, 2-CY)!
    adversarial_streams = [
        ["1", "C", "X", "B", "Y", "B", "X", "A", "X", "2", "C", "Y", "A", "X", "A", "Y", "B", "Y"],
        ["2", "A", "X", "A", "Y", "B", "X", "B", "Y", "1", "B", "Y", "B", "X", "A", "Y", "A", "X"],
    ]
    adv_ok = True
    for stream in adversarial_streams:
        obs = env.reset(custom_stream=stream)
        ep_ref = sb.create()
        done = False
        while not done:
            res = agent.invoke(
                Request(
                    "choose_action",
                    {"state": obs, "gate_eps": 0.0, "outer_gate_eps": 0.0, "inner_gate_eps": 0.0, "record_gate": False},
                    ep_ref,
                    Budget(agent.manifest.order, 2000, 100),
                    DownwardPriors(exploration_temp=0.0),
                )
            )
            obs, _, done, info = env.step(int(res.output["action_idx"]))
            if info["is_probe"] and not info["correct"]:
                adv_ok = False

    return OneTwoAXReport(
        name=name,
        probe_accuracy=round(probe_acc, 3),
        target_hit_rate=round(tgt_hit, 3),
        lure_rejection_rate=round(lure_rej, 3),
        adversarial_suite_passed=adv_ok,
        outer_gate=agent.learned_outer_gate() if is_o3 else (agent.learned_gate() if is_flat else {}),
        inner_gate=agent.learned_inner_gate() if is_o3 else {},
        neurons_grown=len(policy.neurons),
        neurons_pruned=pruned_count,
    )


# =============================================================================
# 5. UNIT TESTS: ORDER-1 & FLAT ORDER-2 FAIL; ORDER-3 EXECUTIVE HIERARCHY SOLVES
# =============================================================================

class TestHierarchical12AXChallenge(unittest.TestCase):
    def test_stateless_order1_fails_12ax(self) -> None:
        sb = ThreadSafeScratchpad()
        policy = BinaryActionNeurogenicPolicy(seed=42, alpha=0.40, replay_sweeps=0, max_neurons=128)
        o1 = SwappableOrder1Module("stateless-o1", ["12ax"], sb, policy)
        rep = run_12ax_benchmark("Stateless Order-1", o1, policy, sb, episodes=300)
        self.assertFalse(rep.adversarial_suite_passed)
        self.assertLess(rep.probe_accuracy, 0.85)

    def test_flat_single_slot_order2_hits_information_bottleneck(self) -> None:
        sb = ThreadSafeScratchpad()
        policy = BinaryActionNeurogenicPolicy(seed=42, alpha=0.40, replay_sweeps=0, max_neurons=128)
        flat_o2 = FlatSingleSlotOrder2("flat-o2", SwappableOrder1Module("o1", ["12ax"], sb, policy), sb, seed=42)
        rep = run_12ax_benchmark("Flat Single-Slot O2", flat_o2, policy, sb, episodes=500)
        self.assertFalse(rep.adversarial_suite_passed)
        self.assertLess(rep.probe_accuracy, 0.85)

    def test_order3_executive_hierarchy_solves_12ax_and_discovers_canonical_outer_gate(self) -> None:
        sb = ThreadSafeScratchpad()
        policy = BinaryActionNeurogenicPolicy(seed=7, alpha=0.40, replay_sweeps=0, max_neurons=512)
        inner_o2 = InnerWorkingMemoryOrder2("inner-o2", SwappableOrder1Module("o1", ["12ax"], sb, policy), sb, seed=7)
        exec_o3 = ExecutiveContextOrder3("exec-o3", inner_o2, sb, seed=7)
        rep = run_12ax_benchmark("Hierarchical O3+O2+O1", exec_o3, policy, sb, episodes=900, seed=7)

        self.assertTrue(rep.adversarial_suite_passed)
        self.assertGreaterEqual(rep.probe_accuracy, 0.90)
        self.assertGreaterEqual(rep.target_hit_rate, 0.90)
        self.assertGreaterEqual(rep.lure_rejection_rate, 0.90)
        # Verify Order-3 discovered the exact canonical outer-context gate without hardcoding
        self.assertEqual(rep.outer_gate.get("1"), "LATCH")
        self.assertEqual(rep.outer_gate.get("2"), "LATCH")
        for non_outer in ("A", "B", "C", "X", "Y", "Z"):
            self.assertEqual(rep.outer_gate.get(non_outer), "IGNORE")
        for inner_sym in ("A", "B", "C"):
            self.assertEqual(rep.inner_gate.get(inner_sym), "LATCH")


if __name__ == "__main__":
    sb1 = ThreadSafeScratchpad()
    p1 = BinaryActionNeurogenicPolicy(seed=42, alpha=0.40, replay_sweeps=0, max_neurons=128)
    r1 = run_12ax_benchmark("Stateless Order-1", SwappableOrder1Module("o1", ["12ax"], sb1, p1), p1, sb1, episodes=400)

    sb2 = ThreadSafeScratchpad()
    p2 = BinaryActionNeurogenicPolicy(seed=42, alpha=0.40, replay_sweeps=0, max_neurons=128)
    r2 = run_12ax_benchmark(
        "Flat Single-Slot O2",
        FlatSingleSlotOrder2("flat-o2", SwappableOrder1Module("o1", ["12ax"], sb2, p2), sb2, seed=42),
        p2,
        sb2,
        episodes=500,
    )

    sb3 = ThreadSafeScratchpad()
    p3 = BinaryActionNeurogenicPolicy(seed=7, alpha=0.40, replay_sweeps=0, max_neurons=512)
    r3 = run_12ax_benchmark(
        "Hierarchical O3+O2+O1",
        ExecutiveContextOrder3(
            "exec-o3",
            InnerWorkingMemoryOrder2("inner-o2", SwappableOrder1Module("o1", ["12ax"], sb3, p3), sb3, seed=7),
            sb3,
            seed=7,
        ),
        p3,
        sb3,
        episodes=900,
        seed=7,
    )

    print("=== Canonical 1-2-AX Hierarchical Working-Memory Benchmark ===")
    for r in (r1, r2, r3):
        print(
            f"{r.name:22s} | probe_acc={r.probe_accuracy:.1%} | tgt_hit={r.target_hit_rate:.1%} | "
            f"lure_rej={r.lure_rejection_rate:.1%} | adv_suite={r.adversarial_suite_passed} | "
            f"neurons={r.neurons_grown} (pruned={r.neurons_pruned})"
        )
    print(f"O3 Outer Gate: {r3.outer_gate}")
    print(f"O2 Inner Gate: {r3.inner_gate}")
