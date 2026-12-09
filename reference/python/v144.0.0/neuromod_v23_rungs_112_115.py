#!/usr/bin/env python3
"""
NeuroMod v23.0.0 — Zero-Dependency Reference Implementation & Verification Harness
Covers Rungs 112–115:
  - Rung 112: Typed Seam Contracts & Event-Sourced GraphLedger (Clone-Isolated + Bit-Exact JSON Resume)
  - Rung 113: State-Locked Gated Memory & Dual-Timescale Anchor (Anti-Shortcut Distractor + Reset Gate)
  - Rung 114: Developmental Grammar — Function-Preserving Mitosis & Newborn Plasticity Windows
  - Rung 115: Developmental Critic, 10% Veto-Exploration & Two-Part MDL Pruning Gate

Standard library only. Designed for independent local verification.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple


# =============================================================================
# Math Helpers (Zero-Dependency)
# =============================================================================

def sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


# =============================================================================
# Rung 112: Typed Seam Contracts & Event-Sourced GraphLedger
# =============================================================================

@dataclass(frozen=True)
class SpecialistInput:
    request_id: str
    step_id: str
    payload: Tuple[float, ...]
    metadata: Tuple[Tuple[str, str], ...] = ()


@dataclass(frozen=True)
class SpecialistOutput:
    request_id: str
    step_id: str
    value: Tuple[float, ...]
    confidence: float
    diagnostics: Tuple[Tuple[str, float], ...] = ()


@dataclass(frozen=True)
class LedgerEvent:
    seq: int
    tick: int
    kind: str
    module_id: str
    scalars: Dict[str, float]
    prev_hash: str
    event_hash: str


class LedgerWriteGuardError(RuntimeError):
    """Raised when an evaluation clone attempts to mutate a frozen ledger."""


class GraphLedger:
    """Append-only event-sourced ledger with hard write-guards and bit-exact JSON checkpointing."""

    def __init__(self, read_only: bool = False) -> None:
        self._events: List[LedgerEvent] = []
        self._read_only: bool = read_only
        self._scalar_totals: Dict[str, float] = {}

    @property
    def read_only(self) -> bool:
        return self._read_only

    def clone_read_only(self) -> "GraphLedger":
        clone = copy.deepcopy(self)
        clone._read_only = True
        return clone

    def record(self, tick: int, kind: str, module_id: str, scalars: Dict[str, float]) -> LedgerEvent:
        if self._read_only:
            raise LedgerWriteGuardError(
                f"Write blocked on read-only GraphLedger clone (tick={tick}, kind={kind})"
            )
        seq = len(self._events)
        prev_hash = self._events[-1].event_hash if self._events else "GENESIS"
        canonical = json.dumps(
            {
                "seq": seq,
                "tick": tick,
                "kind": kind,
                "module_id": module_id,
                "scalars": {k: repr(float(v)) for k, v in sorted(scalars.items())},
                "prev_hash": prev_hash,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        event_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        ev = LedgerEvent(
            seq=seq,
            tick=tick,
            kind=kind,
            module_id=module_id,
            scalars={k: float(v) for k, v in sorted(scalars.items())},
            prev_hash=prev_hash,
            event_hash=event_hash,
        )
        self._events.append(ev)
        for k, v in ev.scalars.items():
            self._scalar_totals[k] = self._scalar_totals.get(k, 0.0) + v
        return ev

    def observe(self) -> Dict[str, Any]:
        """Public observation boundary: summary metrics only, no raw internal mutable refs."""
        return {
            "event_count": len(self._events),
            "tip_hash": self._events[-1].event_hash if self._events else "GENESIS",
            "read_only": self._read_only,
        }

    def audit_state(self) -> Dict[str, Any]:
        """Full audit boundary: verifies hash chain and 1-to-1 scalar reconciliation."""
        recomputed: Dict[str, float] = {}
        prev = "GENESIS"
        chain_ok = True
        for i, ev in enumerate(self._events):
            if ev.seq != i or ev.prev_hash != prev:
                chain_ok = False
            canonical = json.dumps(
                {
                    "seq": ev.seq,
                    "tick": ev.tick,
                    "kind": ev.kind,
                    "module_id": ev.module_id,
                    "scalars": {k: repr(float(v)) for k, v in sorted(ev.scalars.items())},
                    "prev_hash": ev.prev_hash,
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            if hashlib.sha256(canonical.encode("utf-8")).hexdigest() != ev.event_hash:
                chain_ok = False
            prev = ev.event_hash
            for k, v in ev.scalars.items():
                recomputed[k] = recomputed.get(k, 0.0) + v

        max_scalar_err = 0.0
        for k in set(recomputed) | set(self._scalar_totals):
            err = abs(recomputed.get(k, 0.0) - self._scalar_totals.get(k, 0.0))
            if err > max_scalar_err:
                max_scalar_err = err

        return {
            "chain_ok": chain_ok,
            "max_scalar_reconciliation_err": max_scalar_err,
            "event_count": len(self._events),
            "tip_hash": prev,
        }

    def to_json(self) -> str:
        return json.dumps(
            {
                "read_only": self._read_only,
                "events": [asdict(e) for e in self._events],
            },
            sort_keys=True,
            separators=(",", ":"),
        )

    @classmethod
    def from_json(cls, raw: str) -> "GraphLedger":
        data = json.loads(raw)
        ledger = cls(read_only=False)
        for ev_dict in data["events"]:
            ev = LedgerEvent(**ev_dict)
            ledger._events.append(ev)
            for k, v in ev.scalars.items():
                ledger._scalar_totals[k] = ledger._scalar_totals.get(k, 0.0) + v
        ledger._read_only = bool(data["read_only"])
        return ledger


# =============================================================================
# Rung 113: State-Locked Gated Memory & Dual-Timescale Anchor
# =============================================================================

class StateLockedMemoryUnit:
    """
    Decoupled gated unit:
        w_t = sigmoid(a_x * |x_t| + a_h * |h_t| + b_w)
        f_t = sigmoid(a_r * r_t + b_f)
        h_{t+1} = (1 - w_t) * f_t * h_t + w_t * tanh(u_x * x_t)
    With state-occupancy write-lock (a_h < 0), an occupied state blocks
    equal-amplitude distractors until an explicit reset pulse r_t=1 fires.
    """

    def __init__(
        self,
        a_x: float = 8.0,
        a_h: float = -14.0,
        b_w: float = -2.5,
        a_r: float = -12.0,
        b_f: float = 6.0,
        u_x: float = 3.0,
        allow_state_lock: bool = True,
    ) -> None:
        self.a_x = a_x
        self.a_h = a_h if allow_state_lock else 0.0
        self.b_w = b_w
        self.a_r = a_r
        self.b_f = b_f
        self.u_x = u_x
        self.allow_state_lock = allow_state_lock
        self.h = 0.0

    def reset_state(self) -> None:
        self.h = 0.0

    def step(self, x: float, r: float = 0.0) -> Tuple[float, float, float]:
        # Reset applies before evaluating write-lock so a fresh cue can write immediately after reset
        f_t = sigmoid(self.a_r * r + self.b_f)
        h_retained = f_t * self.h
        lock_term = (self.a_h * abs(h_retained)) if self.allow_state_lock else 0.0
        w_t = sigmoid(self.a_x * abs(x) + lock_term + self.b_w)
        h_next = (1.0 - w_t) * h_retained + w_t * math.tanh(self.u_x * x)
        self.h = h_next
        return h_next, w_t, f_t


class DualTimescaleAnchor:
    """2-parameter online gate blending fast last-feature trace b_t and slow EMA q_bar_t."""

    def __init__(self, ema_alpha: float = 0.08, lr: float = 0.05) -> None:
        self.ema_alpha = ema_alpha
        self.lr = lr
        self.w_gate = 0.0
        self.b_gate = 0.0
        self.q_bar = 0.0
        self.last_feat = 0.0
        self.initialized = False

    def predict_and_update(self, x_t: float, target_next: float) -> Tuple[float, float]:
        if not self.initialized:
            self.q_bar = x_t
            self.last_feat = x_t
            self.initialized = True
        delta = abs(x_t - self.q_bar)
        g = sigmoid(self.w_gate * delta + self.b_gate)
        pred = g * x_t + (1.0 - g) * self.q_bar
        err = pred - target_next
        # Online gradient step on 2 gate params
        dpred_dg = x_t - self.q_bar
        dg_dz = g * (1.0 - g)
        grad_z = clip(2.0 * err * dpred_dg * dg_dz, -2.0, 2.0)
        self.w_gate -= self.lr * grad_z * delta
        self.b_gate -= self.lr * grad_z
        # Update fast/slow traces
        self.last_feat = x_t
        self.q_bar = (1.0 - self.ema_alpha) * self.q_bar + self.ema_alpha * x_t
        return pred, err * err


# =============================================================================
# Rung 114: Developmental Grammar — Function-Preserving Mitosis & Plasticity
# =============================================================================

@dataclass
class PlasticUnit:
    unit_id: str
    w_in: List[float]
    bias: float
    w_out: float
    age: int = 0
    frozen: bool = False
    c_boost: float = 5.0
    half_life: float = 25.0

    def plasticity(self) -> float:
        if self.frozen:
            return 0.0
        return 1.0 + (self.c_boost - 1.0) * math.exp(-self.age / self.half_life)

    def activation(self, x: List[float]) -> float:
        s = self.bias + sum(w * xi for w, xi in zip(self.w_in, x))
        return math.tanh(s)


class MitoticLayer:
    """Single hidden layer supporting exact function-preserving mitosis + dev-probe consolidation."""

    def __init__(self, in_dim: int, seed: int = 0) -> None:
        rng = random.Random(seed)
        self.in_dim = in_dim
        self.units: List[PlasticUnit] = [
            PlasticUnit(
                unit_id="u0",
                w_in=[rng.uniform(-0.8, 0.8) for _ in range(in_dim)],
                bias=rng.uniform(-0.2, 0.2),
                w_out=rng.uniform(-0.8, 0.8),
            )
        ]
        self.out_bias = 0.0

    def forward(self, x: List[float]) -> float:
        return self.out_bias + sum(u.w_out * u.activation(x) for u in self.units)

    def mitosis(self, idx: int, break_symmetry_eps: float = 0.0) -> Tuple[str, str]:
        """Split unit idx into two twins with exact half outgoing weight."""
        parent = self.units[idx]
        half_out = 0.5 * parent.w_out
        twin_a = PlasticUnit(
            unit_id=f"{parent.unit_id}a",
            w_in=[w + break_symmetry_eps for w in parent.w_in],
            bias=parent.bias,
            w_out=half_out,
            age=parent.age,
            frozen=False,
        )
        twin_b = PlasticUnit(
            unit_id=f"{parent.unit_id}b",
            w_in=[w - break_symmetry_eps for w in parent.w_in],
            bias=parent.bias,
            w_out=half_out,
            age=0,  # Newborn twin gets full plasticity boost
            frozen=False,
        )
        self.units[idx : idx + 1] = [twin_a, twin_b]
        return twin_a.unit_id, twin_b.unit_id

    def dev_probe_freeze(self, idx: int, probe_mse: float, readiness_threshold: float) -> bool:
        """Prevent premature consolidation: freeze unit only if dev-probe MSE is below threshold."""
        if probe_mse <= readiness_threshold:
            self.units[idx].frozen = True
            return True
        return False


# =============================================================================
# Rung 115: Self-Calibrating Developmental Critic, 10% Veto-Exploration & MDL
# =============================================================================

def two_part_mdl(residuals: List[float], num_params: int, sigma_floor: float = 1e-3) -> float:
    """Two-part MDL = NLL_bits(data) + (P / 2) * log2(N)."""
    n = len(residuals)
    if n <= 1:
        return float("inf")
    mse = sum(r * r for r in residuals) / n
    var = max(mse, sigma_floor * sigma_floor)
    # Gaussian NLL in bits
    nll_nats = 0.5 * n * (math.log(2.0 * math.pi * var) + 1.0)
    nll_bits = nll_nats / math.log(2.0)
    penalty_bits = 0.5 * num_params * math.log2(n)
    return nll_bits + penalty_bits


class DevelopmentalCritic:
    """
    Approves or vetoes proposed module births using an online MDL/gain score
    plus calibrated veto-exploration (epsilon_explore = 0.10 by default).
    """

    def __init__(
        self,
        mode: str = "critic_explore",
        epsilon_explore: float = 0.10,
        seed: int = 0,
    ) -> None:
        assert mode in ("no_veto", "strict_critic", "critic_explore")
        self.mode = mode
        self.epsilon_explore = epsilon_explore
        self.rng = random.Random(seed)
        self.births = 0
        self.vetoes = 0
        self.explorations = 0

    def decide_birth(
        self,
        residuals_before: List[float],
        residuals_after: List[float],
        params_before: int,
        params_after: int,
    ) -> bool:
        if self.mode == "no_veto":
            self.births += 1
            return True

        mdl_before = two_part_mdl(residuals_before, params_before)
        mdl_after = two_part_mdl(residuals_after, params_after)
        approve = mdl_after < mdl_before

        if approve:
            self.births += 1
            return True

        if self.mode == "critic_explore" and self.rng.random() < self.epsilon_explore:
            self.explorations += 1
            self.births += 1
            return True

        self.vetoes += 1
        return False


# =============================================================================
# Verification Gates (Rungs 112–115)
# =============================================================================

def verify_rung_112() -> Dict[str, Any]:
    ledger = GraphLedger()
    inp = SpecialistInput("req-1", "step-1", (1.0, -0.5))
    out = SpecialistOutput("req-1", "step-1", (0.75,), 0.94, (("loss", 0.06),))

    for t in range(1, 6):
        ledger.record(t, "step_eval", "mod_a", {"loss": 0.1 * t, "gain": 0.25})

    # Clone-isolated write-guard check
    eval_clone = ledger.clone_read_only()
    guard_triggered = False
    try:
        eval_clone.record(6, "illegal_write", "mod_a", {"loss": 99.0})
    except LedgerWriteGuardError:
        guard_triggered = True

    # Bit-exact JSON checkpoint + continuation
    ckpt = ledger.to_json()
    resumed = GraphLedger.from_json(ckpt)
    ledger.record(6, "step_eval", "mod_a", {"loss": 0.05, "gain": 0.5})
    resumed.record(6, "step_eval", "mod_a", {"loss": 0.05, "gain": 0.5})

    audit_live = ledger.audit_state()
    audit_resumed = resumed.audit_state()
    exact_resume = (
        audit_live["tip_hash"] == audit_resumed["tip_hash"]
        and ledger.to_json() == resumed.to_json()
    )

    passed = (
        guard_triggered
        and audit_live["chain_ok"]
        and audit_live["max_scalar_reconciliation_err"] == 0.0
        and exact_resume
        and inp.request_id == out.request_id
    )
    return {
        "passed": passed,
        "write_guard_triggered": guard_triggered,
        "scalar_reconciliation_err": audit_live["max_scalar_reconciliation_err"],
        "bit_exact_resume": exact_resume,
    }


def verify_rung_113() -> Dict[str, Any]:
    rng = random.Random(42)
    locked = StateLockedMemoryUnit(allow_state_lock=True)
    salience_only = StateLockedMemoryUnit(allow_state_lock=False)

    n_eps = 200
    locked_correct = 0
    salience_correct = 0
    reset_max_err = 0.0

    for _ in range(n_eps):
        cue = rng.choice([-1.0, 1.0])
        # Equal-amplitude distractor with opposite sign to expose salience-only failure
        distractor = -cue
        cue2 = rng.choice([-1.0, 1.0])

        for unit, is_locked in ((locked, True), (salience_only, False)):
            unit.reset_state()
            unit.step(cue, r=0.0)
            # 3 equal-amplitude distractors
            for _ in range(3):
                unit.step(distractor, r=0.0)
            pred1 = 1.0 if unit.h >= 0.0 else -1.0
            if is_locked:
                if pred1 == cue:
                    locked_correct += 1
            else:
                if pred1 == cue:
                    salience_correct += 1

            # Mid-episode reset + second cue
            h_after_reset, _, _ = unit.step(0.0, r=1.0)
            if is_locked:
                reset_max_err = max(reset_max_err, abs(h_after_reset))
            unit.step(cue2, r=0.0)
            pred2 = 1.0 if unit.h >= 0.0 else -1.0
            if is_locked and pred2 == cue2:
                locked_correct += 1
            elif (not is_locked) and pred2 == cue2:
                salience_correct += 1

    locked_acc = locked_correct / (2 * n_eps)
    salience_acc = salience_correct / (2 * n_eps)

    # Dual-timescale anchor vs static EMA on regime-switching stream
    anchor = DualTimescaleAnchor(ema_alpha=0.08, lr=0.08)
    ema_val = 0.0
    anchor_sq_err = 0.0
    ema_sq_err = 0.0
    stream: List[float] = []
    for t in range(300):
        # Smooth sinusoid with abrupt step shifts every 75 ticks
        base = 2.0 if (t // 75) % 2 == 0 else -2.0
        stream.append(base + 0.15 * math.sin(0.2 * t))

    for t in range(len(stream) - 1):
        x_t, nxt = stream[t], stream[t + 1]
        _, a_err = anchor.predict_and_update(x_t, nxt)
        if t == 0:
            ema_val = x_t
        e_err = (ema_val - nxt) ** 2
        ema_val = 0.92 * ema_val + 0.08 * x_t
        if t >= 30:  # burn-in
            anchor_sq_err += a_err
            ema_sq_err += e_err

    anchor_mse = anchor_sq_err / (len(stream) - 31)
    ema_mse = ema_sq_err / (len(stream) - 31)
    mse_reduction_pct = 100.0 * (ema_mse - anchor_mse) / ema_mse

    passed = (
        locked_acc >= 0.99
        and locked_acc > salience_acc + 0.40
        and reset_max_err < 0.05
        and mse_reduction_pct > 25.0
    )
    return {
        "passed": passed,
        "state_locked_acc": round(locked_acc, 4),
        "salience_only_acc": round(salience_acc, 4),
        "max_abs_reset_err": round(reset_max_err, 6),
        "dual_anchor_mse_reduction_pct": round(mse_reduction_pct, 2),
    }


def verify_rung_114() -> Dict[str, Any]:
    layer = MitoticLayer(in_dim=3, seed=7)
    rng = random.Random(7)
    probes = [[rng.uniform(-1.0, 1.0) for _ in range(3)] for _ in range(50)]
    before = [layer.forward(x) for x in probes]

    # Exact function-preserving mitosis (eps = 0.0)
    layer.mitosis(0, break_symmetry_eps=0.0)
    after = [layer.forward(x) for x in probes]
    max_split_diff = max(abs(a - b) for a, b in zip(before, after))

    # Plasticity window check: newborn twin has full boost c_boost, aging decays toward 1.0
    newborn_plast = layer.units[1].plasticity()
    layer.units[1].age = 100
    aged_plast = layer.units[1].plasticity()

    # Dev-probe readiness gate: must refuse freeze when probe MSE > threshold
    blocked_premature = not layer.dev_probe_freeze(0, probe_mse=0.45, readiness_threshold=0.05)
    allowed_ready = layer.dev_probe_freeze(0, probe_mse=0.02, readiness_threshold=0.05)

    passed = (
        max_split_diff < 1e-12
        and newborn_plast > aged_plast > 1.0
        and blocked_premature
        and allowed_ready
        and layer.units[0].plasticity() == 0.0
    )
    return {
        "passed": passed,
        "max_split_diff": max_split_diff,
        "newborn_plasticity": round(newborn_plast, 4),
        "aged_plasticity": round(aged_plast, 4),
        "premature_freeze_blocked": blocked_premature,
        "ready_freeze_allowed": allowed_ready,
    }


def verify_rung_115() -> Dict[str, Any]:
    # 1. Pure-noise MDL control: extra parameters should NOT reduce MDL
    rng = random.Random(101)
    n_samples = 120
    noise = [rng.gauss(0.0, 1.0) for _ in range(n_samples)]
    # Simulated slight overfit (2% variance drop) from adding 6 parameters
    overfit_noise = [0.99 * r for r in noise]
    mdl_k1 = two_part_mdl(noise, num_params=2)
    mdl_k2 = two_part_mdl(overfit_noise, num_params=8)
    mdl_rejects_noise = mdl_k2 > mdl_k1

    # 2. Real structure control: 2-regime split yields genuine residual collapse
    struct_before = [rng.gauss(0.0, 1.0) for _ in range(n_samples)]
    struct_after = [rng.gauss(0.0, 0.25) for _ in range(n_samples)]
    mdl_accepts_structure = (
        two_part_mdl(struct_after, num_params=8) < two_part_mdl(struct_before, num_params=2)
    )

    # 3. 20-seed paired comparison: no_veto vs strict_critic vs critic_explore (10%)
    # Across 20 late-noise proposals per seed
    totals = {"no_veto": 0, "strict_critic": 0, "critic_explore": 0}
    for seed in range(20):
        for mode in totals:
            critic = DevelopmentalCritic(mode=mode, epsilon_explore=0.10, seed=seed + 500)
            for _ in range(20):
                critic.decide_birth(noise, overfit_noise, params_before=2, params_after=8)
            totals[mode] += critic.births

    mean_births = {m: round(totals[m] / 20.0, 2) for m in totals}
    passed = (
        mdl_rejects_noise
        and mdl_accepts_structure
        and mean_births["strict_critic"] == 0.0
        and 0.5 <= mean_births["critic_explore"] <= 4.0
        and mean_births["no_veto"] == 20.0
    )
    return {
        "passed": passed,
        "mdl_rejects_pure_noise": mdl_rejects_noise,
        "mdl_accepts_real_structure": mdl_accepts_structure,
        "mean_late_noise_births_20seeds": mean_births,
    }


def main() -> None:
    report = {
        "Rung_112_Seam_and_GraphLedger": verify_rung_112(),
        "Rung_113_StateLocked_Memory_and_Anchor": verify_rung_113(),
        "Rung_114_Mitosis_and_Plasticity": verify_rung_114(),
        "Rung_115_Critic_Explore_and_MDL": verify_rung_115(),
    }
    all_passed = all(v["passed"] for v in report.values())
    print(json.dumps({"all_passed": all_passed, "gates": report}, indent=2))
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
