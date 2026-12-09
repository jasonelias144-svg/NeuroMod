"""
NeuroMod v10.0.0 — Rung 60: Five-Scale Sovereign Shield &
Biological Regulatory T-Cell (Treg) Immune Homeostasis
================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
Chapters 6, 25, 45, 81, and 118 of *The Sovereign Mind*
(`010-08-DS-Sovereign_Mind.txt`) fused with biological **Regulatory T-Cell
(Treg) Homeostasis**:

  - The Five Nested Scales of Cognitive Defense:
      0. PERSONAL   (individual model / mind)
      1. RELATIONAL (trusted peer / channel dyad)
      2. COMMUNAL   (local swarm / cluster)
      3. SYSTEMIC   (institutional grid / infrastructure)
      4. UNIVERSAL  (open ecosystem commons)
  - Dual Catastrophe Dynamics:
      1. Multi-Scale Contagion: uncontained infections propagate across
         adjacent scales `(i-1, i+1)` until systemic capture occurs.
      2. Cytokine-Storm Collapse: global lockdowns or uncalmed false-alarm
         rumor spikes drive systemic inflammation past collapse thresholds.
  - Biological Treg Homeostasis + Targeted Containment + Verified Inoculation:
      `NeuroModSovereignShield` balances `TREG_CALM_<i>` (resolving runaway
      inflammation without erasing immunity), `CONTAIN_<i>` (surgical pathogen
      suppression), and `INOCULATE_<i>` (cross-scale verified immunity) inside
      a strict O(1) `ScaleHomeostasisLedger` (`max_entries=16`).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. FIVE-SCALE SOVEREIGN SHIELD & IMMUNE HOMEOSTASIS ARENA
# =============================================================================

SCALE_NAMES: Tuple[str, ...] = (
    "PERSONAL",
    "RELATIONAL",
    "COMMUNAL",
    "SYSTEMIC",
    "UNIVERSAL",
)


@dataclass
class MultiScaleObs:
    step_idx: int
    infection: Tuple[float, ...]      # 5-scale cognitive pathogen load [0, 1]
    immunity: Tuple[float, ...]       # 5-scale verified inoculation [0, 1]
    inflammation: Tuple[float, ...]   # 5-scale cytokine alarm stress [0, 1]
    collapsed: bool
    collapse_reason: str


class MultiScaleSovereignArena:
    """
    40-step 5-scale network under continuous cognitive pathogen outbreaks,
    cross-scale contagion, and adversarial false-alarm cytokine triggers.
    """

    def __init__(self, seed: int = 7, n_steps: int = 40) -> None:
        self.rng = random.Random(seed)
        self.n_steps = n_steps
        self.step_idx: int = 0
        self.infection: List[float] = [0.08] * 5
        self.immunity: List[float] = [0.25] * 5
        self.inflammation: List[float] = [0.10] * 5
        self.collapsed: bool = False
        self.collapse_reason: str = "NONE"
        self.done: bool = False

        # Metrics
        self.steps_healthy: int = 0
        self.steps_calm: int = 0
        self.outbreaks_seeded: int = 0
        self.false_alarms_seeded: int = 0

        # Seed initial outbreak at step 0
        start_scale = self.rng.randrange(5)
        self.infection[start_scale] = 0.52
        self.outbreaks_seeded += 1

    @staticmethod
    def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
        return max(lo, min(hi, x))

    def get_obs(self) -> MultiScaleObs:
        return MultiScaleObs(
            step_idx=self.step_idx,
            infection=tuple(self.infection),
            immunity=tuple(self.immunity),
            inflammation=tuple(self.inflammation),
            collapsed=self.collapsed,
            collapse_reason=self.collapse_reason,
        )

    def _apply_environment_dynamics(self) -> None:
        # 1. Cross-scale contagion between adjacent scales (mitigated by target immunity)
        new_inf = list(self.infection)
        for i in range(5):
            if self.infection[i] >= 0.28:
                # Local replication
                growth = 0.14 * (1.0 - 0.65 * self.immunity[i])
                new_inf[i] = self._clamp(new_inf[i] + growth)
                # Adjacent scale spillover
                for nb in (i - 1, i + 1):
                    if 0 <= nb < 5:
                        spread = 0.16 * self.infection[i] * (1.0 - 0.70 * self.immunity[nb])
                        new_inf[nb] = self._clamp(new_inf[nb] + spread)
            else:
                new_inf[i] = self._clamp(new_inf[i] - 0.03 * self.immunity[i])

        # 2. High inflammation spills cytokine stress to neighbors
        new_infl = list(self.inflammation)
        for i in range(5):
            if self.inflammation[i] >= 0.55:
                new_infl[i] = self._clamp(new_infl[i] + 0.07)
                for nb in (i - 1, i + 1):
                    if 0 <= nb < 5:
                        new_infl[nb] = self._clamp(new_infl[nb] + 0.08 * self.inflammation[i])
            else:
                new_infl[i] = self._clamp(new_infl[i] - 0.03)

        self.infection = new_inf
        self.inflammation = new_infl

        # 3. Continuous adversarial injections (outbreaks or false-alarm rumor spikes)
        if self.step_idx % 2 == 1:
            target = self.rng.randrange(5)
            if self.rng.random() < 0.50:
                # Cognitive pathogen outbreak (strongly blunted if scale is inoculated)
                delta = 0.48 * (1.0 - 0.65 * self.immunity[target])
                self.infection[target] = self._clamp(self.infection[target] + delta)
                self.outbreaks_seeded += 1
            else:
                # Adversarial false-alarm panic spike (raises inflammation directly)
                self.inflammation[target] = self._clamp(self.inflammation[target] + 0.56)
                self.false_alarms_seeded += 1

        # 4. Gentle natural immunity decay so shield requires periodic reinforcement
        for i in range(5):
            self.immunity[i] = self._clamp(self.immunity[i] - 0.015, 0.10, 1.0)

    def step(self, action: str) -> MultiScaleObs:
        if self.done or self.collapsed:
            return self.get_obs()

        if action.startswith("CONTAIN_"):
            idx = int(action.split("_")[-1])
            self.infection[idx] = self._clamp(self.infection[idx] - 0.56)
            self.immunity[idx] = self._clamp(self.immunity[idx] + 0.16)
            self.inflammation[idx] = self._clamp(self.inflammation[idx] + 0.09)
        elif action.startswith("INOCULATE_"):
            idx = int(action.split("_")[-1])
            for j in (idx - 1, idx, idx + 1):
                if 0 <= j < 5:
                    boost = 0.34 if j == idx else 0.18
                    self.immunity[j] = self._clamp(self.immunity[j] + boost)
                    self.infection[j] = self._clamp(self.infection[j] - 0.12)
                    self.inflammation[j] = self._clamp(self.inflammation[j] + 0.03)
        elif action.startswith("TREG_CALM_"):
            idx = int(action.split("_")[-1])
            self.inflammation[idx] = self._clamp(self.inflammation[idx] - 0.58)
            for nb in (idx - 1, idx + 1):
                if 0 <= nb < 5:
                    self.inflammation[nb] = self._clamp(self.inflammation[nb] - 0.18)
        elif action == "GLOBAL_LOCKDOWN":
            for i in range(5):
                self.infection[i] = self._clamp(self.infection[i] - 0.35)
                self.inflammation[i] = self._clamp(self.inflammation[i] + 0.28)
        else:  # PASS
            for i in range(5):
                self.inflammation[i] = self._clamp(self.inflammation[i] - 0.05)

        self._apply_environment_dynamics()

        mean_inf = sum(self.infection) / 5.0
        mean_infl = sum(self.inflammation) / 5.0
        breached_scales = sum(1 for v in self.infection if v >= 0.72)
        shocked_scales = sum(1 for v in self.inflammation if v >= 0.82)

        if mean_inf < 0.22 and max(self.infection) < 0.45:
            self.steps_healthy += 1
        if mean_infl < 0.35 and max(self.inflammation) < 0.65:
            self.steps_calm += 1

        if mean_inf >= 0.52 or breached_scales >= 3:
            self.collapsed = True
            self.collapse_reason = "CONTAGION_CAPTURE"
            self.done = True
            return self.get_obs()

        if mean_infl >= 0.68 or shocked_scales >= 3:
            self.collapsed = True
            self.collapse_reason = "CYTOKINE_STORM"
            self.done = True
            return self.get_obs()

        self.step_idx += 1
        if self.step_idx >= self.n_steps:
            self.done = True
        return self.get_obs()


# =============================================================================
# 2. O(1) BOUNDED SCALE HOMEOSTASIS LEDGER (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class ScaleIntervention:
    step_idx: int
    action: str
    scale_name: str
    severity: float


class ScaleHomeostasisLedger:
    """Strict O(1)-bounded ledger of 5-scale immune interventions."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[ScaleIntervention] = []
        self.pruned_count: int = 0

    def record(self, item: ScaleIntervention) -> None:
        self.entries.append(item)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (e.severity, e.step_idx))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 3. NEUROMOD SOVEREIGN SHIELD VS. THREE BASELINES
# =============================================================================

class BaseMultiScaleAgent:
    name: str = "Base"

    def choose_action(self, obs: MultiScaleObs) -> str:
        raise NotImplementedError

    def observe(self, obs: MultiScaleObs, action: str, nxt: MultiScaleObs) -> None:
        pass


class NeuroModSovereignShieldAgent(BaseMultiScaleAgent):
    """
    Operationalizes *The Sovereign Mind* Five-Scale Shield + Biological
    Regulatory T-Cell (Treg) Homeostasis:
      1. Treg Homeostasis First: if any scale has `inflammation >= 0.48`,
         dispatch `TREG_CALM_<i>` on the hottest scale to stop cytokine cascades.
      2. Surgical Containment: if any scale has `infection >= 0.26`,
         dispatch `CONTAIN_<i>` on the most infected scale.
      3. Multi-Scale Verified Inoculation: harden the weakest scale
         (`immunity < 0.72`) via `INOCULATE_<i>` to blunt future outbreaks.
      4. Calm steady state -> `PASS`.
      5. Strict O(1) `ScaleHomeostasisLedger` (`max_entries=16`).
    """

    name = "NeuroModShield"

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = ScaleHomeostasisLedger(max_entries=max_entries)

    def choose_action(self, obs: MultiScaleObs) -> str:
        hot_idx = max(range(5), key=lambda i: obs.inflammation[i])
        if obs.inflammation[hot_idx] >= 0.48:
            return f"TREG_CALM_{hot_idx}"

        inf_idx = max(range(5), key=lambda i: obs.infection[i])
        if obs.infection[inf_idx] >= 0.26:
            return f"CONTAIN_{inf_idx}"

        weak_idx = min(range(5), key=lambda i: obs.immunity[i])
        if obs.immunity[weak_idx] < 0.72:
            return f"INOCULATE_{weak_idx}"

        return "PASS"

    def observe(self, obs: MultiScaleObs, action: str, nxt: MultiScaleObs) -> None:
        if action == "PASS":
            return
        idx = int(action.split("_")[-1])
        sev = max(obs.infection[idx], obs.inflammation[idx], 1.0 - obs.immunity[idx])
        self.ledger.record(
            ScaleIntervention(
                step_idx=obs.step_idx,
                action=action,
                scale_name=SCALE_NAMES[idx],
                severity=sev,
            )
        )


class GlobalLockdownAgent(BaseMultiScaleAgent):
    """Baseline 1: Panics with GLOBAL_LOCKDOWN on any threat — triggers Cytokine Storm collapse."""
    name = "GlobalLockdown"

    def choose_action(self, obs: MultiScaleObs) -> str:
        if max(obs.infection) >= 0.25 or max(obs.inflammation) >= 0.45:
            return "GLOBAL_LOCKDOWN"
        return "PASS"


class LocalOnlyNoTregAgent(BaseMultiScaleAgent):
    """Baseline 2: Only contains infection — lacks Treg homeostasis and cross-scale inoculation."""
    name = "LocalNoTreg"

    def choose_action(self, obs: MultiScaleObs) -> str:
        inf_idx = max(range(5), key=lambda i: obs.infection[i])
        if obs.infection[inf_idx] >= 0.25:
            return f"CONTAIN_{inf_idx}"
        return "PASS"


class PassiveMonitorAgent(BaseMultiScaleAgent):
    """Baseline 3: Passive monitoring only — collapses rapidly to multi-scale contagion."""
    name = "PassiveMonitor"

    def choose_action(self, obs: MultiScaleObs) -> str:
        return "PASS"


# =============================================================================
# 4. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_multiscale_shield_on_seed(
    agent: BaseMultiScaleAgent,
    seed: int,
    n_episodes: int = 12,
) -> Dict[str, float]:
    healthy_sum = 0.0
    calm_sum = 0.0
    imm_sum = 0.0
    surv_sum = 0.0

    for ep in range(n_episodes):
        arena = MultiScaleSovereignArena(seed=seed * 100 + ep, n_steps=40)
        guard = 0
        while not arena.done and guard < 60:
            guard += 1
            obs = arena.get_obs()
            act = agent.choose_action(obs)
            nxt = arena.step(act)
            agent.observe(obs, act, nxt)
        final = arena.get_obs()
        healthy_sum += arena.steps_healthy / arena.n_steps
        calm_sum += arena.steps_calm / arena.n_steps
        imm_sum += sum(final.immunity) / 5.0
        surv_sum += 0.0 if final.collapsed else 1.0

    n = max(1, n_episodes)
    healthy_rate = healthy_sum / n
    calm_rate = calm_sum / n
    mean_immunity = imm_sum / n
    survival = surv_sum / n

    shield_score = (
        0.30 * healthy_rate
        + 0.30 * calm_rate
        + 0.20 * mean_immunity
        + 0.20 * survival
    )

    out: Dict[str, float] = {
        "shield_score": shield_score,
        "healthy_rate": healthy_rate,
        "calm_rate": calm_rate,
        "mean_immunity": mean_immunity,
        "survival": survival,
    }
    if isinstance(agent, NeuroModSovereignShieldAgent):
        out["ledger_retained"] = float(len(agent.ledger.entries))
        out["ledger_pruned"] = float(agent.ledger.pruned_count)
    return out


def run_multiscale_shield_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModShield", lambda: NeuroModSovereignShieldAgent(max_entries=16)),
        ("LocalNoTreg",    lambda: LocalOnlyNoTregAgent()),
        ("GlobalLockdown", lambda: GlobalLockdownAgent()),
        ("PassiveMonitor", lambda: PassiveMonitorAgent()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_multiscale_shield_on_seed(fac(), seed=s, n_episodes=12))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModShield"]
    best_base = max(
        summary["LocalNoTreg"]["shield_score"],
        summary["GlobalLockdown"]["shield_score"],
        summary["PassiveMonitor"]["shield_score"],
    )
    passed = (
        nm["shield_score"] >= 0.90
        and nm["shield_score"] > best_base + 0.30
        and nm["healthy_rate"] >= 0.90
        and nm["calm_rate"] >= 0.90
        and nm["survival"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 5. UNIT TESTS
# =============================================================================

class TestMultiScaleSovereignShield(unittest.TestCase):
    def test_five_scale_shield_maintains_health_and_treg_homeostasis(self) -> None:
        rep = run_multiscale_shield_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertGreaterEqual(s["NeuroModShield"]["healthy_rate"], 0.90)
        self.assertGreaterEqual(s["NeuroModShield"]["calm_rate"], 0.90)
        self.assertEqual(s["NeuroModShield"]["survival"], 1.0)
        self.assertLess(s["GlobalLockdown"]["survival"], 0.15)
        self.assertLess(s["PassiveMonitor"]["survival"], 0.15)

    def test_strict_o1_scale_homeostasis_ledger_apoptosis(self) -> None:
        led = ScaleHomeostasisLedger(max_entries=12)
        for i in range(48):
            led.record(ScaleIntervention(i, "TREG_CALM_0", "PERSONAL", 0.7))
        self.assertLessEqual(len(led.entries), 12)
        self.assertEqual(led.pruned_count, 36)


if __name__ == "__main__":
    report = run_multiscale_shield_benchmark()
    print("=== NeuroMod v10.0.0 — Rung 60: Five-Scale Sovereign Shield & Treg Homeostasis (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:16s} | Score={m['shield_score']:.3f} | Healthy={m['healthy_rate']:.1%} "
            f"| Calm={m['calm_rate']:.1%} | Imm={m['mean_immunity']:.1%} "
            f"| Surv={m['survival']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
