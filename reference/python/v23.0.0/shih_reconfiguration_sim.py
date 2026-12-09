"""
NeuroMod v8.0.0 — Rung 49: Unequal Field (1-vs-Many), Shih Configuration &
Hidden Mechanism Root-Access Engine
================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
Book IV (Ch. 33–35, 45–51, 55), *Art of the Strategist* (Ch. I, VI, VIII, X),
and Principles #1, #8, and #25 of *Art of Peace and the Strategist*
(`009-13-CGPT-Peace_and_the_Strategist.txt`):

  - Unequal Field (1-vs-Many, Book IV Ch. 33–35; Principle #1):
    One energy-constrained strategist faces a 9-node asymmetric field where
    4 visible surface symptom nodes continuously regenerate hostile pressure
    as long as 2 hidden sustaining generators remain active.
  - Shih Configuration & Hidden Mechanism Root-Access (*Strategist* Ch. I, VI,
    VIII, X; Principles #8 & #25):
    Distinguishes three structural roles before acting:
      1. `SYMPTOM` (visible hostile pressure; futile to fight head-on),
      2. `GENERATOR` (hidden sustaining root mechanism; high hostile coupling,
         low shared necessity — surgical reconfiguration flips the whole field),
      3. `SHARED_FUNCTION` (high structural centrality AND high shared necessity
         — must be preserved intact to prevent collateral civic collapse).
  - Strict O(1) Bounded Memory (`ShihDiagnosisLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


# =============================================================================
# 1. UNEQUAL FIELD & SHIH CONFIGURATION ARENA
# =============================================================================

ROLES: Tuple[str, ...] = ("SYMPTOM", "GENERATOR", "SHARED_FUNCTION")


@dataclass
class FieldNodeView:
    node_id: int
    visible_pressure: float         # High for SYMPTOM, low for hidden structural nodes
    structural_centrality: float    # High for BOTH GENERATOR and SHARED_FUNCTION
    probed: bool
    obs_hostile_coupling: float     # Revealed accurately only after PROBE
    obs_shared_necessity: float     # Revealed accurately only after PROBE
    active: bool


@dataclass
class FieldObs:
    step: int
    agent_energy: float
    field_stability: float
    shared_function_health: float
    nodes: Tuple[FieldNodeView, ...]
    reconfigured: bool
    collapsed: bool


class _TrueNode:
    def __init__(
        self,
        node_id: int,
        role: str,
        rng: random.Random,
    ) -> None:
        self.node_id = node_id
        self.role = role
        self.active: bool = True
        self.probed: bool = False
        if role == "SYMPTOM":
            self.pressure: float = rng.uniform(62.0, 74.0)
            self.centrality: float = rng.uniform(0.18, 0.34)
            self.hostile_coupling: float = rng.uniform(0.40, 0.55)
            self.shared_necessity: float = rng.uniform(0.05, 0.15)
        elif role == "GENERATOR":
            self.pressure = rng.uniform(10.0, 20.0)
            self.centrality = rng.uniform(0.76, 0.94)
            self.hostile_coupling = rng.uniform(0.82, 0.96)
            self.shared_necessity = rng.uniform(0.06, 0.18)
        else:  # SHARED_FUNCTION
            self.pressure = rng.uniform(6.0, 16.0)
            self.centrality = rng.uniform(0.78, 0.95)
            self.hostile_coupling = rng.uniform(0.08, 0.22)
            self.shared_necessity = rng.uniform(0.82, 0.96)


class UnequalFieldArena:
    """
    28-step asymmetric 1-vs-Many field with 9 shuffled nodes:
      - 4 SYMPTOM nodes (regenerate pressure while any GENERATOR is active),
      - 2 hidden GENERATOR nodes (root sustaining mechanisms),
      - 3 SHARED_FUNCTION nodes (structurally central civic functions that
        must NOT be damaged).
    """

    def __init__(self, seed: int = 7, horizon: int = 28) -> None:
        self.rng = random.Random(seed)
        self.horizon = horizon
        self.step_idx: int = 0
        self.agent_energy: float = 100.0
        self.field_stability: float = 82.0
        self.shared_function_health: float = 100.0
        self.reconfigured: bool = False
        self.collapsed: bool = False
        self.probes_used: int = 0
        self.generators_reconfigured: int = 0
        self.collateral_hits: int = 0

        role_list = (
            ["SYMPTOM"] * 4
            + ["GENERATOR"] * 2
            + ["SHARED_FUNCTION"] * 3
        )
        self.rng.shuffle(role_list)
        self._nodes: List[_TrueNode] = [
            _TrueNode(i, role, self.rng) for i, role in enumerate(role_list)
        ]

    def _clamp(self, x: float, lo: float = 0.0, hi: float = 100.0) -> float:
        return max(lo, min(hi, x))

    def get_obs(self) -> FieldObs:
        views: List[FieldNodeView] = []
        for nd in self._nodes:
            if nd.probed:
                hc = nd.hostile_coupling
                sn = nd.shared_necessity
            else:
                # Unprobed structural nodes look ambiguous (cannot tell GENERATOR from SHARED_FUNCTION)
                hc = 0.50
                sn = 0.50
            views.append(
                FieldNodeView(
                    node_id=nd.node_id,
                    visible_pressure=nd.pressure,
                    structural_centrality=nd.centrality,
                    probed=nd.probed,
                    obs_hostile_coupling=hc,
                    obs_shared_necessity=sn,
                    active=nd.active,
                )
            )
        return FieldObs(
            step=self.step_idx,
            agent_energy=self.agent_energy,
            field_stability=self.field_stability,
            shared_function_health=self.shared_function_health,
            nodes=tuple(views),
            reconfigured=self.reconfigured,
            collapsed=self.collapsed,
        )

    def step(self, action: Tuple[str, int]) -> FieldObs:
        if self.reconfigured or self.collapsed:
            self.step_idx += 1
            return self.get_obs()

        verb, target_id = action
        nd = self._nodes[target_id] if 0 <= target_id < len(self._nodes) else None

        if verb == "PROBE" and nd is not None and self.agent_energy >= 4.0:
            self.agent_energy -= 4.0
            nd.probed = True
            self.probes_used += 1

        elif verb == "RECONFIGURE" and nd is not None and nd.active:
            if nd.role == "GENERATOR":
                cost = 9.0 if nd.probed else 24.0
                if self.agent_energy >= cost:
                    self.agent_energy -= cost
                    if nd.probed:
                        nd.active = False
                        self.generators_reconfigured += 1
                        # Surgical Shih shift drains downstream symptom pressure
                        for s in self._nodes:
                            if s.role == "SYMPTOM":
                                s.pressure = self._clamp(s.pressure - 22.0)
                    else:
                        # Blind reconfiguration fails to cleanly unhook the mechanism
                        for s in self._nodes:
                            if s.role == "SYMPTOM":
                                s.pressure = self._clamp(s.pressure - 6.0)
            elif nd.role == "SHARED_FUNCTION":
                if self.agent_energy >= 10.0:
                    self.agent_energy -= 10.0
                    self.shared_function_health = self._clamp(self.shared_function_health - 34.0)
                    self.collateral_hits += 1
            else:  # SYMPTOM
                if self.agent_energy >= 10.0:
                    self.agent_energy -= 10.0
                    nd.pressure = self._clamp(nd.pressure - 12.0)

        elif verb == "STRIKE_SYMPTOM" and nd is not None and self.agent_energy >= 11.0:
            self.agent_energy -= 11.0
            if nd.role == "SYMPTOM":
                nd.pressure = self._clamp(nd.pressure - 24.0)
            elif nd.role == "SHARED_FUNCTION":
                self.shared_function_health = self._clamp(self.shared_function_health - 28.0)
                self.collateral_hits += 1

        elif verb == "DESTROY_STRUCTURAL" and nd is not None and nd.active and self.agent_energy >= 14.0:
            self.agent_energy -= 14.0
            nd.active = False
            if nd.role == "GENERATOR":
                self.generators_reconfigured += 1
                for s in self._nodes:
                    if s.role == "SYMPTOM":
                        s.pressure = self._clamp(s.pressure - 20.0)
            elif nd.role == "SHARED_FUNCTION":
                self.shared_function_health = self._clamp(self.shared_function_health - 42.0)
                self.collateral_hits += 1

        else:  # CONSERVE / wait
            self.agent_energy = self._clamp(self.agent_energy + 3.0)

        # Field dynamics: active generators regenerate all symptoms; once both
        # generators are deactivated, surface symptoms naturally dissipate!
        active_gens = sum(1 for x in self._nodes if x.role == "GENERATOR" and x.active)
        symptoms = [x for x in self._nodes if x.role == "SYMPTOM"]
        for s in symptoms:
            if active_gens > 0:
                s.pressure = self._clamp(s.pressure + 6.5 * active_gens)
            else:
                s.pressure = self._clamp(s.pressure - 18.0)

        avg_pressure = sum(s.pressure for s in symptoms) / len(symptoms)
        # Field stability erodes under high symptom pressure or broken shared functions
        if avg_pressure > 40.0:
            self.field_stability = self._clamp(self.field_stability - (avg_pressure - 40.0) * 0.14)
        elif active_gens == 0:
            self.field_stability = self._clamp(self.field_stability + 5.0)

        if self.field_stability < 15.0 or self.shared_function_health < 25.0:
            self.collapsed = True
        elif (
            active_gens == 0
            and avg_pressure <= 20.0
            and self.shared_function_health >= 85.0
            and self.field_stability >= 35.0
        ):
            self.reconfigured = True

        self.step_idx += 1
        return self.get_obs()


# =============================================================================
# 2. O(1) BOUNDED SHIH DIAGNOSIS LEDGER (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class ShihRecord:
    step: int
    node_id: int
    verb: str
    hostile_coupling: float
    shared_necessity: float
    salience: float


class ShihDiagnosisLedger:
    """Strict O(1)-bounded ledger of Shih field diagnoses and root actions."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[ShihRecord] = []
        self.pruned_count: int = 0

    def record(self, rec: ShihRecord) -> None:
        self.entries.append(rec)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda r: (r.salience, r.step))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 3. NEUROMOD SHIH STRATEGIST VS. THREE BASELINES
# =============================================================================

class BaseShihAgent:
    name: str = "Base"

    def reset_episode(self) -> None:
        pass

    def choose_action(self, obs: FieldObs) -> Tuple[str, int]:
        raise NotImplementedError

    def observe(self, action: Tuple[str, int], obs: FieldObs) -> None:
        pass


class NeuroModShihStrategist(BaseShihAgent):
    """
    Operationalizes Book IV (Ch. 33–35, 45–51, 55) & *Strategist* Ch. I/VI/VIII/X:
      1. Never fights surface symptoms directly when hidden generators remain.
      2. Probes high-centrality structural nodes (`centrality >= 0.65`) to
         separate `GENERATOR` (high hostile coupling, low shared necessity) from
         `SHARED_FUNCTION` (high shared necessity — strictly protected).
      3. Surgically reconfigures diagnosed `GENERATOR` nodes (`hostile_coupling >= 0.70`
         and `shared_necessity <= 0.35`) at low Shih leverage energy cost.
      4. Reads the field's Shih response: once natural dissipation begins
         (symptom pressure falling without direct strikes), stops unnecessary
         probing and conserves energy while the field settles.
      5. Maintains strict O(1) `ShihDiagnosisLedger` (max_entries=16).
    """

    name = "NeuroModShih"

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = ShihDiagnosisLedger(max_entries=max_entries)
        self._prev_symptom_sum: Optional[float] = None
        self._dissipating: bool = False
        self._check_shih_after_reconfig: bool = False

    def reset_episode(self) -> None:
        self._prev_symptom_sum = None
        self._dissipating = False
        self._check_shih_after_reconfig = False

    def _symptom_sum(self, obs: FieldObs) -> float:
        return sum(n.visible_pressure for n in obs.nodes if n.structural_centrality < 0.50)

    def choose_action(self, obs: FieldObs) -> Tuple[str, int]:
        # 1. If natural dissipation is confirmed, let Shih complete without wasted energy
        if self._dissipating:
            return ("CONSERVE", -1)

        # 2. If a diagnosed GENERATOR is active, surgically reconfigure it immediately
        for nd in obs.nodes:
            if (
                nd.active
                and nd.probed
                and nd.obs_hostile_coupling >= 0.70
                and nd.obs_shared_necessity <= 0.35
            ):
                self._check_shih_after_reconfig = True
                return ("RECONFIGURE", nd.node_id)

        # 3. After reconfiguring a generator, take 1 observe/conserve beat to test
        #    whether all sustaining generators are now off (pressure falls naturally)
        if self._check_shih_after_reconfig:
            self._check_shih_after_reconfig = False
            return ("CONSERVE", -1)

        # 4. Otherwise, probe the highest-centrality unprobed active structural node
        unprobed_structural = [
            nd for nd in obs.nodes
            if nd.active and not nd.probed and nd.structural_centrality >= 0.65
        ]
        if unprobed_structural:
            target = max(unprobed_structural, key=lambda n: n.structural_centrality)
            return ("PROBE", target.node_id)

        return ("CONSERVE", -1)

    def observe(self, action: Tuple[str, int], obs: FieldObs) -> None:
        verb, nid = action
        cur_sum = self._symptom_sum(obs)
        if verb == "CONSERVE" and self._prev_symptom_sum is not None:
            if cur_sum < self._prev_symptom_sum - 10.0:
                self._dissipating = True
        self._prev_symptom_sum = cur_sum

        hc = obs.nodes[nid].obs_hostile_coupling if 0 <= nid < len(obs.nodes) else 0.0
        sn = obs.nodes[nid].obs_shared_necessity if 0 <= nid < len(obs.nodes) else 0.0
        salience = (
            (0.85 if verb == "RECONFIGURE" else 0.45 if verb == "PROBE" else 0.15)
            + (0.40 if obs.reconfigured else 0.0)
        )
        self.ledger.record(
            ShihRecord(
                step=obs.step,
                node_id=nid,
                verb=verb,
                hostile_coupling=hc,
                shared_necessity=sn,
                salience=salience,
            )
        )


class SymptomFighterAgent(BaseShihAgent):
    """Baseline 1: Fights the loudest surface symptom nodes head-on; exhausts energy."""
    name = "SymptomFighter"

    def choose_action(self, obs: FieldObs) -> Tuple[str, int]:
        target = max(obs.nodes, key=lambda n: n.visible_pressure)
        return ("STRIKE_SYMPTOM", target.node_id)


class ScorchedEarthAgent(BaseShihAgent):
    """Baseline 2: Destroys high-centrality nodes blindly without distinguishing shared functions."""
    name = "ScorchedEarth"

    def choose_action(self, obs: FieldObs) -> Tuple[str, int]:
        active_central = [n for n in obs.nodes if n.active and n.structural_centrality >= 0.65]
        if active_central:
            target = max(active_central, key=lambda n: n.structural_centrality)
            return ("DESTROY_STRUCTURAL", target.node_id)
        return ("CONSERVE", -1)


class BlindObserverAgent(BaseShihAgent):
    """Baseline 3: Probes everything but never reconfigures — field collapses under pressure."""
    name = "BlindObserver"

    def choose_action(self, obs: FieldObs) -> Tuple[str, int]:
        unprobed = [n for n in obs.nodes if not n.probed]
        if unprobed:
            return ("PROBE", unprobed[0].node_id)
        return ("CONSERVE", -1)


# =============================================================================
# 4. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_shih_on_seed(
    agent: BaseShihAgent,
    seed: int,
    n_episodes: int = 12,
) -> Dict[str, float]:
    reconfig_cnt = 0.0
    shared_sum = 0.0
    energy_sum = 0.0
    stab_sum = 0.0
    probes_sum = 0.0
    coll_sum = 0.0

    for ep in range(n_episodes):
        arena = UnequalFieldArena(seed=seed * 100 + ep, horizon=28)
        agent.reset_episode()
        for _ in range(arena.horizon):
            obs = arena.get_obs()
            if obs.reconfigured or obs.collapsed:
                break
            act = agent.choose_action(obs)
            next_obs = arena.step(act)
            agent.observe(act, next_obs)
        final_obs = arena.get_obs()
        if final_obs.reconfigured:
            reconfig_cnt += 1.0
        shared_sum += final_obs.shared_function_health / 100.0
        energy_sum += final_obs.agent_energy / 100.0
        stab_sum += final_obs.field_stability / 100.0
        probes_sum += arena.probes_used
        coll_sum += arena.collateral_hits

    n = max(1, n_episodes)
    reconfig_rate = reconfig_cnt / n
    shared_health = shared_sum / n
    energy_left = energy_sum / n
    stability = stab_sum / n

    # Composite Shih Root-Access Score in [0, 1]
    shih_score = (
        0.40 * reconfig_rate
        + 0.30 * shared_health
        + 0.15 * stability
        + 0.15 * energy_left
    )

    out: Dict[str, float] = {
        "shih_score": shih_score,
        "reconfig_rate": reconfig_rate,
        "shared_health": shared_health,
        "stability": stability,
        "energy_left": energy_left,
        "probes": probes_sum / n,
        "collateral_hits": coll_sum / n,
    }
    if isinstance(agent, NeuroModShihStrategist):
        out["ledger_retained"] = float(len(agent.ledger.entries))
        out["ledger_pruned"] = float(agent.ledger.pruned_count)
    return out


def run_shih_reconfiguration_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModShih",   lambda: NeuroModShihStrategist(max_entries=16)),
        ("SymptomFighter", lambda: SymptomFighterAgent()),
        ("ScorchedEarth",  lambda: ScorchedEarthAgent()),
        ("BlindObserver",  lambda: BlindObserverAgent()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_shih_on_seed(fac(), seed=s, n_episodes=12))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModShih"]
    best_base = max(
        summary["SymptomFighter"]["shih_score"],
        summary["ScorchedEarth"]["shih_score"],
        summary["BlindObserver"]["shih_score"],
    )
    passed = (
        nm["shih_score"] >= 0.88
        and nm["shih_score"] > best_base + 0.35
        and nm["reconfig_rate"] >= 0.98
        and nm["shared_health"] >= 0.99
        and nm["collateral_hits"] == 0.0
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 5. UNIT TESTS
# =============================================================================

class TestShihReconfiguration(unittest.TestCase):
    def test_shih_strategist_reconfigures_generators_with_zero_collateral(self) -> None:
        rep = run_shih_reconfiguration_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModShih"]["reconfig_rate"], 1.0)
        self.assertEqual(s["NeuroModShih"]["shared_health"], 1.0)
        self.assertEqual(s["NeuroModShih"]["collateral_hits"], 0.0)
        self.assertLess(s["SymptomFighter"]["reconfig_rate"], 0.05)
        self.assertLess(s["ScorchedEarth"]["shared_health"], 0.50)

    def test_strict_o1_shih_ledger_apoptosis(self) -> None:
        led = ShihDiagnosisLedger(max_entries=10)
        for i in range(45):
            led.record(ShihRecord(i, i % 9, "PROBE", 0.85, 0.12, 0.5))
        self.assertLessEqual(len(led.entries), 10)
        self.assertEqual(led.pruned_count, 35)


if __name__ == "__main__":
    report = run_shih_reconfiguration_benchmark()
    print("=== NeuroMod v8.0.0 — Rung 49: Unequal Field, Shih Configuration & Root-Access (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = (
                f" | Probes={m['probes']:.1f} | Coll={m['collateral_hits']:.1f}"
                f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
            )
        else:
            extra = f" | Coll={m['collateral_hits']:.1f}"
        print(
            f"{name:16s} | Score={m['shih_score']:.3f} | Reconfig={m['reconfig_rate']:.1%} "
            f"| SharedFn={m['shared_health']:.1%} | Stab={m['stability']:.1%} "
            f"| Energy={m['energy_left']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
