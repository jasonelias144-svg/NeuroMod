"""
NeuroMod v12.0.0 — Rung 71: Opposites Dynamics, Lattices & Scaling Capstone
(Parts VI–VIII, Rungs 67–70)
================================================================================

Zero-dependency Python 3 capstone benchmark uniting all four Part VI–VIII
engines from *A Mathematical Theory of Opposites* (Rungs 67–70) into a single
4-phase, 64-tick dynamical, lattice-logical, and physical-scaling stress arena:

  - Phase 1 (Ticks 0–15,  Rung 67 — Part VI): Delayed feedback stability
      margins (0 < k < 1 vs 0 < k < 2, G18), repeating signs vs amplitude
      growth (R5), Stuart-Landau radial restoration vs phase persistence
      (EX07), and two-oscillator Kuramoto locking/slipping (EX08).
  - Phase 2 (Ticks 16–31, Rung 68 — Part VI): Capture-point feasibility vs
      static base (EX09), robust disturbance-reserved invariant radius
      R = b - D/omega0 (G19), logarithmic observation-gap handover budget
      tau_max, and exact cosh/sinh two-sample reconstruction (Ch. 46.6).
  - Phase 3 (Ticks 32–47, Rung 69 — Part VII): Graded Fuzzy vs Łukasiewicz
      vs Classical probability (EX10), intuitionistic Heyting double-negation
      closure, quantum orthomodular L(C^2) non-distributivity & projector
      commutation (EX11, Result 67.5.1), and two-qubit Bell vs classical
      joint Pauli correlations (Ch. 49.6).
  - Phase 4 (Ticks 48–63, Rung 70 — Part VIII): Electrostatic midpoint field
      vs potential separation (EX13), fixed-flux parabolic Poiseuille
      dissipation minimum (EX14), canceling rates leaving amplitudes
      A^(beta/alpha)*B (EX18, G21), and normalization retaining residual
      frequency-rate ratio omega/mu (G22).
  - Strict O(1) Bounded Memory (`OppositesDynamicsLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence

from delayed_feedback_phase_sim import (
    DelayedFeedbackPhaseArena,
    ImmediateOnlyBaseline,
    NaiveDynamicsHeuristic,
    NeuroModDynamicsEngine,
    SignRadialCollapseBaseline,
)
from capture_point_handover_sim import (
    CapturePointHandoverArena,
    LinearDriftBaseline,
    NaiveBalanceHeuristic,
    NeuroModCaptureEngine,
    StaticNominalBaseline,
)
from lattice_quantum_fuzzy_sim import (
    BooleanCollapseBaseline,
    LatticeQuantumFuzzyArena,
    LocalMarginalBaseline,
    NaiveClassicalHeuristic,
    NeuroModLatticeEngine,
)
from variational_scaling_balance_sim import (
    CancellationLinearBaseline,
    ExponentOnlyBaseline,
    NaivePhysicsHeuristic,
    NeuroModScalingEngine,
    VariationalScalingArena,
)


# =============================================================================
# 1. O(1) BOUNDED UNIFIED DYNAMICS-LATTICE-SCALING LEDGER (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class DynamicsCapstoneEntry:
    tick: int
    phase: int
    verdict_ok: bool
    salience: float


class OppositesDynamicsLedger:
    """Strict O(1)-bounded ledger spanning all 4 Parts VI–VIII capstone phases."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[DynamicsCapstoneEntry] = []
        self.pruned_count: int = 0

    def record(self, entry: DynamicsCapstoneEntry) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (e.salience, e.tick))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 2. UNIFIED 4-PHASE CAPSTONE AGENT VS. THREE COLLAPSED BASELINES
# =============================================================================

class BaseOppositesV12Agent:
    name: str = "Base"

    def run_episode(self, seed: int, phase_ticks: int = 16) -> Dict[str, float]:
        raise NotImplementedError


class NeuroModOppositesV12Agent(BaseOppositesV12Agent):
    """
    Unified NeuroMod v12.0.0 Opposites Dynamics, Lattices & Scaling stack
    combining Rungs 67–70 under a single O(1)-bounded `OppositesDynamicsLedger`
    (`max_entries=16`).
    """

    name = "NeuroModOppositesV12"

    def __init__(self, max_entries: int = 16) -> None:
        self.dynamics = NeuroModDynamicsEngine(max_entries=16)
        self.capture = NeuroModCaptureEngine(max_entries=16)
        self.lattice = NeuroModLatticeEngine(max_entries=16)
        self.scaling = NeuroModScalingEngine(max_entries=16)
        self.ledger = OppositesDynamicsLedger(max_entries=max_entries)
        self._global_tick: int = 0

    def run_episode(self, seed: int, phase_ticks: int = 16) -> Dict[str, float]:
        # Phase 1: Part VI Delayed Feedback, Limit-Cycle Phase & Kuramoto Locking
        a1 = DelayedFeedbackPhaseArena(seed=seed * 100 + 1, n_queries=phase_ticks)
        while not a1.done:
            ok = a1.step(self.dynamics.evaluate(a1.get_query()))
            self.ledger.record(DynamicsCapstoneEntry(self._global_tick, 1, ok, 0.86))
            self._global_tick += 1
        p1 = a1.correct / max(1, a1.total)

        # Phase 2: Part VI Capture-Point Disturbance Reserve & Gap Handover
        a2 = CapturePointHandoverArena(seed=seed * 100 + 2, n_queries=phase_ticks)
        while not a2.done:
            ok = a2.step(self.capture.evaluate(a2.get_query()))
            self.ledger.record(DynamicsCapstoneEntry(self._global_tick, 2, ok, 0.89))
            self._global_tick += 1
        p2 = a2.correct / max(1, a2.total)

        # Phase 3: Part VII Fuzzy, Heyting & Quantum Orthomodular Lattices
        a3 = LatticeQuantumFuzzyArena(seed=seed * 100 + 3, n_queries=phase_ticks)
        while not a3.done:
            ok = a3.step(self.lattice.evaluate(a3.get_query()))
            self.ledger.record(DynamicsCapstoneEntry(self._global_tick, 3, ok, 0.91))
            self._global_tick += 1
        p3 = a3.correct / max(1, a3.total)

        # Phase 4: Part VIII Dipole Separation, Variational Dissipation & Scaling
        a4 = VariationalScalingArena(seed=seed * 100 + 4, n_queries=phase_ticks)
        while not a4.done:
            ok = a4.step(self.scaling.evaluate(a4.get_query()))
            self.ledger.record(DynamicsCapstoneEntry(self._global_tick, 4, ok, 0.93))
            self._global_tick += 1
        p4 = a4.correct / max(1, a4.total)

        return {"p1": p1, "p2": p2, "p3": p3, "p4": p4}


class SignLinearLocalExpBaseline(BaseOppositesV12Agent):
    """Baseline 1: SignRadialCollapse + LinearDrift + LocalMarginal + ExponentOnly."""

    name = "SignLinearLocalExp"

    def __init__(self) -> None:
        self.dynamics = SignRadialCollapseBaseline()
        self.capture = LinearDriftBaseline()
        self.lattice = LocalMarginalBaseline()
        self.scaling = ExponentOnlyBaseline()

    def run_episode(self, seed: int, phase_ticks: int = 16) -> Dict[str, float]:
        a1 = DelayedFeedbackPhaseArena(seed=seed * 100 + 1, n_queries=phase_ticks)
        while not a1.done:
            a1.step(self.dynamics.evaluate(a1.get_query()))
        a2 = CapturePointHandoverArena(seed=seed * 100 + 2, n_queries=phase_ticks)
        while not a2.done:
            a2.step(self.capture.evaluate(a2.get_query()))
        a3 = LatticeQuantumFuzzyArena(seed=seed * 100 + 3, n_queries=phase_ticks)
        while not a3.done:
            a3.step(self.lattice.evaluate(a3.get_query()))
        a4 = VariationalScalingArena(seed=seed * 100 + 4, n_queries=phase_ticks)
        while not a4.done:
            a4.step(self.scaling.evaluate(a4.get_query()))
        return {
            "p1": a1.correct / max(1, a1.total),
            "p2": a2.correct / max(1, a2.total),
            "p3": a3.correct / max(1, a3.total),
            "p4": a4.correct / max(1, a4.total),
        }


class ImmStaticBoolCancelBaseline(BaseOppositesV12Agent):
    """Baseline 2: ImmediateOnly + StaticNominal + BooleanCollapse + CancellationLinear."""

    name = "ImmStaticBoolCancel"

    def __init__(self) -> None:
        self.dynamics = ImmediateOnlyBaseline()
        self.capture = StaticNominalBaseline()
        self.lattice = BooleanCollapseBaseline()
        self.scaling = CancellationLinearBaseline()

    def run_episode(self, seed: int, phase_ticks: int = 16) -> Dict[str, float]:
        a1 = DelayedFeedbackPhaseArena(seed=seed * 100 + 1, n_queries=phase_ticks)
        while not a1.done:
            a1.step(self.dynamics.evaluate(a1.get_query()))
        a2 = CapturePointHandoverArena(seed=seed * 100 + 2, n_queries=phase_ticks)
        while not a2.done:
            a2.step(self.capture.evaluate(a2.get_query()))
        a3 = LatticeQuantumFuzzyArena(seed=seed * 100 + 3, n_queries=phase_ticks)
        while not a3.done:
            a3.step(self.lattice.evaluate(a3.get_query()))
        a4 = VariationalScalingArena(seed=seed * 100 + 4, n_queries=phase_ticks)
        while not a4.done:
            a4.step(self.scaling.evaluate(a4.get_query()))
        return {
            "p1": a1.correct / max(1, a1.total),
            "p2": a2.correct / max(1, a2.total),
            "p3": a3.correct / max(1, a3.total),
            "p4": a4.correct / max(1, a4.total),
        }


class NaiveCollapsedV12Baseline(BaseOppositesV12Agent):
    """Baseline 3: NaiveDynamics + NaiveBalance + NaiveClassical + NaivePhysics."""

    name = "NaiveCollapsedV12"

    def __init__(self) -> None:
        self.dynamics = NaiveDynamicsHeuristic()
        self.capture = NaiveBalanceHeuristic()
        self.lattice = NaiveClassicalHeuristic()
        self.scaling = NaivePhysicsHeuristic()

    def run_episode(self, seed: int, phase_ticks: int = 16) -> Dict[str, float]:
        a1 = DelayedFeedbackPhaseArena(seed=seed * 100 + 1, n_queries=phase_ticks)
        while not a1.done:
            a1.step(self.dynamics.evaluate(a1.get_query()))
        a2 = CapturePointHandoverArena(seed=seed * 100 + 2, n_queries=phase_ticks)
        while not a2.done:
            a2.step(self.capture.evaluate(a2.get_query()))
        a3 = LatticeQuantumFuzzyArena(seed=seed * 100 + 3, n_queries=phase_ticks)
        while not a3.done:
            a3.step(self.lattice.evaluate(a3.get_query()))
        a4 = VariationalScalingArena(seed=seed * 100 + 4, n_queries=phase_ticks)
        while not a4.done:
            a4.step(self.scaling.evaluate(a4.get_query()))
        return {
            "p1": a1.correct / max(1, a1.total),
            "p2": a2.correct / max(1, a2.total),
            "p3": a3.correct / max(1, a3.total),
            "p4": a4.correct / max(1, a4.total),
        }


# =============================================================================
# 3. EVALUATION & 5-SEED CAPSTONE BENCHMARK
# =============================================================================

def evaluate_opposites_v12_on_seed(
    agent: BaseOppositesV12Agent,
    seed: int,
    n_episodes: int = 8,
) -> Dict[str, float]:
    p1_sum = 0.0
    p2_sum = 0.0
    p3_sum = 0.0
    p4_sum = 0.0
    for ep in range(n_episodes):
        res = agent.run_episode(seed=seed * 50 + ep, phase_ticks=16)
        p1_sum += res["p1"]
        p2_sum += res["p2"]
        p3_sum += res["p3"]
        p4_sum += res["p4"]

    n = max(1, n_episodes)
    p1 = p1_sum / n
    p2 = p2_sum / n
    p3 = p3_sum / n
    p4 = p4_sum / n
    capstone_score = 0.25 * p1 + 0.25 * p2 + 0.25 * p3 + 0.25 * p4

    out: Dict[str, float] = {
        "capstone_score": capstone_score,
        "p1_dynamics": p1,
        "p2_capture": p2,
        "p3_lattice": p3,
        "p4_scaling": p4,
    }
    if isinstance(agent, NeuroModOppositesV12Agent):
        out["ledger_retained"] = float(len(agent.ledger.entries))
        out["ledger_pruned"] = float(agent.ledger.pruned_count)
    return out


def run_opposites_dynamics_capstone(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModOppositesV12", lambda: NeuroModOppositesV12Agent(max_entries=16)),
        ("SignLinearLocalExp",   lambda: SignLinearLocalExpBaseline()),
        ("ImmStaticBoolCancel",  lambda: ImmStaticBoolCancelBaseline()),
        ("NaiveCollapsedV12",    lambda: NaiveCollapsedV12Baseline()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_opposites_v12_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModOppositesV12"]
    best_base = max(
        summary["SignLinearLocalExp"]["capstone_score"],
        summary["ImmStaticBoolCancel"]["capstone_score"],
        summary["NaiveCollapsedV12"]["capstone_score"],
    )
    passed = (
        nm["capstone_score"] >= 0.99
        and nm["capstone_score"] > best_base + 0.25
        and nm["p1_dynamics"] >= 0.99
        and nm["p2_capture"] >= 0.99
        and nm["p3_lattice"] >= 0.99
        and nm["p4_scaling"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 4. UNIT TESTS
# =============================================================================

class TestOppositesDynamicsCapstone(unittest.TestCase):
    def test_capstone_beats_all_collapsed_baselines(self) -> None:
        rep = run_opposites_dynamics_capstone(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModOppositesV12"]["capstone_score"], 1.0)
        self.assertLess(s["SignLinearLocalExp"]["capstone_score"], 0.72)
        self.assertLess(s["ImmStaticBoolCancel"]["capstone_score"], 0.65)
        self.assertLess(s["NaiveCollapsedV12"]["capstone_score"], 0.35)

    def test_strict_o1_dynamics_ledger_apoptosis(self) -> None:
        agent = NeuroModOppositesV12Agent(max_entries=16)
        agent.run_episode(seed=7, phase_ticks=16)
        self.assertLessEqual(len(agent.ledger.entries), 16)
        self.assertEqual(agent.ledger.pruned_count, 48)
        self.assertLessEqual(len(agent.dynamics.ledger.entries), 16)
        self.assertLessEqual(len(agent.capture.ledger.entries), 16)
        self.assertLessEqual(len(agent.lattice.ledger.entries), 16)
        self.assertLessEqual(len(agent.scaling.ledger.entries), 16)


if __name__ == "__main__":
    report = run_opposites_dynamics_capstone()
    print("=== NeuroMod v12.0.0 — Rung 71: Opposites Dynamics, Lattices & Scaling Capstone (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:20s} | Score={m['capstone_score']:.3f} | P1_Dyn={m['p1_dynamics']:.1%} "
            f"| P2_Cap={m['p2_capture']:.1%} | P3_Lat={m['p3_lattice']:.1%} "
            f"| P4_Scl={m['p4_scaling']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
