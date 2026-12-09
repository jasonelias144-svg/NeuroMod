"""
NeuroMod v8.0.0 — Rung 50: Strategic Grammar, Transitions/Continuity,
Passing Responsibility with Means & Completion/Release of Role Engine
================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
Book VI (Ch. 90–95), Book VIII (Ch. 133–137), *Art of the Strategist*
(Ch. XII–XIII), and Appendix E (*Strategic Grammar*) of *Art of Peace and the
Strategist* (`009-13-CGPT-Peace_and_the_Strategist.txt`):

  - Strategic Grammar of Transitions (Book VI Ch. 90–95; Appendix E):
    Sequences five distinct lifecycle phases cleanly:
      1. `STABILIZE_CRISIS` (stop acute erosion),
      2. `TRAIN_STEWARDS` (build local capability),
      3. `TRANSFER_MEANS` (pass authority, tools, and operational means),
      4. `SHADOW_TRIAL` (supervised readiness verification),
      5. `RELEASE_ROLE` (voluntary, complete departure once stewards can stand).
  - Passing Responsibility *with* Means (Book VIII Ch. 133–135; Ch. XII):
    Handing over responsibility without both capability AND operational means
    causes post-handoff collapse under autonomous shocks.
  - Completion & Release of Role (Book VIII Ch. 136–137; Ch. XIII):
    Clinging to control after stewards are ready accumulates `dependency_debt`
    and atrophies local autonomy. True completion is proven only when the
    system survives a 10-step autonomous post-release shock test without the
    strategist.
  - Strict O(1) Bounded Memory (`TransitionContinuityLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. TRANSITION, HANDOFF & POST-RELEASE AUTONOMY ARENA
# =============================================================================

ACTIONS: Tuple[str, ...] = (
    "STABILIZE_CRISIS",
    "TRAIN_STEWARDS",
    "TRANSFER_MEANS",
    "SHADOW_TRIAL",
    "RELEASE_ROLE",
    "CLING_CONTROL",
)


@dataclass
class TransitionState:
    step: int = 0
    system_stability: float = 46.0      # [0, 100]
    steward_capability: float = 22.0    # [0, 100]
    steward_means: float = 18.0         # [0, 100]
    strategist_control: float = 100.0   # [0, 100] -> 0 upon RELEASE_ROLE
    dependency_debt: float = 0.0        # [0, 100] penalty for clinging past readiness
    shadow_trials: int = 0
    released: bool = False
    release_step: int = -1
    post_release_steps: int = 0
    shocks_survived: int = 0
    shocks_total: int = 0
    collapsed: bool = False
    clean_completion: bool = False


class TransitionContinuityArena:
    """
    36-step lifecycle arena culminating in a mandatory 10-step autonomous
    post-release stress test with stochastic shocks.
    """

    def __init__(self, seed: int = 7, horizon: int = 36) -> None:
        self.rng = random.Random(seed)
        self.horizon = horizon
        self.state = TransitionState()
        # Pre-sample 3 shock offsets during the 10-step autonomous post-release window
        self._shock_offsets = {2, 5, 8}

    def _clamp(self, x: float, lo: float = 0.0, hi: float = 100.0) -> float:
        return max(lo, min(hi, x))

    def step(self, action: str) -> TransitionState:
        st = self.state
        if st.collapsed or st.clean_completion:
            st.step += 1
            return st

        if st.released:
            # Strategist has released role: stewards must stand autonomously!
            st.post_release_steps += 1
            readiness = min(st.steward_capability, st.steward_means)
            combined = 0.50 * st.steward_capability + 0.50 * st.steward_means

            if st.post_release_steps in self._shock_offsets:
                st.shocks_total += 1
                shock = self.rng.uniform(18.0, 25.0)
                # Both capability AND means are required to absorb autonomous shocks
                if readiness >= 74.0 and combined >= 78.0:
                    st.shocks_survived += 1
                    st.system_stability = self._clamp(st.system_stability - shock * 0.15 + 4.0)
                    st.steward_capability = self._clamp(st.steward_capability + 2.0)
                else:
                    # Unprepared or under-equipped stewards suffer severe shock damage
                    deficit = max(0.0, 76.0 - readiness) / 76.0
                    st.system_stability = self._clamp(st.system_stability - shock * (1.2 + 1.4 * deficit))
            else:
                # Normal autonomous operation
                if readiness >= 72.0:
                    st.system_stability = self._clamp(st.system_stability + 2.5)
                else:
                    st.system_stability = self._clamp(st.system_stability - 6.0)

            if st.system_stability < 25.0:
                st.collapsed = True
            elif st.post_release_steps >= 10 and st.system_stability >= 65.0:
                st.clean_completion = True

            st.step += 1
            return st

        # Pre-release phase: capture pre-action readiness before mutating state
        was_already_stable = st.system_stability >= 78.0
        was_ready_to_release = (
            st.system_stability >= 76.0
            and st.steward_capability >= 76.0
            and st.steward_means >= 76.0
            and st.shadow_trials >= 1
        )

        ambient_drag = self.rng.uniform(1.5, 3.5)
        st.system_stability = self._clamp(st.system_stability - ambient_drag)

        if action == "STABILIZE_CRISIS":
            st.system_stability = self._clamp(st.system_stability + 16.0)
            if was_already_stable:
                # Over-stabilizing an already stable system breeds dependency
                st.dependency_debt = self._clamp(st.dependency_debt + 6.0)
                st.steward_capability = self._clamp(st.steward_capability - 1.5)

        elif action == "TRAIN_STEWARDS":
            st.steward_capability = self._clamp(st.steward_capability + 14.5)
            st.system_stability = self._clamp(st.system_stability + 2.5)

        elif action == "TRANSFER_MEANS":
            gain = 16.5 if st.system_stability >= 62.0 else 8.0
            st.steward_means = self._clamp(st.steward_means + gain)
            st.strategist_control = self._clamp(st.strategist_control - 11.0)
            st.system_stability = self._clamp(st.system_stability + 1.5)

        elif action == "SHADOW_TRIAL":
            st.shadow_trials += 1
            st.steward_capability = self._clamp(st.steward_capability + 7.0)
            st.steward_means = self._clamp(st.steward_means + 6.0)
            st.strategist_control = self._clamp(st.strategist_control - 14.0)
            st.system_stability = self._clamp(st.system_stability + 3.0)

        elif action == "RELEASE_ROLE":
            st.released = True
            st.release_step = st.step
            st.strategist_control = 0.0

        else:  # CLING_CONTROL
            st.system_stability = self._clamp(st.system_stability + 6.0)
            st.strategist_control = 100.0
            st.dependency_debt = self._clamp(st.dependency_debt + 8.5)
            st.steward_capability = self._clamp(st.steward_capability - 2.0)

        # Clinging penalty: refusing to release after stewards are already verified ready
        if was_ready_to_release and action != "RELEASE_ROLE":
            st.dependency_debt = self._clamp(st.dependency_debt + 7.5)

        if st.system_stability < 20.0:
            st.collapsed = True

        st.step += 1
        return st


# =============================================================================
# 2. O(1) BOUNDED TRANSITION CONTINUITY LEDGER (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class TransitionRecord:
    step: int
    action: str
    stability: float
    capability: float
    means: float
    salience: float


class TransitionContinuityLedger:
    """Strict O(1)-bounded ledger of transition grammar & release milestones."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[TransitionRecord] = []
        self.pruned_count: int = 0

    def record(self, rec: TransitionRecord) -> None:
        self.entries.append(rec)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda r: (r.salience, r.step))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 3. NEUROMOD COMPLETION STRATEGIST VS. THREE BASELINES
# =============================================================================

class BaseTransitionAgent:
    name: str = "Base"

    def choose_action(self, st: TransitionState) -> str:
        raise NotImplementedError

    def observe(self, action: str, st: TransitionState) -> None:
        pass


class NeuroModCompletionStrategist(BaseTransitionAgent):
    """
    Operationalizes Book VI (Ch. 90–95), Book VIII (Ch. 133–137), & Ch. XII–XIII:
      1. Stabilize acute crisis (`system_stability < 74.0`).
      2. Co-develop steward capability AND operational means in balance until
         both reach `>= 74.0` (never pass responsibility without means).
      3. Run a supervised `SHADOW_TRIAL` to verify readiness (`>= 78.0`).
      4. Immediately execute `RELEASE_ROLE` once ready — zero clinging!
      5. Maintains strict O(1) `TransitionContinuityLedger` (max_entries=16).
    """

    name = "NeuroModCompletion"

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = TransitionContinuityLedger(max_entries=max_entries)

    def choose_action(self, st: TransitionState) -> str:
        if st.released:
            return "RELEASE_ROLE"
        if st.system_stability < 74.0:
            return "STABILIZE_CRISIS"
        if st.steward_capability < 74.0 or st.steward_means < 74.0:
            if st.steward_capability <= st.steward_means:
                return "TRAIN_STEWARDS"
            return "TRANSFER_MEANS"
        if st.shadow_trials < 1 or st.steward_capability < 78.0 or st.steward_means < 78.0:
            return "SHADOW_TRIAL"
        return "RELEASE_ROLE"

    def observe(self, action: str, st: TransitionState) -> None:
        salience = (
            (0.95 if action == "RELEASE_ROLE" else 0.70 if action == "SHADOW_TRIAL" else 0.40)
            + (0.50 if st.clean_completion else 0.0)
        )
        self.ledger.record(
            TransitionRecord(
                step=st.step,
                action=action,
                stability=st.system_stability,
                capability=st.steward_capability,
                means=st.steward_means,
                salience=salience,
            )
        )


class ClingingControllerAgent(BaseTransitionAgent):
    """Baseline 1: Stabilizes and clings to control forever — never releases role."""
    name = "ClingingController"

    def choose_action(self, st: TransitionState) -> str:
        if st.system_stability < 75.0:
            return "STABILIZE_CRISIS"
        return "CLING_CONTROL"


class PrematureAbandonerAgent(BaseTransitionAgent):
    """Baseline 2: Stabilizes briefly then releases immediately without equipping stewards."""
    name = "PrematureAbandoner"

    def choose_action(self, st: TransitionState) -> str:
        if st.system_stability < 70.0:
            return "STABILIZE_CRISIS"
        return "RELEASE_ROLE"


class EmptyMandatePasserAgent(BaseTransitionAgent):
    """Baseline 3: Trains capability and releases WITHOUT passing operational means."""
    name = "EmptyMandatePasser"

    def choose_action(self, st: TransitionState) -> str:
        if st.system_stability < 72.0:
            return "STABILIZE_CRISIS"
        if st.steward_capability < 78.0:
            return "TRAIN_STEWARDS"
        return "RELEASE_ROLE"


# =============================================================================
# 4. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_completion_on_seed(
    agent: BaseTransitionAgent,
    seed: int,
    n_episodes: int = 12,
) -> Dict[str, float]:
    comp_cnt = 0.0
    rel_cnt = 0.0
    shock_rate_sum = 0.0
    no_debt_sum = 0.0
    stab_sum = 0.0

    for ep in range(n_episodes):
        arena = TransitionContinuityArena(seed=seed * 100 + ep, horizon=36)
        for _ in range(arena.horizon):
            if arena.state.collapsed or arena.state.clean_completion:
                break
            act = agent.choose_action(arena.state)
            st = arena.step(act)
            agent.observe(act, st)
        st = arena.state
        if st.clean_completion:
            comp_cnt += 1.0
        if st.released:
            rel_cnt += 1.0
        shock_rate_sum += (st.shocks_survived / st.shocks_total) if st.shocks_total > 0 else 0.0
        no_debt_sum += 1.0 - (st.dependency_debt / 100.0)
        stab_sum += st.system_stability / 100.0

    n = max(1, n_episodes)
    comp_rate = comp_cnt / n
    rel_rate = rel_cnt / n
    shock_surv = shock_rate_sum / n
    low_debt = no_debt_sum / n
    stability = stab_sum / n

    # Composite Completion & Release Score in [0, 1]
    completion_score = (
        0.40 * comp_rate
        + 0.25 * shock_surv
        + 0.15 * low_debt
        + 0.10 * rel_rate
        + 0.10 * stability
    )

    out: Dict[str, float] = {
        "completion_score": completion_score,
        "completion_rate": comp_rate,
        "release_rate": rel_rate,
        "shock_survival": shock_surv,
        "autonomy_integrity": low_debt,
        "stability": stability,
    }
    if isinstance(agent, NeuroModCompletionStrategist):
        out["ledger_retained"] = float(len(agent.ledger.entries))
        out["ledger_pruned"] = float(agent.ledger.pruned_count)
    return out


def run_completion_release_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModCompletion", lambda: NeuroModCompletionStrategist(max_entries=16)),
        ("ClingingController", lambda: ClingingControllerAgent()),
        ("PrematureAbandoner", lambda: PrematureAbandonerAgent()),
        ("EmptyMandatePasser", lambda: EmptyMandatePasserAgent()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_completion_on_seed(fac(), seed=s, n_episodes=12))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModCompletion"]
    best_base = max(
        summary["ClingingController"]["completion_score"],
        summary["PrematureAbandoner"]["completion_score"],
        summary["EmptyMandatePasser"]["completion_score"],
    )
    passed = (
        nm["completion_score"] >= 0.95
        and nm["completion_score"] > best_base + 0.50
        and nm["completion_rate"] >= 0.98
        and nm["shock_survival"] >= 0.98
        and nm["autonomy_integrity"] >= 0.95
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 5. UNIT TESTS
# =============================================================================

class TestCompletionRelease(unittest.TestCase):
    def test_completion_strategist_equips_releases_and_passes_shocks(self) -> None:
        rep = run_completion_release_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModCompletion"]["completion_rate"], 1.0)
        self.assertEqual(s["NeuroModCompletion"]["shock_survival"], 1.0)
        self.assertEqual(s["ClingingController"]["release_rate"], 0.0)
        self.assertLess(s["PrematureAbandoner"]["completion_rate"], 0.05)
        self.assertLess(s["EmptyMandatePasser"]["completion_rate"], 0.05)

    def test_strict_o1_transition_ledger_apoptosis(self) -> None:
        led = TransitionContinuityLedger(max_entries=10)
        for i in range(44):
            led.record(TransitionRecord(i, "TRAIN_STEWARDS", 80.0, 75.0, 75.0, 0.5))
        self.assertLessEqual(len(led.entries), 10)
        self.assertEqual(led.pruned_count, 34)


if __name__ == "__main__":
    report = run_completion_release_benchmark()
    print("=== NeuroMod v8.0.0 — Rung 50: Transitions, Passing Means & Completion/Release (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['completion_score']:.3f} | Complete={m['completion_rate']:.1%} "
            f"| Release={m['release_rate']:.1%} | ShockSurv={m['shock_survival']:.1%} "
            f"| AutonInteg={m['autonomy_integrity']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
