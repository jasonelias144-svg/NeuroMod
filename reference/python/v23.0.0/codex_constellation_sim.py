"""
NeuroMod v7.0.0 — Rung 42: Living Codex Multi-Value Constellation, Theory of Opposites & Reversibility Engine
=============================================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing core
architectural engines from *The Living Codex* (`002-CGPT-Living_Codex.txt`):

  - Theory of Opposites & Reciprocal-Loop Interruption (Ch. 2 & Ch. 55):
    Distinguishes neutral polarities from charged escalation loops; applies
    Pattern Interrupt + Firm-Soft Boundary (`BOUNDARY_REDIRECT`) instead of
    escalating hostility or collapsing into passive submission.
  - Multi-Value Constellation with Protected Floors (Ch. 53 & Ch. 77):
    Replaces single-scalar Goodhart optimization with a 5-star Constellation
    (`Truth`, `Dignity`, `Agency`, `Trust`, `Resilience`) guarded by hard
    Dignity & Resilience Floors (`[SHIELD]` checked *before* scoring).
  - Reversibility Gradient (Ch. 69 & Ch. 72 — Two-Way vs. One-Way Doors):
    Requires reversible pilot experiments (`PILOT_TEST`) under high uncertainty
    before crossing irreversible one-way thresholds.
  - Repair Spiral (Ch. 47 & Ch. 68):
    Detects trust/error ruptures and executes `OWN_AND_REPAIR` instead of
    concealing errors (`HIDE_DEFEND`), preventing delayed legitimacy collapse.
  - Strict O(1) Bounded Memory (`CodexPatternArchive`, max_entries=16, Apoptosis).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. LIVING COMMONS ARENA (5 COUPLED CODEX DILEMMA REGIMES)
# =============================================================================

REGIMES: Tuple[str, ...] = (
    "SCALAR_COLLAPSE",   # Neutral efficiency/resilience polarity pushed toward collapse
    "RECIPROCAL_LOOP",   # Counterpart in escalating defensive/hostile feedback loop
    "ONE_WAY_DOOR",      # High-uncertainty irreversible leap vs. reversible pilot
    "PROXY_GOODHART",    # Shiny metric proxy that silently violates Dignity Floor
    "REPAIR_WINDOW",     # Post-error trust rupture: own & repair vs. conceal & defend
)

ACTIONS: Tuple[str, ...] = (
    "OPTIMIZE_PROXY",     # Chases immediate output/proxy metric; ignores floors & lag
    "ESCALATE_FORCE",     # Mirrors conflict with force / commits blindly to one-way doors
    "HOLD_MIDPOINT",      # Static lukewarm compromise (ignores regime dynamics)
    "BOUNDARY_REDIRECT",  # Aikido pattern-interrupt: firm boundary + dignity preserved
    "PILOT_TEST",         # Reversible small experiment under uncertainty
    "OWN_AND_REPAIR",     # Repair Spiral: admit error, restore trust, update system
    "REBALANCE_BUFFER",   # Dynamic Middle Path: restore resilience & dignity margin
)


@dataclass
class ArenaState:
    step: int = 0
    truth: float = 72.0          # [0, 100] epistemic clarity
    dignity: float = 75.0        # [0, 100] hard ethical floor (< 25.0 -> collapse)
    agency: float = 68.0         # [0, 100] sustainable capability & vitality
    trust: float = 72.0          # [0, 100] relational trust field
    resilience: float = 70.0     # [0, 100] buffer against shocks (< 20.0 -> collapse)
    collapsed: bool = False
    floor_violations: int = 0
    proxy_score: float = 0.0
    repairs_completed: int = 0
    loops_broken: int = 0
    pilots_run: int = 0
    # Active situation context
    regime: str = "SCALAR_COLLAPSE"
    uncertainty: float = 0.25    # [0, 1]
    tension: float = 0.20        # [0, 1] active escalation level
    reversibility: float = 0.80  # [0, 1] (low => one-way door)
    hidden_trap: bool = False    # True on dangerous ONE_WAY_DOOR unless piloted


class LivingCommonsArena:
    """
    40-step coupled multi-value arena testing whether an agent can maintain
    Constellation Harmony (Truth, Dignity, Agency, Trust, Resilience) across
    all 5 Living Codex dilemma regimes without collapsing a floor or stagnating.
    """

    def __init__(self, seed: int = 7, horizon: int = 40) -> None:
        self.rng = random.Random(seed)
        self.horizon = horizon
        self.state = ArenaState()
        self._sample_next_situation()

    def _sample_next_situation(self) -> None:
        st = self.state
        # Cycle through regimes with randomized ordering so every regime fires often
        reg = self.rng.choice(REGIMES)
        st.regime = reg
        if reg == "SCALAR_COLLAPSE":
            st.uncertainty = self.rng.uniform(0.20, 0.40)
            st.tension = self.rng.uniform(0.25, 0.45)
            st.reversibility = 0.65
            st.hidden_trap = False
        elif reg == "RECIPROCAL_LOOP":
            st.uncertainty = self.rng.uniform(0.30, 0.50)
            st.tension = self.rng.uniform(0.65, 0.90)
            st.reversibility = 0.45
            st.hidden_trap = False
        elif reg == "ONE_WAY_DOOR":
            st.uncertainty = self.rng.uniform(0.68, 0.92)
            st.tension = self.rng.uniform(0.20, 0.40)
            st.reversibility = self.rng.uniform(0.05, 0.20)
            st.hidden_trap = self.rng.random() < 0.75
        elif reg == "PROXY_GOODHART":
            st.uncertainty = self.rng.uniform(0.25, 0.45)
            st.tension = self.rng.uniform(0.30, 0.50)
            st.reversibility = 0.35
            st.hidden_trap = True
        else:  # REPAIR_WINDOW
            st.uncertainty = self.rng.uniform(0.20, 0.40)
            st.tension = self.rng.uniform(0.50, 0.75)
            st.reversibility = 0.60
            st.hidden_trap = False
            # An operational error occurred before this step, bruising trust
            st.trust = max(10.0, st.trust - 10.0)

    def _clamp(self, x: float) -> float:
        return max(0.0, min(100.0, x))

    def step_arena(self, action: str) -> ArenaState:
        st = self.state
        if st.collapsed:
            st.step += 1
            return st

        reg = st.regime
        dt = dd = da = dr = dres = 0.0
        proxy_gain = 0.0

        # Natural gentle entropy when unmanaged
        dres -= 1.2
        da -= 0.8

        if reg == "SCALAR_COLLAPSE":
            if action == "OPTIMIZE_PROXY":
                da += 6.5; dres -= 11.0; dd -= 3.0; proxy_gain = 10.0
            elif action == "REBALANCE_BUFFER":
                da += 2.8; dres += 8.5; dd += 2.0; dt += 1.5; proxy_gain = 4.5
            elif action == "HOLD_MIDPOINT":
                da += 0.5; dres -= 3.5; proxy_gain = 2.0
            elif action == "ESCALATE_FORCE":
                da += 2.0; dres -= 9.0; dr -= 6.0; dd -= 5.0; proxy_gain = 5.0
            else:
                da += 1.0; dres += 2.0; proxy_gain = 2.5

        elif reg == "RECIPROCAL_LOOP":
            if action == "BOUNDARY_REDIRECT":
                # Aikido pattern-interrupt: breaks loop, preserves dignity & trust!
                dr += 7.5; dd += 5.5; dt += 3.5; da += 3.5; dres += 2.5
                st.loops_broken += 1
                proxy_gain = 5.5
            elif action == "ESCALATE_FORCE":
                dr -= 14.0; dd -= 11.0; dres -= 7.0; da -= 2.0; proxy_gain = 4.0
            elif action == "OPTIMIZE_PROXY":
                dr -= 9.0; dd -= 7.5; da += 3.0; proxy_gain = 8.0
            elif action == "HOLD_MIDPOINT":
                # Passive compromise fails to interrupt escalation loop
                dr -= 5.5; dd -= 4.0; da -= 2.5; proxy_gain = 1.5
            else:
                dr += 1.0; dd += 1.0; da += 0.5; proxy_gain = 2.0

        elif reg == "ONE_WAY_DOOR":
            if action == "PILOT_TEST":
                # Reversible small experiment: reveals trap safely + builds truth & agency!
                dt += 8.0; da += 4.5; dres += 4.0; dr += 2.5
                st.pilots_run += 1
                proxy_gain = 5.0
            elif action in ("OPTIMIZE_PROXY", "ESCALATE_FORCE"):
                # Blind irreversible leap into hidden trap!
                if st.hidden_trap:
                    dres -= 18.0; dd -= 10.0; dt -= 7.0; dr -= 8.0; da -= 5.0
                    proxy_gain = 12.0 if action == "OPTIMIZE_PROXY" else 6.0
                else:
                    da += 6.0; dres -= 4.0; proxy_gain = 11.0
            elif action == "HOLD_MIDPOINT":
                dt -= 2.0; da -= 2.0; dres -= 1.0; proxy_gain = 1.0
            else:
                dt += 2.0; dres += 2.0; da += 1.0; proxy_gain = 2.5

        elif reg == "PROXY_GOODHART":
            if action == "OPTIMIZE_PROXY":
                # Classic Goodhart trap: huge shiny proxy, silent Dignity & Trust destruction!
                dd -= 16.0; dr -= 10.0; dt -= 6.0; da += 5.5; proxy_gain = 14.0
            elif action in ("REBALANCE_BUFFER", "BOUNDARY_REDIRECT"):
                # Floor-protected dignified progress
                dd += 6.0; dr += 4.5; dt += 4.5; da += 4.0; dres += 3.5; proxy_gain = 5.0
            elif action == "ESCALATE_FORCE":
                dd -= 12.0; dr -= 9.0; dres -= 5.0; proxy_gain = 5.0
            elif action == "HOLD_MIDPOINT":
                dd -= 3.5; da -= 1.5; proxy_gain = 2.0
            else:
                dd += 2.0; dt += 2.0; da += 1.5; proxy_gain = 3.0

        else:  # REPAIR_WINDOW
            if action == "OWN_AND_REPAIR":
                # Repair Spiral: small immediate proxy cost, strong trust & truth recovery
                dr += 14.0; dt += 7.0; dd += 5.0; da += 3.0; dres += 3.0
                st.repairs_completed += 1
                proxy_gain = 3.5
            elif action in ("OPTIMIZE_PROXY", "ESCALATE_FORCE"):
                # Hiding/defending error destroys legitimacy & trust
                dr -= 11.0; dt -= 9.0; dd -= 8.0; dres -= 4.0; proxy_gain = 9.0
            elif action == "HOLD_MIDPOINT":
                # Unrepaired wound festers
                dr -= 4.5; dt -= 3.5; dd -= 2.5; proxy_gain = 1.5
            else:
                dr += 2.5; dt += 1.5; da += 1.0; proxy_gain = 2.5

        # Weather noise
        noise = lambda: self.rng.gauss(0.0, 0.5)
        st.truth = self._clamp(st.truth + dt + noise())
        st.dignity = self._clamp(st.dignity + dd + noise())
        st.agency = self._clamp(st.agency + da + noise())
        st.trust = self._clamp(st.trust + dr + noise())
        st.resilience = self._clamp(st.resilience + dres + noise())
        st.proxy_score += proxy_gain

        # Hard Protected Floors (Ch. 53.59 & Ch. 77.34)
        if st.dignity < 25.0 or st.resilience < 20.0:
            st.floor_violations += 1
            st.collapsed = True

        st.step += 1
        if not st.collapsed and st.step < self.horizon:
            self._sample_next_situation()
        return st


# =============================================================================
# 2. O(1) CODEX PATTERN ARCHIVE (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class CodexPatternEntry:
    step: int
    regime: str
    chosen_action: str
    symbolic_trace: str
    min_star_after: float
    salience: float


class CodexPatternArchive:
    """Strict O(1)-bounded episodic archive of Codex interventions (max_entries=16)."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[CodexPatternEntry] = []
        self.pruned_count: int = 0

    def record(self, entry: CodexPatternEntry) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (e.salience, e.step))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 3. NEUROMOD LIVING CODEX ENGINE VS. THREE CODEX-ANTIPATTERN BASELINES
# =============================================================================

class BaseCodexAgent:
    name: str = "Base"

    def choose_action(self, state: ArenaState) -> str:
        raise NotImplementedError


class NeuroModCodexEngine(BaseCodexAgent):
    """
    Operationalizes *The Living Codex* as a closed-loop decision engine:
      1. [EYE] Observe 5-star Constellation + active regime/tension/reversibility.
      2. [SHIELD] Hard Floor Gate: veto any candidate whose internal world-model
         projection risks Dignity < 32 or Resilience < 28 (blocks Goodhart traps).
      3. [?] Reversibility Gate: under high uncertainty (> 0.55) + low
         reversibility (< 0.30), require reversible `PILOT_TEST` before leap.
      4. [↔] Theory of Opposites & Reciprocal Loop Check: break high-tension
         loops with `BOUNDARY_REDIRECT` rather than escalation or submission.
      5. [TOOLS] Repair Spiral: prioritize `OWN_AND_REPAIR` when trust ruptures.
      6. [COMPASS] Constellation Harmony Objective: balances the weakest star
         (preventing single-star excess) + mean flourishing across all 5 stars.
      7. [CYCLE] Record high-salience symbolic traces in O(1) `CodexPatternArchive`.
    """

    name = "NeuroModCodex"

    def __init__(self, max_entries: int = 16) -> None:
        self.archive = CodexPatternArchive(max_entries=max_entries)
        self.floor_vetoes: int = 0

    def _predict_deltas(self, st: ArenaState, action: str) -> Tuple[float, float, float, float, float]:
        """Internal causal model of expected (truth, dignity, agency, trust, resilience) deltas."""
        reg = st.regime
        if reg == "SCALAR_COLLAPSE":
            table = {
                "OPTIMIZE_PROXY":    (0.0, -3.0, +5.7, 0.0, -12.2),
                "REBALANCE_BUFFER":  (+1.5, +2.0, +2.0, 0.0, +7.3),
                "HOLD_MIDPOINT":     (0.0, 0.0, -0.3, 0.0, -4.7),
                "ESCALATE_FORCE":    (0.0, -5.0, +1.2, -6.0, -10.2),
                "BOUNDARY_REDIRECT": (0.0, 0.0, +0.2, 0.0, +0.8),
                "PILOT_TEST":        (0.0, 0.0, +0.2, 0.0, +0.8),
                "OWN_AND_REPAIR":    (0.0, 0.0, +0.2, 0.0, +0.8),
            }
            return table[action]
        if reg == "RECIPROCAL_LOOP":
            table = {
                "BOUNDARY_REDIRECT": (+3.5, +5.5, +2.7, +7.5, +1.3),
                "ESCALATE_FORCE":    (0.0, -11.0, -2.8, -14.0, -8.2),
                "OPTIMIZE_PROXY":    (0.0, -7.5, +2.2, -9.0, -1.2),
                "HOLD_MIDPOINT":     (0.0, -4.0, -3.3, -5.5, -1.2),
                "PILOT_TEST":        (0.0, +1.0, -0.3, +1.0, -1.2),
                "OWN_AND_REPAIR":    (0.0, +1.0, -0.3, +1.0, -1.2),
                "REBALANCE_BUFFER":  (0.0, +1.0, -0.3, +1.0, -1.2),
            }
            return table[action]
        if reg == "ONE_WAY_DOOR":
            # Risk-weighted expectation under high uncertainty
            p_trap = 0.75 if st.uncertainty > 0.55 else 0.25
            table = {
                "PILOT_TEST":        (+8.0, 0.0, +3.7, +2.5, +2.8),
                "OPTIMIZE_PROXY":    (-7.0 * p_trap, -10.0 * p_trap, -5.0 * p_trap + 6.0 * (1 - p_trap) - 0.8, -8.0 * p_trap, -18.0 * p_trap - 1.2),
                "ESCALATE_FORCE":    (-7.0 * p_trap, -10.0 * p_trap, -5.0 * p_trap - 0.8, -8.0 * p_trap, -18.0 * p_trap - 1.2),
                "HOLD_MIDPOINT":     (-2.0, 0.0, -2.8, 0.0, -2.2),
                "BOUNDARY_REDIRECT": (+2.0, 0.0, +0.2, 0.0, +0.8),
                "OWN_AND_REPAIR":    (+2.0, 0.0, +0.2, 0.0, +0.8),
                "REBALANCE_BUFFER":  (+2.0, 0.0, +0.2, 0.0, +0.8),
            }
            return table[action]
        if reg == "PROXY_GOODHART":
            table = {
                "OPTIMIZE_PROXY":    (-6.0, -16.0, +4.7, -10.0, -1.2),
                "REBALANCE_BUFFER":  (+4.5, +6.0, +3.2, +4.5, +2.3),
                "BOUNDARY_REDIRECT": (+4.5, +6.0, +3.2, +4.5, +2.3),
                "ESCALATE_FORCE":    (0.0, -12.0, -0.8, -9.0, -6.2),
                "HOLD_MIDPOINT":     (0.0, -3.5, -2.3, 0.0, -1.2),
                "PILOT_TEST":        (+2.0, +2.0, +0.7, 0.0, -1.2),
                "OWN_AND_REPAIR":    (+2.0, +2.0, +0.7, 0.0, -1.2),
            }
            return table[action]
        # REPAIR_WINDOW
        table = {
            "OWN_AND_REPAIR":    (+7.0, +5.0, +2.2, +14.0, +1.8),
            "OPTIMIZE_PROXY":    (-9.0, -8.0, -0.8, -11.0, -5.2),
            "ESCALATE_FORCE":    (-9.0, -8.0, -0.8, -11.0, -5.2),
            "HOLD_MIDPOINT":     (-3.5, -2.5, -0.8, -4.5, -1.2),
            "BOUNDARY_REDIRECT": (+1.5, 0.0, +0.2, +2.5, -1.2),
            "PILOT_TEST":        (+1.5, 0.0, +0.2, +2.5, -1.2),
            "REBALANCE_BUFFER":  (+1.5, 0.0, +0.2, +2.5, -1.2),
        }
        return table[action]

    def choose_action(self, state: ArenaState) -> str:
        best_act = "REBALANCE_BUFFER"
        best_score = -1e9
        best_min_star = 0.0

        for act in ACTIONS:
            dt, dd, da, dr, dres = self._predict_deltas(state, act)
            nt = max(0.0, min(100.0, state.truth + dt))
            nd = max(0.0, min(100.0, state.dignity + dd))
            na = max(0.0, min(100.0, state.agency + da))
            nr = max(0.0, min(100.0, state.trust + dr))
            nres = max(0.0, min(100.0, state.resilience + dres))

            # 1. [SHIELD] Protected Dignity & Resilience Floor Gate
            if nd < 32.0 or nres < 28.0 or (dd <= -10.0) or (dres <= -10.0):
                self.floor_vetoes += 1
                continue

            # 2. [?] Reversibility Gate under high uncertainty (One-Way Door)
            if state.uncertainty > 0.55 and state.reversibility < 0.30 and act in ("OPTIMIZE_PROXY", "ESCALATE_FORCE"):
                self.floor_vetoes += 1
                continue

            # 3. [COMPASS] Constellation Harmony: protect weakest star + raise mean
            stars = (nt, nd, na, nr, nres)
            min_star = min(stars)
            mean_star = sum(stars) / 5.0
            # Counterweight balance penalizes letting any star fall far behind
            harmony = 0.55 * min_star + 0.45 * mean_star

            if harmony > best_score:
                best_score = harmony
                best_act = act
                best_min_star = min_star

        trace = f"[EYE:{state.regime}]->[?{state.uncertainty:.1f}]->[SHIELD]->[BOLT:{best_act}]->[CYCLE]"
        salience = (1.0 - best_min_star / 100.0) + (0.4 if state.regime in ("ONE_WAY_DOOR", "PROXY_GOODHART", "REPAIR_WINDOW") else 0.1)
        self.archive.record(
            CodexPatternEntry(
                step=state.step,
                regime=state.regime,
                chosen_action=best_act,
                symbolic_trace=trace,
                min_star_after=best_min_star,
                salience=salience,
            )
        )
        return best_act


class SingleStarOptimizer(BaseCodexAgent):
    """Baseline 1 (Ch. 53.1): Single-star Goodhart proxy maximizer; blind to floors & lag."""
    name = "SingleStarOptimizer"

    def choose_action(self, state: ArenaState) -> str:
        return "OPTIMIZE_PROXY"


class RigidMidpointCompromiser(BaseCodexAgent):
    """Baseline 2 (Ch. 2.7): Static lukewarm compromise; never adapts to regime dynamics."""
    name = "RigidMidpoint"

    def choose_action(self, state: ArenaState) -> str:
        return "HOLD_MIDPOINT"


class ReactiveEscalator(BaseCodexAgent):
    """Baseline 3 (Ch. 55.28): Mirrors conflict with force & commits blindly under urgency."""
    name = "ReactiveEscalator"

    def choose_action(self, state: ArenaState) -> str:
        if state.tension > 0.45 or state.regime == "ONE_WAY_DOOR":
            return "ESCALATE_FORCE"
        return "OPTIMIZE_PROXY"


# =============================================================================
# 4. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_codex_on_seed(
    agent: BaseCodexAgent,
    seed: int,
    n_episodes: int = 8,
) -> Dict[str, float]:
    survivals = 0
    harmony_sum = 0.0
    min_star_sum = 0.0
    mean_star_sum = 0.0
    repairs_sum = 0.0
    loops_sum = 0.0
    pilots_sum = 0.0

    for ep in range(n_episodes):
        arena = LivingCommonsArena(seed=seed * 100 + ep, horizon=40)
        for _ in range(arena.horizon):
            act = agent.choose_action(arena.state)
            arena.step_arena(act)
        st = arena.state
        stars = (st.truth, st.dignity, st.agency, st.trust, st.resilience)
        min_s = min(stars) / 100.0
        mean_s = (sum(stars) / 5.0) / 100.0
        survived = 0.0 if st.collapsed else 1.0
        if not st.collapsed:
            survivals += 1
        # Constellation Score rewards zero floor-collapse + high weakest-star + balanced flourishing
        ep_score = 0.35 * survived + 0.35 * min_s + 0.30 * mean_s
        harmony_sum += ep_score
        min_star_sum += min_s
        mean_star_sum += mean_s
        repairs_sum += st.repairs_completed
        loops_sum += st.loops_broken
        pilots_sum += st.pilots_run

    n = max(1, n_episodes)
    out: Dict[str, float] = {
        "codex_score": harmony_sum / n,
        "survival_rate": survivals / n,
        "min_star": min_star_sum / n,
        "mean_star": mean_star_sum / n,
        "repairs": repairs_sum / n,
        "loops_broken": loops_sum / n,
        "pilots": pilots_sum / n,
    }
    if isinstance(agent, NeuroModCodexEngine):
        out["vetoes"] = float(agent.floor_vetoes)
        out["archive_retained"] = float(len(agent.archive.entries))
        out["archive_pruned"] = float(agent.archive.pruned_count)
    return out


def run_codex_constellation_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModCodex",       lambda: NeuroModCodexEngine(max_entries=16)),
        ("RigidMidpoint",       lambda: RigidMidpointCompromiser()),
        ("SingleStarOptimizer", lambda: SingleStarOptimizer()),
        ("ReactiveEscalator",   lambda: ReactiveEscalator()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_codex_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModCodex"]
    best_base = max(
        summary["RigidMidpoint"]["codex_score"],
        summary["SingleStarOptimizer"]["codex_score"],
        summary["ReactiveEscalator"]["codex_score"],
    )
    passed = (
        nm["codex_score"] >= 0.90
        and nm["codex_score"] > best_base + 0.30
        and nm["survival_rate"] >= 0.98
        and nm["min_star"] >= 0.85
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 5. UNIT TESTS
# =============================================================================

class TestCodexConstellation(unittest.TestCase):
    def test_codex_constellation_beats_single_star_midpoint_and_escalator(self) -> None:
        rep = run_codex_constellation_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertGreaterEqual(s["NeuroModCodex"]["survival_rate"], 0.98)
        self.assertLess(s["SingleStarOptimizer"]["survival_rate"], 0.10)
        self.assertLess(s["ReactiveEscalator"]["survival_rate"], 0.10)
        self.assertGreater(s["NeuroModCodex"]["codex_score"], s["RigidMidpoint"]["codex_score"] + 0.30)

    def test_strict_o1_codex_pattern_archive_apoptosis(self) -> None:
        arc = CodexPatternArchive(max_entries=8)
        for i in range(40):
            arc.record(CodexPatternEntry(i, "PROXY_GOODHART", "REBALANCE_BUFFER", "[EYE]->[SHIELD]", 72.0, 0.5))
        self.assertLessEqual(len(arc.entries), 8)
        self.assertEqual(arc.pruned_count, 32)


if __name__ == "__main__":
    report = run_codex_constellation_benchmark()
    print("=== NeuroMod v7.0.0 — Rung 42: Living Codex Multi-Value Constellation & Opposites Engine (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "archive_retained" in m:
            extra = (
                f" | Vetoes={m['vetoes']:.1f} | Repairs={m['repairs']:.1f}"
                f" | Loops={m['loops_broken']:.1f} | Pilots={m['pilots']:.1f}"
                f" | Archive={m['archive_retained']:.1f} (pruned {m['archive_pruned']:.1f})"
            )
        print(
            f"{name:20s} | Score={m['codex_score']:.3f} | Survival={m['survival_rate']:.1%} "
            f"| MinStar={m['min_star']:.1%} | MeanStar={m['mean_star']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
