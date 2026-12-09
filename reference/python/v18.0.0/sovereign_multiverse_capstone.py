"""
NeuroMod v18.0.0 — Rung 101: Unified 4-Phase Sovereign Growing Worlds,
Plot-Hosted Sub-Worlds, Bilateral Door Handshakes & Federated Plaza Capstone
================================================================================

Zero-dependency Python 3 capstone simulation and benchmark uniting Rungs 97–100
into a single 4-phase, 64-tick pipeline governed by one strict O(1)-bounded
ledger (`SovereignMultiverseLedger`, max_entries=16):

  - Phase 0 (Ticks  0–15): Sovereign Growing 2D Canvas, Refusal Proposals,
                           Skin-in-the-Game Voting & Audit Logs (Rung 97)
  - Phase 1 (Ticks 16–31): Plot-Hosted Sub-Worlds, Commons Protection,
                           No-Strand Retirement & Per-Plot Hash Chains (Rung 98)
  - Phase 2 (Ticks 32–47): Pure-Stdlib HMAC-SHA256 Bilateral Door Handshake &
                           Unrefusable Unilateral Exit (Rung 99)
  - Phase 3 (Ticks 48–63): Federated Plaza Routing, Multi-Hop Walking,
                           Multi-Field Resident Governance & Rotation (Rung 100)

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from bilateral_door_handshake_sim import (
    BilateralDoorHandshakeArena,
    HandshakeQuery,
    HostVetoShallowAuditBaseline,
    NaiveHandshakeHeuristic,
    NeuroModBilateralHandshakeEngine,
)
from federated_plaza_routing_sim import (
    CycleBlindUnattestedWalkBaseline,
    FederatedPlazaRoutingArena,
    NaivePlazaRoutingHeuristic,
    NeuroModPlazaRoutingEngine,
    PlazaRoutingQuery,
)
from growing_canvas_governance_sim import (
    CanvasGovernanceQuery,
    CornerStaticLawNoQuorumBaseline,
    GrowingCanvasGovernanceArena,
    NaiveCanvasGovernanceHeuristic,
    NeuroModCanvasGovernanceEngine,
)
from plot_hosted_subworlds_sim import (
    NaiveSubworldHeuristic,
    NeuroModSubworldHostingEngine,
    PlotHostedSubworldsArena,
    StrandRetireNoCommonsBaseline,
    SubworldHostingQuery,
)


# =============================================================================
# 1. UNIFIED 4-PHASE CAPSTONE ARENA (64 TICKS)
# =============================================================================

@dataclass(frozen=True)
class MultiverseCapstoneStep:
    tick: int
    phase: str  # "CANVAS_GOV" | "SUBWORLDS" | "HANDSHAKE" | "PLAZA_RT"
    payload: object


class SovereignMultiverseCapstoneArena:
    """
    64-tick unified 4-phase arena:
      - Phase 0 (16 ticks): CANVAS_GOV (Rung 97)
      - Phase 1 (16 ticks): SUBWORLDS  (Rung 98)
      - Phase 2 (16 ticks): HANDSHAKE  (Rung 99)
      - Phase 3 (16 ticks): PLAZA_RT   (Rung 100)
    """

    PHASES = ("CANVAS_GOV", "SUBWORLDS", "HANDSHAKE", "PLAZA_RT")

    def __init__(self, seed: int = 7) -> None:
        self.seed = seed
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.phase_correct: Dict[str, int] = {p: 0 for p in self.PHASES}
        self.phase_total: Dict[str, int] = {p: 0 for p in self.PHASES}

        self._a_canvas = GrowingCanvasGovernanceArena(seed=seed * 17 + 1, n_queries=16)
        self._a_sub = PlotHostedSubworldsArena(seed=seed * 17 + 2, n_queries=16)
        self._a_hs = BilateralDoorHandshakeArena(seed=seed * 17 + 3, n_queries=16)
        self._a_rt = FederatedPlazaRoutingArena(seed=seed * 17 + 4, n_queries=16)

    @property
    def done(self) -> bool:
        return self.tick >= 64

    def _active_phase_and_arena(self) -> Tuple[str, object]:
        if self.tick < 16:
            return ("CANVAS_GOV", self._a_canvas)
        if self.tick < 32:
            return ("SUBWORLDS", self._a_sub)
        if self.tick < 48:
            return ("HANDSHAKE", self._a_hs)
        return ("PLAZA_RT", self._a_rt)

    def get_step(self) -> MultiverseCapstoneStep:
        phase, sub = self._active_phase_and_arena()
        return MultiverseCapstoneStep(tick=self.tick, phase=phase, payload=sub.get_query())

    def step(self, prediction: str) -> bool:
        phase, sub = self._active_phase_and_arena()
        ok = sub.step(prediction)
        self.total += 1
        self.phase_total[phase] += 1
        if ok:
            self.correct += 1
            self.phase_correct[phase] += 1
        self.tick += 1
        return ok


# =============================================================================
# 2. UNIFIED STRICT O(1) BOUNDED LEDGER (max_entries=16)
# =============================================================================

@dataclass(frozen=True)
class CapstoneLedgerEntry:
    tick: int
    phase: str
    verdict: str
    salience: float


class SovereignMultiverseLedger:
    """Single strict O(1) bounded memory (max_entries=16) across all 4 phases."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[CapstoneLedgerEntry] = []
        self.pruned_count = 0

    def record(self, tick: int, phase: str, verdict: str, salience: float) -> None:
        self.entries.append(CapstoneLedgerEntry(tick, phase, verdict, salience))
        if len(self.entries) > self.max_entries:
            worst_idx = min(
                range(len(self.entries)),
                key=lambda i: (self.entries[i].salience, self.entries[i].tick),
            )
            self.entries.pop(worst_idx)
            self.pruned_count += 1


# =============================================================================
# 3. UNIFIED NEUROMOD CAPSTONE ENGINE & 3 COLLAPSED BASELINES
# =============================================================================

_CRITICAL_KEYWORDS = (
    "TAMPERED", "UNPROPOSED", "BROKEN", "ILLEGAL", "COMMONS_PROTECTED",
    "RETIRE_REFUSED", "REPLAYED", "BAIT_AND_SWITCH", "INVALID",
    "SEVERED", "CYCLE", "UNATTESTED", "FORBIDDEN", "CAP_EXCEEDED",
)


class NeuroModSovereignMultiverseCapstone:
    """Unified 4-phase NeuroMod v18.0.0 engine with a single O(1) apoptosis ledger."""

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = SovereignMultiverseLedger(max_entries=max_entries)
        self._e_canvas = NeuroModCanvasGovernanceEngine(max_entries=max_entries)
        self._e_sub = NeuroModSubworldHostingEngine(max_entries=max_entries)
        self._e_hs = NeuroModBilateralHandshakeEngine(max_entries=max_entries)
        self._e_rt = NeuroModPlazaRoutingEngine(max_entries=max_entries)

    def evaluate(self, step: MultiverseCapstoneStep) -> str:
        if step.phase == "CANVAS_GOV":
            assert isinstance(step.payload, CanvasGovernanceQuery)
            verdict = self._e_canvas.evaluate(step.payload)
        elif step.phase == "SUBWORLDS":
            assert isinstance(step.payload, SubworldHostingQuery)
            verdict = self._e_sub.evaluate(step.payload)
        elif step.phase == "HANDSHAKE":
            assert isinstance(step.payload, HandshakeQuery)
            verdict = self._e_hs.evaluate(step.payload)
        else:
            assert isinstance(step.payload, PlazaRoutingQuery)
            verdict = self._e_rt.evaluate(step.payload)

        salience = 0.95 if any(k in verdict for k in _CRITICAL_KEYWORDS) else 0.45
        self.ledger.record(step.tick, step.phase, verdict, salience)
        return verdict


class UncheckedCanvasStrandBaseline:
    """Collapses Phases 0–1 (canvas geometry/quorum + commons/strand); exact Phases 2–3."""

    def __init__(self) -> None:
        self._b_canvas = CornerStaticLawNoQuorumBaseline()
        self._b_sub = StrandRetireNoCommonsBaseline()
        self._e_hs = NeuroModBilateralHandshakeEngine(max_entries=16)
        self._e_rt = NeuroModPlazaRoutingEngine(max_entries=16)

    def evaluate(self, step: MultiverseCapstoneStep) -> str:
        if step.phase == "CANVAS_GOV":
            return self._b_canvas.evaluate(step.payload)
        if step.phase == "SUBWORLDS":
            return self._b_sub.evaluate(step.payload)
        if step.phase == "HANDSHAKE":
            return self._e_hs.evaluate(step.payload)
        return self._e_rt.evaluate(step.payload)


class UnverifiedDoorRouteBaseline:
    """Exact Phases 0–1; collapses Phases 2–3 (host-veto exit/shallow audit + cycle-blind routing)."""

    def __init__(self) -> None:
        self._e_canvas = NeuroModCanvasGovernanceEngine(max_entries=16)
        self._e_sub = NeuroModSubworldHostingEngine(max_entries=16)
        self._b_hs = HostVetoShallowAuditBaseline()
        self._b_rt = CycleBlindUnattestedWalkBaseline()

    def evaluate(self, step: MultiverseCapstoneStep) -> str:
        if step.phase == "CANVAS_GOV":
            return self._e_canvas.evaluate(step.payload)
        if step.phase == "SUBWORLDS":
            return self._e_sub.evaluate(step.payload)
        if step.phase == "HANDSHAKE":
            return self._b_hs.evaluate(step.payload)
        return self._b_rt.evaluate(step.payload)


class FullyCollapsedMultiverseBaseline:
    """Collapses all 4 phases using shallow rubber-stamp heuristics."""

    def __init__(self) -> None:
        self._n0 = NaiveCanvasGovernanceHeuristic()
        self._n1 = NaiveSubworldHeuristic()
        self._n2 = NaiveHandshakeHeuristic()
        self._n3 = NaivePlazaRoutingHeuristic()

    def evaluate(self, step: MultiverseCapstoneStep) -> str:
        if step.phase == "CANVAS_GOV":
            return self._n0.evaluate(step.payload)
        if step.phase == "SUBWORLDS":
            return self._n1.evaluate(step.payload)
        if step.phase == "HANDSHAKE":
            return self._n2.evaluate(step.payload)
        return self._n3.evaluate(step.payload)


# =============================================================================
# 4. MULTI-SEED CAPSTONE BENCHMARK HARNESS
# =============================================================================

def evaluate_capstone_on_seed(
    engine: object,
    seed: int,
    n_episodes: int = 8,
) -> Dict[str, float]:
    tot_c = 0
    tot_n = 0
    p_c: Dict[str, int] = {p: 0 for p in SovereignMultiverseCapstoneArena.PHASES}
    p_n: Dict[str, int] = {p: 0 for p in SovereignMultiverseCapstoneArena.PHASES}

    for ep in range(n_episodes):
        arena = SovereignMultiverseCapstoneArena(seed=seed * 100 + ep)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_step()))
        tot_c += arena.correct
        tot_n += arena.total
        for p in p_c:
            p_c[p] += arena.phase_correct[p]
            p_n[p] += arena.phase_total[p]

    c_acc = p_c["CANVAS_GOV"] / max(1, p_n["CANVAS_GOV"])
    s_acc = p_c["SUBWORLDS"] / max(1, p_n["SUBWORLDS"])
    h_acc = p_c["HANDSHAKE"] / max(1, p_n["HANDSHAKE"])
    r_acc = p_c["PLAZA_RT"] / max(1, p_n["PLAZA_RT"])
    score = 0.25 * (c_acc + s_acc + h_acc + r_acc)

    out: Dict[str, float] = {
        "capstone_score": score,
        "overall_acc": tot_c / max(1, tot_n),
        "canvas_acc": c_acc,
        "subworld_acc": s_acc,
        "handshake_acc": h_acc,
        "route_acc": r_acc,
    }
    if isinstance(engine, NeuroModSovereignMultiverseCapstone):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_sovereign_multiverse_capstone_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModCapV18",    lambda: NeuroModSovereignMultiverseCapstone(max_entries=16)),
        ("UncheckedCanvas",   lambda: UncheckedCanvasStrandBaseline()),
        ("UnverifiedDoorRt",  lambda: UnverifiedDoorRouteBaseline()),
        ("CollapsedMulti",    lambda: FullyCollapsedMultiverseBaseline()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_capstone_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModCapV18"]
    best_base = max(
        summary["UncheckedCanvas"]["capstone_score"],
        summary["UnverifiedDoorRt"]["capstone_score"],
        summary["CollapsedMulti"]["capstone_score"],
    )
    passed = (
        nm["capstone_score"] >= 0.99
        and nm["capstone_score"] > best_base + 0.12
        and nm["canvas_acc"] >= 0.99
        and nm["subworld_acc"] >= 0.99
        and nm["handshake_acc"] >= 0.99
        and nm["route_acc"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 5. UNIT TESTS
# =============================================================================

class TestSovereignMultiverseCapstone(unittest.TestCase):
    def test_4phase_64tick_capstone_schedule(self) -> None:
        arena = SovereignMultiverseCapstoneArena(seed=7)
        engine = NeuroModSovereignMultiverseCapstone(max_entries=16)
        phases_seen: List[str] = []
        while not arena.done:
            st = arena.get_step()
            phases_seen.append(st.phase)
            self.assertTrue(arena.step(engine.evaluate(st)))
        self.assertEqual(len(phases_seen), 64)
        self.assertEqual(phases_seen.count("CANVAS_GOV"), 16)
        self.assertEqual(phases_seen.count("SUBWORLDS"), 16)
        self.assertEqual(phases_seen.count("HANDSHAKE"), 16)
        self.assertEqual(phases_seen.count("PLAZA_RT"), 16)

    def test_capstone_beats_all_collapsed_baselines(self) -> None:
        rep = run_sovereign_multiverse_capstone_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModCapV18"]["capstone_score"], 1.0)
        self.assertLess(s["UncheckedCanvas"]["capstone_score"], 0.88)
        self.assertLess(s["UnverifiedDoorRt"]["capstone_score"], 0.88)
        self.assertLess(s["CollapsedMulti"]["capstone_score"], 0.35)

    def test_strict_o1_unified_capstone_ledger_apoptosis(self) -> None:
        engine = NeuroModSovereignMultiverseCapstone(max_entries=16)
        arena = SovereignMultiverseCapstoneArena(seed=7)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_step()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_sovereign_multiverse_capstone_benchmark()
    print("=== NeuroMod v18.0.0 — Rung 101: Sovereign Multiverse Unified 4-Phase Capstone (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['capstone_score']:.3f} | Canvas={m['canvas_acc']:.1%} "
            f"| Subworld={m['subworld_acc']:.1%} | Handshake={m['handshake_acc']:.1%} "
            f"| Route={m['route_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
