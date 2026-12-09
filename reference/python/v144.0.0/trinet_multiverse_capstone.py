"""
NeuroMod v20.0.0 — Rung 111: Unified 4-Phase TriNet & Multiverse Capstone
================================================================================

Zero-dependency Python 3 capstone simulation and benchmark uniting Rungs 107–110
into a single 4-phase, 64-tick pipeline governed by one strict O(1)-bounded
ledger (`TriNetMultiverseLedger`, max_entries=16):

  - Phase 0 (Ticks  0–15): Sealed Rooms, Keeperless P2P DAGs, Untrusted Door/Look
                           Privacy & Two-Pass Talk Ranking (Rung 107)
  - Phase 1 (Ticks 16–31): Consent-First Contacts, Zero-Trail Handoffs,
                           Edition-Bound Libraries & Continuing Workspaces (Rung 108)
  - Phase 2 (Ticks 32–47): Interactive Inquiry Worlds (Transformation, Observation,
                           Repair) & Composable PatternLedger (Rung 109)
  - Phase 3 (Ticks 48–63): Fixed-Point TriNet (SCALE=1000), DelayLine/Purkinje
                           Cancellation, Yellow/MESU & Bicameral Consolidation (Rung 110)

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from bicameral_trinet_consolidation_sim import (
    LeakyAdditiveUnscopedBaseline,
    LinearNoDelayBaseline,
    NaiveTriNetHeuristic,
    NeuroModTriNetConsolidationEngine,
    TriNetConsolidationArena,
    TriNetConsolidationQuery,
)
from consent_handoff_library_sim import (
    ConflatedLibraryWorkspaceBaseline,
    ConsentLibraryArena,
    ConsentLibraryQuery,
    NaiveConsentLibraryHeuristic,
    NeuroModConsentLibraryEngine,
    PermissiveConsentHandoffBaseline,
)
from inquiry_worlds_pattern_sim import (
    InquiryPatternArena,
    InquiryPatternQuery,
    NaiveInquiryPatternHeuristic,
    NaiveInverseMutatingBaseline,
    NeuroModInquiryPatternEngine,
    UnboundedMigrationBaseline,
)
from sealed_p2p_doors_sim import (
    LeakyLookSybilRankBaseline,
    NaiveSealedDoorsHeuristic,
    NeuroModSealedP2PDoorsEngine,
    NoRotateOrphanBaseline,
    SealedP2PDoorsArena,
    SealedP2PDoorsQuery,
)


# =============================================================================
# 1. UNIFIED 4-PHASE, 64-TICK CAPSTONE ARENA
# =============================================================================

@dataclass(frozen=True)
class V20CapstoneQuery:
    tick: int
    phase: int  # 0=SealedDoors, 1=ConsentLib, 2=InquiryPattern, 3=TriNetBicameral
    payload: object


class TriNetMultiverseCapstoneArena:
    """4-phase, 64-tick arena (16 ticks per phase) uniting Rungs 107–110."""

    PHASE_NAMES = ("sealed_doors", "consent_lib", "inquiry_pattern", "trinet_bicameral")

    def __init__(self, seed: int = 7) -> None:
        self.a0 = SealedP2PDoorsArena(seed=seed * 10 + 1, n_queries=16)
        self.a1 = ConsentLibraryArena(seed=seed * 10 + 2, n_queries=16)
        self.a2 = InquiryPatternArena(seed=seed * 10 + 3, n_queries=16)
        self.a3 = TriNetConsolidationArena(seed=seed * 10 + 4, n_queries=16)
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.phase_correct: List[int] = [0, 0, 0, 0]
        self.phase_total: List[int] = [0, 0, 0, 0]

    @property
    def done(self) -> bool:
        return self.tick >= 64

    def _active_arena(self) -> Tuple[int, object]:
        phase = self.tick // 16
        return phase, (self.a0, self.a1, self.a2, self.a3)[phase]

    def get_query(self) -> V20CapstoneQuery:
        phase, arena = self._active_arena()
        return V20CapstoneQuery(tick=self.tick, phase=phase, payload=arena.get_query())

    def step(self, verdict: str) -> bool:
        phase, arena = self._active_arena()
        ok = arena.step(verdict)
        self.total += 1
        self.phase_total[phase] += 1
        if ok:
            self.correct += 1
            self.phase_correct[phase] += 1
        self.tick += 1
        return ok


# =============================================================================
# 2. STRICT O(1) BOUNDED LEDGER & UNIFIED CAPSTONE ENGINE
# =============================================================================

@dataclass(frozen=True)
class V20CapstoneLedgerEntry:
    tick: int
    phase: int
    verdict: str


class TriNetMultiverseLedger:
    """Single strict O(1) bounded ledger with oldest-entry apoptosis across all 4 phases."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[V20CapstoneLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, tick: int, phase: int, verdict: str) -> None:
        self.entries.append(V20CapstoneLedgerEntry(tick, phase, verdict))
        while len(self.entries) > self.max_entries:
            self.entries.pop(0)
            self.pruned_count += 1


class NeuroModV20Cap:
    """Unified NeuroMod v20.0.0 Capstone (Rung 111) across Rungs 107–110."""

    def __init__(self, max_entries: int = 16) -> None:
        self.e0 = NeuroModSealedP2PDoorsEngine(max_entries=max_entries)
        self.e1 = NeuroModConsentLibraryEngine(max_entries=max_entries)
        self.e2 = NeuroModInquiryPatternEngine(max_entries=max_entries)
        self.e3 = NeuroModTriNetConsolidationEngine(max_entries=max_entries)
        self.ledger = TriNetMultiverseLedger(max_entries=max_entries)

    def evaluate(self, q: V20CapstoneQuery) -> str:
        if q.phase == 0:
            assert isinstance(q.payload, SealedP2PDoorsQuery)
            v = self.e0.evaluate(q.payload)
        elif q.phase == 1:
            assert isinstance(q.payload, ConsentLibraryQuery)
            v = self.e1.evaluate(q.payload)
        elif q.phase == 2:
            assert isinstance(q.payload, InquiryPatternQuery)
            v = self.e2.evaluate(q.payload)
        else:
            assert isinstance(q.payload, TriNetConsolidationQuery)
            v = self.e3.evaluate(q.payload)
        self.ledger.record(q.tick, q.phase, v)
        return v


# =============================================================================
# 3. COLLAPSED CAPSTONE BASELINES
# =============================================================================

class CollapsedCryptoWorldBaseline:
    def __init__(self) -> None:
        self.b0 = NoRotateOrphanBaseline()
        self.b1 = PermissiveConsentHandoffBaseline()
        self.b2 = NaiveInverseMutatingBaseline()
        self.b3 = LinearNoDelayBaseline()

    def evaluate(self, q: V20CapstoneQuery) -> str:
        return (self.b0, self.b1, self.b2, self.b3)[q.phase].evaluate(q.payload)


class CollapsedPrivacyTriNetBaseline:
    def __init__(self) -> None:
        self.b0 = LeakyLookSybilRankBaseline()
        self.b1 = ConflatedLibraryWorkspaceBaseline()
        self.b2 = UnboundedMigrationBaseline()
        self.b3 = LeakyAdditiveUnscopedBaseline()

    def evaluate(self, q: V20CapstoneQuery) -> str:
        return (self.b0, self.b1, self.b2, self.b3)[q.phase].evaluate(q.payload)


class NaiveV20CapstoneHeuristic:
    def __init__(self) -> None:
        self.b0 = NaiveSealedDoorsHeuristic()
        self.b1 = NaiveConsentLibraryHeuristic()
        self.b2 = NaiveInquiryPatternHeuristic()
        self.b3 = NaiveTriNetHeuristic()

    def evaluate(self, q: V20CapstoneQuery) -> str:
        return (self.b0, self.b1, self.b2, self.b3)[q.phase].evaluate(q.payload)


# =============================================================================
# 4. BENCHMARK HARNESS
# =============================================================================

def evaluate_v20_capstone_on_seed(
    engine: object,
    seed: int = 7,
    n_episodes: int = 8,
) -> Dict[str, float]:
    p_c = [0, 0, 0, 0]
    p_n = [0, 0, 0, 0]
    tot_c = 0
    tot_n = 0

    for ep in range(n_episodes):
        arena = TriNetMultiverseCapstoneArena(seed=seed * 100 + ep)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for i in range(4):
            p_c[i] += arena.phase_correct[i]
            p_n[i] += arena.phase_total[i]

    accs = [p_c[i] / max(1, p_n[i]) for i in range(4)]
    score = 0.25 * sum(accs)
    out: Dict[str, float] = {
        "v20_capstone_score": score,
        "overall_acc": tot_c / max(1, tot_n),
        "sealed_doors_acc": accs[0],
        "consent_lib_acc": accs[1],
        "inquiry_pattern_acc": accs[2],
        "trinet_bicameral_acc": accs[3],
    }
    if isinstance(engine, NeuroModV20Cap):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_trinet_multiverse_capstone_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModV20Cap",      lambda: NeuroModV20Cap(max_entries=16)),
        ("CollapsedCrypto",     lambda: CollapsedCryptoWorldBaseline()),
        ("CollapsedPrivTriNet", lambda: CollapsedPrivacyTriNetBaseline()),
        ("NaiveV20Cap",         lambda: NaiveV20CapstoneHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_v20_capstone_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModV20Cap"]
    best_base = max(
        summary["CollapsedCrypto"]["v20_capstone_score"],
        summary["CollapsedPrivTriNet"]["v20_capstone_score"],
        summary["NaiveV20Cap"]["v20_capstone_score"],
    )
    passed = (
        nm["v20_capstone_score"] >= 0.99
        and nm["v20_capstone_score"] > best_base + 0.15
        and nm["sealed_doors_acc"] >= 0.99
        and nm["consent_lib_acc"] >= 0.99
        and nm["inquiry_pattern_acc"] >= 0.99
        and nm["trinet_bicameral_acc"] >= 0.99
    )
    return {"seeds": list(seeds), "summary": summary, "passed": passed}


# =============================================================================
# 5. UNIT TESTS
# =============================================================================

class TestTriNetMultiverseCapstone(unittest.TestCase):
    def test_four_phase_64_tick_pipeline_and_o1_apoptosis(self) -> None:
        engine = NeuroModV20Cap(max_entries=16)
        arena = TriNetMultiverseCapstoneArena(seed=7)
        while not arena.done:
            self.assertTrue(arena.step(engine.evaluate(arena.get_query())))
        self.assertEqual(arena.total, 64)
        self.assertEqual(arena.correct, 64)
        self.assertEqual(arena.phase_correct, [16, 16, 16, 16])
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)

    def test_capstone_benchmark_beats_all_collapsed_baselines(self) -> None:
        rep = run_trinet_multiverse_capstone_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModV20Cap"]["v20_capstone_score"], 1.0)
        self.assertLess(s["CollapsedCrypto"]["v20_capstone_score"], 0.85)
        self.assertLess(s["CollapsedPrivTriNet"]["v20_capstone_score"], 0.85)
        self.assertLess(s["NaiveV20Cap"]["v20_capstone_score"], 0.40)


if __name__ == "__main__":
    report = run_trinet_multiverse_capstone_benchmark()
    print("=== NeuroMod v20.0.0 — Rung 111: Unified 4-Phase TriNet & Multiverse Capstone (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:20s} | Score={m['v20_capstone_score']:.3f} | Sealed={m['sealed_doors_acc']:.1%} "
            f"| Consent={m['consent_lib_acc']:.1%} | Inquiry={m['inquiry_pattern_acc']:.1%} "
            f"| TriNet={m['trinet_bicameral_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
