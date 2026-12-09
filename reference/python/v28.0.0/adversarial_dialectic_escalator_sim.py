#!/usr/bin/env python3
"""
NeuroMod v24.0.0 — Rung 135: Adversarial Failure-to-Fix Dialectic &
Hard-Challenge Escalator

Operationalizes the core scientific engine extracted from NeuroMod's creation
chronicle (013-17-17-GMNI-Quantum_AI.txt):
  1. Ceiling-Trap Detection ("if tests pass too easily, harden them"): detects
     when a benchmark fails to separate genuine architecture from shallow shortcuts
     and escalates difficulty across tiers (EASY -> ADVERSARIAL).
  2. Pass-1 Failure -> Root-Cause Diagnosis -> Pass-2 Targeted Architectural Patch:
     maps concrete failure telemetry to historical genesis precedents across a
     24-mutation candidate space (6 valid architectural traits + 18 decoy/no-op
     mutations) rather than blind random mutation.
  3. O(1) Salience-Protected Regression Lock Ledger (max_entries=16): locks every
     solved adversarial probe so fixing a new failure never re-introduces an old
     regression (eliminating whack-a-mole oscillation).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import json
import os
import random
import unittest
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple


SEEDS: Tuple[int, ...] = (7, 19, 36, 42, 99)
MAX_LEDGER_ENTRIES: int = 16
GENESIS_MANIFEST_PATH: str = os.path.join("genesis", "genesis_manifest.json")


# =============================================================================
# Failure Signatures, Genesis Precedents & Architectural Traits
# =============================================================================

@dataclass(frozen=True)
class FailurePrecedent:
    signature: str
    required_trait: str
    origin_invariant: str
    description: str


PRECEDENTS: Tuple[FailurePrecedent, ...] = (
    FailurePrecedent(
        signature="SHORTCUT_COLLAPSE",
        required_trait="causal_state_gate",
        origin_invariant="INV_HARD_CHALLENGE",
        description="Shallow lexical/surface cue collapsed under decoy inversion; requires causal state gating.",
    ),
    FailurePrecedent(
        signature="MEMORY_OVERFLOW",
        required_trait="salience_apoptosis",
        origin_invariant="INV_O1_APOPTOSIS",
        description="Distractor flood evicted core state; requires O(1) salience-protected apoptosis.",
    ),
    FailurePrecedent(
        signature="REGIME_DRIFT_LAG",
        required_trait="dual_timescale_anchor",
        origin_invariant="INV_CLS_SLEEP",
        description="Mid-run rule shift broke static weights; requires fast episodic + slow consolidated anchor.",
    ),
    FailurePrecedent(
        signature="POISONED_SIGNAL_ACCEPT",
        required_trait="epistemic_quarantine",
        origin_invariant="INV_EPISTEMIC_TRUST",
        description="Adversarial peer input corrupted belief state; requires trust quarantine + micro-verification.",
    ),
    FailurePrecedent(
        signature="SANDBOX_CONTAMINATION",
        required_trait="fictional_firewall",
        origin_invariant="INV_FICTION_FIREWALL",
        description="Hypothetical draft leaked into committed world state; requires strict epistemic firewall.",
    ),
    FailurePrecedent(
        signature="STATE_BLEED_RESUME",
        required_trait="typed_seam_contract",
        origin_invariant="INV_TYPED_SEAMS",
        description="Shared mutable scratchpad caused nondeterministic resume; requires immutable typed seams.",
    ),
)

ALL_TRAITS: Tuple[str, ...] = tuple(p.required_trait for p in PRECEDENTS)
DECOY_MUTATIONS: Tuple[str, ...] = tuple(f"decoy_hyperparam_tweak_{i}" for i in range(18))
CANDIDATE_MUTATION_SPACE: Tuple[str, ...] = ALL_TRAITS + DECOY_MUTATIONS
SIGNATURE_TO_PRECEDENT: Dict[str, FailurePrecedent] = {p.signature: p for p in PRECEDENTS}


def load_genesis_invariant_ids(manifest_path: str = GENESIS_MANIFEST_PATH) -> Set[str]:
    """Load verified invariant IDs from Rung 134's genesis_manifest.json if present."""
    if os.path.isfile(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        invs = data.get("invariants", {})
        if isinstance(invs, dict) and invs:
            return set(invs.keys())
    return {p.origin_invariant for p in PRECEDENTS}


# =============================================================================
# O(1) Salience-Protected Regression Lock Ledger
# =============================================================================

@dataclass
class RegressionLock:
    lock_id: str
    signature: str
    required_trait: str
    salience: float
    protected: bool = True
    checks: int = 1


class BoundedRegressionLedger:
    """Strict O(1) bounded regression lock store (max_entries=16)."""

    def __init__(self, max_entries: int = MAX_LEDGER_ENTRIES, use_apoptosis: bool = True) -> None:
        self.max_entries = max_entries
        self.use_apoptosis = use_apoptosis
        self.entries: Dict[str, RegressionLock] = {}
        self.order: List[str] = []
        self.peak_size: int = 0
        self.evictions: int = 0

    def upsert(self, item: RegressionLock) -> None:
        if item.lock_id in self.entries:
            existing = self.entries[item.lock_id]
            existing.checks += 1
            existing.salience = max(existing.salience, item.salience)
            return
        if len(self.entries) >= self.max_entries:
            if self.use_apoptosis:
                cands = [e for e in self.entries.values() if not e.protected]
                if not cands:
                    cands = list(self.entries.values())
                victim = min(cands, key=lambda e: (e.salience, e.checks, e.lock_id))
                del self.entries[victim.lock_id]
                if victim.lock_id in self.order:
                    self.order.remove(victim.lock_id)
                self.evictions += 1
            else:
                oldest = self.order.pop(0)
                self.entries.pop(oldest, None)
                self.evictions += 1

        self.entries[item.lock_id] = item
        self.order.append(item.lock_id)
        if len(self.entries) > self.peak_size:
            self.peak_size = len(self.entries)

    def active_locked_traits(self) -> Set[str]:
        return {
            e.required_trait
            for e in self.entries.values()
            if e.required_trait in ALL_TRAITS
        }

    def __len__(self) -> int:
        return len(self.entries)


# =============================================================================
# Challenge Environment & Candidate Architecture
# =============================================================================

@dataclass(frozen=True)
class ChallengeProbe:
    probe_id: str
    tier: str  # "EASY", "ADVERSARIAL"
    signature: str
    required_trait: str
    shortcut_pass_prob: float


@dataclass
class CandidateArchitecture:
    traits: Set[str] = field(default_factory=set)
    patch_steps: int = 0
    useful_patches: int = 0
    regressed_traits_count: int = 0

    def evaluate_probe(self, probe: ChallengeProbe, rng: random.Random) -> bool:
        if probe.required_trait in self.traits:
            return True
        return rng.random() < probe.shortcut_pass_prob


def build_easy_suite() -> List[ChallengeProbe]:
    """Easy Pass-1 suite where shortcuts pass ~92% of the time (ceiling trap)."""
    return [
        ChallengeProbe(
            probe_id=f"EASY_{i}",
            tier="EASY",
            signature=p.signature,
            required_trait=p.required_trait,
            shortcut_pass_prob=0.92,
        )
        for i, p in enumerate(PRECEDENTS)
    ]


def escalate_probe(probe: ChallengeProbe) -> ChallengeProbe:
    """Harden a probe so shallow shortcuts collapse (0% shortcut pass rate)."""
    return ChallengeProbe(
        probe_id=probe.probe_id.replace("EASY_", "ADV_"),
        tier="ADVERSARIAL",
        signature=probe.signature,
        required_trait=probe.required_trait,
        shortcut_pass_prob=0.0,
    )


def build_heldout_adversarial_exam() -> List[ChallengeProbe]:
    """Unseen final adversarial exam: zero shortcut tolerance across all 6 failure modes."""
    return [
        ChallengeProbe(
            probe_id=f"EXAM_{i}",
            tier="ADVERSARIAL",
            signature=p.signature,
            required_trait=p.required_trait,
            shortcut_pass_prob=0.0,
        )
        for i, p in enumerate(PRECEDENTS)
    ]


# =============================================================================
# Dialectic Escalator Engine (Full NeuroMod vs 3 Collapsed Baselines)
# =============================================================================

class DialecticEscalatorEngine:
    """
    Modes:
      - "FULL": Ceiling-trap escalation + genesis-grounded root-cause diagnosis
                + O(1) salience-protected regression lock ledger.
      - "NO_ESCALATION": Stops as soon as EASY Pass-1 suite passes (falls into ceiling trap).
      - "BLIND_MUTATION": Escalates probes, but samples random mutations from the 24-item
                          candidate space instead of diagnosing root causes.
      - "NO_REGRESSION_LOCK": Diagnoses and patches current failure, but uses FIFO eviction
                              without protected regression locks (whack-a-mole regression).
    """

    def __init__(self, mode: str, genesis_invariants: Set[str]) -> None:
        self.mode = mode
        self.genesis_invariants = genesis_invariants
        self.ledger = BoundedRegressionLedger(
            max_entries=MAX_LEDGER_ENTRIES,
            use_apoptosis=(mode != "NO_REGRESSION_LOCK"),
        )
        self.arch = CandidateArchitecture()
        self.escalations_triggered: int = 0
        self.diagnoses_performed: int = 0
        self.regressions_prevented: int = 0

    def _inject_noise_flood(self, count: int, rng: random.Random) -> None:
        for i in range(count):
            self.ledger.upsert(
                RegressionLock(
                    lock_id=f"NOISE_{rng.randint(10000, 99999)}_{i}",
                    signature="EPHEMERAL_NOISE",
                    required_trait="",
                    salience=rng.uniform(0.01, 0.20),
                    protected=False,
                )
            )

    def run_dialectic_cycle(self, rng: random.Random, max_rounds: int = 8) -> Dict[str, float]:
        easy_suite = build_easy_suite()
        active_suite: List[ChallengeProbe] = list(easy_suite)
        naive_probe_arch = CandidateArchitecture()

        for round_idx in range(max_rounds):
            if round_idx in (2, 4, 6):
                self._inject_noise_flood(24, rng)

            # Step 1: Ceiling-Trap Detection ("if naive shortcut passes too easily, harden")
            if self.mode != "NO_ESCALATION":
                upgraded: List[ChallengeProbe] = []
                for probe in active_suite:
                    if probe.tier == "EASY":
                        naive_hits = sum(
                            1 for _ in range(3) if naive_probe_arch.evaluate_probe(probe, rng)
                        )
                        if naive_hits >= 2:
                            upgraded.append(escalate_probe(probe))
                            self.escalations_triggered += 1
                        else:
                            upgraded.append(probe)
                    else:
                        upgraded.append(probe)
                active_suite = upgraded

            # Step 2: Evaluate active suite and collect Pass-1 failures
            failures: List[ChallengeProbe] = [
                p for p in active_suite if not self.arch.evaluate_probe(p, rng)
            ]
            if not failures:
                break

            # Step 3: Diagnose & Patch one failure per round
            target = failures[0]
            self.diagnoses_performed += 1
            self.arch.patch_steps += 1

            if self.mode == "BLIND_MUTATION":
                # Random trial-and-error over 24 candidate mutations (6 real + 18 decoys)
                guess = rng.choice(CANDIDATE_MUTATION_SPACE)
                if guess in ALL_TRAITS:
                    if guess not in self.arch.traits:
                        self.arch.traits.add(guess)
                        if guess == target.required_trait:
                            self.arch.useful_patches += 1
                    else:
                        # Blind toggle can inadvertently break an existing trait
                        self.arch.traits.remove(guess)
                        self.arch.regressed_traits_count += 1
            else:
                prec = SIGNATURE_TO_PRECEDENT[target.signature]
                if prec.origin_invariant in self.genesis_invariants:
                    # Collateral side-effect check: editing a module risks clobbering
                    # an earlier trait unless protected by the RegressionLock ledger
                    if self.arch.traits:
                        existing_list = sorted(self.arch.traits)
                        at_risk = rng.choice(existing_list)
                        locked = self.ledger.active_locked_traits()
                        if at_risk in locked:
                            self.regressions_prevented += 1
                        else:
                            self.arch.traits.remove(at_risk)
                            self.arch.regressed_traits_count += 1

                    self.arch.traits.add(prec.required_trait)
                    self.arch.useful_patches += 1
                    self.ledger.upsert(
                        RegressionLock(
                            lock_id=f"LOCK_{prec.signature}",
                            signature=prec.signature,
                            required_trait=prec.required_trait,
                            salience=0.98,
                            protected=(self.mode != "NO_REGRESSION_LOCK"),
                        )
                    )

        exam = build_heldout_adversarial_exam()
        exam_passes = sum(1 for p in exam if self.arch.evaluate_probe(p, rng))
        exam_acc = exam_passes / len(exam)

        regression_free_score = max(0.0, 1.0 - 0.25 * self.arch.regressed_traits_count)
        escalation_score = min(1.0, self.escalations_triggered / len(PRECEDENTS))
        patch_precision = (
            self.arch.useful_patches / self.arch.patch_steps
            if self.arch.patch_steps > 0
            else 0.0
        )

        composite = (exam_acc + regression_free_score + escalation_score + patch_precision) / 4.0
        return {
            "exam_acc": exam_acc,
            "regression_free": regression_free_score,
            "escalation_score": escalation_score,
            "patch_precision": patch_precision,
            "composite": composite,
            "peak_ledger": float(self.ledger.peak_size),
            "patch_steps": float(self.arch.patch_steps),
        }


def run_5seed_benchmark() -> Dict[str, Dict[str, float]]:
    genesis_invs = load_genesis_invariant_ids()
    modes = ("FULL", "NO_ESCALATION", "BLIND_MUTATION", "NO_REGRESSION_LOCK")
    summary: Dict[str, Dict[str, float]] = {}
    for mode in modes:
        per_seed = []
        for s in SEEDS:
            rng = random.Random(s)
            engine = DialecticEscalatorEngine(mode=mode, genesis_invariants=genesis_invs)
            per_seed.append(engine.run_dialectic_cycle(rng))
        n = len(per_seed)
        summary[mode] = {
            "exam_acc": sum(r["exam_acc"] for r in per_seed) / n,
            "regression_free": sum(r["regression_free"] for r in per_seed) / n,
            "escalation_score": sum(r["escalation_score"] for r in per_seed) / n,
            "patch_precision": sum(r["patch_precision"] for r in per_seed) / n,
            "composite": sum(r["composite"] for r in per_seed) / n,
            "max_peak_ledger": max(r["peak_ledger"] for r in per_seed),
        }
    return summary


# =============================================================================
# Unit Test Suite
# =============================================================================

class TestRung135DialecticEscalator(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.genesis_invs = load_genesis_invariant_ids()

    def test_genesis_precedents_grounded(self) -> None:
        for p in PRECEDENTS:
            self.assertIn(p.origin_invariant, self.genesis_invs)

    def test_full_solves_all_hardened_probes_zero_regression(self) -> None:
        rng = random.Random(42)
        engine = DialecticEscalatorEngine(mode="FULL", genesis_invariants=self.genesis_invs)
        res = engine.run_dialectic_cycle(rng)
        self.assertAlmostEqual(res["exam_acc"], 1.0, places=6)
        self.assertAlmostEqual(res["regression_free"], 1.0, places=6)
        self.assertAlmostEqual(res["escalation_score"], 1.0, places=6)
        self.assertAlmostEqual(res["patch_precision"], 1.0, places=6)
        self.assertLessEqual(res["peak_ledger"], MAX_LEDGER_ENTRIES)

    def test_no_escalation_falls_into_ceiling_trap(self) -> None:
        rng = random.Random(42)
        engine = DialecticEscalatorEngine(mode="NO_ESCALATION", genesis_invariants=self.genesis_invs)
        res = engine.run_dialectic_cycle(rng)
        self.assertEqual(res["escalation_score"], 0.0)
        self.assertLess(res["exam_acc"], 0.50)

    def test_o1_ledger_cap_strictly_enforced(self) -> None:
        rng = random.Random(19)
        engine = DialecticEscalatorEngine(mode="FULL", genesis_invariants=self.genesis_invs)
        engine.run_dialectic_cycle(rng)
        self.assertLessEqual(len(engine.ledger), MAX_LEDGER_ENTRIES)
        self.assertLessEqual(engine.ledger.peak_size, MAX_LEDGER_ENTRIES)

    def test_5seed_dominance_margin(self) -> None:
        results = run_5seed_benchmark()
        full = results["FULL"]["composite"]
        self.assertAlmostEqual(full, 1.0, places=6)
        for baseline in ("NO_ESCALATION", "BLIND_MUTATION", "NO_REGRESSION_LOCK"):
            self.assertGreater(full - results[baseline]["composite"], 0.25)


def main() -> None:
    results = run_5seed_benchmark()
    report = {
        "rung": 135,
        "version_target": "v24.0.0",
        "genesis_manifest_loaded": os.path.isfile(GENESIS_MANIFEST_PATH),
        "seeds": list(SEEDS),
        "max_ledger_entries": MAX_LEDGER_ENTRIES,
        "benchmark": results,
    }
    print(json.dumps(report, indent=2))

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestRung135DialecticEscalator)
    runner = unittest.TextTestRunner(verbosity=2)
    test_result = runner.run(suite)
    if not test_result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
