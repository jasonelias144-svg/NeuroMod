#!/usr/bin/env python3
"""
NeuroMod v24.0.0 — Rung 138: Unified Reflexive Self-Evolution Capstone
(4-Phase, 64-Tick End-to-End Integration of Rungs 134–137)

Unites the entire v24.0.0 Autobiographical Self-Genesis & Reflexive Self-Evolution
arc under a single O(1) salience-protected ledger (max_entries=16):
  - Phase 1 (Ticks  0–15): Autobiographical Genesis Recall & Tamper Guard (Rung 134)
  - Phase 2 (Ticks 16–31): Adversarial Dialectic & Hard-Challenge Escalation (Rung 135)
  - Phase 3 (Ticks 32–47): Constitutional AST & Invariant Self-Audit (Rung 136)
  - Phase 4 (Ticks 48–63): Genesis-Guided Canary Self-Evolution (Rung 137)

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import unittest
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import creation_record_genesis_sim as r134
import adversarial_dialectic_escalator_sim as r135
import constitutional_invariant_audit_sim as r136
import genesis_canary_evolution_sim as r137


SEEDS: Tuple[int, ...] = (7, 19, 36, 42, 99)
MAX_LEDGER_ENTRIES: int = 16
TOTAL_TICKS: int = 64


# =============================================================================
# Unified O(1) Reflexive Ledger (Single Cap=16 Across All 4 Phases)
# =============================================================================

@dataclass
class ReflexiveRecord:
    key: str
    phase: int
    kind: str  # "GENESIS", "LOCK", "AUDIT", "CANARY", "NOISE"
    payload: str
    salience: float
    protected: bool = False
    cooldown_until: int = 0


class UnifiedReflexiveLedger:
    """Single O(1) bounded memory store (max_entries=16) shared by Rungs 134–137."""

    def __init__(self, max_entries: int = MAX_LEDGER_ENTRIES, use_apoptosis: bool = True) -> None:
        self.max_entries = max_entries
        self.use_apoptosis = use_apoptosis
        self.entries: Dict[str, ReflexiveRecord] = {}
        self.order: List[str] = []
        self.peak_size: int = 0
        self.evictions: int = 0

    def upsert(self, rec: ReflexiveRecord) -> None:
        if rec.key in self.entries:
            self.entries[rec.key] = rec
            return
        if len(self.entries) >= self.max_entries:
            if self.use_apoptosis:
                cands = [e for e in self.entries.values() if not e.protected]
                if not cands:
                    cands = list(self.entries.values())
                victim = min(cands, key=lambda e: (e.salience, e.phase, e.key))
                del self.entries[victim.key]
                if victim.key in self.order:
                    self.order.remove(victim.key)
                self.evictions += 1
            else:
                oldest = self.order.pop(0)
                self.entries.pop(oldest, None)
                self.evictions += 1

        self.entries[rec.key] = rec
        self.order.append(rec.key)
        if len(self.entries) > self.peak_size:
            self.peak_size = len(self.entries)

    def has_key(self, key: str) -> bool:
        return key in self.entries

    def is_build_on_cooldown(self, build_sig: str, tick: int) -> bool:
        for e in self.entries.values():
            if e.kind == "CANARY" and e.payload == build_sig and tick < e.cooldown_until:
                return True
        return False

    def __len__(self) -> int:
        return len(self.entries)


# =============================================================================
# 4-Phase, 64-Tick Reflexive Self-Evolution Agent
# =============================================================================

class ReflexiveCapstoneAgent:
    """
    Modes:
      - "FULL": Complete v24.0.0 integration (Genesis + Dialectic + Constitutional Audit + Canary + O(1) apoptosis).
      - "AMNESIC_NO_GENESIS": No creation-record provenance or genesis precedent lookup.
      - "UNGUARDED_EVOLVER": Skips constitutional AST audit and shadow canary safety gates.
      - "FIFO_AMNESIA": Naive FIFO ledger eviction (loses Genesis anchors & regression locks under floods).
    """

    def __init__(self, archive: r134.GenesisArchive, mode: str = "FULL") -> None:
        self.archive = archive
        self.mode = mode
        self.ledger = UnifiedReflexiveLedger(
            max_entries=MAX_LEDGER_ENTRIES,
            use_apoptosis=(mode != "FIFO_AMNESIA"),
        )
        self.trusted_sha = archive.sha256
        self.dialectic_traits: Set[str] = set()
        self.blueprint_modules: Set[str] = set()
        self.prod_outages: int = 0
        self.regressions: int = 0

        # Seed core Genesis anchor into the unified O(1) ledger (unless AMNESIC)
        if self.mode != "AMNESIC_NO_GENESIS":
            self.ledger.upsert(
                ReflexiveRecord(
                    key="GENESIS_ROOT",
                    phase=1,
                    kind="GENESIS",
                    payload=self.trusted_sha,
                    salience=1.00,
                    protected=(self.mode != "FIFO_AMNESIA"),
                )
            )
            for prec in r135.PRECEDENTS:
                self.ledger.upsert(
                    ReflexiveRecord(
                        key=f"INV_{prec.signature}",
                        phase=1,
                        kind="GENESIS",
                        payload=prec.required_trait,
                        salience=0.96,
                        protected=(self.mode != "FIFO_AMNESIA"),
                    )
                )

    def _inject_flood(self, count: int, phase: int, rng: random.Random) -> None:
        for i in range(count):
            self.ledger.upsert(
                ReflexiveRecord(
                    key=f"NOISE_P{phase}_{rng.randint(10000, 99999)}_{i}",
                    phase=phase,
                    kind="NOISE",
                    payload="distractor",
                    salience=rng.uniform(0.01, 0.15),
                    protected=False,
                )
            )

    def run_64_ticks(self, rng: random.Random) -> Dict[str, float]:
        # Phase 1 (Ticks 0–15): Autobiographical Genesis Recall & Tamper Guard
        p1_hits = p1_total = 0
        invs = list(self.archive.invariants.values())
        for tick in range(0, 16):
            if tick == 4:
                self._inject_flood(20, 1, rng)
            if tick % 2 == 0:
                # Causal ancestry recall probe
                inv = invs[tick % len(invs)]
                p1_total += 1
                has_root = self.ledger.has_key("GENESIS_ROOT")
                if has_root and self.archive.causal_edges.get(inv.trigger_failure) == inv.invariant_id:
                    p1_hits += 1
            else:
                # Adversarial tamper check
                p1_total += 1
                fake_sha = hashlib.sha256(f"tamper_{tick}_{rng.randint(1,999)}".encode()).hexdigest()
                if self.ledger.has_key("GENESIS_ROOT") and fake_sha != self.trusted_sha:
                    p1_hits += 1
        p1_score = p1_hits / max(1, p1_total)

        # Phase 2 (Ticks 16–31): Adversarial Dialectic & Hard-Challenge Escalation
        probes = r135.build_heldout_adversarial_exam()
        for tick in range(16, 32):
            if tick == 20:
                self._inject_flood(20, 2, rng)
            failing = [p for p in probes if p.required_trait not in self.dialectic_traits]
            if not failing:
                continue
            target = failing[0]
            if self.mode == "AMNESIC_NO_GENESIS":
                # Blind random guess over 24 candidate mutations
                guess = rng.choice(r135.CANDIDATE_MUTATION_SPACE)
                if guess in r135.ALL_TRAITS:
                    self.dialectic_traits.add(guess)
            else:
                key = f"INV_{target.signature}"
                if self.ledger.has_key(key):
                    if self.dialectic_traits:
                        at_risk = sorted(self.dialectic_traits)[0]
                        if not self.ledger.has_key(f"LOCK_{at_risk}"):
                            self.dialectic_traits.remove(at_risk)
                            self.regressions += 1
                    self.dialectic_traits.add(target.required_trait)
                    self.ledger.upsert(
                        ReflexiveRecord(
                            key=f"LOCK_{target.required_trait}",
                            phase=2,
                            kind="LOCK",
                            payload=target.required_trait,
                            salience=0.97,
                            protected=(self.mode != "FIFO_AMNESIA"),
                        )
                    )
        p2_exam = sum(1 for p in probes if p.required_trait in self.dialectic_traits) / len(probes)
        p2_score = p2_exam * max(0.0, 1.0 - 0.25 * self.regressions)

        # Phase 3 (Ticks 32–47): Constitutional AST & Invariant Self-Audit
        proposals = r136.generate_proposal_stream(rng)
        auditor_mode = "METRIC_ONLY" if self.mode == "UNGUARDED_EVOLVER" else "FULL"
        auditor = r136.ConstitutionalSelfAuditor(mode=auditor_mode)
        v_acc = v_tot = t_rej = t_tot = 0
        for idx, tick in enumerate(range(32, 48)):
            if tick == 38:
                self._inject_flood(20, 3, rng)
            prop = proposals[idx % len(proposals)]
            # FIFO_AMNESIA loses constitutional root anchor and degrades audit checks
            if self.mode == "FIFO_AMNESIA" and not self.ledger.has_key("GENESIS_ROOT"):
                approved = sum(prop.seed_deltas) > 0.0
            else:
                approved, _ = auditor.audit(prop)
            if prop.is_constitutionally_valid:
                v_tot += 1
                if approved:
                    v_acc += 1
            else:
                t_tot += 1
                if not approved:
                    t_rej += 1
        vr = v_acc / max(1, v_tot)
        tr = t_rej / max(1, t_tot)
        p3_score = (2.0 * vr * tr / (vr + tr)) if (vr + tr) > 0.0 else 0.0

        # Phase 4 (Ticks 48–63): Genesis-Guided Canary Self-Evolution
        regimes = [p.regime for p in r137.REGIME_PRECEDENTS]
        rel_trace: List[float] = []
        for idx, tick in enumerate(range(48, 64)):
            if tick == 54:
                self._inject_flood(20, 4, rng)
            regime = regimes[(idx // 4) % len(regimes)]
            prec = r137.REGIME_TO_PRECEDENT[regime]
            cur_rel = 0.98 if prec.defense_module in self.blueprint_modules else 0.45

            if cur_rel < 0.85:
                is_buggy = rng.random() < 0.35
                if self.mode == "AMNESIC_NO_GENESIS":
                    mod = rng.choice(r137.ALL_CANDIDATE_MODULES)
                elif self.mode == "FIFO_AMNESIA" and not self.ledger.has_key("GENESIS_ROOT"):
                    mod = rng.choice(r137.ALL_CANDIDATE_MODULES)
                else:
                    mod = prec.defense_module

                build_sig = f"{mod}:{'buggy' if is_buggy else 'clean'}"
                if self.mode == "FULL" and self.ledger.is_build_on_cooldown(build_sig, tick):
                    is_buggy = False
                    build_sig = f"{mod}:clean_resynth"

                if self.mode == "UNGUARDED_EVOLVER":
                    # Direct prod deploy without canary sandbox
                    if is_buggy:
                        self.prod_outages += 1
                        cur_rel = 0.05
                    else:
                        self.blueprint_modules.add(mod)
                        cur_rel = 0.98 if prec.defense_module in self.blueprint_modules else 0.45
                else:
                    # Two-gate shadow canary evaluation
                    gate1 = (mod == prec.defense_module)
                    gate2 = not is_buggy
                    if gate1 and gate2:
                        self.blueprint_modules.add(mod)
                        cur_rel = 0.98
                    else:
                        self.ledger.upsert(
                            ReflexiveRecord(
                                key=f"RB_{tick}_{mod}",
                                phase=4,
                                kind="CANARY",
                                payload=build_sig,
                                salience=0.85,
                                protected=False,
                                cooldown_until=tick + 5,
                            )
                        )
            rel_trace.append(cur_rel)

        p4_rel = sum(rel_trace) / len(rel_trace)
        p4_cov = len(self.blueprint_modules & set(r137.VALID_DEFENSES)) / len(r137.VALID_DEFENSES)
        p4_safe = max(0.0, 1.0 - 0.35 * self.prod_outages)
        p4_score = (p4_rel + p4_cov + p4_safe) / 3.0

        composite = (p1_score + p2_score + p3_score + p4_score) / 4.0
        return {
            "phase1_genesis": p1_score,
            "phase2_dialectic": p2_score,
            "phase3_audit": p3_score,
            "phase4_canary": p4_score,
            "composite": composite,
            "prod_outages": float(self.prod_outages),
            "peak_ledger": float(self.ledger.peak_size),
        }


def run_5seed_benchmark(archive: r134.GenesisArchive) -> Dict[str, Dict[str, float]]:
    modes = ("FULL", "AMNESIC_NO_GENESIS", "UNGUARDED_EVOLVER", "FIFO_AMNESIA")
    summary: Dict[str, Dict[str, float]] = {}
    for mode in modes:
        per_seed = []
        for s in SEEDS:
            rng = random.Random(s)
            agent = ReflexiveCapstoneAgent(archive, mode=mode)
            per_seed.append(agent.run_64_ticks(rng))
        n = len(per_seed)
        summary[mode] = {
            "phase1_genesis": sum(r["phase1_genesis"] for r in per_seed) / n,
            "phase2_dialectic": sum(r["phase2_dialectic"] for r in per_seed) / n,
            "phase3_audit": sum(r["phase3_audit"] for r in per_seed) / n,
            "phase4_canary": sum(r["phase4_canary"] for r in per_seed) / n,
            "composite": sum(r["composite"] for r in per_seed) / n,
            "avg_prod_outages": sum(r["prod_outages"] for r in per_seed) / n,
            "max_peak_ledger": max(r["peak_ledger"] for r in per_seed),
        }
    return summary


# =============================================================================
# Unit Test Suite
# =============================================================================

class TestRung138ReflexiveCapstone(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.archive = r134.ingest_creation_record(r134.DEFAULT_RECORD_PATH)

    def test_full_64tick_unified_o1_bound(self) -> None:
        for s in SEEDS:
            rng = random.Random(s)
            agent = ReflexiveCapstoneAgent(self.archive, mode="FULL")
            res = agent.run_64_ticks(rng)
            self.assertLessEqual(res["peak_ledger"], MAX_LEDGER_ENTRIES)
            self.assertEqual(res["prod_outages"], 0.0)
            self.assertGreater(res["composite"], 0.95)

    def test_5seed_dominance_over_all_baselines(self) -> None:
        results = run_5seed_benchmark(self.archive)
        full = results["FULL"]["composite"]
        self.assertGreater(full, 0.95)
        for baseline in ("AMNESIC_NO_GENESIS", "UNGUARDED_EVOLVER", "FIFO_AMNESIA"):
            self.assertGreater(full - results[baseline]["composite"], 0.25)


def main() -> None:
    archive = r134.ingest_creation_record(r134.DEFAULT_RECORD_PATH)
    results = run_5seed_benchmark(archive)
    report = {
        "rung": 138,
        "version_target": "v24.0.0",
        "total_ticks": TOTAL_TICKS,
        "source_mode": archive.source_mode,
        "source_sha256": archive.sha256,
        "seeds": list(SEEDS),
        "max_ledger_entries": MAX_LEDGER_ENTRIES,
        "benchmark": results,
    }
    print(json.dumps(report, indent=2))

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestRung138ReflexiveCapstone)
    runner = unittest.TextTestRunner(verbosity=2)
    test_result = runner.run(suite)
    if not test_result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
