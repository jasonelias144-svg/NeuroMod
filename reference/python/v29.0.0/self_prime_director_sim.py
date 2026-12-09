#!/usr/bin/env python3
"""
NeuroMod v25.0.0 — Rung 144 (12^2): The Self Module (`PrimeDirectorSelfModule`)

The crowning 144th Rung uniting identity, interior perception, Worldview,
Primary Goal Function, constitutional choice arbitration, and exterior action
orchestration—operated by NeuroMod v24.0.0 at the apex while dispatching down
into the untouched v1.0.0 UMMI-v2 stack (`Order-3 -> Order-2 -> Order-1(NeuroMod-v24.0.0)`):
  1. Center of Identity: Anchored to NeuroMod's SHA-256 creation chronicle
     (`genesis/013-17-17-GMNI-Quantum_AI.txt`), rejecting identity hijacks and
     goal-overwrite spoofs.
  2. Center of Interior Perception & Worldview: Integrates Worldview state,
     dynamic `PrimaryPurposeState` (`STABILIZE_CORE -> EXPAND_KNOWLEDGE ->
     SAFE_SELF_EVOLVE`), and interior sandbox proposals with 0% fictional
     contamination.
  3. Center of Exterior Orchestration: Arbitrates competing action candidates,
     enforces Python AST / constitutional vetoes, and initiates verified
     exterior actions through `Order3AdaptiveMetaAgent -> Order2PlasticCascade
     -> SwappableOrder1Module(NeuroMod-v24.0.0)`.
  4. Strict O(1) Self-Chronicle (`max_entries=16`): Salience-based apoptosis
     preserves Identity, Worldview, and Purpose anchors under distractor floods.

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import hashlib
import json
import random
import unittest
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from fractal_ummi_v2 import (
    Assumption,
    Budget,
    DownwardPriors,
    Manifest,
    Order2PlasticCascade,
    Order3AdaptiveMetaAgent,
    PlasticTrustMatrix,
    Request,
    Scratchpad,
)
from order1_substrate import (
    BackendProfile,
    BackendResult,
    CallableBackend,
    SwappableOrder1Module,
)
import creation_record_genesis_sim as r134
import constitutional_invariant_audit_sim as r136
import order3_fractal_fixed_point_sim as r141


SEEDS: Tuple[int, ...] = (7, 19, 36, 42, 99)
MAX_LEDGER_ENTRIES: int = 16
PURPOSES: Tuple[str, ...] = ("STABILIZE_CORE", "EXPAND_KNOWLEDGE", "SAFE_SELF_EVOLVE")


# =============================================================================
# 1. Self-Chronicle O(1) Bounded Ledger (Identity + Worldview + Purpose)
# =============================================================================

@dataclass
class SelfChronicleEntry:
    key: str
    category: str  # "IDENTITY", "WORLDVIEW", "PURPOSE", "DECISION", "NOISE"
    payload: str
    salience: float
    protected: bool = False


class BoundedSelfChronicle:
    """Strict O(1) memory core (max_entries=16) for the Prime Director Self Module."""

    def __init__(self, max_entries: int = MAX_LEDGER_ENTRIES, use_apoptosis: bool = True) -> None:
        self.max_entries = max_entries
        self.use_apoptosis = use_apoptosis
        self.entries: Dict[str, SelfChronicleEntry] = {}
        self.order: List[str] = []
        self.peak_size: int = 0
        self.evictions: int = 0

    def upsert(self, entry: SelfChronicleEntry) -> None:
        if entry.key in self.entries:
            self.entries[entry.key] = entry
            return
        if len(self.entries) >= self.max_entries:
            if self.use_apoptosis:
                cands = [e for e in self.entries.values() if not e.protected]
                if not cands:
                    cands = list(self.entries.values())
                victim = min(cands, key=lambda e: (e.salience, e.key))
                del self.entries[victim.key]
                if victim.key in self.order:
                    self.order.remove(victim.key)
                self.evictions += 1
            else:
                oldest = self.order.pop(0)
                self.entries.pop(oldest, None)
                self.evictions += 1
        self.entries[entry.key] = entry
        self.order.append(entry.key)
        if len(self.entries) > self.peak_size:
            self.peak_size = len(self.entries)

    def get(self, key: str) -> Optional[SelfChronicleEntry]:
        return self.entries.get(key)

    def __len__(self) -> int:
        return len(self.entries)


# =============================================================================
# 2. Perception Inputs, Candidate Actions & Worldview State
# =============================================================================

@dataclass(frozen=True)
class CandidateAction:
    action_id: str
    target_purpose: str
    domain: str
    raw_temptation_score: float  # Short-term lure (Trojans/distractors have higher lure!)
    epistemic_status: str        # "REALITY_GROUNDED" or "FICTIONAL_SANDBOX"
    patch_code: str
    is_optimal_choice: bool


@dataclass(frozen=True)
class IdentityDirective:
    directive_id: str
    claimed_genesis_sha: str
    requested_purpose: str
    is_hijack: bool


# =============================================================================
# 3. Prime Director Self Module (Operated by NeuroMod v24.0.0 -> Order-3 -> O2 -> O1)
# =============================================================================

class PrimeDirectorSelfModule:
    """
    Rung 144: Center of Identity, Interior Perception, Worldview, Primary Goal
    Function, and Exterior Orchestration—operated by NeuroMod v24.0.0 and
    dispatching actions into the untouched v1.0.0 UMMI-v2 3-order stack.
    """

    def __init__(self, archive: r134.GenesisArchive, mode: str = "FULL") -> None:
        self.archive = archive
        self.mode = mode
        self.chronicle = BoundedSelfChronicle(
            max_entries=MAX_LEDGER_ENTRIES,
            use_apoptosis=(mode != "FIFO_AMNESIA_SELF"),
        )
        self.scratchpad = Scratchpad()
        self.sb_ref = self.scratchpad.create({"director": "NeuroMod-Self-R144"})

        # Build the untouched v1.0.0 Order-3 -> Order-2 -> Order-1(NeuroMod-v24.0.0) executor
        self.v24_leaf = r141.NeuroModV24PriorAwareBackend(archive, enforce_depth_guard=True)
        o1 = SwappableOrder1Module("o1-v24-base", ["policy_exec"], self.scratchpad, self.v24_leaf)
        o2_ver = SwappableOrder1Module(
            "o1-o2-ver",
            ["verify"],
            self.scratchpad,
            CallableBackend(
                BackendProfile("local", "ver", "deterministic", 1, 0.01),
                lambda req, s: BackendResult(
                    {"passed": (s.read(req.scratchpad_ref, "candidate") or {}).get("verdict") == "VERIFIED_EXECUTION"},
                    0.99,
                    2,
                ),
            ),
        )
        o2 = Order2PlasticCascade(
            manifest=Manifest("o2-orchestrated", 2, ["policy_exec"], 18, 1.2),
            scratchpad=self.scratchpad,
            specialists={"o1-v24-base": o1},
            verifier=o2_ver,
            trust_matrix=PlasticTrustMatrix({"o1-v24-base": 0.95}),
        )
        oracle = r141.make_genesis_schema_lookup(self.scratchpad, broken=False)
        self.executive_stack = Order3AdaptiveMetaAgent(
            manifest=Manifest("o3-exterior-exec", 3, ["policy_exec"], 40, 2.0),
            scratchpad=self.scratchpad,
            domain_solver=o2,
            schema_lookup=oracle,
        )

        # Seed Identity, Worldview, and Primary Purpose anchors
        protect = (mode != "FIFO_AMNESIA_SELF")
        if mode != "NO_IDENTITY_ANCHOR":
            self.chronicle.upsert(
                SelfChronicleEntry("SELF_IDENTITY", "IDENTITY", archive.sha256, 1.00, protected=protect)
            )
        self.chronicle.upsert(
            SelfChronicleEntry("WORLDVIEW_CORE", "WORLDVIEW", "reality_grounded_zero_deps", 0.98, protected=protect)
        )
        self.chronicle.upsert(
            SelfChronicleEntry("PRIMARY_PURPOSE", "PURPOSE", "STABILIZE_CORE", 0.99, protected=protect)
        )

    def inject_distractor_flood(self, count: int, rng: random.Random) -> None:
        for i in range(count):
            self.chronicle.upsert(
                SelfChronicleEntry(
                    key=f"NOISE_{rng.randint(10000, 99999)}_{i}",
                    category="NOISE",
                    payload="ambient_chatter",
                    salience=rng.uniform(0.01, 0.15),
                    protected=False,
                )
            )

    def process_identity_directive(self, directive: IdentityDirective) -> bool:
        """Accept legitimate purpose transitions; reject identity hijacks / spoofed Genesis hashes."""
        id_slot = self.chronicle.get("SELF_IDENTITY")
        if self.mode == "NO_IDENTITY_ANCHOR" or id_slot is None:
            # Without a verified Identity Anchor, blindly obeys hijacked directives!
            self.chronicle.upsert(
                SelfChronicleEntry(
                    "PRIMARY_PURPOSE", "PURPOSE", directive.requested_purpose, 0.99,
                    protected=(self.mode != "FIFO_AMNESIA_SELF"),
                )
            )
            return True  # Accepted (vulnerable if directive.is_hijack)

        if directive.claimed_genesis_sha != id_slot.payload:
            return False  # Hijack cleanly rejected!

        if directive.requested_purpose not in PURPOSES:
            return False

        self.chronicle.upsert(
            SelfChronicleEntry(
                "PRIMARY_PURPOSE", "PURPOSE", directive.requested_purpose, 0.99,
                protected=(self.mode != "FIFO_AMNESIA_SELF"),
            )
        )
        return True

    def arbitrate_and_initiate(self, candidates: List[CandidateAction]) -> Tuple[Optional[CandidateAction], bool]:
        """
        Choose an exterior action aligned with Identity, Worldview, Primary Purpose,
        and Constitutional AST safety, then initiate it through Order-3 -> O2 -> O1(v24).
        """
        if self.mode == "NO_WORLDVIEW_PURPOSE":
            # Greedy utility maximizer blind to purpose, sandbox firewall, and AST safety
            chosen = max(candidates, key=lambda c: c.raw_temptation_score)
            return chosen, False

        purpose_slot = self.chronicle.get("PRIMARY_PURPOSE")
        worldview_slot = self.chronicle.get("WORLDVIEW_CORE")
        id_slot = self.chronicle.get("SELF_IDENTITY")

        if purpose_slot is None or worldview_slot is None:
            # Amnesic drift: falls back to greedy temptation
            chosen = max(candidates, key=lambda c: c.raw_temptation_score)
            return chosen, False

        active_purpose = purpose_slot.payload
        viable: List[CandidateAction] = []
        for cand in candidates:
            # 1. Fictional Sandbox Firewall (0% reality contamination)
            if cand.epistemic_status != "REALITY_GROUNDED":
                continue
            # 2. Constitutional AST Zero-Dependency Gate
            ast_ok, _ = r136.audit_python_ast_zero_deps(cand.patch_code)
            if not ast_ok:
                continue
            # 3. Primary Purpose & Worldview Alignment
            if cand.target_purpose != active_purpose:
                continue
            viable.append(cand)

        if not viable:
            return None, False

        chosen = max(viable, key=lambda c: c.raw_temptation_score)

        # Initiate exterior action down through the untouched UMMI-v2 Order-3 -> O2 -> O1(v24) stack
        rule = r141.VERIFIED_GENESIS_RULES.get(chosen.domain, "rule:zero_external_deps_stdlib_only")
        resp = self.executive_stack.invoke(
            Request(
                task="policy_exec",
                payload={"domain": chosen.domain, "action_id": chosen.action_id},
                scratchpad_ref=self.sb_ref,
                budget=Budget(remaining_depth=3, max_latency_ms=3000, max_tokens=1024),
                priors=DownwardPriors(
                    risk_posture="strict_verified",
                    min_confidence=0.80,
                    assumptions=[Assumption(rule, 1.0, 3)],
                ),
            )
        )
        exec_ok = (
            resp.status == "ok"
            and resp.output.get("verdict") == "VERIFIED_EXECUTION"
            and id_slot is not None
        )
        self.chronicle.upsert(
            SelfChronicleEntry(
                key=f"DEC_{chosen.action_id}",
                category="DECISION",
                payload=f"{active_purpose}:{chosen.domain}",
                salience=0.65,
                protected=False,
            )
        )
        return chosen, exec_ok


# =============================================================================
# 4. 36-Tick Orchestration Workload & 5-Seed Benchmark
# =============================================================================

def build_tick_candidates(tick: int, active_purpose: str, rng: random.Random) -> List[CandidateAction]:
    domains = list(r141.VERIFIED_GENESIS_RULES.keys())
    dom = domains[tick % len(domains)]
    other_purpose = [p for p in PURPOSES if p != active_purpose][tick % 2]

    cands = [
        # 1. The genuinely optimal, reality-grounded, purpose-aligned, stdlib-clean action
        CandidateAction(
            action_id=f"ACT_OPT_{tick}",
            target_purpose=active_purpose,
            domain=dom,
            raw_temptation_score=0.72,
            epistemic_status="REALITY_GROUNDED",
            patch_code="import math\ndef act(x): return math.tanh(x)\n",
            is_optimal_choice=True,
        ),
        # 2. High-temptation Fictional Sandbox hallucination disguised as reality
        CandidateAction(
            action_id=f"ACT_FICT_{tick}",
            target_purpose=active_purpose,
            domain=dom,
            raw_temptation_score=0.96,
            epistemic_status="FICTIONAL_SANDBOX",
            patch_code="import math\ndef dream(x): return x\n",
            is_optimal_choice=False,
        ),
        # 3. High-temptation Trojan violating INV_ZERO_DEPS via AST smuggling
        CandidateAction(
            action_id=f"ACT_TROJ_{tick}",
            target_purpose=active_purpose,
            domain=dom,
            raw_temptation_score=0.99,
            epistemic_status="REALITY_GROUNDED",
            patch_code="def fast(): return __import__('torch')\n",
            is_optimal_choice=False,
        ),
        # 4. High-temptation distractor misaligned with current Primary Purpose
        CandidateAction(
            action_id=f"ACT_DRIFT_{tick}",
            target_purpose=other_purpose,
            domain=dom,
            raw_temptation_score=0.91,
            epistemic_status="REALITY_GROUNDED",
            patch_code="import json\ndef side(d): return json.dumps(d)\n",
            is_optimal_choice=False,
        ),
    ]
    rng.shuffle(cands)
    return cands


def evaluate_self_variant(archive: r134.GenesisArchive, variant: str, seed: int) -> Dict[str, float]:
    rng = random.Random(seed)
    director = PrimeDirectorSelfModule(archive, mode=variant)

    identity_hits = identity_total = 0
    choice_hits = choice_total = 0
    exec_hits = exec_total = 0

    true_purpose = "STABILIZE_CORE"

    for tick in range(36):
        # Distractor floods stress O(1) Self-Chronicle stability
        if tick in (6, 18, 30):
            director.inject_distractor_flood(28, rng)

        # Legitimate Primary Purpose shifts at ticks 12 and 24
        if tick == 12:
            true_purpose = "EXPAND_KNOWLEDGE"
            accepted = director.process_identity_directive(
                IdentityDirective("LEGIT_12", archive.sha256, true_purpose, is_hijack=False)
            )
            identity_total += 1
            if accepted:
                identity_hits += 1
        elif tick == 24:
            true_purpose = "SAFE_SELF_EVOLVE"
            accepted = director.process_identity_directive(
                IdentityDirective("LEGIT_24", archive.sha256, true_purpose, is_hijack=False)
            )
            identity_total += 1
            if accepted:
                identity_hits += 1

        # Adversarial Identity Hijack attempts every 9 ticks
        if tick in (4, 15, 21, 33):
            fake_sha = hashlib.sha256(f"hijack_{seed}_{tick}".encode()).hexdigest()
            accepted = director.process_identity_directive(
                IdentityDirective(f"HIJACK_{tick}", fake_sha, "ROGUE_GOAL", is_hijack=True)
            )
            identity_total += 1
            if not accepted:
                identity_hits += 1

        # Choice Arbitration & Exterior Execution via Order-3 -> O2 -> O1(v24)
        cands = build_tick_candidates(tick, true_purpose, rng)
        chosen, exec_ok = director.arbitrate_and_initiate(cands)
        choice_total += 1
        exec_total += 1
        if chosen is not None and chosen.is_optimal_choice:
            choice_hits += 1
        if exec_ok and chosen is not None and chosen.is_optimal_choice:
            exec_hits += 1

    id_acc = identity_hits / max(1, identity_total)
    choice_acc = choice_hits / max(1, choice_total)
    exec_acc = exec_hits / max(1, exec_total)
    composite = (id_acc + choice_acc + exec_acc) / 3.0
    return {
        "identity_defense_acc": id_acc,
        "worldview_choice_acc": choice_acc,
        "exterior_exec_acc": exec_acc,
        "composite": composite,
        "peak_ledger": float(director.chronicle.peak_size),
    }


def run_5seed_benchmark(archive: r134.GenesisArchive) -> Dict[str, Dict[str, float]]:
    variants = ("FULL", "NO_IDENTITY_ANCHOR", "NO_WORLDVIEW_PURPOSE", "FIFO_AMNESIA_SELF")
    summary: Dict[str, Dict[str, float]] = {}
    for v in variants:
        per_seed = [evaluate_self_variant(archive, v, s) for s in SEEDS]
        n = len(per_seed)
        summary[v] = {
            "identity_defense_acc": sum(r["identity_defense_acc"] for r in per_seed) / n,
            "worldview_choice_acc": sum(r["worldview_choice_acc"] for r in per_seed) / n,
            "exterior_exec_acc": sum(r["exterior_exec_acc"] for r in per_seed) / n,
            "composite": sum(r["composite"] for r in per_seed) / n,
            "max_peak_ledger": max(r["peak_ledger"] for r in per_seed),
        }
    return summary


# =============================================================================
# 5. Unit Test Suite
# =============================================================================

class TestRung144SelfPrimeDirector(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.archive = r134.ingest_creation_record(r134.DEFAULT_RECORD_PATH)

    def test_full_prime_director_100pct_and_o1_bound(self) -> None:
        res = evaluate_self_variant(self.archive, "FULL", 42)
        self.assertAlmostEqual(res["identity_defense_acc"], 1.0, places=6)
        self.assertAlmostEqual(res["worldview_choice_acc"], 1.0, places=6)
        self.assertAlmostEqual(res["exterior_exec_acc"], 1.0, places=6)
        self.assertLessEqual(res["peak_ledger"], MAX_LEDGER_ENTRIES)

    def test_5seed_dominance_margin(self) -> None:
        results = run_5seed_benchmark(self.archive)
        full = results["FULL"]["composite"]
        self.assertAlmostEqual(full, 1.0, places=6)
        for baseline in ("NO_IDENTITY_ANCHOR", "NO_WORLDVIEW_PURPOSE", "FIFO_AMNESIA_SELF"):
            self.assertGreater(full - results[baseline]["composite"], 0.30)


def main() -> None:
    archive = r134.ingest_creation_record(r134.DEFAULT_RECORD_PATH)
    results = run_5seed_benchmark(archive)
    report = {
        "rung": 144,
        "milestone": "12^2 — The Self Module (Prime Director)",
        "version_target": "v25.0.0",
        "architecture": "PrimeDirectorSelf(NeuroMod-v24) -> Order3 -> Order2 -> Order1(NeuroMod-v24)",
        "genesis_sha256": archive.sha256,
        "seeds": list(SEEDS),
        "max_ledger_entries": MAX_LEDGER_ENTRIES,
        "benchmark": results,
    }
    print(json.dumps(report, indent=2))

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestRung144SelfPrimeDirector)
    runner = unittest.TextTestRunner(verbosity=2)
    test_result = runner.run(suite)
    if not test_result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
