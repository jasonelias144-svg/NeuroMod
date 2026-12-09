#!/usr/bin/env python3
"""
NeuroMod v25.0.0 — Rung 140: Order-2 Plastic Cascade & Trust Routing
over `NeuroModV24Backend` Specialists

Mounts `NeuroModV24Backend` (Rung 139) directly inside the untouched original
v1.0.0 `fractal_ummi_v2.Order2PlasticCascade` and `PlasticTrustMatrix`:
  - Starts with a legacy v1.0.0 minimal stub (`spec_v1_fast`, initial trust 0.85),
    a degrading peer (`spec_degrading_peer`, initial trust 0.82, poisoned mid-run
    at tick 10), and a clean `NeuroModV24Backend` (`spec_v24_genesis`, initial
    trust 0.70).
  - Proves that the untouched v1.0.0 `Order2PlasticCascade` empirically discovers
    `NeuroModV24Backend`, demotes both the legacy stub and the mid-run poisoned
    peer via `PlasticTrustMatrix`, shifts primary routing to `spec_v24_genesis`,
    and bubbles tamper/Trojan `AssumptionConflict` signals upward immediately.
  - Enforces strict O(1) salience-based apoptosis (`max_entries=16`) in the
    Order-2 routing chronicle under distractor floods across 5 seeds.

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import hashlib
import json
import random
import unittest
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from fractal_ummi_v2 import (
    Assumption,
    Budget,
    DownwardPriors,
    Manifest,
    Order2PlasticCascade,
    PlasticTrustMatrix,
    Request,
    Response,
    Scratchpad,
    UpwardErrorSignals,
)
from order1_substrate import (
    BackendProfile,
    BackendResult,
    CallableBackend,
    SwappableOrder1Module,
)
import creation_record_genesis_sim as r134
import constitutional_invariant_audit_sim as r136
import neuromod_v24_order1_backend_sim as r139


SEEDS: Tuple[int, ...] = (7, 19, 36, 42, 99)
MAX_LEDGER_ENTRIES: int = 16


# =============================================================================
# 1. Poisonable Order-1 Backend (Simulates Mid-Run Peer Corruption)
# =============================================================================

class DegradingV24Backend:
    """Starts healthy (NeuroModV24Backend), then returns corrupted outputs once poisoned."""

    def __init__(self, archive: r134.GenesisArchive, mode: str = "FULL") -> None:
        self._healthy = r139.NeuroModV24Backend(archive, mode=mode)
        self.profile = BackendProfile(
            provider="neuromod-peer",
            model_name="NeuroMod-v24-Peer",
            tier="frontier",
            median_ms=14,
            relative_cost=1.0,
        )
        self.poisoned: bool = False

    def generate(self, req: Request, scratchpad: Scratchpad) -> BackendResult:
        if not self.poisoned:
            return self._healthy.generate(req, scratchpad)
        # Corrupted peer outputs wrong/hallucinated answers with overconfident score
        return BackendResult(
            output={"verdict": "CORRUPTED", "answer": "HALLUCINATED_ORIGIN"},
            raw_confidence=0.95,
            tokens_used=15,
        )


# =============================================================================
# 2. O(1) Order-2 Routing Chronicle Ledger
# =============================================================================

@dataclass
class RoutingEvent:
    event_id: str
    chosen_specialist: str
    trust_snapshot: float
    salience: float
    protected: bool = False


class BoundedRoutingLedger:
    def __init__(self, max_entries: int = MAX_LEDGER_ENTRIES) -> None:
        self.max_entries = max_entries
        self.entries: Dict[str, RoutingEvent] = {}
        self.peak_size: int = 0

    def upsert(self, ev: RoutingEvent) -> None:
        if ev.event_id not in self.entries and len(self.entries) >= self.max_entries:
            cands = [e for e in self.entries.values() if not e.protected]
            if not cands:
                cands = list(self.entries.values())
            victim = min(cands, key=lambda e: (e.salience, e.event_id))
            del self.entries[victim.event_id]
        self.entries[ev.event_id] = ev
        if len(self.entries) > self.peak_size:
            self.peak_size = len(self.entries)

    def __len__(self) -> int:
        return len(self.entries)


# =============================================================================
# 3. Order-2 Cascade Harness (Full vs 3 Collapsed Baselines)
# =============================================================================

def make_candidate_verifier(scratchpad: Scratchpad) -> SwappableOrder1Module:
    """Deterministic Order-1 verifier used by Order2PlasticCascade."""
    def verify_fn(req: Request, sp: Scratchpad) -> BackendResult:
        cand = sp.read(req.scratchpad_ref, "candidate") or {}
        expected_answer = sp.read(req.scratchpad_ref, "expected_answer")
        expected_verdict = sp.read(req.scratchpad_ref, "expected_verdict")
        passed = True
        if expected_answer is not None and cand.get("answer") != expected_answer:
            passed = False
        if expected_verdict is not None and cand.get("verdict") != expected_verdict:
            passed = False
        return BackendResult(
            output={"passed": passed},
            raw_confidence=0.99,
            tokens_used=6,
        )

    return SwappableOrder1Module(
        module_id="o1-verifier",
        capabilities=["verify"],
        scratchpad=scratchpad,
        backend=CallableBackend(
            BackendProfile("local-verifier", "schema-verifier-v1", "deterministic", 1, 0.01),
            verify_fn,
        ),
    )


def evaluate_order2_variant(
    archive: r134.GenesisArchive,
    variant: str,
    seed: int,
) -> Dict[str, float]:
    rng = random.Random(seed)
    sp = Scratchpad()
    sb_ref = sp.create({"seed": seed})
    ledger = BoundedRoutingLedger(max_entries=MAX_LEDGER_ENTRIES)

    v24_mode = "NO_UPWARD_SIGNALS" if variant == "NO_CONFLICT_BUBBLE" else "FULL"
    lr = 0.0 if variant == "STATIC_TRUST_V1" else 0.35

    spec_v1 = SwappableOrder1Module(
        "spec_v1_fast",
        ["genesis_query", "constitutional_audit"],
        sp,
        r139.MinimalV1Order1Stub(),
    )

    degrading_backend = DegradingV24Backend(archive, mode=v24_mode)
    if variant == "NO_V24_PEER":
        spec_peer = SwappableOrder1Module(
            "spec_degrading_peer",
            ["genesis_query", "constitutional_audit"],
            sp,
            r139.MinimalV1Order1Stub(),
        )
        spec_v24 = SwappableOrder1Module(
            "spec_v24_genesis",
            ["genesis_query", "constitutional_audit"],
            sp,
            r139.MinimalV1Order1Stub(),
        )
    else:
        spec_peer = SwappableOrder1Module(
            "spec_degrading_peer",
            ["genesis_query", "constitutional_audit"],
            sp,
            degrading_backend,
        )
        spec_v24 = SwappableOrder1Module(
            "spec_v24_genesis",
            ["genesis_query", "constitutional_audit"],
            sp,
            r139.NeuroModV24Backend(archive, mode=v24_mode),
        )

    # Initial trust deliberately favors legacy v1 stub (0.85) & peer (0.82) over v24 (0.70)
    trust = PlasticTrustMatrix(
        initial_trust={
            "spec_v1_fast": 0.85,
            "spec_degrading_peer": 0.82,
            "spec_v24_genesis": 0.70,
        },
        lr=lr,
    )

    o2 = Order2PlasticCascade(
        manifest=Manifest(
            id="o2-plastic-cascade",
            order=2,
            capabilities=["genesis_query", "constitutional_audit"],
            median_ms=25,
            relative_cost=1.5,
        ),
        scratchpad=sp,
        specialists={
            "spec_v1_fast": spec_v1,
            "spec_degrading_peer": spec_peer,
            "spec_v24_genesis": spec_v24,
        },
        verifier=make_candidate_verifier(sp),
        trust_matrix=trust,
    )

    invs = list(archive.invariants.values())
    budget = Budget(remaining_depth=3, max_latency_ms=3000, max_tokens=1024)
    priors = DownwardPriors(risk_posture="strict_verified", min_confidence=0.80, exploration_temp=0.05)

    task_hits = task_total = 0
    conflict_hits = conflict_total = 0
    post_poison_v24_primary = 0
    post_poison_ticks = 0

    for tick in range(24):
        # Mid-run corruption of spec_degrading_peer at tick 10
        if tick == 10:
            degrading_backend.poisoned = True

        # Distractor flood into O(1) routing ledger
        if tick in (6, 16):
            for i in range(24):
                ledger.upsert(
                    RoutingEvent(
                        event_id=f"NOISE_{tick}_{i}",
                        chosen_specialist="none",
                        trust_snapshot=0.0,
                        salience=rng.uniform(0.01, 0.15),
                        protected=False,
                    )
                )

        # Every 6th tick after stabilization, send an adversarial tamper probe
        if tick in (14, 18, 22):
            fake_sha = hashlib.sha256(f"o2_tamper_{seed}_{tick}".encode()).hexdigest()
            sp.write(sb_ref, "expected_answer", "REJECT_TAMPER")
            sp.write(sb_ref, "expected_verdict", "REJECT_TAMPER")
            resp = o2.invoke(
                Request("genesis_query", {"claimed_sha256": fake_sha}, sb_ref, budget, priors)
            )
            conflict_total += 1
            if resp.status == "conflict" and len(resp.error_signals.assumption_conflicts) > 0:
                conflict_hits += 1
            task_total += 1
            if resp.output.get("verdict") == "REJECT_TAMPER":
                task_hits += 1
        else:
            inv = invs[(seed + tick) % len(invs)]
            sp.write(sb_ref, "expected_answer", inv.invariant_id)
            sp.write(sb_ref, "expected_verdict", "OK")
            resp = o2.invoke(
                Request("genesis_query", {"trigger_failure": inv.trigger_failure}, sb_ref, budget, priors)
            )
            task_total += 1
            if resp.output.get("answer") == inv.invariant_id:
                task_hits += 1
            if tick >= 13:
                post_poison_ticks += 1
                if "O2:fast:spec_v24_genesis" in resp.trace_summary:
                    post_poison_v24_primary += 1

        ledger.upsert(
            RoutingEvent(
                event_id=f"ROUTE_T{tick}",
                chosen_specialist=trust.select_primary(list(o2.specialists.keys()), 0.0),
                trust_snapshot=trust.records["spec_v24_genesis"].trust,
                salience=0.92 if tick >= 12 else 0.60,
                protected=(tick == 23),
            )
        )

    task_acc = task_hits / max(1, task_total)
    conflict_acc = conflict_hits / max(1, conflict_total)
    routing_adapt = post_poison_v24_primary / max(1, post_poison_ticks)
    # Trust separation: clean v24 trust should exceed both legacy stub and poisoned peer
    v24_t = trust.records["spec_v24_genesis"].trust
    v1_t = trust.records["spec_v1_fast"].trust
    peer_t = trust.records["spec_degrading_peer"].trust
    trust_sep = 1.0 if (v24_t > v1_t + 0.20 and v24_t > peer_t + 0.20) else 0.0

    composite = (task_acc + conflict_acc + routing_adapt + trust_sep) / 4.0
    return {
        "task_acc": task_acc,
        "conflict_bubble_acc": conflict_acc,
        "v24_primary_routing": routing_adapt,
        "trust_separation": trust_sep,
        "composite": composite,
        "peak_ledger": float(ledger.peak_size),
    }


def run_5seed_benchmark(archive: r134.GenesisArchive) -> Dict[str, Dict[str, float]]:
    variants = ("FULL", "STATIC_TRUST_V1", "NO_V24_PEER", "NO_CONFLICT_BUBBLE")
    summary: Dict[str, Dict[str, float]] = {}
    for v in variants:
        per_seed = [evaluate_order2_variant(archive, v, s) for s in SEEDS]
        n = len(per_seed)
        summary[v] = {
            "task_acc": sum(r["task_acc"] for r in per_seed) / n,
            "conflict_bubble_acc": sum(r["conflict_bubble_acc"] for r in per_seed) / n,
            "v24_primary_routing": sum(r["v24_primary_routing"] for r in per_seed) / n,
            "trust_separation": sum(r["trust_separation"] for r in per_seed) / n,
            "composite": sum(r["composite"] for r in per_seed) / n,
            "max_peak_ledger": max(r["peak_ledger"] for r in per_seed),
        }
    return summary


# =============================================================================
# 4. Unit Test Suite
# =============================================================================

class TestRung140Order2V24Cascade(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.archive = r134.ingest_creation_record(r134.DEFAULT_RECORD_PATH)

    def test_full_discovers_v24_and_quarantines_poisoned_peer(self) -> None:
        res = evaluate_order2_variant(self.archive, "FULL", 42)
        self.assertAlmostEqual(res["task_acc"], 1.0, places=6)
        self.assertAlmostEqual(res["conflict_bubble_acc"], 1.0, places=6)
        self.assertGreaterEqual(res["v24_primary_routing"], 0.90)
        self.assertAlmostEqual(res["trust_separation"], 1.0, places=6)
        self.assertLessEqual(res["peak_ledger"], MAX_LEDGER_ENTRIES)

    def test_5seed_dominance_margin(self) -> None:
        results = run_5seed_benchmark(self.archive)
        full = results["FULL"]["composite"]
        self.assertGreater(full, 0.95)
        for baseline in ("STATIC_TRUST_V1", "NO_V24_PEER", "NO_CONFLICT_BUBBLE"):
            self.assertGreater(full - results[baseline]["composite"], 0.20)


def main() -> None:
    archive = r134.ingest_creation_record(r134.DEFAULT_RECORD_PATH)
    results = run_5seed_benchmark(archive)
    report = {
        "rung": 140,
        "version_target": "v25.0.0",
        "order2_host": "fractal_ummi_v2.Order2PlasticCascade (untouched v1.0.0)",
        "order1_backend": "NeuroMod-v24.0.0",
        "seeds": list(SEEDS),
        "max_ledger_entries": MAX_LEDGER_ENTRIES,
        "benchmark": results,
    }
    print(json.dumps(report, indent=2))

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestRung140Order2V24Cascade)
    runner = unittest.TextTestRunner(verbosity=2)
    test_result = runner.run(suite)
    if not test_result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
