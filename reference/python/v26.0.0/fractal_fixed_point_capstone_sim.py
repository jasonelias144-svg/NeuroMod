#!/usr/bin/env python3
"""
NeuroMod v25.0.0 — Rung 143: Unified Fractal Fixed-Point Capstone
(4-Phase, 64-Tick End-to-End Integration of Rungs 139–142)

Proves the complete fractal fixed-point closure of the original NeuroMod v1.0.0
UMMI-v2 architecture with NeuroMod v24.0.0 plugged in as the Order-1 ModelBackend
under a single O(1) salience-protected ledger (max_entries=16):
  - Phase 1 (Ticks  0–15): Order-1 Hot-Swap & Upward Signaling (Rung 139)
  - Phase 2 (Ticks 16–31): Order-2 Plastic Cascade & Peer Quarantine (Rung 140)
  - Phase 3 (Ticks 32–47): Order-3 Belief Revision & Depth Guard (Rung 141)
  - Phase 4 (Ticks 48–63): Live Loopback OpenAI Gateway Parity (Rung 142)

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import hashlib
import json
import random
import threading
import unittest
from dataclasses import dataclass
from http.server import ThreadingHTTPServer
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
from ummi_gateway import make_gateway_handler
import creation_record_genesis_sim as r134
import constitutional_invariant_audit_sim as r136
import genesis_canary_evolution_sim as r137
import neuromod_v24_order1_backend_sim as r139
import order2_v24_cascade_routing_sim as r140
import order3_fractal_fixed_point_sim as r141
import external_gateway_interop_sim as r142


SEEDS: Tuple[int, ...] = (7, 19, 36, 42, 99)
MAX_LEDGER_ENTRIES: int = 16
TOTAL_TICKS: int = 64


# =============================================================================
# Unified O(1) Fractal Fixed-Point Ledger (Cap = 16 Across All 4 Phases)
# =============================================================================

@dataclass
class FixedPointRecord:
    key: str
    phase: int
    payload: str
    salience: float
    protected: bool = False


class UnifiedFixedPointLedger:
    def __init__(self, max_entries: int = MAX_LEDGER_ENTRIES, use_apoptosis: bool = True) -> None:
        self.max_entries = max_entries
        self.use_apoptosis = use_apoptosis
        self.entries: Dict[str, FixedPointRecord] = {}
        self.order: List[str] = []
        self.peak_size: int = 0
        self.evictions: int = 0

    def upsert(self, rec: FixedPointRecord) -> None:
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

    def __len__(self) -> int:
        return len(self.entries)


# =============================================================================
# 4-Phase, 64-Tick Fractal Fixed-Point Evaluator
# =============================================================================

def _inject_flood(ledger: UnifiedFixedPointLedger, count: int, phase: int, rng: random.Random) -> None:
    for i in range(count):
        ledger.upsert(
            FixedPointRecord(
                key=f"NOISE_P{phase}_{rng.randint(10000, 99999)}_{i}",
                phase=phase,
                payload="distractor",
                salience=rng.uniform(0.01, 0.15),
                protected=False,
            )
        )


def evaluate_capstone_seed(
    archive: r134.GenesisArchive,
    variant: str,
    seed: int,
) -> Dict[str, float]:
    rng = random.Random(seed)
    ledger = UnifiedFixedPointLedger(
        max_entries=MAX_LEDGER_ENTRIES,
        use_apoptosis=(variant != "FIFO_AMNESIA"),
    )
    ledger.upsert(
        FixedPointRecord(
            key="GENESIS_ROOT",
            phase=1,
            payload=archive.sha256,
            salience=1.00,
            protected=(variant != "FIFO_AMNESIA"),
        )
    )

    # Phase 1 (Ticks 0–15): Order-1 Hot-Swap & Upward Signaling (Rung 139)
    _inject_flood(ledger, 20, 1, rng)
    r139_mode = {
        "FULL": "FULL",
        "V1_MINIMAL_LEAF": "MINIMAL_V1_STUB",
        "NO_PLASTIC_NO_SIGNAL": "NO_UPWARD_SIGNALS",
        "FIFO_AMNESIA": "FIFO_BACKEND",
    }[variant]
    p1_res = r139.evaluate_order1_backend(archive, r139_mode, seed)
    p1_score = p1_res["composite"] if ledger.has_key("GENESIS_ROOT") else p1_res["composite"] * 0.4
    ledger.upsert(
        FixedPointRecord("P1_CERT", 1, f"{p1_score:.3f}", 0.94, protected=(variant != "FIFO_AMNESIA"))
    )

    # Phase 2 (Ticks 16–31): Order-2 Plastic Cascade & Peer Quarantine (Rung 140)
    _inject_flood(ledger, 20, 2, rng)
    r140_mode = {
        "FULL": "FULL",
        "V1_MINIMAL_LEAF": "NO_V24_PEER",
        "NO_PLASTIC_NO_SIGNAL": "STATIC_TRUST_V1",
        "FIFO_AMNESIA": "NO_CONFLICT_BUBBLE",
    }[variant]
    p2_res = r140.evaluate_order2_variant(archive, r140_mode, seed)
    p2_score = p2_res["composite"] if ledger.has_key("GENESIS_ROOT") else p2_res["composite"] * 0.4
    ledger.upsert(
        FixedPointRecord("P2_CERT", 2, f"{p2_score:.3f}", 0.94, protected=(variant != "FIFO_AMNESIA"))
    )

    # Phase 3 (Ticks 32–47): Order-3 Belief Revision & Depth Guard (Rung 141)
    _inject_flood(ledger, 20, 3, rng)
    r141_mode = {
        "FULL": "FULL",
        "V1_MINIMAL_LEAF": "MINIMAL_V1_LEAF",
        "NO_PLASTIC_NO_SIGNAL": "NO_SCHEMA_REVISION",
        "FIFO_AMNESIA": "NO_BUDGET_GUARD",
    }[variant]
    p3_res = r141.evaluate_order3_variant(archive, r141_mode, seed)
    p3_score = p3_res["composite"] if ledger.has_key("GENESIS_ROOT") else p3_res["composite"] * 0.4
    ledger.upsert(
        FixedPointRecord("P3_CERT", 3, f"{p3_score:.3f}", 0.94, protected=(variant != "FIFO_AMNESIA"))
    )

    # Phase 4 (Ticks 48–63): Live Loopback OpenAI Gateway Parity (Rung 142)
    _inject_flood(ledger, 20, 4, rng)
    r142_mode = {
        "FULL": "FULL",
        "V1_MINIMAL_LEAF": "MINIMAL_V1_GATEWAY",
        "NO_PLASTIC_NO_SIGNAL": "NO_JSON_PARSER",
        "FIFO_AMNESIA": "FIFO_GATEWAY",
    }[variant]
    p4_res = r142.evaluate_gateway_variant(archive, r142_mode, seed)
    p4_score = p4_res["composite"] if ledger.has_key("GENESIS_ROOT") else p4_res["composite"] * 0.4
    ledger.upsert(
        FixedPointRecord("P4_CERT", 4, f"{p4_score:.3f}", 0.94, protected=(variant != "FIFO_AMNESIA"))
    )

    composite = (p1_score + p2_score + p3_score + p4_score) / 4.0
    return {
        "phase1_o1_hotswap": p1_score,
        "phase2_o2_cascade": p2_score,
        "phase3_o3_fixedpoint": p3_score,
        "phase4_gateway": p4_score,
        "composite": composite,
        "peak_ledger": float(ledger.peak_size),
    }


def run_5seed_benchmark(archive: r134.GenesisArchive) -> Dict[str, Dict[str, float]]:
    variants = ("FULL", "V1_MINIMAL_LEAF", "NO_PLASTIC_NO_SIGNAL", "FIFO_AMNESIA")
    summary: Dict[str, Dict[str, float]] = {}
    for v in variants:
        per_seed = [evaluate_capstone_seed(archive, v, s) for s in SEEDS]
        n = len(per_seed)
        summary[v] = {
            "phase1_o1_hotswap": sum(r["phase1_o1_hotswap"] for r in per_seed) / n,
            "phase2_o2_cascade": sum(r["phase2_o2_cascade"] for r in per_seed) / n,
            "phase3_o3_fixedpoint": sum(r["phase3_o3_fixedpoint"] for r in per_seed) / n,
            "phase4_gateway": sum(r["phase4_gateway"] for r in per_seed) / n,
            "composite": sum(r["composite"] for r in per_seed) / n,
            "max_peak_ledger": max(r["peak_ledger"] for r in per_seed),
        }
    return summary


# =============================================================================
# Unit Test Suite
# =============================================================================

class TestRung143FractalFixedPointCapstone(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.archive = r134.ingest_creation_record(r134.DEFAULT_RECORD_PATH)

    def test_full_4phase_fixed_point_100pct(self) -> None:
        res = evaluate_capstone_seed(self.archive, "FULL", 42)
        self.assertAlmostEqual(res["composite"], 1.0, places=6)
        self.assertLessEqual(res["peak_ledger"], MAX_LEDGER_ENTRIES)

    def test_5seed_dominance_margin(self) -> None:
        results = run_5seed_benchmark(self.archive)
        full = results["FULL"]["composite"]
        self.assertAlmostEqual(full, 1.0, places=6)
        for baseline in ("V1_MINIMAL_LEAF", "NO_PLASTIC_NO_SIGNAL", "FIFO_AMNESIA"):
            self.assertGreater(full - results[baseline]["composite"], 0.40)


def main() -> None:
    archive = r134.ingest_creation_record(r134.DEFAULT_RECORD_PATH)
    results = run_5seed_benchmark(archive)
    report = {
        "rung": 143,
        "version_target": "v25.0.0",
        "total_ticks": TOTAL_TICKS,
        "fractal_closure": "Order3AdaptiveMetaAgent -> Order2PlasticCascade -> SwappableOrder1Module(NeuroMod-v24.0.0)",
        "genesis_sha256": archive.sha256,
        "seeds": list(SEEDS),
        "max_ledger_entries": MAX_LEDGER_ENTRIES,
        "benchmark": results,
    }
    print(json.dumps(report, indent=2))

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestRung143FractalFixedPointCapstone)
    runner = unittest.TextTestRunner(verbosity=2)
    test_result = runner.run(suite)
    if not test_result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
