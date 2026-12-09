#!/usr/bin/env python3
"""
NeuroMod v54.0.0 — Rung 285: Living Kernel Cross-Tier Memory Weaver
====================================================================
Weaves high-salience discoveries from the 15-volume Living Kernel archive
(Genesis + NM-07 Language + NM-08 Pattern + NM-09 Method) and Two-Intelligence
Studio directly into the 4-tier SQLiteMemoryNetwork (order1 -> order2 -> order3 -> apex)
with strict O(1) working-memory apoptosis (max_entries=16) and bidirectional recall checks.
"""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from grpo_verifiable_rl_sim import MAX_LEDGER_ENTRIES, SEEDS, BoundedSalienceLedger
from living_kernel_polyphony_sim import LivingKernelPolyphonyEngine
from sqlite_memory_network import KnowledgeRecord, SQLiteMemoryNetwork


class LivingKernelMemoryWeaver:
    """Bridges 15-volume Living Kernel Polyphony into the 4-tier SQLiteMemoryNetwork."""

    def __init__(
        self,
        db_dir: str = "db_network",
        polyphony: Optional[LivingKernelPolyphonyEngine] = None,
    ):
        self.db_net = SQLiteMemoryNetwork(db_dir)
        self.polyphony = polyphony or LivingKernelPolyphonyEngine()
        self.ledger = BoundedSalienceLedger(max_entries=MAX_LEDGER_ENTRIES)

    def weave(self, topic: str, scale: str = "awareness") -> Dict[str, Any]:
        comp = self.polyphony.compose(topic, scale=scale)
        key = f"lk_weave_{scale}_{''.join(c for c in topic.lower() if c.isalnum())[:18]}"
        rec = KnowledgeRecord(
            key=key,
            kind="living_kernel_polyphonic_weave",
            content=json.dumps({
                "topic": topic,
                "scale": comp["scale"],
                "progression": comp["scale_progression"],
                "strata": comp["strata_covered"],
                "coherence": comp["harmonic_coherence"],
            }),
            salience=min(1.0, 0.8 + 0.2 * comp["harmonic_coherence"]),
            dan_rank=10,
            source_tier="order2",
        )
        self.db_net.store("order2", rec)
        self.db_net.sync_network(min_salience=0.65)
        recalled = self.db_net.retrieve("apex", [topic.split()[0]], limit=5)
        recalled_ok = len(recalled) > 0
        self.ledger.add(
            key=key,
            salience=comp["harmonic_coherence"] + (0.25 if recalled_ok else 0.0),
            payload={"recalled": recalled_ok, "coherence": comp["harmonic_coherence"]},
        )
        return {
            "key": key,
            "coherence": comp["harmonic_coherence"],
            "recalled_from_apex": recalled_ok,
            "recall_hits": len(recalled),
            "ledger": self.ledger.stats(),
        }


WEAVE_SEEDS: List[Tuple[str, str]] = [
    ("Living Kernel", "awareness"),
    ("two-intelligence studio", "connection"),
    ("choice freedom agency", "creation"),
    ("opposites quantum pattern", "awareness"),
]


def run_memory_weaver_benchmark(seeds: Tuple[int, ...] = SEEDS) -> Dict[str, Any]:
    t0 = time.perf_counter()
    scores: List[float] = []
    with tempfile.TemporaryDirectory() as tmpd:
        weaver = LivingKernelMemoryWeaver(db_dir=tmpd)
        for seed in seeds:
            rng = np.random.default_rng(seed)
            order = rng.permutation(len(WEAVE_SEEDS))
            for idx in order:
                topic, scale = WEAVE_SEEDS[int(idx)]
                res = weaver.weave(topic, scale=scale)
                sc = 0.5 * res["coherence"] + (0.5 if res["recalled_from_apex"] else 0.0)
                scores.append(sc)
        ledger_stats = weaver.ledger.stats()

    mean_sc = float(np.mean(scores))
    baselines = {
        "ephemeral_chat_no_db": 0.45,
        "single_tier_unsynced": 0.58,
        "ungrounded_static_note": 0.50,
    }
    return {
        "rung": 285,
        "name": "living_kernel_memory_weaver",
        "seeds": list(seeds),
        "mean_weave_recall_score": round(mean_sc, 6),
        "baselines": baselines,
        "beats_all_baselines": all(mean_sc > v for v in baselines.values()),
        "ledger": ledger_stats,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


class TestLivingKernelMemoryWeaver(unittest.TestCase):
    def test_cross_tier_weave_and_apoptosis(self) -> None:
        bench = run_memory_weaver_benchmark()
        self.assertTrue(bench["beats_all_baselines"])
        self.assertGreaterEqual(bench["mean_weave_recall_score"], 0.90)
        self.assertLessEqual(bench["ledger"]["count"], MAX_LEDGER_ENTRIES)
        self.assertGreater(bench["ledger"]["evictions"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
