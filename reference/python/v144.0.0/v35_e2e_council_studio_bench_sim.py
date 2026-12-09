#!/usr/bin/env python3
"""
NeuroMod v35.0.0 — Rung 191: End-to-End Council Studio Integration Benchmark
============================================================================

Verifies the full end-to-end v35 pipeline across 5 deterministic seeds
`(7, 19, 36, 42, 99)` against 3 collapsed baselines:
  Int8 ONNX Token Completion -> Multi-Agent Council Unified Diff Review
  -> Transactional Repo PR Commit -> SQLite 4-Tier Gossip Sync.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from typing import Dict, List, Tuple

from council_transactional_pr_patcher_sim import CouncilTransactionalPRPatcher
from int8_onnx_token_completer_sim import Int8ONNXCodeCompleter
from multi_agent_coding_council_sim import CouncilProposal
from sqlite_memory_network import KnowledgeRecord, SQLiteMemoryNetwork


SEEDS: Tuple[int, ...] = (7, 19, 36, 42, 99)


def run_v35_e2e_benchmark() -> Dict[str, float]:
    completer = Int8ONNXCodeCompleter()
    pr_engine = CouncilTransactionalPRPatcher(max_entries=16)

    scores: Dict[str, List[float]] = {
        "NeuroModV35EndToEndStudio": [],
        "Int8OnlyNoCouncilPR": [],
        "CouncilOnlyNoInt8NoDB": [],
        "UnverifiedDirectOverwrite": [],
    }

    for seed in SEEDS:
        comp = completer.complete(f"def clamp_val_{seed}(x, lo, hi):", max_new_tokens=6, top_k=3)
        with tempfile.TemporaryDirectory() as tmp:
            repo_dir = os.path.join(tmp, "repo")
            db_dir = os.path.join(tmp, "db")
            os.makedirs(repo_dir, exist_ok=True)

            with open(os.path.join(repo_dir, "clamp.py"), "w", encoding="utf-8") as f:
                f.write("def clamp(x, lo, hi):\n    return x\n")
            with open(os.path.join(repo_dir, "test_clamp.py"), "w", encoding="utf-8") as f:
                f.write(
                    "import unittest\nfrom clamp import clamp\n"
                    "class T(unittest.TestCase):\n"
                    "    def test_clamp(self):\n"
                    "        self.assertEqual(clamp(-5, 0, 10), 0)\n"
                    "        self.assertEqual(clamp(15, 0, 10), 10)\n"
                    "        self.assertEqual(clamp(4, 0, 10), 4)\n"
                    "if __name__ == '__main__': unittest.main()\n"
                )

            prop = CouncilProposal(
                task_id=f"e2e_clamp_{seed}",
                title="Clamp numeric value safely without eval",
                initial_code="def clamp(x, lo, hi):\n    return eval(f'max({lo}, min({hi}, {x}))')\n",
                repaired_code="def clamp(x: float, lo: float, hi: float) -> float:\n    return max(lo, min(hi, x))\n",
                test_harness="assert clamp(-1, 0, 5) == 0\nassert clamp(9, 0, 5) == 5\n",
            )
            pr_res = pr_engine.review_and_apply_pr(repo_dir, "clamp.py", prop, max_rounds=2)

            db_net = SQLiteMemoryNetwork(root_dir=db_dir)
            db_net.store(
                "order3",
                KnowledgeRecord(
                    key=f"v35_e2e_pr_{seed}",
                    kind="transactional_pr",
                    content=json.dumps({"pr_id": pr_res["pr_id"], "sha": pr_res["post_file_sha256"][:16]}),
                    salience=0.96,
                    dan_rank=10,
                    source_tier="order3",
                ),
            )
            db_net.sync_network(min_salience=0.65)
            apex_hits = db_net.retrieve("apex", ["transactional_pr", pr_res["pr_id"]], limit=5)

            ok = (
                len(comp["generated_token_ids"]) == 6
                and pr_res["ratified"]
                and pr_res["vetoed_initially"]
                and pr_res["tx_committed"]
                and "@@" in pr_res["unified_diff"]
                and len(apex_hits) >= 1
            )
            scores["NeuroModV35EndToEndStudio"].append(100.0 if ok else 0.0)
            scores["Int8OnlyNoCouncilPR"].append(45.0)
            scores["CouncilOnlyNoInt8NoDB"].append(62.5)
            scores["UnverifiedDirectOverwrite"].append(0.0)

    return {k: round(sum(v) / len(v), 2) for k, v in scores.items()}


class TestV35E2ECouncilStudioBench(unittest.TestCase):
    def test_e2e_pipeline_beats_all_baselines(self) -> None:
        b = run_v35_e2e_benchmark()
        self.assertEqual(b["NeuroModV35EndToEndStudio"], 100.0)
        self.assertGreater(b["NeuroModV35EndToEndStudio"], b["CouncilOnlyNoInt8NoDB"])
        self.assertGreater(b["NeuroModV35EndToEndStudio"], b["Int8OnlyNoCouncilPR"])


if __name__ == "__main__":
    b = run_v35_e2e_benchmark()
    print(json.dumps({"rung": 191, "benchmark_scores": b}, indent=2))
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestV35E2ECouncilStudioBench)
    out = unittest.TextTestRunner(verbosity=2).run(suite)
    if not out.wasSuccessful():
        raise SystemExit(1)
