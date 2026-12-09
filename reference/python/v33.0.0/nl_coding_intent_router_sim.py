#!/usr/bin/env python3
"""
NeuroMod v32.0.0 — Rung 173: Natural-Language Coding Intent & RAG Task Router
=============================================================================

Routes natural-language developer requests to the exact NeuroMod subsystem
while retrieving relevant coding priors from the 4-tier `SQLiteMemoryNetwork`:
  - `synthesize_python`: write/create/implement Python functions or algorithms
  - `polyglot_verify`: check/verify SQL, C, or JavaScript code
  - `repo_audit`: audit codebase health, cyclomatic hotspots, or import cycles
  - `transactional_refactor`: multi-file refactor/patch with auto-rollback
  - `memory_query`: search/recall stored AST patterns, katas, or textbook rules
  - `telemetry_status`: inspect Dan rank, neural weights, and SQLite DB status

Enforces strict O(1) bounded routing history (`max_entries=16`).
"""

from __future__ import annotations

import json
import random
import re
import tempfile
import unittest
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from sqlite_memory_network import KnowledgeRecord, SQLiteMemoryNetwork


SEEDS: Tuple[int, ...] = (7, 19, 36, 42, 99)
MAX_ROUTE_HISTORY: int = 16


INTENT_RULES: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
    ("telemetry_status", ("status", "telemetry", "weights", "neurons", "lineage", "rank", "dan"), "apex"),
    ("repo_audit", ("audit", "cycles", "circular", "hotspot", "codebase", "health"), "order3"),
    ("transactional_refactor", ("refactor", "patch", "rollback", "rename", "multi-file", "transaction"), "order2"),
    ("polyglot_verify", ("sql", "sqlite", "javascript", "js", "c code", "gcc", "polyglot", "schema"), "order2"),
    ("memory_query", ("search", "query", "recall", "remember", "find in db", "lookup"), "order3"),
    ("synthesize_python", ("write", "create", "build", "implement", "code", "function", "python", "sort", "cache"), "order1"),
)


@dataclass
class RoutedTask:
    prompt: str
    intent: str
    target_tier: str
    confidence: float
    keywords: List[str]
    rag_priors: List[Dict[str, Any]]


class NLCodingIntentRouter:
    """Routes developer NL prompts to NeuroMod subsystems + retrieves SQLite RAG priors."""

    def __init__(self, db_net: SQLiteMemoryNetwork) -> None:
        self.db_net = db_net
        self.history: Dict[str, float] = {}

    def _record_history(self, key: str, salience: float) -> None:
        if key not in self.history and len(self.history) >= MAX_ROUTE_HISTORY:
            victim = min(self.history, key=lambda k: self.history[k])
            del self.history[victim]
        self.history[key] = salience

    def route(self, prompt: str, top_k_priors: int = 3) -> RoutedTask:
        low = prompt.lower()
        tokens = re.findall(r"[a-z0-9_+-]+", low)
        best_intent = "synthesize_python"
        best_tier = "order1"
        best_hits = 0

        for intent, kws, tier in INTENT_RULES:
            hits = sum(1 for kw in kws if kw in low)
            if hits > best_hits:
                best_hits = hits
                best_intent = intent
                best_tier = tier

        confidence = round(min(0.99, 0.55 + 0.15 * best_hits), 3)
        priors = self.db_net.retrieve(best_tier, tokens[:6], limit=top_k_priors)
        self._record_history(f"{best_intent}:{len(self.history)}", confidence)
        return RoutedTask(
            prompt=prompt,
            intent=best_intent,
            target_tier=best_tier,
            confidence=confidence,
            keywords=tokens[:8],
            rag_priors=priors,
        )


LABELED_PROMPTS: Tuple[Tuple[str, str], ...] = (
    ("Show telemetry status of neural weights and Dan rank", "telemetry_status"),
    ("Audit the codebase for circular imports and hotspots", "repo_audit"),
    ("Refactor core.py across multiple files with rollback", "transactional_refactor"),
    ("Verify this SQLite SQL schema and JavaScript contract", "polyglot_verify"),
    ("Search and recall bounded memory rules from the database", "memory_query"),
    ("Write a Python function to implement a bounded cache", "synthesize_python"),
)


def run_router_benchmark() -> Dict[str, float]:
    scores: Dict[str, List[float]] = {
        "NLCodingIntentRouter": [],
        "AlwaysPythonFallback": [],
        "FirstWordNaive": [],
        "RandomRouter": [],
    }
    intents = [r[0] for r in INTENT_RULES]
    for seed in SEEDS:
        rng = random.Random(seed)
        with tempfile.TemporaryDirectory() as tmp:
            net = SQLiteMemoryNetwork(root_dir=tmp)
            net.store("order1", KnowledgeRecord("k1", "idiom", "def bounded_cache(): pass", 0.9, 10, "order1"))
            router = NLCodingIntentRouter(net)
            order = list(LABELED_PROMPTS)
            rng.shuffle(order)

            c_full = c_py = c_fw = c_rand = 0
            for prompt, expected in order:
                if router.route(prompt).intent == expected:
                    c_full += 1
                if "synthesize_python" == expected:
                    c_py += 1
                fw = prompt.lower().split()[0]
                fw_pred = "repo_audit" if fw == "audit" else ("synthesize_python" if fw == "write" else "memory_query")
                if fw_pred == expected:
                    c_fw += 1
                if rng.choice(intents) == expected:
                    c_rand += 1

            n = float(len(order))
            scores["NLCodingIntentRouter"].append(round(100.0 * c_full / n, 2))
            scores["AlwaysPythonFallback"].append(round(100.0 * c_py / n, 2))
            scores["FirstWordNaive"].append(round(100.0 * c_fw / n, 2))
            scores["RandomRouter"].append(round(100.0 * c_rand / n, 2))
    return {k: round(sum(v) / len(v), 2) for k, v in scores.items()}


class TestNLCodingIntentRouter(unittest.TestCase):
    def test_routes_all_six_intents_and_bounds_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            net = SQLiteMemoryNetwork(root_dir=tmp)
            router = NLCodingIntentRouter(net)
            for prompt, expected in LABELED_PROMPTS:
                self.assertEqual(router.route(prompt).intent, expected)
            for i in range(25):
                router.route(f"write python fn {i}")
            self.assertLessEqual(len(router.history), MAX_ROUTE_HISTORY)

    def test_benchmark_beats_all_baselines(self) -> None:
        b = run_router_benchmark()
        self.assertEqual(b["NLCodingIntentRouter"], 100.0)
        self.assertGreater(b["NLCodingIntentRouter"], b["AlwaysPythonFallback"])
        self.assertGreater(b["NLCodingIntentRouter"], b["FirstWordNaive"])
        self.assertGreater(b["NLCodingIntentRouter"], b["RandomRouter"])


if __name__ == "__main__":
    b = run_router_benchmark()
    print(json.dumps({"rung": 173, "benchmark_scores": b}, indent=2))
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestNLCodingIntentRouter)
    out = unittest.TextTestRunner(verbosity=2).run(suite)
    if not out.wasSuccessful():
        raise SystemExit(1)
