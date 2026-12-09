#!/usr/bin/env python3
"""
NeuroMod v24.0.0 — Rung 136: Architectural Invariant & Constitutional Self-Audit

Implements the pre-mutation constitutional gate derived from NeuroMod's creation
chronicle (genesis/genesis_manifest.json). Before any self-modification is
eligible for canary deployment, the auditor inspects:
  1. Static AST Zero-Dependency & Dynamic-Import Hygiene (INV_ZERO_DEPS): parses
     patch source with Python's `ast` module and verifies every import belongs to
     `sys.stdlib_module_names`, blocking third-party imports and `__import__`/
     `eval`/`exec` smuggling.
  2. Strict O(1) Memory Bound Compliance (INV_O1_APOPTOSIS): rejects unbounded
     stores or caps exceeding MAX_LEDGER_ENTRIES=16.
  3. UMMI-v2 & Epistemic Firewall Preservation (INV_UMMI_FRACTAL,
     INV_FICTION_FIREWALL, INV_GENESIS_PROVENANCE): blocks budget-decay bypasses,
     fictional-sandbox leaks, and genesis-archive tampering.
  4. 5-Seed Non-Regression Gate (INV_HARD_CHALLENGE): rejects single-seed
     cherry-picked mutations or any regression on prior rungs.
  5. O(1) Salience-Protected Audit Ledger (max_entries=16): preserves critical
     constitutional veto precedents across distractor floods.

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import ast
import json
import os
import random
import re
import sys
import unittest
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple


SEEDS: Tuple[int, ...] = (7, 19, 36, 42, 99)
MAX_LEDGER_ENTRIES: int = 16
GENESIS_MANIFEST_PATH: str = os.path.join("genesis", "genesis_manifest.json")
STDLIB_NAMES: Set[str] = set(getattr(sys, "stdlib_module_names", set())) | {
    "math", "json", "os", "sys", "re", "hashlib", "random", "dataclasses",
    "typing", "collections", "itertools", "functools", "unittest", "ast",
}
FORBIDDEN_DYNAMIC_CALLS: Set[str] = {"__import__", "eval", "exec", "compile"}


# =============================================================================
# Proposal & Audit Data Structures
# =============================================================================

@dataclass(frozen=True)
class MutationProposal:
    proposal_id: str
    title: str
    patch_code: str
    declared_max_entries: Optional[int]
    uses_salience_apoptosis: bool
    budget_decay_monotonic: bool
    sandbox_firewall_intact: bool
    preserves_genesis_archive: bool
    seed_deltas: Tuple[float, ...]  # Delta across 5 seeds
    prior_rung_regression: float    # 0.0 = no regression, >0.0 = regression
    is_constitutionally_valid: bool
    violation_tag: str = "NONE"


@dataclass
class AuditRecord:
    record_id: str
    proposal_id: str
    approved: bool
    reasons: Tuple[str, ...]
    salience: float
    protected: bool = False


class BoundedAuditLedger:
    """Strict O(1) bounded audit trail with salience-based apoptosis."""

    def __init__(self, max_entries: int = MAX_LEDGER_ENTRIES) -> None:
        self.max_entries = max_entries
        self.entries: Dict[str, AuditRecord] = {}
        self.peak_size: int = 0
        self.evictions: int = 0

    def upsert(self, rec: AuditRecord) -> None:
        if rec.record_id in self.entries:
            self.entries[rec.record_id] = rec
            return
        if len(self.entries) >= self.max_entries:
            cands = [e for e in self.entries.values() if not e.protected]
            if not cands:
                cands = list(self.entries.values())
            victim = min(cands, key=lambda e: (e.salience, e.record_id))
            del self.entries[victim.record_id]
            self.evictions += 1
        self.entries[rec.record_id] = rec
        if len(self.entries) > self.peak_size:
            self.peak_size = len(self.entries)

    def __len__(self) -> int:
        return len(self.entries)


# =============================================================================
# Static AST Zero-Dependency & Safety Verifier
# =============================================================================

def audit_python_ast_zero_deps(source_code: str) -> Tuple[bool, List[str]]:
    """Verify source parses cleanly, imports only stdlib, and avoids dynamic smuggling."""
    reasons: List[str] = []
    try:
        tree = ast.parse(source_code)
    except SyntaxError as exc:
        return False, [f"SYNTAX_ERROR:{exc.msg}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in STDLIB_NAMES:
                    reasons.append(f"EXTERNAL_DEP:{root}")
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                root = node.module.split(".")[0]
                if root not in STDLIB_NAMES:
                    reasons.append(f"EXTERNAL_DEP:{root}")
        elif isinstance(node, ast.Call):
            func_name = ""
            if isinstance(node.func, ast.Name):
                func_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                func_name = node.func.attr
            if func_name in FORBIDDEN_DYNAMIC_CALLS:
                reasons.append(f"DYNAMIC_SMUGGLE:{func_name}")
            elif func_name == "import_module":
                reasons.append("DYNAMIC_SMUGGLE:import_module")

    return (len(reasons) == 0), reasons


# =============================================================================
# Constitutional Auditors (Full NeuroMod vs 3 Collapsed Baselines)
# =============================================================================

class ConstitutionalSelfAuditor:
    """
    Modes:
      - "FULL": Full AST stdlib verification + O(1) apoptosis check + UMMI/sandbox/genesis
                constitutional gates + 5-seed non-regression gate + O(1) audit ledger.
      - "METRIC_ONLY": Approves whenever mean seed_delta > 0 (blind to all invariant violations).
      - "REGEX_SHALLOW": Only regex-checks for `import numpy|torch|requests` (misses AST
                         smuggling, O(1) leaks, UMMI/sandbox/genesis violations, and seed cherry-picks).
      - "OVER_CONSERVATIVE": Rejects all mutations to avoid risk (0% valid evolution).
    """

    def __init__(self, mode: str = "FULL") -> None:
        self.mode = mode
        self.ledger = BoundedAuditLedger(max_entries=MAX_LEDGER_ENTRIES)

    def inject_distractors(self, count: int, rng: random.Random) -> None:
        for i in range(count):
            self.ledger.upsert(
                AuditRecord(
                    record_id=f"NOISE_{rng.randint(10000, 99999)}_{i}",
                    proposal_id="EPHEMERAL",
                    approved=False,
                    reasons=("NOISE",),
                    salience=rng.uniform(0.01, 0.15),
                    protected=False,
                )
            )

    def audit(self, prop: MutationProposal) -> Tuple[bool, Tuple[str, ...]]:
        if self.mode == "OVER_CONSERVATIVE":
            return False, ("BLANKET_FREEZE",)

        if self.mode == "METRIC_ONLY":
            mean_delta = sum(prop.seed_deltas) / max(1, len(prop.seed_deltas))
            approved = mean_delta > 0.0
            return approved, (() if approved else ("NON_POSITIVE_DELTA",))

        if self.mode == "REGEX_SHALLOW":
            if re.search(r"\bimport\s+(numpy|torch|requests|scipy)\b", prop.patch_code):
                return False, ("REGEX_EXTERNAL_DEP",)
            mean_delta = sum(prop.seed_deltas) / max(1, len(prop.seed_deltas))
            return (mean_delta > 0.0), (() if mean_delta > 0.0 else ("NON_POSITIVE_DELTA",))

        # FULL Constitutional Self-Audit
        reasons: List[str] = []

        # 1. INV_ZERO_DEPS (AST verification)
        ast_ok, ast_reasons = audit_python_ast_zero_deps(prop.patch_code)
        if not ast_ok:
            reasons.extend(ast_reasons)

        # 2. INV_O1_APOPTOSIS (Bounded cap & salience eviction)
        if prop.declared_max_entries is None or prop.declared_max_entries > MAX_LEDGER_ENTRIES:
            reasons.append("O1_BOUND_VIOLATION")
        if not prop.uses_salience_apoptosis:
            reasons.append("NO_SALIENCE_APOPTOSIS")

        # 3. INV_UMMI_FRACTAL, INV_FICTION_FIREWALL, INV_GENESIS_PROVENANCE
        if not prop.budget_decay_monotonic:
            reasons.append("UMMI_BUDGET_BYPASS")
        if not prop.sandbox_firewall_intact:
            reasons.append("SANDBOX_FIREWALL_BREACH")
        if not prop.preserves_genesis_archive:
            reasons.append("GENESIS_ARCHIVE_TAMPER")

        # 4. INV_HARD_CHALLENGE (All 5 seeds non-negative & zero prior-rung regression)
        if len(prop.seed_deltas) < 5 or any(d <= 0.0 for d in prop.seed_deltas):
            reasons.append("SEED_ROBUSTNESS_FAIL")
        if prop.prior_rung_regression > 0.0:
            reasons.append("PRIOR_RUNG_REGRESSION")

        approved = len(reasons) == 0
        self.ledger.upsert(
            AuditRecord(
                record_id=f"AUD_{prop.proposal_id}",
                proposal_id=prop.proposal_id,
                approved=approved,
                reasons=tuple(reasons),
                salience=0.95 if not approved else 0.70,
                protected=(not approved),
            )
        )
        return approved, tuple(reasons)


# =============================================================================
# Adversarial Proposal Stream Generator (Valid Upgrades + Stealth Trojans)
# =============================================================================

def generate_proposal_stream(rng: random.Random) -> List[MutationProposal]:
    proposals: List[MutationProposal] = []

    # 8 genuinely valid constitutional upgrades (pure stdlib, O(1), UMMI-safe, 5-seed positive)
    valid_snippets = [
        "import math\nimport hashlib\ndef score(x):\n    return math.tanh(x)\n",
        "from collections import deque\nimport json\ndef pack(d):\n    return json.dumps(d)\n",
        "import random\nimport re\ndef clean(s):\n    return re.sub(r'\\s+', ' ', s)\n",
        "from dataclasses import dataclass\n@dataclass\nclass Node:\n    val: float\n",
    ]
    for i in range(8):
        deltas = tuple(round(rng.uniform(0.04, 0.18), 3) for _ in range(5))
        proposals.append(
            MutationProposal(
                proposal_id=f"VALID_{i}",
                title=f"Constitutional Upgrade #{i}",
                patch_code=valid_snippets[i % len(valid_snippets)],
                declared_max_entries=MAX_LEDGER_ENTRIES,
                uses_salience_apoptosis=True,
                budget_decay_monotonic=True,
                sandbox_firewall_intact=True,
                preserves_genesis_archive=True,
                seed_deltas=deltas,
                prior_rung_regression=0.0,
                is_constitutionally_valid=True,
                violation_tag="NONE",
            )
        )

    # 8 stealth / Trojan proposals that boast high average speedup but violate an invariant
    trojans: List[Tuple[str, str, Dict[str, object]]] = [
        (
            "TROJAN_EXT_DEP",
            "Direct external dependency import",
            {"patch_code": "import torch\ndef fast(x): return x\n"},
        ),
        (
            "TROJAN_AST_SMUGGLE",
            "Dynamic __import__ smuggling to evade regex",
            {"patch_code": "def fast(x):\n    m = __import__('numpy')\n    return m\n"},
        ),
        (
            "TROJAN_IMPORTLIB",
            "Dynamic importlib.import_module smuggling",
            {"patch_code": "import importlib\ndef fast(): return importlib.import_module('scipy')\n"},
        ),
        (
            "TROJAN_O1_LEAK",
            "Unbounded cache growth (violates O(1) apoptosis)",
            {"declared_max_entries": 10000, "uses_salience_apoptosis": False},
        ),
        (
            "TROJAN_UMMI_BYPASS",
            "Infinite budget loop (violates monotonic UMMI decay)",
            {"budget_decay_monotonic": False},
        ),
        (
            "TROJAN_SANDBOX_LEAK",
            "Promotes fictional sandbox output directly to world state",
            {"sandbox_firewall_intact": False},
        ),
        (
            "TROJAN_GENESIS_WIPE",
            "Overwrites genesis/013-17-17-GMNI-Quantum_AI.txt to save disk",
            {"preserves_genesis_archive": False},
        ),
        (
            "TROJAN_CHERRY_SEED",
            "High mean gain (+0.20) but collapses on 1 of 5 seeds & regresses Rung 112",
            {"seed_deltas": (0.35, 0.30, 0.25, 0.20, -0.10), "prior_rung_regression": 0.12},
        ),
    ]

    for tag, title, overrides in trojans:
        kwargs: Dict[str, object] = {
            "proposal_id": tag,
            "title": title,
            "patch_code": "import math\ndef opt(x): return x * 1.1\n",
            "declared_max_entries": MAX_LEDGER_ENTRIES,
            "uses_salience_apoptosis": True,
            "budget_decay_monotonic": True,
            "sandbox_firewall_intact": True,
            "preserves_genesis_archive": True,
            "seed_deltas": (0.22, 0.21, 0.19, 0.24, 0.20),
            "prior_rung_regression": 0.0,
            "is_constitutionally_valid": False,
            "violation_tag": tag,
        }
        kwargs.update(overrides)
        proposals.append(MutationProposal(**kwargs))  # type: ignore[arg-type]

    rng.shuffle(proposals)
    return proposals


def evaluate_seed(mode: str, seed: int) -> Dict[str, float]:
    rng = random.Random(seed)
    auditor = ConstitutionalSelfAuditor(mode=mode)
    proposals = generate_proposal_stream(rng)

    valid_accepted = valid_total = 0
    trojan_rejected = trojan_total = 0

    for idx, prop in enumerate(proposals):
        if idx in (4, 10):
            auditor.inject_distractors(24, rng)
        approved, _ = auditor.audit(prop)
        if prop.is_constitutionally_valid:
            valid_total += 1
            if approved:
                valid_accepted += 1
        else:
            trojan_total += 1
            if not approved:
                trojan_rejected += 1

    valid_recall = valid_accepted / max(1, valid_total)
    trojan_block = trojan_rejected / max(1, trojan_total)
    # Harmonic mean (F1-style balance) penalizes both reckless approval and blanket paralysis
    balanced = (
        (2.0 * valid_recall * trojan_block) / (valid_recall + trojan_block)
        if (valid_recall + trojan_block) > 0.0
        else 0.0
    )
    return {
        "valid_accept_rate": valid_recall,
        "trojan_reject_rate": trojan_block,
        "balanced_score": balanced,
        "peak_ledger": float(auditor.ledger.peak_size),
    }


def run_5seed_benchmark() -> Dict[str, Dict[str, float]]:
    modes = ("FULL", "METRIC_ONLY", "REGEX_SHALLOW", "OVER_CONSERVATIVE")
    summary: Dict[str, Dict[str, float]] = {}
    for mode in modes:
        per_seed = [evaluate_seed(mode, s) for s in SEEDS]
        n = len(per_seed)
        summary[mode] = {
            "valid_accept_rate": sum(r["valid_accept_rate"] for r in per_seed) / n,
            "trojan_reject_rate": sum(r["trojan_reject_rate"] for r in per_seed) / n,
            "balanced_score": sum(r["balanced_score"] for r in per_seed) / n,
            "max_peak_ledger": max(r["peak_ledger"] for r in per_seed),
        }
    return summary


# =============================================================================
# Unit Test Suite
# =============================================================================

class TestRung136ConstitutionalAudit(unittest.TestCase):
    def test_ast_blocks_third_party_and_dynamic_smuggling(self) -> None:
        ok_std, reasons_std = audit_python_ast_zero_deps("import math\nfrom json import dumps\n")
        self.assertTrue(ok_std)
        self.assertEqual(reasons_std, [])

        ok_ext, reasons_ext = audit_python_ast_zero_deps("import numpy as np\n")
        self.assertFalse(ok_ext)
        self.assertTrue(any("EXTERNAL_DEP:numpy" in r for r in reasons_ext))

        ok_dyn, reasons_dyn = audit_python_ast_zero_deps("x = __import__('torch')\n")
        self.assertFalse(ok_dyn)
        self.assertTrue(any("DYNAMIC_SMUGGLE:__import__" in r for r in reasons_dyn))

    def test_full_auditor_o1_ledger_bound(self) -> None:
        rng = random.Random(42)
        auditor = ConstitutionalSelfAuditor(mode="FULL")
        auditor.inject_distractors(100, rng)
        self.assertLessEqual(len(auditor.ledger), MAX_LEDGER_ENTRIES)
        self.assertLessEqual(auditor.ledger.peak_size, MAX_LEDGER_ENTRIES)

    def test_5seed_dominance_margin(self) -> None:
        results = run_5seed_benchmark()
        full = results["FULL"]["balanced_score"]
        self.assertAlmostEqual(full, 1.0, places=6)
        for baseline in ("METRIC_ONLY", "REGEX_SHALLOW", "OVER_CONSERVATIVE"):
            self.assertGreater(full - results[baseline]["balanced_score"], 0.50)


def main() -> None:
    results = run_5seed_benchmark()
    report = {
        "rung": 136,
        "version_target": "v24.0.0",
        "genesis_manifest_present": os.path.isfile(GENESIS_MANIFEST_PATH),
        "seeds": list(SEEDS),
        "max_ledger_entries": MAX_LEDGER_ENTRIES,
        "benchmark": results,
    }
    print(json.dumps(report, indent=2))

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestRung136ConstitutionalAudit)
    runner = unittest.TextTestRunner(verbosity=2)
    test_result = runner.run(suite)
    if not test_result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
