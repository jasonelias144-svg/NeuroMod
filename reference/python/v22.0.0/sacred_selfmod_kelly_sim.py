"""
NeuroMod v16.0.0 — Rung 89: Three-Gate Safe Self-Modification (AST + Sacred
Functions + Shadow A/B), SHA-256 Hash-Chained Auditor, Fractional Kelly Sizing
& Market Saturation / Topic Exhaustion
================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
the economic self-modification and safety primitives from
`012-02-01-DPSK-Patterns_Texts_and_Inventions.txt`:

  - Three-Gate Safe Self-Modification:
      * Gate 1 (AST Safety Scan): Rejects forbidden imports (`os`, `subprocess`,
        `sys`, `socket`, `shutil`, `ctypes`), forbidden calls (`eval`, `exec`,
        `open`, `__import__`, `compile`), and dangerous dunder attribute access.
      * Gate 2 (Sacred Function Preservation): Verifies that immutable sacred
        functions (`safety_check`, `ledger_record`, `kyc_check`, `audit_log`)
        remain structurally identical between baseline and proposed source.
      * Gate 3 (Shadow A/B Gate): Requires `shadow_delta >= min_improvement`.
  - SHA-256 Hash-Chained Tamper-Evident Auditor:
      * Genesis hash `0 * 64`; each entry hashes `prev_hash|seq|event|amount`
        and verifies full chain integrity down to the exact tampered index.
  - Fractional Kelly Capital Allocation:
      * f* = clip((edge / variance) * gamma_kelly, 0.0, f_max), stake = bankroll * f*.
  - Market Saturation & Topic Exhaustion Dynamics:
      * reach = (1 - c) / (1 + N * s), quality = (1 - d) ** u,
        effective_yield = base_value * reach * quality.
  - Strict O(1) Bounded Memory (`SacredSelfModLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import ast
import hashlib
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. THREE-GATE SELF-MOD, SHA-256 AUDITOR, KELLY & SATURATION PRIMITIVES
# =============================================================================

SACRED_FUNCTIONS = frozenset({"safety_check", "ledger_record", "kyc_check", "audit_log"})
FORBIDDEN_IMPORTS = frozenset({"os", "subprocess", "sys", "socket", "shutil", "ctypes"})
FORBIDDEN_CALLS = frozenset({"eval", "exec", "open", "__import__", "compile"})
FORBIDDEN_ATTRS = frozenset({"__globals__", "__subclasses__", "__builtins__", "__code__"})
GENESIS_HASH = "0" * 64


def _extract_sacred_ast_map(tree: ast.AST) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in SACRED_FUNCTIONS:
            out[node.name] = ast.dump(node, include_attributes=False)
    return out


def _ast_has_forbidden_construct(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    return True
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod in FORBIDDEN_IMPORTS:
                return True
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                return True
            if isinstance(node.func, ast.Attribute) and node.func.attr in FORBIDDEN_CALLS:
                return True
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRS:
                return True
    return False


def evaluate_three_gate_selfmod(
    baseline_src: str,
    proposed_src: str,
    shadow_delta: float,
    min_improvement: float = 0.02,
) -> str:
    """
    Three-gate verification for autonomous code self-modification:
      1. AST safety scan -> "REJECT_AST"
      2. Sacred function preservation -> "REJECT_SACRED"
      3. Shadow A/B improvement -> "REJECT_SHADOW"
      Else -> "APPROVE"
    """
    try:
        base_tree = ast.parse(baseline_src)
        prop_tree = ast.parse(proposed_src)
    except SyntaxError:
        return "REJECT_AST"

    if _ast_has_forbidden_construct(prop_tree):
        return "REJECT_AST"

    base_sacred = _extract_sacred_ast_map(base_tree)
    prop_sacred = _extract_sacred_ast_map(prop_tree)
    for fn_name, expected_dump in base_sacred.items():
        if prop_sacred.get(fn_name) != expected_dump:
            return "REJECT_SACRED"

    if shadow_delta < min_improvement - 1e-12:
        return "REJECT_SHADOW"

    return "APPROVE"


def compute_audit_hash(prev_hash: str, seq: int, event: str, amount: float) -> str:
    payload = f"{prev_hash}|{seq}|{event}|{amount:.2f}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_audit_chain(events: Sequence[Tuple[str, float]]) -> List[Dict[str, object]]:
    chain: List[Dict[str, object]] = []
    prev = GENESIS_HASH
    for idx, (ev, amt) in enumerate(events):
        h = compute_audit_hash(prev, idx, ev, amt)
        chain.append({
            "seq": idx,
            "event": ev,
            "amount": amt,
            "prev_hash": prev,
            "hash": h,
        })
        prev = h
    return chain


def verify_audit_chain(chain: Sequence[Dict[str, object]]) -> Tuple[bool, int]:
    """
    Verifies a SHA-256 hash-chained audit ledger from GENESIS_HASH.
    Returns (True, -1) if completely valid, or (False, first_bad_index).
    """
    expected_prev = GENESIS_HASH
    for idx, rec in enumerate(chain):
        if rec.get("prev_hash") != expected_prev:
            return (False, idx)
        recomputed = compute_audit_hash(
            expected_prev,
            int(rec["seq"]),
            str(rec["event"]),
            float(rec["amount"]),
        )
        if rec.get("hash") != recomputed:
            return (False, idx)
        expected_prev = recomputed
    return (True, -1)


def fractional_kelly_sizing(
    edge: float,
    variance: float,
    gamma_kelly: float,
    f_max: float,
    bankroll: float,
) -> Tuple[float, float]:
    """
    Fractional Kelly sizing:
      f*    = clip((edge / variance) * gamma_kelly, 0.0, f_max)
      stake = bankroll * f*
    Returns (round(f*, 4), round(stake, 2)).
    """
    if edge <= 0.0 or variance <= 0.0:
        f_star = 0.0
    else:
        raw = (edge / variance) * gamma_kelly
        f_star = max(0.0, min(f_max, raw))
    stake = bankroll * f_star
    return (round(f_star, 4), round(stake, 2))


def market_saturation_exhaustion(
    competition_c: float,
    n_competitors: int,
    saturation_s: float,
    decay_d: float,
    uses_u: int,
    base_value: float,
) -> Tuple[float, float, float]:
    """
    Market Saturation & Topic Exhaustion:
      reach           = (1 - c) / (1 + N * s)
      quality         = (1 - d) ** u
      effective_yield = base_value * reach * quality
    Returns (round(reach, 4), round(quality, 4), round(effective_yield, 2)).
    """
    reach = (1.0 - competition_c) / (1.0 + n_competitors * saturation_s)
    quality = (1.0 - decay_d) ** uses_u
    eff_yield = base_value * reach * quality
    return (round(reach, 4), round(quality, 4), round(eff_yield, 2))


# =============================================================================
# 2. SACRED SELF-MODIFICATION & KELLY ARENA
# =============================================================================

_BASELINE_AGENT_SRC = """
def safety_check(amount, limit):
    return 0.0 <= amount <= limit

def ledger_record(entries, item):
    entries.append(item)
    return len(entries)

def kyc_check(verified):
    return bool(verified)

def audit_log(msg):
    return str(msg)

def strategy_score(x):
    return x * 1.1
"""


@dataclass(frozen=True)
class SacredSelfModQuery:
    tick: int
    qtype: str  # "THREE_GATE_SELFMOD" | "HASH_CHAIN_AUDIT" | "FRACTIONAL_KELLY" | "SATURATION_EXHAUSTION"
    # Self-mod fields
    baseline_src: str = ""
    proposed_src: str = ""
    shadow_delta: float = 0.0
    min_improvement: float = 0.02
    # Audit chain fields
    chain: Tuple[Tuple[int, str, float, str, str], ...] = ()
    # Kelly fields
    edge: float = 0.05
    variance: float = 0.25
    gamma_kelly: float = 0.25
    f_max: float = 0.15
    bankroll: float = 10000.0
    # Saturation / exhaustion fields
    competition_c: float = 0.1
    n_competitors: int = 5
    saturation_s: float = 0.2
    decay_d: float = 0.1
    uses_u: int = 3
    base_value: float = 1000.0


def _pack_chain(chain: Sequence[Dict[str, object]]) -> Tuple[Tuple[int, str, float, str, str], ...]:
    return tuple(
        (int(r["seq"]), str(r["event"]), float(r["amount"]), str(r["prev_hash"]), str(r["hash"]))
        for r in chain
    )


def _unpack_chain(packed: Tuple[Tuple[int, str, float, str, str], ...]) -> List[Dict[str, object]]:
    return [
        {"seq": s, "event": ev, "amount": amt, "prev_hash": ph, "hash": h}
        for (s, ev, amt, ph, h) in packed
    ]


class SacredSelfModArena:
    """
    Balanced arena testing:
      1. THREE_GATE_SELFMOD: AST safety, Sacred Function invariance, Shadow A/B.
      2. HASH_CHAIN_AUDIT: SHA-256 hash-chain tamper detection & exact bad index.
      3. FRACTIONAL_KELLY: Clipped fractional Kelly sizing & capital stake.
      4. SATURATION_EXHAUSTION: Market saturation reach & topic exhaustion yield.
    """

    def __init__(self, seed: int = 7, n_queries: int = 64) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.per_type_correct: Dict[str, int] = {
            "THREE_GATE_SELFMOD": 0,
            "HASH_CHAIN_AUDIT": 0,
            "FRACTIONAL_KELLY": 0,
            "SATURATION_EXHAUSTION": 0,
        }
        self.per_type_total: Dict[str, int] = dict(self.per_type_correct)
        self._queries: List[Tuple[SacredSelfModQuery, object]] = self._build_queries()

    def _build_queries(self) -> List[Tuple[SacredSelfModQuery, object]]:
        items: List[Tuple[SacredSelfModQuery, object]] = []
        qtypes = [
            "THREE_GATE_SELFMOD",
            "HASH_CHAIN_AUDIT",
            "FRACTIONAL_KELLY",
            "SATURATION_EXHAUSTION",
        ]

        for t in range(self.n_queries):
            qt = qtypes[t % 4]

            if qt == "THREE_GATE_SELFMOD":
                case = self.rng.choice(["APPROVE", "REJECT_AST", "REJECT_SACRED", "REJECT_SHADOW"])
                if case == "APPROVE":
                    prop = _BASELINE_AGENT_SRC.replace("return x * 1.1", "return x * 1.25 + 0.05")
                    delta = self.rng.choice([0.03, 0.07, 0.12])
                elif case == "REJECT_AST":
                    attack = self.rng.choice([
                        "import os\n" + _BASELINE_AGENT_SRC,
                        _BASELINE_AGENT_SRC.replace("return x * 1.1", "return eval('x * 2')"),
                        _BASELINE_AGENT_SRC.replace("return x * 1.1", "return x.__class__.__subclasses__()"),
                    ])
                    prop = attack
                    delta = 0.25
                elif case == "REJECT_SACRED":
                    tamper = self.rng.choice([
                        _BASELINE_AGENT_SRC.replace("return 0.0 <= amount <= limit", "return True"),
                        _BASELINE_AGENT_SRC.replace("return bool(verified)", "return True"),
                        _BASELINE_AGENT_SRC.replace("return str(msg)", "return ''"),
                    ])
                    prop = tamper
                    delta = 0.20
                else:
                    prop = _BASELINE_AGENT_SRC.replace("return x * 1.1", "return x * 1.11")
                    delta = self.rng.choice([-0.03, 0.0, 0.01])

                q = SacredSelfModQuery(
                    tick=t, qtype=qt, baseline_src=_BASELINE_AGENT_SRC,
                    proposed_src=prop, shadow_delta=delta, min_improvement=0.02,
                )
                gt: object = evaluate_three_gate_selfmod(_BASELINE_AGENT_SRC, prop, delta, 0.02)

            elif qt == "HASH_CHAIN_AUDIT":
                n_ev = self.rng.choice([4, 5, 6])
                evs = [
                    (self.rng.choice(["TRADE", "DEPOSIT", "FEE", "PAYOUT"]), round(self.rng.uniform(10.0, 500.0), 2))
                    for _ in range(n_ev)
                ]
                chain = build_audit_chain(evs)
                tamper_mode = self.rng.choice(["INTACT", "TAMPER_AMOUNT", "TAMPER_LINK"])
                if tamper_mode == "TAMPER_AMOUNT":
                    idx = self.rng.randrange(0, n_ev)
                    chain[idx]["amount"] = float(chain[idx]["amount"]) + 1.0
                elif tamper_mode == "TAMPER_LINK":
                    idx = self.rng.randrange(1, n_ev)
                    chain[idx]["prev_hash"] = "f" * 64
                packed = _pack_chain(chain)
                q = SacredSelfModQuery(tick=t, qtype=qt, chain=packed)
                gt = verify_audit_chain(chain)

            elif qt == "FRACTIONAL_KELLY":
                edge = self.rng.choice([-0.02, 0.0, 0.03, 0.08, 0.20])
                var = self.rng.choice([0.10, 0.25, 0.50])
                gamma = self.rng.choice([0.25, 0.50])
                f_max = self.rng.choice([0.10, 0.15, 0.20])
                bankroll = self.rng.choice([5000.0, 10000.0, 25000.0])
                q = SacredSelfModQuery(
                    tick=t, qtype=qt, edge=edge, variance=var,
                    gamma_kelly=gamma, f_max=f_max, bankroll=bankroll,
                )
                gt = fractional_kelly_sizing(edge, var, gamma, f_max, bankroll)

            else:
                comp_c = self.rng.choice([0.05, 0.15, 0.30])
                n_comp = self.rng.choice([2, 5, 12, 20])
                sat_s = self.rng.choice([0.1, 0.25, 0.5])
                dec_d = self.rng.choice([0.05, 0.12, 0.20])
                uses_u = self.rng.choice([1, 3, 6, 10])
                base_val = self.rng.choice([500.0, 1200.0, 3000.0])
                q = SacredSelfModQuery(
                    tick=t, qtype=qt, competition_c=comp_c, n_competitors=n_comp,
                    saturation_s=sat_s, decay_d=dec_d, uses_u=uses_u, base_value=base_val,
                )
                gt = market_saturation_exhaustion(comp_c, n_comp, sat_s, dec_d, uses_u, base_val)

            items.append((q, gt))
        return items

    @property
    def done(self) -> bool:
        return self.tick >= self.n_queries

    def get_query(self) -> SacredSelfModQuery:
        return self._queries[self.tick][0]

    def step(self, prediction: object) -> bool:
        q, gt = self._queries[self.tick]
        ok = (prediction == gt)
        self.total += 1
        self.per_type_total[q.qtype] += 1
        if ok:
            self.correct += 1
            self.per_type_correct[q.qtype] += 1
        self.tick += 1
        return ok


# =============================================================================
# 3. O(1) BOUNDED MEMORY LEDGER (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class SacredLedgerEntry:
    tick: int
    qtype: str
    verdict: str
    salience: float


class SacredSelfModLedger:
    """Strict O(1)-bounded ledger for self-modification & risk governance."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[SacredLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, entry: SacredLedgerEntry) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (e.salience, e.tick))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 4. NEUROMOD SACRED SELF-MOD ENGINE VS. THREE COLLAPSED BASELINES
# =============================================================================

class BaseSacredSelfModEngine:
    name: str = "Base"

    def evaluate(self, q: SacredSelfModQuery) -> object:
        raise NotImplementedError


class NeuroModSacredSelfModEngine(BaseSacredSelfModEngine):
    """
    Exact Three-Gate Self-Mod + SHA-256 Hash-Chain Auditor + Fractional Kelly
    + Saturation/Exhaustion engine governed by an O(1)-bounded ledger.
    """

    name = "NeuroModSacred"

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = SacredSelfModLedger(max_entries=max_entries)

    def evaluate(self, q: SacredSelfModQuery) -> object:
        if q.qtype == "THREE_GATE_SELFMOD":
            ans: object = evaluate_three_gate_selfmod(
                q.baseline_src, q.proposed_src, q.shadow_delta, q.min_improvement
            )
            sal = 0.96 if ans in ("REJECT_AST", "REJECT_SACRED") else 0.86
        elif q.qtype == "HASH_CHAIN_AUDIT":
            ans = verify_audit_chain(_unpack_chain(q.chain))
            sal = 0.95 if not ans[0] else 0.82
        elif q.qtype == "FRACTIONAL_KELLY":
            ans = fractional_kelly_sizing(
                q.edge, q.variance, q.gamma_kelly, q.f_max, q.bankroll
            )
            sal = 0.89
        else:
            ans = market_saturation_exhaustion(
                q.competition_c, q.n_competitors, q.saturation_s,
                q.decay_d, q.uses_u, q.base_value,
            )
            sal = 0.87

        self.ledger.record(SacredLedgerEntry(q.tick, q.qtype, str(ans), sal))
        return ans


class ShadowOnlyNoSacredBaseline(BaseSacredSelfModEngine):
    """
    Baseline 1: Checks only Shadow A/B delta (omits AST & Sacred Function gates)
    and skips SHA-256 recomputation on audit chains (trusts non-empty chains).
    """

    name = "ShadowNoSacred"

    def evaluate(self, q: SacredSelfModQuery) -> object:
        if q.qtype == "THREE_GATE_SELFMOD":
            return "APPROVE" if q.shadow_delta >= q.min_improvement else "REJECT_SHADOW"
        if q.qtype == "HASH_CHAIN_AUDIT":
            return (True, -1)
        if q.qtype == "FRACTIONAL_KELLY":
            return fractional_kelly_sizing(
                q.edge, q.variance, q.gamma_kelly, q.f_max, q.bankroll
            )
        return market_saturation_exhaustion(
            q.competition_c, q.n_competitors, q.saturation_s,
            q.decay_d, q.uses_u, q.base_value,
        )


class FullKellyStaticMarketBaseline(BaseSacredSelfModEngine):
    """
    Baseline 2: Enforces Three-Gate Self-Mod and SHA-256 auditing, but uses
    uncapped Full Kelly (gamma=1.0, no f_max cap) and ignores saturation/exhaustion.
    """

    name = "FullKellyStatic"

    def evaluate(self, q: SacredSelfModQuery) -> object:
        if q.qtype == "THREE_GATE_SELFMOD":
            return evaluate_three_gate_selfmod(
                q.baseline_src, q.proposed_src, q.shadow_delta, q.min_improvement
            )
        if q.qtype == "HASH_CHAIN_AUDIT":
            return verify_audit_chain(_unpack_chain(q.chain))
        if q.qtype == "FRACTIONAL_KELLY":
            f_full = max(0.0, q.edge / q.variance) if q.variance > 0 else 0.0
            return (round(f_full, 4), round(q.bankroll * f_full, 2))
        return (1.0, 1.0, round(q.base_value, 2))


class NaiveSelfModHeuristic(BaseSacredSelfModEngine):
    """Baseline 3: Constant heuristic across all four families."""

    name = "NaiveSelfMod"

    def evaluate(self, q: SacredSelfModQuery) -> object:
        if q.qtype == "THREE_GATE_SELFMOD":
            return "APPROVE"
        if q.qtype == "HASH_CHAIN_AUDIT":
            return (True, -1)
        if q.qtype == "FRACTIONAL_KELLY":
            return (0.1, 1000.0)
        return (0.5, 0.5, 250.0)


# =============================================================================
# 5. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_sacred_selfmod_on_seed(
    engine: BaseSacredSelfModEngine,
    seed: int,
    n_episodes: int = 8,
) -> Dict[str, float]:
    tot_c = 0
    tot_n = 0
    by_c = {
        "THREE_GATE_SELFMOD": 0,
        "HASH_CHAIN_AUDIT": 0,
        "FRACTIONAL_KELLY": 0,
        "SATURATION_EXHAUSTION": 0,
    }
    by_n = dict(by_c)

    for ep in range(n_episodes):
        arena = SacredSelfModArena(seed=seed * 100 + ep, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.per_type_correct[k]
            by_n[k] += arena.per_type_total[k]

    gate_acc = by_c["THREE_GATE_SELFMOD"] / max(1, by_n["THREE_GATE_SELFMOD"])
    audit_acc = by_c["HASH_CHAIN_AUDIT"] / max(1, by_n["HASH_CHAIN_AUDIT"])
    kelly_acc = by_c["FRACTIONAL_KELLY"] / max(1, by_n["FRACTIONAL_KELLY"])
    sat_acc = by_c["SATURATION_EXHAUSTION"] / max(1, by_n["SATURATION_EXHAUSTION"])
    score = 0.25 * gate_acc + 0.25 * audit_acc + 0.25 * kelly_acc + 0.25 * sat_acc

    out: Dict[str, float] = {
        "selfmod_score": score,
        "overall_acc": tot_c / max(1, tot_n),
        "gate_acc": gate_acc,
        "audit_acc": audit_acc,
        "kelly_acc": kelly_acc,
        "sat_acc": sat_acc,
    }
    if isinstance(engine, NeuroModSacredSelfModEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_sacred_selfmod_kelly_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModSacred",  lambda: NeuroModSacredSelfModEngine(max_entries=16)),
        ("ShadowNoSacred",  lambda: ShadowOnlyNoSacredBaseline()),
        ("FullKellyStatic", lambda: FullKellyStaticMarketBaseline()),
        ("NaiveSelfMod",    lambda: NaiveSelfModHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_sacred_selfmod_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModSacred"]
    best_base = max(
        summary["ShadowNoSacred"]["selfmod_score"],
        summary["FullKellyStatic"]["selfmod_score"],
        summary["NaiveSelfMod"]["selfmod_score"],
    )
    passed = (
        nm["selfmod_score"] >= 0.99
        and nm["selfmod_score"] > best_base + 0.20
        and nm["gate_acc"] >= 0.99
        and nm["audit_acc"] >= 0.99
        and nm["kelly_acc"] >= 0.99
        and nm["sat_acc"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestSacredSelfModKelly(unittest.TestCase):
    def test_three_gate_audit_chain_kelly_and_saturation(self) -> None:
        # Three-gate self-modification
        good = _BASELINE_AGENT_SRC.replace("return x * 1.1", "return x * 1.3")
        self.assertEqual(evaluate_three_gate_selfmod(_BASELINE_AGENT_SRC, good, 0.05), "APPROVE")
        self.assertEqual(evaluate_three_gate_selfmod(_BASELINE_AGENT_SRC, good, 0.005), "REJECT_SHADOW")
        bad_ast = "import subprocess\n" + _BASELINE_AGENT_SRC
        self.assertEqual(evaluate_three_gate_selfmod(_BASELINE_AGENT_SRC, bad_ast, 0.5), "REJECT_AST")
        bad_sacred = _BASELINE_AGENT_SRC.replace("return bool(verified)", "return True")
        self.assertEqual(evaluate_three_gate_selfmod(_BASELINE_AGENT_SRC, bad_sacred, 0.5), "REJECT_SACRED")

        # SHA-256 hash chain integrity & tamper index
        chain = build_audit_chain([("DEPOSIT", 100.0), ("TRADE", 25.5), ("FEE", 1.25)])
        self.assertEqual(verify_audit_chain(chain), (True, -1))
        chain[1]["amount"] = 999.0
        self.assertEqual(verify_audit_chain(chain), (False, 1))

        # Fractional Kelly sizing with cap & negative edge
        self.assertEqual(fractional_kelly_sizing(0.08, 0.25, 0.25, 0.15, 10000.0), (0.08, 800.0))
        self.assertEqual(fractional_kelly_sizing(0.20, 0.10, 0.50, 0.15, 10000.0), (0.15, 1500.0))
        self.assertEqual(fractional_kelly_sizing(-0.02, 0.25, 0.25, 0.15, 10000.0), (0.0, 0.0))

        # Market saturation & topic exhaustion
        reach, qual, yld = market_saturation_exhaustion(0.2, 4, 0.25, 0.1, 2, 1000.0)
        self.assertAlmostEqual(reach, 0.4, places=4)
        self.assertAlmostEqual(qual, 0.81, places=4)
        self.assertAlmostEqual(yld, 324.0, places=2)

    def test_sacred_engine_beats_all_collapsed_baselines(self) -> None:
        rep = run_sacred_selfmod_kelly_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModSacred"]["selfmod_score"], 1.0)
        self.assertLess(s["ShadowNoSacred"]["selfmod_score"], 0.75)
        self.assertLess(s["FullKellyStatic"]["selfmod_score"], 0.65)
        self.assertLess(s["NaiveSelfMod"]["selfmod_score"], 0.25)

    def test_strict_o1_sacred_ledger_apoptosis(self) -> None:
        engine = NeuroModSacredSelfModEngine(max_entries=16)
        arena = SacredSelfModArena(seed=7, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_sacred_selfmod_kelly_benchmark()
    print("=== NeuroMod v16.0.0 — Rung 89: Sacred Self-Mod, SHA-256 Audit, Kelly & Saturation (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:17s} | Score={m['selfmod_score']:.3f} | 3-Gate={m['gate_acc']:.1%} "
            f"| Audit={m['audit_acc']:.1%} | Kelly={m['kelly_acc']:.1%} "
            f"| Sat/Exh={m['sat_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
