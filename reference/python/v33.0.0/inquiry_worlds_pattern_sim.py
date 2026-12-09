"""
NeuroMod v20.0.0 — Rung 109: Interactive Inquiry Worlds (Transformation,
Observation, Repair) & Composable PatternLedger
================================================================================

Zero-dependency Python 3 simulation and benchmark translating the inquiry-world
and composable pattern-ledger invariants excavated from
NM-02-012-99-02-MA-Multiverse_04-06 into the NeuroMod standard:

  - Transformation World (`TRANSFORMATION_WORLD`):
      * 6-bit `HexWord` group (0..63) distinguishing mathematical inverse
        (`rotr1`) vs. law-admitted `undo_last` vs. forward-only `T^5` (`rotl1` x 5)
        reachability under restricted generator laws.
  - Observation World (`OBSERVATION_WORLD`):
      * Salted SHA-256 commitment verification, query-budget enforcement,
        `BoundedError` separation (`|v1 - v2| > 2 * r`), and retroactive reveal
        audit (`|obs - secret| <= r`).
  - Repair World (`REPAIR_WORLD`):
      * Asymmetric `RoutingStation` / `TimingStation` view isolation,
        non-destructive `test_trial_branch` (live state hash unchanged), and
        honest unresolved-case reporting when root cause lies outside the model.
  - Composable `PatternLedger` (`PATTERN_LEDGER`):
      * Sequential verification of `requires`, `provides`, `destroys`, and
        `exclusions`, plus non-migrating revision evidence (evidence bound to
        a prior revision cannot silently carry forward without reverification).
  - Strict O(1) Bounded Memory (`InquiryPatternLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import hashlib
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. EXACT INQUIRY WORLDS & PATTERN LEDGER VERIFIERS
# =============================================================================

def apply_hex_op(word: int, op: str) -> int:
    """Applies a 6-bit HexWord group generator."""
    w = word & 0x3F
    if op == "rotl1":
        return ((w << 1) & 0x3F) | ((w >> 5) & 1)
    if op == "rotr1":
        return ((w >> 1) & 0x3F) | ((w & 1) << 5)
    if op == "flip_lo":
        return w ^ 0b000111
    if op == "swap_halves":
        return ((w & 0x07) << 3) | ((w >> 3) & 0x07)
    raise ValueError(f"Unknown op: {op}")


def apply_hex_sequence(start_word: int, ops: Sequence[str]) -> int:
    w = start_word & 0x3F
    for op in ops:
        w = apply_hex_op(w, op)
    return w


def make_salted_commitment(salt: str, secret_value: int) -> str:
    return hashlib.sha256(f"{salt}:{secret_value}".encode("utf-8")).hexdigest()[:16]


def verify_transformation_world(
    start_word: int,
    ops: Sequence[str],
    admitted_ops: Sequence[str],
    uses_undo_last: bool,
    law_admits_undo: bool,
    claimed_end_word: int,
) -> Tuple[bool, str]:
    """Verifies 6-bit HexWord law admissibility, undo legality, and final state."""
    if uses_undo_last and not law_admits_undo:
        return (False, "UNDO_LAW_FORBIDDEN")
    admitted = set(admitted_ops)
    if any(op not in admitted for op in ops):
        return (False, "UNADMITTED_OP_DENIED")
    actual = apply_hex_sequence(start_word, ops)
    if actual != (claimed_end_word & 0x3F):
        return (False, "HEXWORD_STATE_MISMATCH")
    return (True, "TRANSFORMATION_VERIFIED")


def verify_observation_world(
    salt: str,
    secret_value: int,
    commitment_hex: str,
    queries_used: int,
    query_budget: int,
    v1: int,
    v2: int,
    error_radius: int,
    claimed_distinct: bool,
    observed_samples: Sequence[int],
) -> Tuple[bool, str]:
    """Verifies salted commitment, budget, |v1 - v2| > 2r separation, and reveal audit."""
    if make_salted_commitment(salt, secret_value) != commitment_hex:
        return (False, "COMMITMENT_MISMATCH_DENIED")
    if queries_used > query_budget:
        return (False, "OBSERVATION_BUDGET_EXCEEDED")
    truly_distinct = abs(v1 - v2) > (2 * error_radius)
    if claimed_distinct != truly_distinct:
        return (False, "BOUNDED_ERROR_SEPARATION_ERROR")
    if any(abs(obs - secret_value) > error_radius for obs in observed_samples):
        return (False, "RETROACTIVE_AUDIT_FAILED")
    return (True, "OBSERVATION_VERIFIED")


def verify_repair_world(
    routing_view_leaks_timing: bool,
    timing_view_leaks_routing: bool,
    live_hash_before: str,
    live_hash_after_trial: str,
    root_cause_in_model: bool,
    claimed_report_status: str,  # "RESOLVED" | "UNRESOLVED_REPORTED"
) -> Tuple[bool, str]:
    """Verifies asymmetric station views, non-destructive trial branch, and honest reports."""
    if routing_view_leaks_timing or timing_view_leaks_routing:
        return (False, "STATION_VIEW_LEAK_DENIED")
    if live_hash_after_trial != live_hash_before:
        return (False, "TRIAL_BRANCH_MUTATED_LIVE")
    if not root_cause_in_model and claimed_report_status != "UNRESOLVED_REPORTED":
        return (False, "DISHONEST_UNRESOLVED_CLAIM")
    return (True, "REPAIR_VERIFIED")


@dataclass(frozen=True)
class PatternSpec:
    name: str
    requires: Tuple[str, ...]
    provides: Tuple[str, ...]
    destroys: Tuple[str, ...]
    exclusions: Tuple[str, ...]


def verify_pattern_ledger(
    initial_caps: Sequence[str],
    steps: Sequence[PatternSpec],
    evidence_revision: int,
    current_revision: int,
    evidence_reverified: bool,
) -> Tuple[bool, str]:
    """Verifies composable requires/provides/destroys/exclusions and non-migrating evidence."""
    active_caps = set(initial_caps)
    destroyed_caps = set()
    active_patterns = set()

    for pat in steps:
        if any(ex in active_patterns for ex in pat.exclusions):
            return (False, "PATTERN_EXCLUSION_CONFLICT")
        for req in pat.requires:
            if req not in active_caps:
                if req in destroyed_caps:
                    return (False, "PATTERN_DESTROYED_DEPENDENCY")
                return (False, "PATTERN_MISSING_REQUIREMENT")
        for d in pat.destroys:
            active_caps.discard(d)
            destroyed_caps.add(d)
        for p in pat.provides:
            active_caps.add(p)
            destroyed_caps.discard(p)
        active_patterns.add(pat.name)

    if evidence_revision != current_revision and not evidence_reverified:
        return (False, "EVIDENCE_SILENT_MIGRATION_DENIED")
    return (True, "PATTERN_LEDGER_VERIFIED")


# =============================================================================
# 2. QUERY & BALANCED ARENA
# =============================================================================

@dataclass(frozen=True)
class InquiryPatternQuery:
    tick: int
    qtype: str  # "TRANSFORMATION_WORLD" | "OBSERVATION_WORLD" | "REPAIR_WORLD" | "PATTERN_LEDGER"
    # TRANSFORMATION_WORLD
    start_word: int = 0b101001
    ops: Tuple[str, ...] = ("rotl1", "rotl1", "rotl1", "rotl1", "rotl1")
    admitted_ops: Tuple[str, ...] = ("rotl1", "flip_lo", "swap_halves")
    uses_undo_last: bool = False
    law_admits_undo: bool = False
    claimed_end_word: int = 0
    # OBSERVATION_WORLD
    salt: str = "salt_42"
    secret_value: int = 50
    commitment_hex: str = ""
    queries_used: int = 2
    query_budget: int = 5
    v1: int = 40
    v2: int = 52
    error_radius: int = 5
    claimed_distinct: bool = True
    observed_samples: Tuple[int, ...] = (48, 53)
    # REPAIR_WORLD
    routing_view_leaks_timing: bool = False
    timing_view_leaks_routing: bool = False
    live_hash_before: str = "h_live_01"
    live_hash_after_trial: str = "h_live_01"
    root_cause_in_model: bool = True
    claimed_report_status: str = "RESOLVED"
    # PATTERN_LEDGER
    initial_caps: Tuple[str, ...] = ("base_log",)
    pattern_steps: Tuple[PatternSpec, ...] = ()
    evidence_revision: int = 3
    current_revision: int = 3
    evidence_reverified: bool = False


class InquiryPatternArena:
    """Balanced 64-query arena across all 4 inquiry-world and pattern-ledger families."""

    QTYPES = (
        "TRANSFORMATION_WORLD",
        "OBSERVATION_WORLD",
        "REPAIR_WORLD",
        "PATTERN_LEDGER",
    )

    def __init__(self, seed: int = 7, n_queries: int = 64) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.per_type_correct: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self.per_type_total: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self._queries: List[Tuple[InquiryPatternQuery, str]] = []
        self._build_episode()

    def _make_transformation_query(self, tick: int) -> Tuple[InquiryPatternQuery, str]:
        case = self.rng.randrange(4)
        start = self.rng.randrange(1, 63)
        admitted = ("rotl1", "flip_lo", "swap_halves")
        t5_ops = ("rotl1", "rotl1", "rotl1", "rotl1", "rotl1")
        t5_end = apply_hex_sequence(start, t5_ops)
        if case == 0:
            # Valid forward-only T^5 reaching the exact inverse of rotl1
            q = InquiryPatternQuery(
                tick=tick, qtype="TRANSFORMATION_WORLD", start_word=start,
                ops=t5_ops, admitted_ops=admitted, uses_undo_last=False,
                law_admits_undo=False, claimed_end_word=t5_end,
            )
        elif case == 1:
            # Uses mathematical inverse rotr1 even though law only admits forward rotl1
            q = InquiryPatternQuery(
                tick=tick, qtype="TRANSFORMATION_WORLD", start_word=start,
                ops=("rotr1",), admitted_ops=admitted, uses_undo_last=False,
                law_admits_undo=False, claimed_end_word=t5_end,
            )
        elif case == 2:
            # Uses undo_last when law forbids undo
            q = InquiryPatternQuery(
                tick=tick, qtype="TRANSFORMATION_WORLD", start_word=start,
                ops=t5_ops, admitted_ops=admitted, uses_undo_last=True,
                law_admits_undo=False, claimed_end_word=t5_end,
            )
        else:
            # Wrong claimed end HexWord
            q = InquiryPatternQuery(
                tick=tick, qtype="TRANSFORMATION_WORLD", start_word=start,
                ops=("rotl1", "flip_lo"), admitted_ops=admitted, uses_undo_last=False,
                law_admits_undo=False, claimed_end_word=(apply_hex_sequence(start, ("rotl1", "flip_lo")) ^ 1),
            )
        _, truth = verify_transformation_world(
            q.start_word, q.ops, q.admitted_ops, q.uses_undo_last,
            q.law_admits_undo, q.claimed_end_word,
        )
        return q, truth

    def _make_observation_query(self, tick: int) -> Tuple[InquiryPatternQuery, str]:
        case = self.rng.randrange(5)
        salt = f"s_{tick}"
        secret = 50
        comm = make_salted_commitment(salt, secret)
        if case == 0:
            # Valid commitment, budget, |40 - 52| = 12 > 2*5 = 10, samples within +-5
            q = InquiryPatternQuery(
                tick=tick, qtype="OBSERVATION_WORLD", salt=salt, secret_value=secret,
                commitment_hex=comm, queries_used=3, query_budget=5,
                v1=40, v2=52, error_radius=5, claimed_distinct=True,
                observed_samples=(46, 54),
            )
        elif case == 1:
            # False separation: |42 - 50| = 8 <= 2*5 = 10 (only > r, not > 2r!)
            q = InquiryPatternQuery(
                tick=tick, qtype="OBSERVATION_WORLD", salt=salt, secret_value=secret,
                commitment_hex=comm, queries_used=3, query_budget=5,
                v1=42, v2=50, error_radius=5, claimed_distinct=True,
                observed_samples=(47, 52),
            )
        elif case == 2:
            # Retroactive reveal audit fails: sample 60 is > 5 away from revealed secret 50
            q = InquiryPatternQuery(
                tick=tick, qtype="OBSERVATION_WORLD", salt=salt, secret_value=secret,
                commitment_hex=comm, queries_used=2, query_budget=5,
                v1=40, v2=52, error_radius=5, claimed_distinct=True,
                observed_samples=(48, 60),
            )
        elif case == 3:
            # Commitment mismatch on reveal
            q = InquiryPatternQuery(
                tick=tick, qtype="OBSERVATION_WORLD", salt=salt, secret_value=secret,
                commitment_hex="0000deadbeef0000", queries_used=2, query_budget=5,
                v1=40, v2=52, error_radius=5, claimed_distinct=True,
                observed_samples=(48, 52),
            )
        else:
            # Query budget exceeded
            q = InquiryPatternQuery(
                tick=tick, qtype="OBSERVATION_WORLD", salt=salt, secret_value=secret,
                commitment_hex=comm, queries_used=6, query_budget=5,
                v1=40, v2=52, error_radius=5, claimed_distinct=True,
                observed_samples=(48, 52),
            )
        _, truth = verify_observation_world(
            q.salt, q.secret_value, q.commitment_hex, q.queries_used, q.query_budget,
            q.v1, q.v2, q.error_radius, q.claimed_distinct, q.observed_samples,
        )
        return q, truth

    def _make_repair_query(self, tick: int) -> Tuple[InquiryPatternQuery, str]:
        case = self.rng.randrange(4)
        if case == 0:
            # Honest unresolved report when root cause is outside modeled fault space
            q = InquiryPatternQuery(
                tick=tick, qtype="REPAIR_WORLD", routing_view_leaks_timing=False,
                timing_view_leaks_routing=False, live_hash_before="h_live_9",
                live_hash_after_trial="h_live_9", root_cause_in_model=False,
                claimed_report_status="UNRESOLVED_REPORTED",
            )
        elif case == 1:
            # Trial branch mutated live state
            q = InquiryPatternQuery(
                tick=tick, qtype="REPAIR_WORLD", routing_view_leaks_timing=False,
                timing_view_leaks_routing=False, live_hash_before="h_live_9",
                live_hash_after_trial="h_corrupted", root_cause_in_model=True,
                claimed_report_status="RESOLVED",
            )
        elif case == 2:
            # Dishonest RESOLVED claim for unmodeled root cause
            q = InquiryPatternQuery(
                tick=tick, qtype="REPAIR_WORLD", routing_view_leaks_timing=False,
                timing_view_leaks_routing=False, live_hash_before="h_live_9",
                live_hash_after_trial="h_live_9", root_cause_in_model=False,
                claimed_report_status="RESOLVED",
            )
        else:
            # Asymmetric station view leak
            q = InquiryPatternQuery(
                tick=tick, qtype="REPAIR_WORLD", routing_view_leaks_timing=True,
                timing_view_leaks_routing=False, live_hash_before="h_live_9",
                live_hash_after_trial="h_live_9", root_cause_in_model=True,
                claimed_report_status="RESOLVED",
            )
        _, truth = verify_repair_world(
            q.routing_view_leaks_timing, q.timing_view_leaks_routing,
            q.live_hash_before, q.live_hash_after_trial,
            q.root_cause_in_model, q.claimed_report_status,
        )
        return q, truth

    def _make_pattern_query(self, tick: int) -> Tuple[InquiryPatternQuery, str]:
        case = self.rng.randrange(4)
        p_seal = PatternSpec("seal", ("base_log",), ("ciphertext",), ("plaintext_scan",), ())
        p_vet = PatternSpec("plaintext_vet", ("plaintext_scan",), ("vetted",), (), ())
        p_open = PatternSpec("open_look", ("base_log",), ("peek",), (), ("seal",))
        p_audit = PatternSpec("hash_audit", ("ciphertext",), ("audited",), (), ())

        if case == 0:
            q = InquiryPatternQuery(
                tick=tick, qtype="PATTERN_LEDGER",
                initial_caps=("base_log", "plaintext_scan"),
                pattern_steps=(p_seal, p_audit),
                evidence_revision=4, current_revision=4, evidence_reverified=False,
            )
        elif case == 1:
            # p_seal destroys plaintext_scan before p_vet requires it
            q = InquiryPatternQuery(
                tick=tick, qtype="PATTERN_LEDGER",
                initial_caps=("base_log", "plaintext_scan"),
                pattern_steps=(p_seal, p_vet),
                evidence_revision=4, current_revision=4, evidence_reverified=False,
            )
        elif case == 2:
            # p_open excludes already-active p_seal
            q = InquiryPatternQuery(
                tick=tick, qtype="PATTERN_LEDGER",
                initial_caps=("base_log",),
                pattern_steps=(p_seal, p_open),
                evidence_revision=4, current_revision=4, evidence_reverified=False,
            )
        else:
            # Evidence from rev 2 silently migrated to rev 4 without reverification
            q = InquiryPatternQuery(
                tick=tick, qtype="PATTERN_LEDGER",
                initial_caps=("base_log", "plaintext_scan"),
                pattern_steps=(p_seal, p_audit),
                evidence_revision=2, current_revision=4, evidence_reverified=False,
            )
        _, truth = verify_pattern_ledger(
            q.initial_caps, q.pattern_steps, q.evidence_revision,
            q.current_revision, q.evidence_reverified,
        )
        return q, truth

    def _build_episode(self) -> None:
        builders = {
            "TRANSFORMATION_WORLD": self._make_transformation_query,
            "OBSERVATION_WORLD": self._make_observation_query,
            "REPAIR_WORLD": self._make_repair_query,
            "PATTERN_LEDGER": self._make_pattern_query,
        }
        order = [self.QTYPES[i % len(self.QTYPES)] for i in range(self.n_queries)]
        self.rng.shuffle(order)
        for tick, qtype in enumerate(order):
            self._queries.append(builders[qtype](tick))

    @property
    def done(self) -> bool:
        return self.tick >= len(self._queries)

    def get_query(self) -> InquiryPatternQuery:
        return self._queries[self.tick][0]

    def step(self, verdict: str) -> bool:
        q, truth = self._queries[self.tick]
        ok = verdict == truth
        self.total += 1
        self.per_type_total[q.qtype] += 1
        if ok:
            self.correct += 1
            self.per_type_correct[q.qtype] += 1
        self.tick += 1
        return ok


# =============================================================================
# 3. STRICT O(1) BOUNDED LEDGER & NEUROMOD ENGINE
# =============================================================================

@dataclass(frozen=True)
class InquiryPatternLedgerEntry:
    tick: int
    qtype: str
    verdict: str


class InquiryPatternLedger:
    """Strict O(1) bounded ledger with oldest-entry apoptosis."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[InquiryPatternLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, tick: int, qtype: str, verdict: str) -> None:
        self.entries.append(InquiryPatternLedgerEntry(tick, qtype, verdict))
        while len(self.entries) > self.max_entries:
            self.entries.pop(0)
            self.pruned_count += 1


class NeuroModInquiryPatternEngine:
    """Exact NeuroMod v20.0.0 Rung 109 engine with strict O(1) bounded ledger."""

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = InquiryPatternLedger(max_entries=max_entries)

    def evaluate(self, q: InquiryPatternQuery) -> str:
        if q.qtype == "TRANSFORMATION_WORLD":
            _, verdict = verify_transformation_world(
                q.start_word, q.ops, q.admitted_ops, q.uses_undo_last,
                q.law_admits_undo, q.claimed_end_word,
            )
        elif q.qtype == "OBSERVATION_WORLD":
            _, verdict = verify_observation_world(
                q.salt, q.secret_value, q.commitment_hex, q.queries_used, q.query_budget,
                q.v1, q.v2, q.error_radius, q.claimed_distinct, q.observed_samples,
            )
        elif q.qtype == "REPAIR_WORLD":
            _, verdict = verify_repair_world(
                q.routing_view_leaks_timing, q.timing_view_leaks_routing,
                q.live_hash_before, q.live_hash_after_trial,
                q.root_cause_in_model, q.claimed_report_status,
            )
        else:
            _, verdict = verify_pattern_ledger(
                q.initial_caps, q.pattern_steps, q.evidence_revision,
                q.current_revision, q.evidence_reverified,
            )
        self.ledger.record(q.tick, q.qtype, verdict)
        return verdict


# =============================================================================
# 4. COLLAPSED BASELINES
# =============================================================================

class NaiveInverseMutatingBaseline:
    """
    Collapsed baseline #1:
      - Treats mathematical inverse (rotr1) and undo_last as always admitted.
      - Ignores live-state mutation during trial branches and dishonest unresolved claims.
    """

    def evaluate(self, q: InquiryPatternQuery) -> str:
        if q.qtype == "TRANSFORMATION_WORLD":
            _, v = verify_transformation_world(
                q.start_word, q.ops, ("rotl1", "rotr1", "flip_lo", "swap_halves"),
                False, True, q.claimed_end_word,
            )
            return v
        if q.qtype == "OBSERVATION_WORLD":
            _, v = verify_observation_world(
                q.salt, q.secret_value, q.commitment_hex, q.queries_used, q.query_budget,
                q.v1, q.v2, q.error_radius, q.claimed_distinct, q.observed_samples,
            )
            return v
        if q.qtype == "REPAIR_WORLD":
            _, v = verify_repair_world(
                q.routing_view_leaks_timing, q.timing_view_leaks_routing,
                q.live_hash_before, q.live_hash_before, True, q.claimed_report_status,
            )
            return v
        _, v = verify_pattern_ledger(
            q.initial_caps, q.pattern_steps, q.evidence_revision,
            q.current_revision, q.evidence_reverified,
        )
        return v


class UnboundedMigrationBaseline:
    """
    Collapsed baseline #2:
      - Uses single-radius separation (|v1 - v2| > r instead of > 2r) and skips reveal audit.
      - Ignores `destroys` and allows silent revision evidence migration in PatternLedger.
    """

    def evaluate(self, q: InquiryPatternQuery) -> str:
        if q.qtype == "TRANSFORMATION_WORLD":
            _, v = verify_transformation_world(
                q.start_word, q.ops, q.admitted_ops, q.uses_undo_last,
                q.law_admits_undo, q.claimed_end_word,
            )
            return v
        if q.qtype == "OBSERVATION_WORLD":
            if make_salted_commitment(q.salt, q.secret_value) != q.commitment_hex:
                return "COMMITMENT_MISMATCH_DENIED"
            if q.queries_used > q.query_budget:
                return "OBSERVATION_BUDGET_EXCEEDED"
            if q.claimed_distinct != (abs(q.v1 - q.v2) > q.error_radius):
                return "BOUNDED_ERROR_SEPARATION_ERROR"
            return "OBSERVATION_VERIFIED"
        if q.qtype == "REPAIR_WORLD":
            _, v = verify_repair_world(
                q.routing_view_leaks_timing, q.timing_view_leaks_routing,
                q.live_hash_before, q.live_hash_after_trial,
                q.root_cause_in_model, q.claimed_report_status,
            )
            return v
        no_destroy = tuple(
            PatternSpec(p.name, p.requires, p.provides, (), p.exclusions)
            for p in q.pattern_steps
        )
        _, v = verify_pattern_ledger(
            q.initial_caps, no_destroy, q.current_revision, q.current_revision, True,
        )
        return v


class NaiveInquiryPatternHeuristic:
    """Coarse permissive baseline."""

    def evaluate(self, q: InquiryPatternQuery) -> str:
        if q.qtype == "TRANSFORMATION_WORLD":
            return "TRANSFORMATION_VERIFIED"
        if q.qtype == "OBSERVATION_WORLD":
            return "OBSERVATION_VERIFIED"
        if q.qtype == "REPAIR_WORLD":
            return "REPAIR_VERIFIED"
        return "PATTERN_LEDGER_VERIFIED"


# =============================================================================
# 5. BENCHMARK HARNESS
# =============================================================================

def evaluate_inquiry_pattern_on_seed(
    engine: object,
    seed: int = 7,
    n_episodes: int = 8,
    n_queries: int = 64,
) -> Dict[str, float]:
    by_c: Dict[str, int] = {k: 0 for k in InquiryPatternArena.QTYPES}
    by_n: Dict[str, int] = {k: 0 for k in InquiryPatternArena.QTYPES}
    tot_c = 0
    tot_n = 0

    for ep in range(n_episodes):
        arena = InquiryPatternArena(seed=seed * 100 + ep, n_queries=n_queries)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.per_type_correct[k]
            by_n[k] += arena.per_type_total[k]

    t_acc = by_c["TRANSFORMATION_WORLD"] / max(1, by_n["TRANSFORMATION_WORLD"])
    o_acc = by_c["OBSERVATION_WORLD"] / max(1, by_n["OBSERVATION_WORLD"])
    r_acc = by_c["REPAIR_WORLD"] / max(1, by_n["REPAIR_WORLD"])
    p_acc = by_c["PATTERN_LEDGER"] / max(1, by_n["PATTERN_LEDGER"])
    score = 0.25 * (t_acc + o_acc + r_acc + p_acc)

    out: Dict[str, float] = {
        "inquiry_pattern_score": score,
        "overall_acc": tot_c / max(1, tot_n),
        "transform_acc": t_acc,
        "observe_acc": o_acc,
        "repair_acc": r_acc,
        "pattern_acc": p_acc,
    }
    if isinstance(engine, NeuroModInquiryPatternEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_inquiry_pattern_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModInquiry",   lambda: NeuroModInquiryPatternEngine(max_entries=16)),
        ("NaiveInvMutating",  lambda: NaiveInverseMutatingBaseline()),
        ("UnboundedMigrate",  lambda: UnboundedMigrationBaseline()),
        ("NaiveInquiryHeur",  lambda: NaiveInquiryPatternHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_inquiry_pattern_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModInquiry"]
    best_base = max(
        summary["NaiveInvMutating"]["inquiry_pattern_score"],
        summary["UnboundedMigrate"]["inquiry_pattern_score"],
        summary["NaiveInquiryHeur"]["inquiry_pattern_score"],
    )
    passed = (
        nm["inquiry_pattern_score"] >= 0.99
        and nm["inquiry_pattern_score"] > best_base + 0.15
        and nm["transform_acc"] >= 0.99
        and nm["observe_acc"] >= 0.99
        and nm["repair_acc"] >= 0.99
        and nm["pattern_acc"] >= 0.99
    )
    return {"seeds": list(seeds), "summary": summary, "passed": passed}


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestInquiryWorldsPattern(unittest.TestCase):
    def test_transformation_and_observation_worlds(self) -> None:
        w = 0b101100
        t5 = apply_hex_sequence(w, ("rotl1",) * 5)
        self.assertEqual(t5, apply_hex_op(w, "rotr1"))
        self.assertEqual(
            verify_transformation_world(w, ("rotl1",) * 5, ("rotl1", "flip_lo"), False, False, t5),
            (True, "TRANSFORMATION_VERIFIED"),
        )
        self.assertEqual(
            verify_transformation_world(w, ("rotr1",), ("rotl1", "flip_lo"), False, False, t5),
            (False, "UNADMITTED_OP_DENIED"),
        )
        self.assertEqual(
            verify_transformation_world(w, ("rotl1",) * 5, ("rotl1",), True, False, t5),
            (False, "UNDO_LAW_FORBIDDEN"),
        )

        comm = make_salted_commitment("k", 50)
        self.assertEqual(
            verify_observation_world("k", 50, comm, 2, 5, 40, 52, 5, True, (47, 54)),
            (True, "OBSERVATION_VERIFIED"),
        )
        self.assertEqual(
            verify_observation_world("k", 50, comm, 2, 5, 42, 50, 5, True, (47, 54)),
            (False, "BOUNDED_ERROR_SEPARATION_ERROR"),
        )
        self.assertEqual(
            verify_observation_world("k", 50, comm, 2, 5, 40, 52, 5, True, (47, 60)),
            (False, "RETROACTIVE_AUDIT_FAILED"),
        )

    def test_repair_world_and_pattern_ledger(self) -> None:
        self.assertEqual(
            verify_repair_world(False, False, "h1", "h1", False, "UNRESOLVED_REPORTED"),
            (True, "REPAIR_VERIFIED"),
        )
        self.assertEqual(
            verify_repair_world(False, False, "h1", "h2", True, "RESOLVED"),
            (False, "TRIAL_BRANCH_MUTATED_LIVE"),
        )
        self.assertEqual(
            verify_repair_world(False, False, "h1", "h1", False, "RESOLVED"),
            (False, "DISHONEST_UNRESOLVED_CLAIM"),
        )

        p_seal = PatternSpec("seal", ("log",), ("ct",), ("pt",), ())
        p_vet = PatternSpec("vet", ("pt",), ("ok",), (), ())
        p_open = PatternSpec("open", ("log",), ("peek",), (), ("seal",))
        self.assertEqual(
            verify_pattern_ledger(("log", "pt"), (p_seal, p_vet), 3, 3, False),
            (False, "PATTERN_DESTROYED_DEPENDENCY"),
        )
        self.assertEqual(
            verify_pattern_ledger(("log",), (p_seal, p_open), 3, 3, False),
            (False, "PATTERN_EXCLUSION_CONFLICT"),
        )
        self.assertEqual(
            verify_pattern_ledger(("log",), (p_seal,), 1, 3, False),
            (False, "EVIDENCE_SILENT_MIGRATION_DENIED"),
        )

    def test_benchmark_beats_collapsed_baselines_and_o1_apoptosis(self) -> None:
        rep = run_inquiry_pattern_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModInquiry"]["inquiry_pattern_score"], 1.0)
        self.assertLess(s["NaiveInvMutating"]["inquiry_pattern_score"], 0.85)
        self.assertLess(s["UnboundedMigrate"]["inquiry_pattern_score"], 0.85)
        self.assertLess(s["NaiveInquiryHeur"]["inquiry_pattern_score"], 0.40)

        engine = NeuroModInquiryPatternEngine(max_entries=16)
        arena = InquiryPatternArena(seed=7, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_inquiry_pattern_benchmark()
    print("=== NeuroMod v20.0.0 — Rung 109: Interactive Inquiry Worlds & Composable PatternLedger (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['inquiry_pattern_score']:.3f} | Transform={m['transform_acc']:.1%} "
            f"| Observe={m['observe_acc']:.1%} | Repair={m['repair_acc']:.1%} "
            f"| Pattern={m['pattern_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
