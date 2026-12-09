"""
NeuroMod v11.0.0 — Rung 62: Four-Region Predicate Classifier, Unknown-vs-Neither
Epistemic Separation & Carrier-Restriction Engine
================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
Parts I–II (Chapters 3.6, 10–14, 19, 129; EX01, EX19; Results G01–G05, G16) of
*A Mathematical Theory of Opposites* (`A_Mathematical_Theory_of_Opposites_20.md`):

  - Four Disjoint Membership Regions (G01–G02):
      R10 = A \ B, R01 = B \ A, R11 = A ∩ B, R00 = X \ (A ∪ B).
      Classifies classical predicate pairs into the exact 4 flag profiles
      (`COMPLEMENTARY`, `CONTRARY`, `SUBCONTRARY`, `OVERLAP_AND_GAP`),
      including empty-pole complements (A = ∅, B = X -> COMPLEMENTARY).
  - Unknown-vs-Neither Epistemic Separation (Ch. 12.8, Ch. 19.6–19.7, G16):
      An unknown membership (`None`) is NEVER a `00` neither-witness. Evaluates
      the exact family of compatible completions:
        * Settled `E=0` iff a definite `11` witness exists; settled `E=1` iff
          no admitted case can take signature `11`.
        * Settled `C=0` iff a definite `00` witness exists; settled `C=1` iff
          no admitted case can take signature `00`.
        * Emits `UNRESOLVED` whenever either flag varies across completions.
  - Carrier Restriction & Eligibility Filtering (Ch. 3.6, Ch. 10.7, Ch. 129.3, G03):
      Recomputes all witnesses strictly on the active eligible sub-carrier
      `V ∩ E0`, preventing excluded ambient witnesses from contaminating `V`.
  - Strict O(1) Bounded Memory (`AtlasWitnessLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


# =============================================================================
# 1. RELATIONAL CLASSIFICATION & EPISTEMIC SEPARATION ARENA
# =============================================================================

CLASSES: Tuple[str, ...] = (
    "COMPLEMENTARY",     # (E=1, C=1)
    "CONTRARY",          # (E=1, C=0)
    "SUBCONTRARY",       # (E=0, C=1)
    "OVERLAP_AND_GAP",   # (E=0, C=0)
    "UNRESOLVED",        # Multiple classes remain compatible with known entries
)


@dataclass
class PredicateQuery:
    query_idx: int
    ambient_cases: Tuple[str, ...]
    active_subset: Tuple[str, ...]               # Restricted carrier V ⊆ X
    eligible_subset: Tuple[str, ...]             # Eligible domain E0 ⊆ X
    p_obs: Dict[str, Optional[int]]              # 1=True, 0=False, None=Unknown
    q_obs: Dict[str, Optional[int]]              # 1=True, 0=False, None=Unknown
    query_kind: str                              # Task category for diagnostic tracking


def exact_settled_class(
    cases: Sequence[str],
    p_obs: Dict[str, Optional[int]],
    q_obs: Dict[str, Optional[int]],
) -> str:
    """
    Exact classical completion-family classifier (Ch. 14 & Ch. 19.6–19.7).
    Computes whether Exclusion (E) and Coverage (C) are settled across all
    classical completions of unknown entries on the given nonempty carrier.
    """
    if not cases:
        return "UNRESOLVED"

    has_def_11 = False
    can_be_11 = False
    has_def_00 = False
    can_be_00 = False

    for c in cases:
        p = p_obs.get(c, None)
        q = q_obs.get(c, None)

        if p == 1 and q == 1:
            has_def_11 = True
            can_be_11 = True
        elif (p in (1, None)) and (q in (1, None)):
            can_be_11 = True

        if p == 0 and q == 0:
            has_def_00 = True
            can_be_00 = True
        elif (p in (0, None)) and (q in (0, None)):
            can_be_00 = True

    e_flag: Optional[int]
    if has_def_11:
        e_flag = 0
    elif not can_be_11:
        e_flag = 1
    else:
        e_flag = None

    c_flag: Optional[int]
    if has_def_00:
        c_flag = 0
    elif not can_be_00:
        c_flag = 1
    else:
        c_flag = None

    if e_flag is None or c_flag is None:
        return "UNRESOLVED"
    if e_flag == 1 and c_flag == 1:
        return "COMPLEMENTARY"
    if e_flag == 1 and c_flag == 0:
        return "CONTRARY"
    if e_flag == 0 and c_flag == 1:
        return "SUBCONTRARY"
    return "OVERLAP_AND_GAP"


class RelationalAtlasArena:
    """
    48-query benchmark covering:
      - COMPLETE_FOUR_FLAG: Full classical tables (including empty-pole complements)
      - UNKNOWN_UNRESOLVED: Missing entries leaving E or C unsettled (must emit UNRESOLVED)
      - UNKNOWN_SETTLED:    Missing entries present, yet definite witnesses settle the class
      - RESTRICTED_CARRIER: Ambient witnesses excluded by V ⊆ X (must recompute on V)
      - INELIGIBLE_FILTER:  Out-of-domain cases outside E0 ⊆ X (must not count as 00)
    """

    def __init__(self, seed: int = 7, n_queries: int = 48) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.query_idx: int = 0
        self.done: bool = False

        self.total: int = 0
        self.correct: int = 0
        self.unknown_total: int = 0
        self.unknown_correct: int = 0
        self.restriction_total: int = 0
        self.restriction_correct: int = 0
        self.empty_pole_total: int = 0
        self.empty_pole_correct: int = 0

        self._current: PredicateQuery = self._spawn_query()
        self._truth: str = self._compute_truth(self._current)

    @staticmethod
    def _compute_truth(q: PredicateQuery) -> str:
        elig_set = set(q.eligible_subset)
        active = [c for c in q.active_subset if c in elig_set]
        return exact_settled_class(active, q.p_obs, q.q_obs)

    def _spawn_query(self) -> PredicateQuery:
        n_cases = self.rng.randint(4, 6)
        cases = tuple(f"x{i}" for i in range(n_cases))
        p_obs: Dict[str, Optional[int]] = {}
        q_obs: Dict[str, Optional[int]] = {}
        active = cases
        eligible = cases

        r = self.rng.random()
        if r < 0.20:
            # Empty-pole complement (G02): A = ∅, B = X or A = X, B = ∅
            kind = "EMPTY_POLE_COMPLEMENT"
            flip = self.rng.random() < 0.5
            for c in cases:
                p_obs[c] = 1 if flip else 0
                q_obs[c] = 0 if flip else 1
        elif r < 0.45:
            # Unknown entries leaving E or C genuinely unresolved (G16 / Ch. 19.7)
            kind = "UNKNOWN_UNRESOLVED"
            p_obs[cases[0]], q_obs[cases[0]] = 1, 0
            p_obs[cases[1]], q_obs[cases[1]] = 0, 1
            for c in cases[2:]:
                mode = self.rng.randrange(3)
                if mode == 0:
                    p_obs[c], q_obs[c] = 1, None
                elif mode == 1:
                    p_obs[c], q_obs[c] = None, 0
                else:
                    p_obs[c], q_obs[c] = None, None
        elif r < 0.65:
            # Unknown entries present, but definite witnesses settle the class (Ch. 19.7)
            kind = "UNKNOWN_SETTLED"
            p_obs[cases[0]], q_obs[cases[0]] = 1, 1  # definite both -> E=0
            p_obs[cases[1]], q_obs[cases[1]] = 0, 0  # definite neither -> C=0
            for c in cases[2:]:
                p_obs[c] = self.rng.choice((0, 1, None))
                q_obs[c] = self.rng.choice((0, 1, None))
        elif r < 0.85:
            # Carrier restriction (EX01 / Ch. 129.3 / G03): ambient b=11, d=00 excluded from V
            kind = "RESTRICTED_CARRIER"
            p_obs[cases[0]], q_obs[cases[0]] = 1, 0
            p_obs[cases[1]], q_obs[cases[1]] = 0, 1
            p_obs[cases[2]], q_obs[cases[2]] = 1, 1
            p_obs[cases[3]], q_obs[cases[3]] = 0, 0
            for c in cases[4:]:
                p_obs[c] = self.rng.choice((0, 1))
                q_obs[c] = self.rng.choice((0, 1))
            # Restrict V to exclude at least one of the 11 / 00 ambient witnesses
            sub_choice = self.rng.randrange(3)
            if sub_choice == 0:
                active = (cases[0], cases[1])            # COMPLEMENTARY on V
            elif sub_choice == 1:
                active = (cases[0], cases[1], cases[3])  # CONTRARY on V
            else:
                active = (cases[0], cases[1], cases[2])  # SUBCONTRARY on V
        else:
            # Eligibility filtering (Ch. 10.7): ineligible cases carry (0, 0) outside E0
            kind = "INELIGIBLE_FILTER"
            eligible = cases[:-1]
            for c in eligible:
                if self.rng.random() < 0.5:
                    p_obs[c], q_obs[c] = 1, 0
                else:
                    p_obs[c], q_obs[c] = 0, 1
            # Ineligible case looks like (0, 0) if not filtered
            p_obs[cases[-1]], q_obs[cases[-1]] = 0, 0

        return PredicateQuery(
            query_idx=self.query_idx,
            ambient_cases=cases,
            active_subset=active,
            eligible_subset=eligible,
            p_obs=p_obs,
            q_obs=q_obs,
            query_kind=kind,
        )

    def get_query(self) -> PredicateQuery:
        return self._current

    def step(self, prediction: str) -> bool:
        if self.done:
            return False
        ok = (prediction == self._truth)
        self.total += 1
        if ok:
            self.correct += 1
        if self._current.query_kind in ("UNKNOWN_UNRESOLVED", "UNKNOWN_SETTLED"):
            self.unknown_total += 1
            if ok:
                self.unknown_correct += 1
        if self._current.query_kind in ("RESTRICTED_CARRIER", "INELIGIBLE_FILTER"):
            self.restriction_total += 1
            if ok:
                self.restriction_correct += 1
        if self._current.query_kind == "EMPTY_POLE_COMPLEMENT":
            self.empty_pole_total += 1
            if ok:
                self.empty_pole_correct += 1

        self.query_idx += 1
        if self.query_idx >= self.n_queries:
            self.done = True
        else:
            self._current = self._spawn_query()
            self._truth = self._compute_truth(self._current)
        return ok


# =============================================================================
# 2. O(1) BOUNDED ATLAS WITNESS LEDGER (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class WitnessEntry:
    query_idx: int
    classification: str
    active_size: int
    salience: float


class AtlasWitnessLedger:
    """Strict O(1)-bounded ledger of relational classifications and witnesses."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[WitnessEntry] = []
        self.pruned_count: int = 0

    def record(self, entry: WitnessEntry) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (e.salience, e.query_idx))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 3. NEUROMOD RELATIONAL ATLAS AGENT VS. THREE BASELINES
# =============================================================================

class BaseAtlasAgent:
    name: str = "Base"

    def classify(self, q: PredicateQuery) -> str:
        raise NotImplementedError


class NeuroModRelationalAtlasAgent(BaseAtlasAgent):
    """
    Operationalizes Parts I–II of *A Mathematical Theory of Opposites*:
      1. Restricts strictly to the active eligible carrier `V ∩ E0`.
      2. Preserves unknown (`None`) as compatible completion sets rather than
         fabricating `00` neither-witnesses (G16).
      3. Evaluates exact 4-region Exclusion (E) and Coverage (C), including
         empty-pole complements (G02).
      4. Maintains strict O(1) `AtlasWitnessLedger` (`max_entries=16`).
    """

    name = "NeuroModAtlas"

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = AtlasWitnessLedger(max_entries=max_entries)

    def classify(self, q: PredicateQuery) -> str:
        elig_set = set(q.eligible_subset)
        active = [c for c in q.active_subset if c in elig_set]
        pred = exact_settled_class(active, q.p_obs, q.q_obs)
        sal = 0.90 if pred == "UNRESOLVED" else 0.70
        self.ledger.record(WitnessEntry(q.query_idx, pred, len(active), sal))
        return pred


class UnknownAsFalseClassifier(BaseAtlasAgent):
    """Baseline 1 (Violates G16): Treats unknown `None` as `0`, fabricating `00` neither-witnesses."""
    name = "UnknownAsFalse"

    def classify(self, q: PredicateQuery) -> str:
        elig_set = set(q.eligible_subset)
        active = [c for c in q.active_subset if c in elig_set]
        p_filled = {c: (0 if q.p_obs.get(c) is None else q.p_obs[c]) for c in active}
        q_filled = {c: (0 if q.q_obs.get(c) is None else q.q_obs[c]) for c in active}
        return exact_settled_class(active, p_filled, q_filled)


class IgnoreRestrictionClassifier(BaseAtlasAgent):
    """Baseline 2 (Violates G03 / Ch. 10.7): Classifies on full ambient X, ignoring V and E0."""
    name = "IgnoreRestriction"

    def classify(self, q: PredicateQuery) -> str:
        return exact_settled_class(q.ambient_cases, q.p_obs, q.q_obs)


class NonEmptyPoleHeuristic(BaseAtlasAgent):
    """Baseline 3 (Violates G02 & G16): Rejects empty-pole complements and guesses on unknowns."""
    name = "NonEmptyHeuristic"

    def classify(self, q: PredicateQuery) -> str:
        elig_set = set(q.eligible_subset)
        active = [c for c in q.active_subset if c in elig_set]
        p_pos = sum(1 for c in active if q.p_obs.get(c) == 1)
        q_pos = sum(1 for c in active if q.q_obs.get(c) == 1)
        both = sum(1 for c in active if q.p_obs.get(c) == 1 and q.q_obs.get(c) == 1)
        neither = sum(1 for c in active if q.p_obs.get(c) == 0 and q.q_obs.get(c) == 0)
        if p_pos == 0 or q_pos == 0:
            return "CONTRARY"
        if both == 0 and neither == 0:
            return "COMPLEMENTARY"
        if both == 0 and neither > 0:
            return "CONTRARY"
        if both > 0 and neither == 0:
            return "SUBCONTRARY"
        return "OVERLAP_AND_GAP"


# =============================================================================
# 4. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_four_region_on_seed(
    agent: BaseAtlasAgent,
    seed: int,
    n_episodes: int = 12,
) -> Dict[str, float]:
    acc_sum = 0.0
    unk_sum = 0.0
    res_sum = 0.0
    emp_sum = 0.0

    for ep in range(n_episodes):
        arena = RelationalAtlasArena(seed=seed * 100 + ep, n_queries=48)
        while not arena.done:
            q = arena.get_query()
            pred = agent.classify(q)
            arena.step(pred)
        acc_sum += arena.correct / max(1, arena.total)
        unk_sum += arena.unknown_correct / max(1, arena.unknown_total)
        res_sum += arena.restriction_correct / max(1, arena.restriction_total)
        emp_sum += arena.empty_pole_correct / max(1, arena.empty_pole_total)

    n = max(1, n_episodes)
    overall_acc = acc_sum / n
    unknown_acc = unk_sum / n
    restrict_acc = res_sum / n
    empty_pole_acc = emp_sum / n

    atlas_score = (
        0.35 * overall_acc
        + 0.25 * unknown_acc
        + 0.25 * restrict_acc
        + 0.15 * empty_pole_acc
    )

    out: Dict[str, float] = {
        "atlas_score": atlas_score,
        "overall_acc": overall_acc,
        "unknown_acc": unknown_acc,
        "restrict_acc": restrict_acc,
        "empty_pole_acc": empty_pole_acc,
    }
    if isinstance(agent, NeuroModRelationalAtlasAgent):
        out["ledger_retained"] = float(len(agent.ledger.entries))
        out["ledger_pruned"] = float(agent.ledger.pruned_count)
    return out


def run_four_region_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModAtlas",     lambda: NeuroModRelationalAtlasAgent(max_entries=16)),
        ("UnknownAsFalse",    lambda: UnknownAsFalseClassifier()),
        ("IgnoreRestriction", lambda: IgnoreRestrictionClassifier()),
        ("NonEmptyHeuristic", lambda: NonEmptyPoleHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_four_region_on_seed(fac(), seed=s, n_episodes=12))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModAtlas"]
    best_base = max(
        summary["UnknownAsFalse"]["atlas_score"],
        summary["IgnoreRestriction"]["atlas_score"],
        summary["NonEmptyHeuristic"]["atlas_score"],
    )
    passed = (
        nm["atlas_score"] >= 0.99
        and nm["atlas_score"] > best_base + 0.20
        and nm["unknown_acc"] >= 0.99
        and nm["restrict_acc"] >= 0.99
        and nm["empty_pole_acc"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 5. UNIT TESTS
# =============================================================================

class TestOppositesFourRegion(unittest.TestCase):
    def test_four_region_atlas_beats_epistemic_and_restriction_baselines(self) -> None:
        rep = run_four_region_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModAtlas"]["atlas_score"], 1.0)
        self.assertLess(s["UnknownAsFalse"]["unknown_acc"], 0.65)
        self.assertLess(s["IgnoreRestriction"]["restrict_acc"], 0.25)
        self.assertEqual(s["NonEmptyHeuristic"]["empty_pole_acc"], 0.0)

    def test_strict_o1_atlas_witness_ledger_apoptosis(self) -> None:
        led = AtlasWitnessLedger(max_entries=12)
        for i in range(48):
            led.record(WitnessEntry(i, "COMPLEMENTARY", 4, 0.7))
        self.assertLessEqual(len(led.entries), 12)
        self.assertEqual(led.pruned_count, 36)


if __name__ == "__main__":
    report = run_four_region_benchmark()
    print("=== NeuroMod v11.0.0 — Rung 62: Four-Region Predicate Classifier & Epistemic Separation (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['atlas_score']:.3f} | Overall={m['overall_acc']:.1%} "
            f"| Unk={m['unknown_acc']:.1%} | Restr={m['restrict_acc']:.1%} "
            f"| EmptyPole={m['empty_pole_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
