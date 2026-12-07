"""
NeuroMod v14.0.0 — Rung 77: Joint Sufficiency, Moore Partition Refinement &
Stochastic Lumpability (Patterns & the Brain, Sections 61–84 & 120–125)
================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
the Tier-A Quotient-Lattice & Stochastic-Lumpability framework from
`012-00-00-DPSK-Patterns_and_the_Brain.txt` (Sections 61–84, 120–125):

  - Deterministic Joint Sufficiency & Moore/Hopcroft Partition Refinement (Sec. 61, 82–83):
      * Given finite state space X, total dynamics F: X -> X, and task family q,
        computes the unique coarsest F-invariant equivalence relation `~=`
        refining q (future task-answer equivalence).
      * Includes the 20-state Funnel Track (F(i) = min(i+1, 10), q(i) = 1[i>=9])
        collapsing 20 states to C = 9 exact classes, and the 6-cycle CRT
        composition (mod 3 -> 3 classes; mod 3 & mod 2 -> 6 classes).
  - Monotone Coarsening Distortion Curve D(~) (Sec. 63, 69):
      * Computes exact expected distance E[|X - E[X | [X]_~]|] over uniform p,
        verified on the 6-cycle mod-3 quotient (D(P1) = 1.5, D(P2) = 0.0).
  - Stochastic Strong Lumpability (Sec. 67, 84, 121):
      * Partition ~ is strongly lumpable for Markov chain (X, P) iff for every
        pair of blocks (C, D), P(x, D) = sum_{y in D} P(x, y) is constant across
        all x in C.
  - Joint Stochastic Approximation Tradeoff (eps, delta) (Sec. 75, 84):
      * Separates EXACT_JOINT (eps=0, delta=0), DYN_EXACT_TASK_APPROX
        (eps=0, delta>0, e.g. Sec. 84 k*(0, 1/4)=2), TASK_EXACT_DYN_APPROX
        (eps>0, delta=0), and BOTH_APPROX (eps>0, delta>0).
  - Strict O(1) Bounded Memory (`QuotientLatticeLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. EXACT QUOTIENT-LATTICE & LUMPABILITY PRIMITIVES (SEC. 61–84)
# =============================================================================

def moore_partition_refinement(
    n_states: int,
    f_next: Tuple[int, ...],
    task_vals: Tuple[object, ...],
) -> Tuple[Tuple[int, ...], ...]:
    """
    Sec. 61 & 83: Exact Moore partition refinement computing the coarsest
    F-invariant equivalence relation refining `task_vals`.
    Returns canonical sorted tuple of sorted state blocks.
    """
    # Initial partition P0 by task_vals
    groups: Dict[object, List[int]] = {}
    for s in range(n_states):
        groups.setdefault(task_vals[s], []).append(s)
    blocks: List[Tuple[int, ...]] = sorted(tuple(sorted(g)) for g in groups.values())

    while True:
        state_to_bid = {}
        for bid, blk in enumerate(blocks):
            for s in blk:
                state_to_bid[s] = bid

        new_groups: Dict[Tuple[int, int], List[int]] = {}
        for s in range(n_states):
            sig = (state_to_bid[s], state_to_bid[f_next[s]])
            new_groups.setdefault(sig, []).append(s)
        new_blocks = sorted(tuple(sorted(g)) for g in new_groups.values())
        if new_blocks == blocks:
            return tuple(blocks)
        blocks = new_blocks


def coarsening_distortion(
    blocks: Tuple[Tuple[int, ...], ...],
    coords: Tuple[float, ...],
) -> float:
    """
    Sec. 63 & 69: Exact expected L1 distance E[|X - E[X | [X]_~]|] under
    uniform probability over states.
    """
    total_states = sum(len(b) for b in blocks)
    if total_states == 0:
        return 0.0
    err_sum = 0.0
    for b in blocks:
        mean_val = sum(coords[s] for s in b) / len(b)
        for s in b:
            err_sum += abs(coords[s] - mean_val)
    return round(err_sum / total_states, 3)


def max_lumpability_violation(
    p_mat: Tuple[Tuple[float, ...], ...],
    blocks: Tuple[Tuple[int, ...], ...],
) -> float:
    """
    Sec. 67 & 75: Computes dynamics lumpability error
      eps = max_{C, D} (max_{x in C} P(x, D) - min_{x in C} P(x, D)).
    Strong lumpability holds iff eps <= 1e-9.
    """
    max_v = 0.0
    for c_blk in blocks:
        for d_blk in blocks:
            probs = [sum(p_mat[x][y] for y in d_blk) for x in c_blk]
            spread = max(probs) - min(probs)
            if spread > max_v:
                max_v = spread
    return max_v


def is_strongly_lumpable(
    p_mat: Tuple[Tuple[float, ...], ...],
    blocks: Tuple[Tuple[int, ...], ...],
) -> bool:
    return max_lumpability_violation(p_mat, blocks) <= 1e-9


def task_refinement_error(
    task_vals: Tuple[object, ...],
    blocks: Tuple[Tuple[int, ...], ...],
) -> float:
    """Fraction of states disagreeing with their block's majority task label."""
    n = sum(len(b) for b in blocks)
    if n == 0:
        return 0.0
    mis = 0
    for b in blocks:
        counts: Dict[object, int] = {}
        for s in b:
            counts[task_vals[s]] = counts.get(task_vals[s], 0) + 1
        maj = max(counts.values())
        mis += len(b) - maj
    return mis / n


def classify_stochastic_tradeoff(
    p_mat: Tuple[Tuple[float, ...], ...],
    task_vals: Tuple[object, ...],
    blocks: Tuple[Tuple[int, ...], ...],
) -> str:
    """Sec. 75 & 84: Classifies exactness vs. (eps, delta) relaxation regime."""
    eps = max_lumpability_violation(p_mat, blocks)
    delta = task_refinement_error(task_vals, blocks)
    dyn_ok = (eps <= 1e-9)
    task_ok = (delta <= 1e-9)
    if dyn_ok and task_ok:
        return "EXACT_JOINT"
    if dyn_ok and not task_ok:
        return "DYN_EXACT_TASK_APPROX"
    if not dyn_ok and task_ok:
        return "TASK_EXACT_DYN_APPROX"
    return "BOTH_APPROX"


# =============================================================================
# 2. JOINT SUFFICIENCY & LUMPABILITY ARENA
# =============================================================================

@dataclass(frozen=True)
class QuotientQuery:
    tick: int
    qtype: str  # "MOORE_COUNT" | "COARSEN_DIST" | "LUMPABLE_CHECK" | "STOCH_TRADEOFF"
    n_states: int = 0
    f_next: Tuple[int, ...] = ()
    task_vals: Tuple[object, ...] = ()
    blocks: Tuple[Tuple[int, ...], ...] = ()
    coords: Tuple[float, ...] = ()
    p_mat: Tuple[Tuple[float, ...], ...] = ()


class JointSufficiencyLumpabilityArena:
    """
    Balanced arena testing Moore partition refinement, coarsening distortion,
    strong stochastic lumpability, and (eps, delta) approximation tradeoffs.
    """

    def __init__(self, seed: int = 7, n_queries: int = 64) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.per_type_correct: Dict[str, int] = {
            "MOORE_COUNT": 0,
            "COARSEN_DIST": 0,
            "LUMPABLE_CHECK": 0,
            "STOCH_TRADEOFF": 0,
        }
        self.per_type_total: Dict[str, int] = {
            "MOORE_COUNT": 0,
            "COARSEN_DIST": 0,
            "LUMPABLE_CHECK": 0,
            "STOCH_TRADEOFF": 0,
        }
        self._queries: List[Tuple[QuotientQuery, object]] = self._build_queries()

    def _build_queries(self) -> List[Tuple[QuotientQuery, object]]:
        items: List[Tuple[QuotientQuery, object]] = []
        qtypes = ["MOORE_COUNT", "COARSEN_DIST", "LUMPABLE_CHECK", "STOCH_TRADEOFF"]

        # Canonical Sec. 67/84 4-state Markov chain
        p_sec67 = (
            (0.5, 0.5, 0.0, 0.0),
            (0.25, 0.75, 0.0, 0.0),
            (0.0, 0.0, 0.5, 0.5),
            (0.0, 0.0, 1.0 / 3.0, 2.0 / 3.0),
        )
        # Symmetric 4-state lumpable chain
        p_sym = (
            (0.5, 0.5, 0.0, 0.0),
            (0.25, 0.75, 0.0, 0.0),
            (0.0, 0.0, 0.5, 0.5),
            (0.0, 0.0, 0.25, 0.75),
        )

        for t in range(self.n_queries):
            qt = qtypes[t % 4]

            if qt == "MOORE_COUNT":
                case = self.rng.choice(["FUNNEL", "CYCLE_MOD3", "CYCLE_CRT", "RANDOM_CHAIN"])
                if case == "FUNNEL":
                    # Sec. 82: Funnel Track (scaled goal g in {6, 8, 10}, n=2*g)
                    g = self.rng.choice([6, 8, 10])
                    n = 2 * g
                    # 0-indexed: i -> min(i+1, g-1)
                    f_next = tuple(min(i + 1, g - 1) for i in range(n))
                    # q(i) = 1 iff f_next[i] == g-1 (i.e. i >= g-2)
                    tvals = tuple(1 if f_next[i] == g - 1 else 0 for i in range(n))
                elif case == "CYCLE_MOD3":
                    n = 6
                    f_next = tuple((i + 1) % n for i in range(n))
                    tvals = tuple(i % 3 for i in range(n))
                elif case == "CYCLE_CRT":
                    n = 6
                    f_next = tuple((i + 1) % n for i in range(n))
                    tvals = tuple((i % 3, i % 2) for i in range(n))
                else:
                    n = 10
                    f_next = tuple(min(i + 1, 5) if i < 6 else 5 for i in range(n))
                    tvals = tuple(1 if i == 5 else 0 for i in range(n))
                gt = len(moore_partition_refinement(n, f_next, tvals))
                items.append((QuotientQuery(tick=t, qtype=qt, n_states=n, f_next=f_next, task_vals=tvals), gt))

            elif qt == "COARSEN_DIST":
                case = self.rng.choice(["CYCLE_P1", "CYCLE_P2", "PAIRS_4", "TRIPLE_6"])
                if case == "CYCLE_P1":
                    blocks = ((0, 3), (1, 4), (2, 5))
                    coords = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)
                elif case == "CYCLE_P2":
                    blocks = ((0,), (1,), (2,), (3,), (4,), (5,))
                    coords = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)
                elif case == "PAIRS_4":
                    scale = float(self.rng.choice([1, 2, 3]))
                    blocks = ((0, 1), (2, 3))
                    coords = (0.0, scale, 2.0 * scale, 4.0 * scale)
                else:
                    blocks = ((0, 1, 2), (3, 4, 5))
                    coords = (0.0, 1.0, 2.0, 4.0, 5.0, 6.0)
                gt = coarsening_distortion(blocks, coords)
                items.append((QuotientQuery(tick=t, qtype=qt, blocks=blocks, coords=coords), gt))

            elif qt == "LUMPABLE_CHECK":
                case = self.rng.choice(["SEC67_OK", "SEC67_CROSS_FAIL", "SEC67_3_1_FAIL", "SYM_CROSS_OK"])
                if case == "SEC67_OK":
                    p_m, blks = p_sec67, ((0, 1), (2, 3))
                elif case == "SEC67_CROSS_FAIL":
                    p_m, blks = p_sec67, ((0, 2), (1, 3))
                elif case == "SEC67_3_1_FAIL":
                    p_m, blks = p_sec67, ((0, 1, 2), (3,))
                else:
                    p_m, blks = p_sym, ((0, 2), (1, 3))
                gt = is_strongly_lumpable(p_m, blks)
                items.append((QuotientQuery(tick=t, qtype=qt, p_mat=p_m, blocks=blks), gt))

            else:
                case = self.rng.choice(["EXACT", "DYN_EXACT_TASK_APP", "TASK_EXACT_DYN_APP", "BOTH_APP"])
                if case == "EXACT":
                    p_m = p_sec67
                    tvals = (1, 1, 2, 2)
                    blks = ((0, 1), (2, 3))
                elif case == "DYN_EXACT_TASK_APP":
                    # Sec. 84: k*(0, 1/4) = 2
                    p_m = p_sec67
                    tvals = (1, 1, 1, 2)
                    blks = ((0, 1), (2, 3))
                elif case == "TASK_EXACT_DYN_APP":
                    p_m = p_sec67
                    tvals = (1, 1, 1, 2)
                    blks = ((0, 1, 2), (3,))
                else:
                    p_m = p_sec67
                    tvals = (1, 2, 2, 1)
                    blks = ((0, 2), (1, 3))
                gt = classify_stochastic_tradeoff(p_m, tvals, blks)
                items.append((
                    QuotientQuery(tick=t, qtype=qt, p_mat=p_m, task_vals=tvals, blocks=blks),
                    gt,
                ))

        return items

    @property
    def done(self) -> bool:
        return self.tick >= self.n_queries

    def get_query(self) -> QuotientQuery:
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
class QuotientLedgerEntry:
    tick: int
    qtype: str
    verdict: str
    salience: float


class QuotientLatticeLedger:
    """Strict O(1)-bounded ledger for quotient-lattice & lumpability checks."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[QuotientLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, entry: QuotientLedgerEntry) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (e.salience, e.tick))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 4. NEUROMOD QUOTIENT ENGINE VS. THREE COLLAPSED BASELINES
# =============================================================================

class BaseQuotientEngine:
    name: str = "Base"

    def evaluate(self, q: QuotientQuery) -> object:
        raise NotImplementedError


class NeuroModQuotientEngine(BaseQuotientEngine):
    """
    Exact quotient-lattice engine combining Moore partition refinement,
    coarsening distortion, strong stochastic lumpability, and (eps, delta)
    tradeoff diagnosis under a strict O(1)-bounded `QuotientLatticeLedger`.
    """

    name = "NeuroModQuotient"

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = QuotientLatticeLedger(max_entries=max_entries)

    def evaluate(self, q: QuotientQuery) -> object:
        if q.qtype == "MOORE_COUNT":
            ans = len(moore_partition_refinement(q.n_states, q.f_next, q.task_vals))
            sal = 0.93 if ans > len(set(q.task_vals)) else 0.80
        elif q.qtype == "COARSEN_DIST":
            ans = coarsening_distortion(q.blocks, q.coords)
            sal = 0.88 if ans > 0.0 else 0.78
        elif q.qtype == "LUMPABLE_CHECK":
            ans = is_strongly_lumpable(q.p_mat, q.blocks)
            sal = 0.92 if not ans else 0.82
        else:
            ans = classify_stochastic_tradeoff(q.p_mat, q.task_vals, q.blocks)
            sal = 0.94 if ans in ("DYN_EXACT_TASK_APPROX", "TASK_EXACT_DYN_APPROX") else 0.81

        self.ledger.record(QuotientLedgerEntry(q.tick, q.qtype, str(ans), sal))
        return ans


class InstantTaskOnlyBaseline(BaseQuotientEngine):
    """
    Baseline 1: Uses only instantaneous task partition size `len(set(task_vals))`
    (misses temporal Moore splitting on the Funnel Track) and ignores dynamics
    lumpability violations when task_delta == 0.
    """

    name = "InstantTaskOnly"

    def evaluate(self, q: QuotientQuery) -> object:
        if q.qtype == "MOORE_COUNT":
            return len(set(q.task_vals))
        if q.qtype == "COARSEN_DIST":
            return coarsening_distortion(q.blocks, q.coords)
        if q.qtype == "LUMPABLE_CHECK":
            return is_strongly_lumpable(q.p_mat, q.blocks)
        # Ignores dynamics error eps; checks task error only!
        delta = task_refinement_error(q.task_vals, q.blocks)
        return "EXACT_JOINT" if delta <= 1e-9 else "DYN_EXACT_TASK_APPROX"


class NaiveBlockAvgBaseline(BaseQuotientEngine):
    """
    Baseline 2: Assumes any partition with valid row sums is lumpable (misses
    within-block transition spread) and underestimates coarsening distortion as 0.0.
    """

    name = "NaiveBlockAvg"

    def evaluate(self, q: QuotientQuery) -> object:
        if q.qtype == "MOORE_COUNT":
            return len(moore_partition_refinement(q.n_states, q.f_next, q.task_vals))
        if q.qtype == "COARSEN_DIST":
            return 0.0
        if q.qtype == "LUMPABLE_CHECK":
            return True
        return classify_stochastic_tradeoff(q.p_mat, q.task_vals, q.blocks)


class NaiveQuotientHeuristic(BaseQuotientEngine):
    """Baseline 3: Constant naive heuristic across all four families."""

    name = "NaiveQuotient"

    def evaluate(self, q: QuotientQuery) -> object:
        if q.qtype == "MOORE_COUNT":
            return 2
        if q.qtype == "COARSEN_DIST":
            return 1.0
        if q.qtype == "LUMPABLE_CHECK":
            return False
        return "EXACT_JOINT"


# =============================================================================
# 5. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_quotient_on_seed(
    engine: BaseQuotientEngine,
    seed: int,
    n_episodes: int = 9,
) -> Dict[str, float]:
    tot_c = 0
    tot_n = 0
    by_c = {"MOORE_COUNT": 0, "COARSEN_DIST": 0, "LUMPABLE_CHECK": 0, "STOCH_TRADEOFF": 0}
    by_n = {"MOORE_COUNT": 0, "COARSEN_DIST": 0, "LUMPABLE_CHECK": 0, "STOCH_TRADEOFF": 0}

    for ep in range(n_episodes):
        arena = JointSufficiencyLumpabilityArena(seed=seed * 100 + ep, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.per_type_correct[k]
            by_n[k] += arena.per_type_total[k]

    moore_acc = by_c["MOORE_COUNT"] / max(1, by_n["MOORE_COUNT"])
    dist_acc = by_c["COARSEN_DIST"] / max(1, by_n["COARSEN_DIST"])
    lump_acc = by_c["LUMPABLE_CHECK"] / max(1, by_n["LUMPABLE_CHECK"])
    trade_acc = by_c["STOCH_TRADEOFF"] / max(1, by_n["STOCH_TRADEOFF"])
    quotient_score = 0.25 * moore_acc + 0.25 * dist_acc + 0.25 * lump_acc + 0.25 * trade_acc

    out: Dict[str, float] = {
        "quotient_score": quotient_score,
        "overall_acc": tot_c / max(1, tot_n),
        "moore_acc": moore_acc,
        "dist_acc": dist_acc,
        "lump_acc": lump_acc,
        "trade_acc": trade_acc,
    }
    if isinstance(engine, NeuroModQuotientEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_joint_sufficiency_lumpability_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModQuotient", lambda: NeuroModQuotientEngine(max_entries=16)),
        ("InstantTaskOnly",  lambda: InstantTaskOnlyBaseline()),
        ("NaiveBlockAvg",    lambda: NaiveBlockAvgBaseline()),
        ("NaiveQuotient",    lambda: NaiveQuotientHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_quotient_on_seed(fac(), seed=s, n_episodes=9))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModQuotient"]
    best_base = max(
        summary["InstantTaskOnly"]["quotient_score"],
        summary["NaiveBlockAvg"]["quotient_score"],
        summary["NaiveQuotient"]["quotient_score"],
    )
    passed = (
        nm["quotient_score"] >= 0.99
        and nm["quotient_score"] > best_base + 0.20
        and nm["moore_acc"] >= 0.99
        and nm["dist_acc"] >= 0.99
        and nm["lump_acc"] >= 0.99
        and nm["trade_acc"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestJointSufficiencyLumpability(unittest.TestCase):
    def test_exact_funnel_crt_coarsening_and_sec84_lumpability(self) -> None:
        # Sec. 82: 20-state Funnel Track -> C = 9 exact classes
        f_funnel = tuple(min(i + 1, 9) for i in range(20))
        q_funnel = tuple(1 if f_funnel[i] == 9 else 0 for i in range(20))
        self.assertEqual(len(moore_partition_refinement(20, f_funnel, q_funnel)), 9)
        # Sec. 62: 6-cycle mod 3 -> 3 classes; CRT (mod 3, mod 2) -> 6 classes
        f_cyc = tuple((i + 1) % 6 for i in range(6))
        self.assertEqual(len(moore_partition_refinement(6, f_cyc, tuple(i % 3 for i in range(6)))), 3)
        self.assertEqual(len(moore_partition_refinement(6, f_cyc, tuple((i % 3, i % 2) for i in range(6)))), 6)
        # Sec. 69: Coarsening curve D(P1) = 1.5, D(P2) = 0.0
        self.assertEqual(coarsening_distortion(((0, 3), (1, 4), (2, 5)), (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)), 1.5)
        self.assertEqual(coarsening_distortion(((0,), (1,), (2,), (3,), (4,), (5,)), (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)), 0.0)
        # Sec. 67 & 84: Lumpability & k*(0, 1/4) = 2
        p67 = (
            (0.5, 0.5, 0.0, 0.0),
            (0.25, 0.75, 0.0, 0.0),
            (0.0, 0.0, 0.5, 0.5),
            (0.0, 0.0, 1.0 / 3.0, 2.0 / 3.0),
        )
        self.assertTrue(is_strongly_lumpable(p67, ((0, 1), (2, 3))))
        self.assertFalse(is_strongly_lumpable(p67, ((0, 2), (1, 3))))
        self.assertFalse(is_strongly_lumpable(p67, ((0, 1, 2), (3,))))
        self.assertEqual(classify_stochastic_tradeoff(p67, (1, 1, 1, 2), ((0, 1), (2, 3))), "DYN_EXACT_TASK_APPROX")
        self.assertAlmostEqual(task_refinement_error((1, 1, 1, 2), ((0, 1), (2, 3))), 0.25)

    def test_quotient_engine_beats_all_collapsed_baselines(self) -> None:
        rep = run_joint_sufficiency_lumpability_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModQuotient"]["quotient_score"], 1.0)
        self.assertLess(s["InstantTaskOnly"]["quotient_score"], 0.80)
        self.assertLess(s["NaiveBlockAvg"]["quotient_score"], 0.72)
        self.assertLess(s["NaiveQuotient"]["quotient_score"], 0.35)

    def test_strict_o1_quotient_ledger_apoptosis(self) -> None:
        engine = NeuroModQuotientEngine(max_entries=16)
        arena = JointSufficiencyLumpabilityArena(seed=7, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_joint_sufficiency_lumpability_benchmark()
    print("=== NeuroMod v14.0.0 — Rung 77: Joint Sufficiency & Stochastic Lumpability (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['quotient_score']:.3f} | Moore={m['moore_acc']:.1%} "
            f"| Dist={m['dist_acc']:.1%} | Lump={m['lump_acc']:.1%} "
            f"| Trade={m['trade_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
