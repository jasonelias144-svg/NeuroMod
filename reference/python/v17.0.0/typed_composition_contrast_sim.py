"""
NeuroMod v13.0.0 — Rung 74: Typed Composition, Additive Contrast, Constant
Controls & Fiber Recoverability (Part XI, Chapters 111 & 116, EX21, G04, G14–G15)
================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
Part XI & Composition Results (Chapters 23.4, 111.2–111.6, 116.1–116.5; EX21;
Results G04, G14, G15, R6) of *A Mathematical Theory of Opposites*
(`A_Mathematical_Theory_of_Opposites_20.md`):

  - Held-Fixed Dependence vs. Pair Recoverability on Declared Domains (G14,
    Result 116.2.1, Ch. 111.2–111.5):
      * On D subset {0,1}^2, F depends on arg1 iff there exist (a,b),(a',b) in D
        with F(a,b) != F(a',b). F recovers the ordered pair iff F is injective on D.
      * Separates Constant (False, False, False), Projection (True, False, False),
        Sum/XOR/Product (True, True, False), Ordered Pair (True, True, True),
        and complement-restricted K = {(0,1),(1,0)} where held-fixed witnesses
        vanish yet pairing still recovers (a,b) while sum is constant (=1).
  - Additive Interaction Contrast (G15, Result 116.3.2, Ch. 116.3):
      * For real-valued F on {0,1}^2:
          Delta F = F(1,1) - F(1,0) - F(0,1) + F(0,0).
      * Delta F == 0 iff F(a,b) = f(a) + g(b) (separable): e.g., ordinary sum
        depends on BOTH arguments yet has Delta S = 0, whereas product has
        Delta M = 1, XOR has Delta Q = -2, and squared sum (a+b)^2 has Delta = 2.
  - Exact Fiber-Based Partial Recovery (Ch. 116.4–116.5):
      * Target q: D -> W is recoverable from F: D -> Z iff
          F(x) = F(x') => q(x) = q(x')   for all x, x' in D.
      * Captures both non-injective partial recovery (e.g., sum recovers parity
        a^b even though it fails to recover a) and side-information recovery
        (enriched report (S, b) recovers a).
  - Complement Fixed-Subset & Output-Sort Controls (G04, Result 23.4.1 & G14):
      * Complement N_X(A) = X \\ A has a fixed subset A = N_X(A) iff X is empty
        (A = empty set); on every nonempty carrier X, complement has NO fixed subset.
      * Wrapping a constant output in a fresh output sort does NOT establish
        input dependence.
  - Strict O(1) Bounded Memory (`CompositionContrastLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. EXACT PART XI PRIMITIVES (EX21, G04, G14, G15)
# =============================================================================

def eval_dependence_and_recovery(
    table: Tuple[Tuple[Tuple[int, int], object], ...],
) -> Tuple[bool, bool, bool]:
    """
    G14 / Definition 116.1.1 / Result 116.2.1:
    Given a finite domain-value mapping `table = (((a, b), val), ...)`, returns
    exact (depends_on_a, depends_on_b, recovers_pair).
    """
    mapping = dict(table)
    dom = list(mapping.keys())

    dep_a = False
    dep_b = False
    for (a1, b1), v1 in mapping.items():
        for (a2, b2), v2 in mapping.items():
            if b1 == b2 and a1 != a2 and v1 != v2:
                dep_a = True
            if a1 == a2 and b1 != b2 and v1 != v2:
                dep_b = True

    recovers_pair = (len(set(mapping.values())) == len(dom))
    return (dep_a, dep_b, recovers_pair)


def eval_additive_contrast(
    f00: float,
    f01: float,
    f10: float,
    f11: float,
) -> Tuple[bool, float]:
    """
    G15 / Result 116.3.2:
      Delta F = F(1,1) - F(1,0) - F(0,1) + F(0,0).
      Separable (F(a,b) = f(a) + g(b)) iff |Delta F| <= 1e-9.
    """
    delta = (f11 - f10 - f01 + f00)
    is_sep = (abs(delta) <= 1e-9)
    return (is_sep, round(delta, 3))


def eval_fiber_recovery(
    f_table: Tuple[Tuple[Tuple[int, int], object], ...],
    q_table: Tuple[Tuple[Tuple[int, int], object], ...],
) -> bool:
    """
    Ch. 116.4: Target q is recoverable from report F on D iff
      F(x) == F(x') => q(x) == q(x') for all x, x' in D.
    """
    q_map = dict(q_table)
    fibers: Dict[object, object] = {}
    for x, fx in f_table:
        qx = q_map[x]
        if fx in fibers and fibers[fx] != qx:
            return False
        fibers[fx] = qx
    return True


def eval_g04_and_sort_control(kind: str, carrier_size: int, output_values: Tuple[str, ...]) -> bool:
    """
    G04 & G14 controls:
      - COMPLEMENT_HAS_FIXED_SUBSET: True iff carrier_size == 0 (empty carrier exception!).
      - NEW_SORT_DEPENDS_ON_INPUT:   True iff output_values takes >= 2 distinct values.
    """
    if kind == "COMPLEMENT_HAS_FIXED_SUBSET":
        return (carrier_size == 0)
    # NEW_SORT_DEPENDS_ON_INPUT
    return (len(set(output_values)) >= 2)


# =============================================================================
# 2. PART XI TYPED COMPOSITION & CONTRAST ARENA
# =============================================================================

@dataclass(frozen=True)
class CompositionQuery:
    tick: int
    qtype: str  # "DEP_RECOV" | "ADD_CONTRAST" | "FIBER_RECOV" | "G04_SORT"
    # DEP_RECOV & FIBER_RECOV
    f_table: Tuple[Tuple[Tuple[int, int], object], ...] = ()
    q_table: Tuple[Tuple[Tuple[int, int], object], ...] = ()
    # ADD_CONTRAST
    f00: float = 0.0
    f01: float = 0.0
    f10: float = 0.0
    f11: float = 0.0
    # G04_SORT
    control_kind: str = "COMPLEMENT_HAS_FIXED_SUBSET"
    carrier_size: int = 0
    output_values: Tuple[str, ...] = ()


class TypedCompositionContrastArena:
    """
    Generates balanced Part XI (EX21, G04, G14–G15) queries testing held-fixed
    dependence vs. pair recoverability, additive contrast Delta F, fiber-based
    partial recovery, and G04/G14 carrier/sort controls.
    """

    def __init__(self, seed: int = 7, n_queries: int = 64) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.per_type_correct: Dict[str, int] = {
            "DEP_RECOV": 0,
            "ADD_CONTRAST": 0,
            "FIBER_RECOV": 0,
            "G04_SORT": 0,
        }
        self.per_type_total: Dict[str, int] = {
            "DEP_RECOV": 0,
            "ADD_CONTRAST": 0,
            "FIBER_RECOV": 0,
            "G04_SORT": 0,
        }
        self._queries: List[Tuple[CompositionQuery, object]] = self._build_queries()

    def _build_queries(self) -> List[Tuple[CompositionQuery, object]]:
        items: List[Tuple[CompositionQuery, object]] = []
        qtypes = ["DEP_RECOV", "ADD_CONTRAST", "FIBER_RECOV", "G04_SORT"]
        full_sq = [(0, 0), (0, 1), (1, 0), (1, 1)]
        comp_k = [(0, 1), (1, 0)]

        for t in range(self.n_queries):
            qt = qtypes[t % 4]

            if qt == "DEP_RECOV":
                case = self.rng.choice([
                    "CONST_FULL", "PROJ_FULL", "SUM_FULL", "XOR_FULL",
                    "PROD_FULL", "PAIR_FULL", "SUM_COMP", "PAIR_COMP",
                ])
                if case == "CONST_FULL":
                    tbl = tuple((x, "z") for x in full_sq)
                elif case == "PROJ_FULL":
                    tbl = tuple((x, x[0]) for x in full_sq)
                elif case == "SUM_FULL":
                    tbl = tuple((x, x[0] + x[1]) for x in full_sq)
                elif case == "XOR_FULL":
                    tbl = tuple((x, x[0] ^ x[1]) for x in full_sq)
                elif case == "PROD_FULL":
                    tbl = tuple((x, x[0] * x[1]) for x in full_sq)
                elif case == "PAIR_FULL":
                    tbl = tuple((x, x) for x in full_sq)
                elif case == "SUM_COMP":
                    tbl = tuple((x, x[0] + x[1]) for x in comp_k)
                else:
                    tbl = tuple((x, x) for x in comp_k)
                gt = eval_dependence_and_recovery(tbl)
                items.append((CompositionQuery(tick=t, qtype=qt, f_table=tbl), gt))

            elif qt == "ADD_CONTRAST":
                case = self.rng.choice(["SUM", "AFFINE_SEP", "PROD", "XOR", "SQ_SUM"])
                if case == "SUM":
                    vals = (0.0, 1.0, 1.0, 2.0)
                elif case == "AFFINE_SEP":
                    c0 = float(self.rng.choice([1, 2, 3]))
                    da = float(self.rng.choice([2, 4]))
                    db = float(self.rng.choice([3, 5]))
                    vals = (c0, c0 + db, c0 + da, c0 + da + db)
                elif case == "PROD":
                    vals = (0.0, 0.0, 0.0, 1.0)
                elif case == "XOR":
                    vals = (0.0, 1.0, 1.0, 0.0)
                else:
                    # (a + b)^2 -> (0, 1, 1, 4), Delta = 2
                    vals = (0.0, 1.0, 1.0, 4.0)
                gt = eval_additive_contrast(*vals)
                items.append((
                    CompositionQuery(
                        tick=t, qtype=qt,
                        f00=vals[0], f01=vals[1], f10=vals[2], f11=vals[3],
                    ),
                    gt,
                ))

            elif qt == "FIBER_RECOV":
                case = self.rng.choice([
                    "SUM_RECOV_XOR", "SUM_RECOV_A", "SUM_PLUS_B_RECOV_A",
                    "XOR_RECOV_SUM", "PROD_RECOV_A", "PAIR_RECOV_A",
                ])
                if case == "SUM_RECOV_XOR":
                    # Non-injective sum STILL recovers parity a^b! (0->0, 1->1, 2->0)
                    ft = tuple((x, x[0] + x[1]) for x in full_sq)
                    qt_tbl = tuple((x, x[0] ^ x[1]) for x in full_sq)
                elif case == "SUM_RECOV_A":
                    # Sum alone fails to recover a: (0,1)->1 vs (1,0)->1
                    ft = tuple((x, x[0] + x[1]) for x in full_sq)
                    qt_tbl = tuple((x, x[0]) for x in full_sq)
                elif case == "SUM_PLUS_B_RECOV_A":
                    # Ch. 116.5: Enriched report (S, b) recovers a!
                    ft = tuple((x, (x[0] + x[1], x[1])) for x in full_sq)
                    qt_tbl = tuple((x, x[0]) for x in full_sq)
                elif case == "XOR_RECOV_SUM":
                    ft = tuple((x, x[0] ^ x[1]) for x in full_sq)
                    qt_tbl = tuple((x, x[0] + x[1]) for x in full_sq)
                elif case == "PROD_RECOV_A":
                    ft = tuple((x, x[0] * x[1]) for x in full_sq)
                    qt_tbl = tuple((x, x[0]) for x in full_sq)
                else:
                    ft = tuple((x, x) for x in full_sq)
                    qt_tbl = tuple((x, x[0]) for x in full_sq)
                gt = eval_fiber_recovery(ft, qt_tbl)
                items.append((CompositionQuery(tick=t, qtype=qt, f_table=ft, q_table=qt_tbl), gt))

            else:
                case = self.rng.choice(["EMPTY_CARRIER", "NONEMPTY_CARRIER", "CONST_SORT", "VARYING_SORT"])
                if case == "EMPTY_CARRIER":
                    kind, csize, ovals = "COMPLEMENT_HAS_FIXED_SUBSET", 0, ()
                elif case == "NONEMPTY_CARRIER":
                    kind, csize, ovals = "COMPLEMENT_HAS_FIXED_SUBSET", self.rng.choice([1, 2, 4, 6]), ()
                elif case == "CONST_SORT":
                    kind, csize, ovals = "NEW_SORT_DEPENDS_ON_INPUT", 4, ("Z_NEW", "Z_NEW", "Z_NEW", "Z_NEW")
                else:
                    kind, csize, ovals = "NEW_SORT_DEPENDS_ON_INPUT", 4, ("Z_0", "Z_1", "Z_1", "Z_2")
                gt = eval_g04_and_sort_control(kind, csize, ovals)
                items.append((
                    CompositionQuery(
                        tick=t, qtype=qt,
                        control_kind=kind, carrier_size=csize, output_values=ovals,
                    ),
                    gt,
                ))

        return items

    @property
    def done(self) -> bool:
        return self.tick >= self.n_queries

    def get_query(self) -> CompositionQuery:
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
class CompositionLedgerEntry:
    tick: int
    qtype: str
    verdict: str
    salience: float


class CompositionContrastLedger:
    """Strict O(1)-bounded ledger for Part XI composition & contrast records."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[CompositionLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, entry: CompositionLedgerEntry) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (e.salience, e.tick))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 4. NEUROMOD COMPOSITION ENGINE VS. THREE COLLAPSED BASELINES
# =============================================================================

class BaseCompositionEngine:
    name: str = "Base"

    def evaluate(self, q: CompositionQuery) -> object:
        raise NotImplementedError


class NeuroModCompositionEngine(BaseCompositionEngine):
    """
    Exact Part XI engine preserving held-fixed domain dependence vs. pair
    recoverability (G14), additive contrast Delta F (G15), fiber-based partial
    recovery (Ch. 116.4), and G04 empty-carrier / new-sort controls under a
    strict O(1)-bounded `CompositionContrastLedger` (`max_entries=16`).
    """

    name = "NeuroModComposition"

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = CompositionContrastLedger(max_entries=max_entries)

    def evaluate(self, q: CompositionQuery) -> object:
        if q.qtype == "DEP_RECOV":
            ans = eval_dependence_and_recovery(q.f_table)
            sal = 0.93 if len(q.f_table) == 2 else 0.82
        elif q.qtype == "ADD_CONTRAST":
            ans = eval_additive_contrast(q.f00, q.f01, q.f10, q.f11)
            sal = 0.91 if ans[0] else 0.85
        elif q.qtype == "FIBER_RECOV":
            ans = eval_fiber_recovery(q.f_table, q.q_table)
            sal = 0.90 if ans else 0.79
        else:
            ans = eval_g04_and_sort_control(q.control_kind, q.carrier_size, q.output_values)
            sal = 0.94 if (q.control_kind == "COMPLEMENT_HAS_FIXED_SUBSET" and q.carrier_size == 0) else 0.80

        self.ledger.record(CompositionLedgerEntry(q.tick, q.qtype, str(ans), sal))
        return ans


class DepAsInteractionBaseline(BaseCompositionEngine):
    """
    Baseline 1: Conflates dependence on both inputs with recoverability AND
    with nonzero additive interaction (assumes if F varies with both a and b,
    then recovers_pair=True and is_additive_separable=False).
    """

    name = "DepAsInteraction"

    def evaluate(self, q: CompositionQuery) -> object:
        if q.qtype == "DEP_RECOV":
            da, db, _ = eval_dependence_and_recovery(q.f_table)
            # Collapses recovers_pair into (da and db)!
            return (da, db, da and db)
        if q.qtype == "ADD_CONTRAST":
            is_sep, delta = eval_additive_contrast(q.f00, q.f01, q.f10, q.f11)
            # If F depends on both inputs, wrongly assumes NOT separable!
            dep_a = (q.f10 != q.f00) or (q.f11 != q.f01)
            dep_b = (q.f01 != q.f00) or (q.f11 != q.f10)
            if dep_a and dep_b:
                return (False, delta)
            return (is_sep, delta)
        if q.qtype == "FIBER_RECOV":
            return eval_fiber_recovery(q.f_table, q.q_table)
        return eval_g04_and_sort_control(q.control_kind, q.carrier_size, q.output_values)


class InjectivityAndNonemptyBaseline(BaseCompositionEngine):
    """
    Baseline 2: Demands full injectivity of F for ANY partial recovery q
    (misses non-injective fiber recovery like sum -> parity), and ignores the
    G04 empty-carrier exception and G14 constant-new-sort control.
    """

    name = "InjectiveNonempty"

    def evaluate(self, q: CompositionQuery) -> object:
        if q.qtype == "DEP_RECOV":
            return eval_dependence_and_recovery(q.f_table)
        if q.qtype == "ADD_CONTRAST":
            return eval_additive_contrast(q.f00, q.f01, q.f10, q.f11)
        if q.qtype == "FIBER_RECOV":
            # Only checks if F is globally injective!
            vals = [v for _, v in q.f_table]
            return len(set(vals)) == len(vals)
        # Ignores empty-carrier exception (always False) and assumes new sort implies dependence (always True)
        if q.control_kind == "COMPLEMENT_HAS_FIXED_SUBSET":
            return False
        return True


class NaiveCompositionHeuristic(BaseCompositionEngine):
    """Baseline 3: Constant naive heuristic across all four Part XI families."""

    name = "NaiveComp"

    def evaluate(self, q: CompositionQuery) -> object:
        if q.qtype == "DEP_RECOV":
            return (True, True, True)
        if q.qtype == "ADD_CONTRAST":
            return (True, 0.0)
        if q.qtype == "FIBER_RECOV":
            return False
        return False


# =============================================================================
# 5. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_composition_on_seed(
    engine: BaseCompositionEngine,
    seed: int,
    n_episodes: int = 9,
) -> Dict[str, float]:
    tot_c = 0
    tot_n = 0
    by_c = {"DEP_RECOV": 0, "ADD_CONTRAST": 0, "FIBER_RECOV": 0, "G04_SORT": 0}
    by_n = {"DEP_RECOV": 0, "ADD_CONTRAST": 0, "FIBER_RECOV": 0, "G04_SORT": 0}

    for ep in range(n_episodes):
        arena = TypedCompositionContrastArena(seed=seed * 100 + ep, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.per_type_correct[k]
            by_n[k] += arena.per_type_total[k]

    dep_acc = by_c["DEP_RECOV"] / max(1, by_n["DEP_RECOV"])
    con_acc = by_c["ADD_CONTRAST"] / max(1, by_n["ADD_CONTRAST"])
    fib_acc = by_c["FIBER_RECOV"] / max(1, by_n["FIBER_RECOV"])
    g04_acc = by_c["G04_SORT"] / max(1, by_n["G04_SORT"])
    comp_score = 0.25 * dep_acc + 0.25 * con_acc + 0.25 * fib_acc + 0.25 * g04_acc

    out: Dict[str, float] = {
        "comp_score": comp_score,
        "overall_acc": tot_c / max(1, tot_n),
        "dep_acc": dep_acc,
        "con_acc": con_acc,
        "fib_acc": fib_acc,
        "g04_acc": g04_acc,
    }
    if isinstance(engine, NeuroModCompositionEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_typed_composition_contrast_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModComposition", lambda: NeuroModCompositionEngine(max_entries=16)),
        ("DepAsInteraction",    lambda: DepAsInteractionBaseline()),
        ("InjectiveNonempty",   lambda: InjectivityAndNonemptyBaseline()),
        ("NaiveComp",           lambda: NaiveCompositionHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_composition_on_seed(fac(), seed=s, n_episodes=9))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModComposition"]
    best_base = max(
        summary["DepAsInteraction"]["comp_score"],
        summary["InjectiveNonempty"]["comp_score"],
        summary["NaiveComp"]["comp_score"],
    )
    passed = (
        nm["comp_score"] >= 0.99
        and nm["comp_score"] > best_base + 0.15
        and nm["dep_acc"] >= 0.99
        and nm["con_acc"] >= 0.99
        and nm["fib_acc"] >= 0.99
        and nm["g04_acc"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestTypedCompositionContrast(unittest.TestCase):
    def test_exact_ex21_g04_g14_g15_results(self) -> None:
        sq = [(0, 0), (0, 1), (1, 0), (1, 1)]
        comp = [(0, 1), (1, 0)]
        # G14: Sum depends on both, does not recover pair; Pairing on K has no held-fixed witness yet recovers pair
        self.assertEqual(eval_dependence_and_recovery(tuple((x, x[0] + x[1]) for x in sq)), (True, True, False))
        self.assertEqual(eval_dependence_and_recovery(tuple((x, x) for x in sq)), (True, True, True))
        self.assertEqual(eval_dependence_and_recovery(tuple((x, x) for x in comp)), (False, False, True))
        self.assertEqual(eval_dependence_and_recovery(tuple((x, x[0] + x[1]) for x in comp)), (False, False, False))
        # G15: Delta F = F(1,1) - F(1,0) - F(0,1) + F(0,0)
        self.assertEqual(eval_additive_contrast(0.0, 1.0, 1.0, 2.0), (True, 0.0))
        self.assertEqual(eval_additive_contrast(0.0, 0.0, 0.0, 1.0), (False, 1.0))
        self.assertEqual(eval_additive_contrast(0.0, 1.0, 1.0, 0.0), (False, -2.0))
        self.assertEqual(eval_additive_contrast(0.0, 1.0, 1.0, 4.0), (False, 2.0))
        # Ch. 116.4: Sum recovers parity (XOR), fails to recover a; (Sum, b) recovers a
        sum_t = tuple((x, x[0] + x[1]) for x in sq)
        xor_q = tuple((x, x[0] ^ x[1]) for x in sq)
        a_q = tuple((x, x[0]) for x in sq)
        sb_t = tuple((x, (x[0] + x[1], x[1])) for x in sq)
        self.assertTrue(eval_fiber_recovery(sum_t, xor_q))
        self.assertFalse(eval_fiber_recovery(sum_t, a_q))
        self.assertTrue(eval_fiber_recovery(sb_t, a_q))
        # G04: Empty carrier exception vs nonempty carrier
        self.assertTrue(eval_g04_and_sort_control("COMPLEMENT_HAS_FIXED_SUBSET", 0, ()))
        self.assertFalse(eval_g04_and_sort_control("COMPLEMENT_HAS_FIXED_SUBSET", 3, ()))
        self.assertFalse(eval_g04_and_sort_control("NEW_SORT_DEPENDS_ON_INPUT", 4, ("z", "z", "z", "z")))

    def test_composition_engine_beats_all_collapsed_baselines(self) -> None:
        rep = run_typed_composition_contrast_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModComposition"]["comp_score"], 1.0)
        self.assertLess(s["DepAsInteraction"]["comp_score"], 0.80)
        self.assertLess(s["InjectiveNonempty"]["comp_score"], 0.85)
        self.assertLess(s["NaiveComp"]["comp_score"], 0.45)

    def test_strict_o1_composition_ledger_apoptosis(self) -> None:
        engine = NeuroModCompositionEngine(max_entries=16)
        arena = TypedCompositionContrastArena(seed=7, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_typed_composition_contrast_benchmark()
    print("=== NeuroMod v13.0.0 — Rung 74: Typed Composition & Additive Contrast (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:20s} | Score={m['comp_score']:.3f} | DepRec={m['dep_acc']:.1%} "
            f"| Contrast={m['con_acc']:.1%} | Fiber={m['fib_acc']:.1%} "
            f"| G04Sort={m['g04_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
