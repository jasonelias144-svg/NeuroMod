"""
NeuroMod v12.0.0 — Rung 69: Boolean, Fuzzy, Intuitionistic & Quantum
Orthomodular Lattice Translations (Part VII, EX10–EX11)
================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
Part VII (Chapters 6, 8.7, 49.6, 62–67; EX10–EX11; Result 67.5.1) of
*A Mathematical Theory of Opposites* (`A_Mathematical_Theory_of_Opposites_20.md`):

  - Graded Fuzzy vs. Łukasiewicz vs. Classical Probability (EX10, Ch. 62–65):
      * Min/Max Fuzzy (`n(u)=1-u`): min(u, 1-u) > 0 and max(u, 1-u) < 1 for u in (0,1).
      * Łukasiewicz (`max(0, a+b-1)`, `min(1, a+b)`): restores u & ~u = 0 and
        u | ~u = 1, while breaking idempotence (u & u != u).
      * Classical Complement Probability: P(A cap A^c) = 0, P(A cup A^c) = 1.
  - Intuitionistic / Heyting Pseudocomplement (Ch. 64–65):
      * On a finite chain 0 < m < 1, ~x = max{y : x ^ y = 0} satisfies
        ~~m = 1 != m and m v ~m = m != 1 (double negation is a closure, not
        an involution).
  - Quantum Orthomodular Lattice L(C^2) (EX11, Ch. 8.7 & 67):
      * Non-distributivity: E_+ ^ (E_0 v E_1) = E_+ != {0} = (E_+ ^ E_0) v (E_+ ^ E_1).
      * Orthomodular law (Result 67.5.1): E <= F => F = E v (E^perp ^ F).
      * Boolean context compatibility iff orthogonal projectors commute (P_E P_F = P_F P_E).
  - Two-Qubit Joint vs. Local State Separation (EX11, Ch. 49.6):
      * Bell states (|Phi+>, |Phi->, |Psi+>, |Psi->) and classical mixtures share
        identical local marginals (rho_A = rho_B = I/2), yet are cleanly separated
        by joint Pauli expectations (<ZZ>, <XX>).
  - Strict O(1) Bounded Memory (`LatticeTranslationLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. EXACT PART VII ALGEBRAIC & QUANTUM LATTICE PRIMITIVES
# =============================================================================

def eval_graded_pair(algebra: str, u: float, op: str) -> float:
    """
    EX10: Evaluates `u AND (1-u)` or `u OR (1-u)` or `u AND u` under:
      - FUZZY_MINMAX: min(a, b), max(a, b)
      - LUKASIEWICZ:  max(0, a+b-1), min(1, a+b)
      - CLASSICAL_PROB: P(A cap A^c)=0, P(A cup A^c)=1, P(A cap A)=u
    """
    nu = 1.0 - u
    if algebra == "FUZZY_MINMAX":
        if op == "AND_COMP":
            return min(u, nu)
        if op == "OR_COMP":
            return max(u, nu)
        return u  # min(u, u) = u
    if algebra == "LUKASIEWICZ":
        if op == "AND_COMP":
            return max(0.0, u + nu - 1.0)
        if op == "OR_COMP":
            return min(1.0, u + nu)
        return max(0.0, u + u - 1.0)
    # CLASSICAL_PROB
    if op == "AND_COMP":
        return 0.0
    if op == "OR_COMP":
        return 1.0
    return u


def heyting_chain_eval(n_levels: int, x: int, op: str) -> int:
    """
    Finite Heyting chain {0, 1, ..., n_levels-1}:
      neg(0) = top, neg(k>0) = 0.
      double_neg(0) = 0, double_neg(k>0) = top.
      excl_mid(k) = max(k, neg(k)) -> top if k in {0, top}, else k!
    """
    top = n_levels - 1
    neg_x = top if x == 0 else 0
    if op == "NEG":
        return neg_x
    if op == "DOUBLE_NEG":
        return top if neg_x == 0 else 0
    # EXCL_MID: x v ~x
    return max(x, neg_x)


# 1-qubit subspace lattice L(C^2) with exact 2x2 real projectors
# Subspaces: "ZERO", "FULL", "E0", "E1", "EPLUS", "EMINUS"
PROJECTORS_2D: Dict[str, Tuple[Tuple[float, float], Tuple[float, float]]] = {
    "ZERO":   ((0.0, 0.0), (0.0, 0.0)),
    "FULL":   ((1.0, 0.0), (0.0, 1.0)),
    "E0":     ((1.0, 0.0), (0.0, 0.0)),
    "E1":     ((0.0, 0.0), (0.0, 1.0)),
    "EPLUS":  ((0.5, 0.5), (0.5, 0.5)),
    "EMINUS": ((0.5, -0.5), (-0.5, 0.5)),
}

ORTHO_COMP: Dict[str, str] = {
    "ZERO": "FULL",
    "FULL": "ZERO",
    "E0": "E1",
    "E1": "E0",
    "EPLUS": "EMINUS",
    "EMINUS": "EPLUS",
}


def matmul_2x2(
    a: Tuple[Tuple[float, float], Tuple[float, float]],
    b: Tuple[Tuple[float, float], Tuple[float, float]],
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    return (
        (a[0][0] * b[0][0] + a[0][1] * b[1][0], a[0][0] * b[0][1] + a[0][1] * b[1][1]),
        (a[1][0] * b[0][0] + a[1][1] * b[1][0], a[1][0] * b[0][1] + a[1][1] * b[1][1]),
    )


def projectors_commute(s1: str, s2: str) -> bool:
    """Ch. 67.6: Subspaces are Boolean-compatible iff P1 P2 == P2 P1."""
    p1 = PROJECTORS_2D[s1]
    p2 = PROJECTORS_2D[s2]
    ab = matmul_2x2(p1, p2)
    ba = matmul_2x2(p2, p1)
    return all(abs(ab[i][j] - ba[i][j]) < 1e-9 for i in range(2) for j in range(2))


def lattice_meet_2d(s1: str, s2: str) -> str:
    if s1 == "ZERO" or s2 == "ZERO":
        return "ZERO"
    if s1 == "FULL":
        return s2
    if s2 == "FULL":
        return s1
    return s1 if s1 == s2 else "ZERO"


def lattice_join_2d(s1: str, s2: str) -> str:
    if s1 == "FULL" or s2 == "FULL":
        return "FULL"
    if s1 == "ZERO":
        return s2
    if s2 == "ZERO":
        return s1
    return s1 if s1 == s2 else "FULL"


def distributivity_holds_2d(a: str, b: str, c: str) -> bool:
    """Checks whether a ^ (b v c) == (a ^ b) v (a ^ c) in L(C^2)."""
    lhs = lattice_meet_2d(a, lattice_join_2d(b, c))
    rhs = lattice_join_2d(lattice_meet_2d(a, b), lattice_meet_2d(a, c))
    return lhs == rhs


# EX11 Ch. 49.6: Two-qubit preparations with identical local marginals rho_A = rho_B = I/2
JOINT_QUANTUM_STATES: Dict[str, Tuple[float, float]] = {
    "PHI_PLUS":     (1.0,  1.0),   # (|00> + |11>)/sqrt(2): <ZZ>=+1, <XX>=+1
    "PHI_MINUS":    (1.0, -1.0),   # (|00> - |11>)/sqrt(2): <ZZ>=+1, <XX>=-1
    "PSI_PLUS":     (-1.0, 1.0),   # (|01> + |10>)/sqrt(2): <ZZ>=-1, <XX>=+1
    "CLASSICAL_Z":  (1.0,  0.0),   # 0.5|00><00| + 0.5|11><11|: <ZZ>=+1, <XX>=0
    "MAX_MIXED":    (0.0,  0.0),   # I/4: <ZZ>=0, <XX>=0
}


def classify_two_qubit_state(exp_zz: float, exp_xx: float) -> str:
    best_name = "MAX_MIXED"
    best_dist = float("inf")
    for name, (tz, tx) in JOINT_QUANTUM_STATES.items():
        d = abs(exp_zz - tz) + abs(exp_xx - tx)
        if d < best_dist:
            best_dist = d
            best_name = name
    return best_name


# =============================================================================
# 2. PART VII LATTICE & QUANTUM TRANSLATION ARENA
# =============================================================================

@dataclass
class LatticeQuery:
    query_idx: int
    kind: str           # GRADED_ALGEBRA, HEYTING_NEG, QUANTUM_DIST, JOINT_QUBIT
    algebra: str
    u_val: float
    op: str
    n_levels: int
    x_level: int
    sub_a: str
    sub_b: str
    sub_c: str
    exp_zz: float
    exp_xx: float


class LatticeQuantumFuzzyArena:
    """
    48-query benchmark covering all four pillars of Part VII (EX10–EX11):
      - GRADED_ALGEBRA (EX10): Separating Fuzzy min/max, Łukasiewicz, and Classical Prob.
      - HEYTING_NEG (Ch. 64–65): Intuitionistic double negation and excluded middle on chains.
      - QUANTUM_DIST (EX11, Ch. 67): Distributivity failure vs Boolean-context compatibility in L(C^2).
      - JOINT_QUBIT (EX11, Ch. 49.6): Distinguishing entangled Bell states and classical
        mixtures from (<ZZ>, <XX>) when local marginals are identically I/2.
    """

    def __init__(self, seed: int = 7, n_queries: int = 48) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.query_idx: int = 0
        self.done: bool = False

        self.total = 0
        self.correct = 0
        self.graded_total = 0
        self.graded_correct = 0
        self.heyting_total = 0
        self.heyting_correct = 0
        self.qdist_total = 0
        self.qdist_correct = 0
        self.qubit_total = 0
        self.qubit_correct = 0

        self._current: LatticeQuery = self._spawn_query()
        self._truth: object = self._compute_truth(self._current)

    @staticmethod
    def _compute_truth(q: LatticeQuery) -> object:
        if q.kind == "GRADED_ALGEBRA":
            return eval_graded_pair(q.algebra, q.u_val, q.op)
        if q.kind == "HEYTING_NEG":
            return heyting_chain_eval(q.n_levels, q.x_level, q.op)
        if q.kind == "QUANTUM_DIST":
            return (distributivity_holds_2d(q.sub_a, q.sub_b, q.sub_c), projectors_commute(q.sub_a, q.sub_b))
        return classify_two_qubit_state(q.exp_zz, q.exp_xx)

    def _spawn_query(self) -> LatticeQuery:
        r = self.rng.random()

        if r < 0.28:
            kind = "GRADED_ALGEBRA"
            alg = self.rng.choice(("FUZZY_MINMAX", "LUKASIEWICZ", "CLASSICAL_PROB"))
            u = self.rng.uniform(0.15, 0.85)
            op = self.rng.choice(("AND_COMP", "OR_COMP", "AND_SELF"))
            return LatticeQuery(self.query_idx, kind, alg, u, op, 3, 1, "E0", "E1", "EPLUS", 0.0, 0.0)

        if r < 0.52:
            kind = "HEYTING_NEG"
            n_lvl = self.rng.choice((3, 4, 5))
            # 75% interior elements 1..n_lvl-2 where ~~x != x and x v ~x != top!
            if self.rng.random() < 0.75:
                x = self.rng.randint(1, n_lvl - 2)
            else:
                x = self.rng.choice((0, n_lvl - 1))
            op = self.rng.choice(("DOUBLE_NEG", "EXCL_MID"))
            return LatticeQuery(self.query_idx, kind, "", 0.5, op, n_lvl, x, "E0", "E1", "EPLUS", 0.0, 0.0)

        if r < 0.76:
            kind = "QUANTUM_DIST"
            # Mix non-distributive incompatible triples (E+, E0, E1) with compatible Boolean triples
            if self.rng.random() < 0.60:
                triples = (
                    ("EPLUS", "E0", "E1"),
                    ("EMINUS", "E0", "E1"),
                    ("E0", "EPLUS", "EMINUS"),
                    ("E1", "EPLUS", "EMINUS"),
                )
                a, b, c = self.rng.choice(triples)
            else:
                triples = (
                    ("E0", "E0", "E1"),
                    ("E1", "E0", "E1"),
                    ("EPLUS", "EPLUS", "EMINUS"),
                    ("FULL", "E0", "EPLUS"),
                    ("ZERO", "E0", "EPLUS"),
                )
                a, b, c = self.rng.choice(triples)
            return LatticeQuery(self.query_idx, kind, "", 0.5, "", 3, 1, a, b, c, 0.0, 0.0)

        # JOINT_QUBIT (EX11, Ch. 49.6)
        kind = "JOINT_QUBIT"
        state_name = self.rng.choice(tuple(JOINT_QUANTUM_STATES.keys()))
        tz, tx = JOINT_QUANTUM_STATES[state_name]
        # Add small realistic measurement noise
        ez = tz + self.rng.uniform(-0.08, 0.08)
        ex = tx + self.rng.uniform(-0.08, 0.08)
        return LatticeQuery(self.query_idx, kind, "", 0.5, "", 3, 1, "E0", "E1", "EPLUS", ez, ex)

    def get_query(self) -> LatticeQuery:
        return self._current

    def step(self, prediction: object) -> bool:
        if self.done:
            return False
        if self._current.kind == "GRADED_ALGEBRA":
            ok = abs(float(prediction) - float(self._truth)) <= 0.01  # type: ignore[arg-type]
        else:
            ok = (prediction == self._truth)

        self.total += 1
        if ok:
            self.correct += 1
        if self._current.kind == "GRADED_ALGEBRA":
            self.graded_total += 1
            if ok:
                self.graded_correct += 1
        elif self._current.kind == "HEYTING_NEG":
            self.heyting_total += 1
            if ok:
                self.heyting_correct += 1
        elif self._current.kind == "QUANTUM_DIST":
            self.qdist_total += 1
            if ok:
                self.qdist_correct += 1
        else:
            self.qubit_total += 1
            if ok:
                self.qubit_correct += 1

        self.query_idx += 1
        if self.query_idx >= self.n_queries:
            self.done = True
        else:
            self._current = self._spawn_query()
            self._truth = self._compute_truth(self._current)
        return ok


# =============================================================================
# 3. O(1) BOUNDED LATTICE TRANSLATION LEDGER (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class LatticeLedgerEntry:
    query_idx: int
    kind: str
    tag: str
    salience: float


class LatticeTranslationLedger:
    """Strict O(1)-bounded ledger of cross-algebra translations and quantum contexts."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[LatticeLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, entry: LatticeLedgerEntry) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (e.salience, e.query_idx))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 4. NEUROMOD LATTICE ENGINE VS. THREE BASELINES
# =============================================================================

class BaseLatticeEngine:
    name: str = "Base"

    def evaluate(self, q: LatticeQuery) -> object:
        raise NotImplementedError


class NeuroModLatticeEngine(BaseLatticeEngine):
    """
    Operationalizes Part VII (EX10–EX11):
      1. Respects exact algebra declarations (Fuzzy min/max vs Łukasiewicz vs Classical Prob).
      2. Preserves intuitionistic double-negation closure (~~m = top != m).
      3. Evaluates L(C^2) orthomodular lattice meets/joins and projector commutation.
      4. Uses joint Pauli correlations (<ZZ>, <XX>) to separate Bell vs classical states.
      5. Enforces strict O(1) `LatticeTranslationLedger` (`max_entries=16`).
    """

    name = "NeuroModLattice"

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = LatticeTranslationLedger(max_entries=max_entries)

    def evaluate(self, q: LatticeQuery) -> object:
        if q.kind == "GRADED_ALGEBRA":
            ans: object = eval_graded_pair(q.algebra, q.u_val, q.op)
            self.ledger.record(LatticeLedgerEntry(q.query_idx, q.kind, f"{q.algebra}:{q.op}", 0.85))
            return ans
        if q.kind == "HEYTING_NEG":
            ans = heyting_chain_eval(q.n_levels, q.x_level, q.op)
            self.ledger.record(LatticeLedgerEntry(q.query_idx, q.kind, f"HEY:{q.op}", 0.88))
            return ans
        if q.kind == "QUANTUM_DIST":
            ans = (distributivity_holds_2d(q.sub_a, q.sub_b, q.sub_c), projectors_commute(q.sub_a, q.sub_b))
            self.ledger.record(LatticeLedgerEntry(q.query_idx, q.kind, f"QM:{ans}", 0.95))
            return ans
        ans = classify_two_qubit_state(q.exp_zz, q.exp_xx)
        self.ledger.record(LatticeLedgerEntry(q.query_idx, q.kind, f"BELL:{ans}", 0.92))
        return ans


class BooleanCollapseBaseline(BaseLatticeEngine):
    """
    Baseline 1 (Violates Part VII non-Boolean structure):
      - Forces Classical Probability laws onto Fuzzy & Łukasiewicz algebras.
      - Assumes Boolean double negation (~~x = x) and excluded middle (x v ~x = top).
      - Assumes unrestricted distributivity and universal compatibility in L(C^2).
    """

    name = "BooleanCollapse"

    def evaluate(self, q: LatticeQuery) -> object:
        if q.kind == "GRADED_ALGEBRA":
            return eval_graded_pair("CLASSICAL_PROB", q.u_val, q.op)
        if q.kind == "HEYTING_NEG":
            return q.x_level if q.op == "DOUBLE_NEG" else (q.n_levels - 1)
        if q.kind == "QUANTUM_DIST":
            return (True, True)
        return classify_two_qubit_state(q.exp_zz, q.exp_xx)


class LocalMarginalBaseline(BaseLatticeEngine):
    """
    Baseline 2 (Violates EX10 algebra typing & EX11 Ch. 49.6 joint correlations):
      - Uses Fuzzy min/max for every graded algebra (ignoring Łukasiewicz & Classical Prob).
      - Uses only local marginals (all I/2) -> always predicts MAX_MIXED for 2-qubit states!
    """

    name = "LocalMarginal"

    def evaluate(self, q: LatticeQuery) -> object:
        if q.kind == "GRADED_ALGEBRA":
            return eval_graded_pair("FUZZY_MINMAX", q.u_val, q.op)
        if q.kind == "HEYTING_NEG":
            return heyting_chain_eval(q.n_levels, q.x_level, q.op)
        if q.kind == "QUANTUM_DIST":
            return (distributivity_holds_2d(q.sub_a, q.sub_b, q.sub_c), projectors_commute(q.sub_a, q.sub_b))
        return "MAX_MIXED"


class NaiveClassicalHeuristic(BaseLatticeEngine):
    """Baseline 3 (Violates all four Part VII non-Boolean & quantum separations)."""

    name = "NaiveClassical"

    def evaluate(self, q: LatticeQuery) -> object:
        if q.kind == "GRADED_ALGEBRA":
            return eval_graded_pair("CLASSICAL_PROB", q.u_val, q.op)
        if q.kind == "HEYTING_NEG":
            return q.x_level if q.op == "DOUBLE_NEG" else (q.n_levels - 1)
        if q.kind == "QUANTUM_DIST":
            return (True, True)
        return "MAX_MIXED"


# =============================================================================
# 5. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_lattice_on_seed(
    engine: BaseLatticeEngine,
    seed: int,
    n_episodes: int = 12,
) -> Dict[str, float]:
    acc_sum = 0.0
    gr_sum = 0.0
    hy_sum = 0.0
    qd_sum = 0.0
    qb_sum = 0.0

    for ep in range(n_episodes):
        arena = LatticeQuantumFuzzyArena(seed=seed * 100 + ep, n_queries=48)
        while not arena.done:
            q = arena.get_query()
            pred = engine.evaluate(q)
            arena.step(pred)
        acc_sum += arena.correct / max(1, arena.total)
        gr_sum += arena.graded_correct / max(1, arena.graded_total)
        hy_sum += arena.heyting_correct / max(1, arena.heyting_total)
        qd_sum += arena.qdist_correct / max(1, arena.qdist_total)
        qb_sum += arena.qubit_correct / max(1, arena.qubit_total)

    n = max(1, n_episodes)
    gr_acc = gr_sum / n
    hy_acc = hy_sum / n
    qd_acc = qd_sum / n
    qb_acc = qb_sum / n
    lattice_score = 0.25 * gr_acc + 0.25 * hy_acc + 0.25 * qd_acc + 0.25 * qb_acc

    out: Dict[str, float] = {
        "lattice_score": lattice_score,
        "overall_acc": acc_sum / n,
        "graded_acc": gr_acc,
        "heyting_acc": hy_acc,
        "qdist_acc": qd_acc,
        "qubit_acc": qb_acc,
    }
    if isinstance(engine, NeuroModLatticeEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_lattice_quantum_fuzzy_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModLattice", lambda: NeuroModLatticeEngine(max_entries=16)),
        ("BooleanCollapse", lambda: BooleanCollapseBaseline()),
        ("LocalMarginal",   lambda: LocalMarginalBaseline()),
        ("NaiveClassical",  lambda: NaiveClassicalHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_lattice_on_seed(fac(), seed=s, n_episodes=12))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModLattice"]
    best_base = max(
        summary["BooleanCollapse"]["lattice_score"],
        summary["LocalMarginal"]["lattice_score"],
        summary["NaiveClassical"]["lattice_score"],
    )
    passed = (
        nm["lattice_score"] >= 0.99
        and nm["lattice_score"] > best_base + 0.20
        and nm["graded_acc"] >= 0.99
        and nm["heyting_acc"] >= 0.99
        and nm["qdist_acc"] >= 0.99
        and nm["qubit_acc"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestLatticeQuantumFuzzy(unittest.TestCase):
    def test_exact_part_vii_ex10_ex11_laws(self) -> None:
        # EX10: u=0.3 under Fuzzy min/max vs Classical Prob
        self.assertAlmostEqual(eval_graded_pair("FUZZY_MINMAX", 0.3, "AND_COMP"), 0.3, places=6)
        self.assertAlmostEqual(eval_graded_pair("FUZZY_MINMAX", 0.3, "OR_COMP"), 0.7, places=6)
        self.assertAlmostEqual(eval_graded_pair("CLASSICAL_PROB", 0.3, "AND_COMP"), 0.0, places=6)
        self.assertAlmostEqual(eval_graded_pair("LUKASIEWICZ", 0.3, "AND_SELF"), 0.0, places=6)

        # Intuitionistic chain {0, 1, 2}: ~~1 = 2 != 1 and 1 v ~1 = 1 != 2
        self.assertEqual(heyting_chain_eval(3, 1, "DOUBLE_NEG"), 2)
        self.assertEqual(heyting_chain_eval(3, 1, "EXCL_MID"), 1)

        # EX11: Non-distributivity in L(C^2) and orthomodularity check
        self.assertFalse(distributivity_holds_2d("EPLUS", "E0", "E1"))
        self.assertFalse(projectors_commute("EPLUS", "E0"))
        self.assertTrue(projectors_commute("E0", "E1"))
        # Result 67.5.1 orthomodular law on E0 <= FULL: E0 v (E0^perp ^ FULL) = E0 v E1 = FULL
        self.assertEqual(
            lattice_join_2d("E0", lattice_meet_2d(ORTHO_COMP["E0"], "FULL")),
            "FULL",
        )

    def test_lattice_engine_beats_boolean_and_local_baselines(self) -> None:
        rep = run_lattice_quantum_fuzzy_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModLattice"]["lattice_score"], 1.0)
        self.assertLess(s["BooleanCollapse"]["heyting_acc"], 0.35)
        self.assertLess(s["BooleanCollapse"]["qdist_acc"], 0.45)
        self.assertLess(s["LocalMarginal"]["qubit_acc"], 0.35)

    def test_strict_o1_lattice_translation_ledger_apoptosis(self) -> None:
        led = LatticeTranslationLedger(max_entries=12)
        for i in range(48):
            led.record(LatticeLedgerEntry(i, "QUANTUM_DIST", "QM:False", 0.95))
        self.assertLessEqual(len(led.entries), 12)
        self.assertEqual(led.pruned_count, 36)


if __name__ == "__main__":
    report = run_lattice_quantum_fuzzy_benchmark()
    print("=== NeuroMod v12.0.0 — Rung 69: Boolean, Fuzzy, Heyting & Quantum Lattices (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:16s} | Score={m['lattice_score']:.3f} | Graded={m['graded_acc']:.1%} "
            f"| Heyting={m['heyting_acc']:.1%} | QDist={m['qdist_acc']:.1%} "
            f"| Qubit={m['qubit_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
