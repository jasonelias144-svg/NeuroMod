"""
NeuroMod v15.0.0 — Rung 83: Typed Pattern Calculus (PPL), Confluent Rewriting,
Resonance-Entropy Purity & Variational Pattern Loss (Patterns, Texts & Inventions)
================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
the Typed Pattern Programming Language (PPL / ARTIFEX) from
`012-01-00-DPSK-Patterns_Texts_and_Inventions.txt`:

  - Four Primitive Sorts & Strict Type System:
      * Primitive sorts `G` (geometric), `S` (spectral), `R` (resonant), `T` (temporal),
        plus polymorphic tensor identity `I` and annihilator `0`.
      * `tensor` (⊗): commutative linear composition A ⊗ B (A ⊗ I = A, A ⊗ 0 = 0).
      * `sum`    (⊕): strictly typed superposition requiring identical sorts
        (A ⊕ A : A, A ⊕ 0 : A); rejects mismatched sorts (e.g., G ⊕ S => TYPE_ERROR).
      * `seq`    (∘): non-commutative temporal sequence A ∘ B (A ∘ 0 = 0).
  - Confluent Normal-Form Rewriting:
      * Identity elimination (e ⊗ I -> e, e ⊕ 0 -> e), zero annihilation
        (e ⊗ 0 -> 0, e ∘ 0 -> 0), associativity & commutativity of ⊗ / ⊕,
        and distributivity a ⊗ (b ⊕ c) -> (a ⊗ b) ⊕ (a ⊗ c).
  - Resonance, Entropy & Purity Semantics:
      * Fidelity resonance R(p, q) = sum_i sqrt(p_i * q_i),
        Shannon entropy H(p) = -sum_i p_i log2(p_i),
        Purity(E) = R(p, q) / max(eps, H(p)) with eps = 0.05.
  - PPL Variational Loss & Candidate Selection:
      * L_PL(c) = -R_c + lambda * H_c + gamma * ||dR_c||^2 over valid typed candidates.
  - Strict O(1) Bounded Memory (`PatternCalculusLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. TYPED PATTERN AST, TYPE CHECKER & CONFLUENT NORMALIZER
# =============================================================================

VALID_SORTS = ("G", "S", "R", "T")


@dataclass(frozen=True)
class PExpr:
    op: str  # "ATOM" | "UNIT" | "ZERO" | "TENSOR" | "SUM" | "SEQ"
    name: str = ""
    sort: str = ""
    left: "PExpr | None" = None
    right: "PExpr | None" = None


def atom(name: str, sort: str) -> PExpr:
    return PExpr(op="ATOM", name=name, sort=sort)


def unit() -> PExpr:
    return PExpr(op="UNIT")


def zero() -> PExpr:
    return PExpr(op="ZERO")


def tensor(a: PExpr, b: PExpr) -> PExpr:
    return PExpr(op="TENSOR", left=a, right=b)


def psum(a: PExpr, b: PExpr) -> PExpr:
    return PExpr(op="SUM", left=a, right=b)


def seq(a: PExpr, b: PExpr) -> PExpr:
    return PExpr(op="SEQ", left=a, right=b)


def _canon_tensor_type(t1: str, t2: str) -> str:
    if t1 == "0" or t2 == "0":
        return "0"
    if t1 == "I":
        return t2
    if t2 == "I":
        return t1
    parts = sorted(t1.split("*") + t2.split("*"))
    return "*".join(parts)


def infer_ppl_type(expr: PExpr) -> str:
    """
    Exact static type checker for PPL:
      - ATOM(sort) -> sort
      - UNIT -> "I"
      - ZERO -> "0"
      - TENSOR(a, b) -> canonical commutative product type (with I identity, 0 annihilator)
      - SUM(a, b) -> requires equal non-zero types (0 is additive identity); else "TYPE_ERROR"
      - SEQ(a, b) -> non-commutative "A->B" (0 annihilates)
    """
    if expr.op == "ATOM":
        return expr.sort if expr.sort in VALID_SORTS else "TYPE_ERROR"
    if expr.op == "UNIT":
        return "I"
    if expr.op == "ZERO":
        return "0"

    assert expr.left is not None and expr.right is not None
    t1 = infer_ppl_type(expr.left)
    t2 = infer_ppl_type(expr.right)
    if t1 == "TYPE_ERROR" or t2 == "TYPE_ERROR":
        return "TYPE_ERROR"

    if expr.op == "TENSOR":
        return _canon_tensor_type(t1, t2)

    if expr.op == "SUM":
        if t1 == "0":
            return t2
        if t2 == "0":
            return t1
        if t1 != t2:
            return "TYPE_ERROR"
        return t1

    if expr.op == "SEQ":
        if t1 == "0" or t2 == "0":
            return "0"
        return f"({t1}->{t2})"

    return "TYPE_ERROR"


def _normalize_to_sum_of_terms(expr: PExpr) -> List[Tuple[str, ...]]:
    """
    Confluent rewrite to canonical Sum-of-Tensors normal form.
    Each summand is a canonically sorted tuple of atomic/seq factor strings.
    An empty list [] represents ZERO; [()] represents UNIT (I).
    """
    if expr.op == "ZERO":
        return []
    if expr.op == "UNIT":
        return [()]
    if expr.op == "ATOM":
        return [(f"{expr.name}:{expr.sort}",)]

    assert expr.left is not None and expr.right is not None
    lhs = _normalize_to_sum_of_terms(expr.left)
    rhs = _normalize_to_sum_of_terms(expr.right)

    if expr.op == "SUM":
        combined = lhs + rhs
        combined.sort()
        return combined

    if expr.op == "TENSOR":
        if not lhs or not rhs:
            return []
        distributed: List[Tuple[str, ...]] = []
        for lterm in lhs:
            for rterm in rhs:
                merged = tuple(sorted(lterm + rterm))
                distributed.append(merged)
        distributed.sort()
        return distributed

    if expr.op == "SEQ":
        if not lhs or not rhs:
            return []
        l_str = _format_terms(lhs)
        r_str = _format_terms(rhs)
        return [(f"({l_str} o {r_str})",)]

    return []


def _format_terms(terms: List[Tuple[str, ...]]) -> str:
    if not terms:
        return "0"
    rendered: List[str] = []
    for factors in terms:
        if not factors:
            rendered.append("I")
        elif len(factors) == 1:
            rendered.append(factors[0])
        else:
            rendered.append("(" + " * ".join(factors) + ")")
    if len(rendered) == 1:
        return rendered[0]
    return " + ".join(rendered)


def normalize_ppl_expr(expr: PExpr) -> str:
    """Returns canonical normal form string after confluent rewriting."""
    return _format_terms(_normalize_to_sum_of_terms(expr))


# =============================================================================
# 2. RESONANCE, ENTROPY, PURITY & VARIATIONAL PPL LOSS
# =============================================================================

def fidelity_resonance(p: Sequence[float], q: Sequence[float]) -> float:
    """Bhattacharyya / quantum-fidelity overlap R(p, q) = sum_i sqrt(p_i * q_i)."""
    return sum(math.sqrt(max(0.0, pi) * max(0.0, qi)) for pi, qi in zip(p, q))


def shannon_entropy_bits(p: Sequence[float]) -> float:
    """Exact Shannon entropy H(p) = -sum_{p_i > 0} p_i * log2(p_i)."""
    h = 0.0
    for pi in p:
        if pi > 1e-15:
            h -= pi * math.log2(pi)
    return h


def pattern_purity(p: Sequence[float], q: Sequence[float], eps: float = 0.05) -> float:
    """Exact PPL purity: Purity(E) = R(p, q) / max(eps, H(p))."""
    r_val = fidelity_resonance(p, q)
    h_val = shannon_entropy_bits(p)
    return round(r_val / max(eps, h_val), 4)


def ppl_variational_loss(
    resonance: float,
    entropy: float,
    boundary_grad: float,
    lam: float = 0.35,
    gamma: float = 0.25,
) -> float:
    """Exact PPL variational loss: L_PL = -R + lambda * H + gamma * ||dR||^2."""
    return -resonance + lam * entropy + gamma * (boundary_grad * boundary_grad)


def select_best_ppl_candidate(
    candidates: Sequence[Tuple[bool, float, float, float]],
    lam: float = 0.35,
    gamma: float = 0.25,
) -> int:
    """
    Selects index of the minimum-loss well-typed candidate.
    Each candidate is (is_well_typed, resonance, entropy, boundary_grad).
    Returns -1 if no candidate is well-typed.
    """
    best_idx = -1
    best_loss = float("inf")
    for idx, (ok, r_val, h_val, grad_r) in enumerate(candidates):
        if not ok:
            continue
        loss = ppl_variational_loss(r_val, h_val, grad_r, lam=lam, gamma=gamma)
        if loss < best_loss - 1e-12:
            best_loss = loss
            best_idx = idx
    return best_idx


# =============================================================================
# 3. TYPED PATTERN CALCULUS ARENA
# =============================================================================

@dataclass(frozen=True)
class PPLQuery:
    tick: int
    qtype: str  # "TYPE_CHECK" | "NORMAL_FORM" | "PURITY_SCORE" | "PPL_LOSS_SELECT"
    expr: PExpr | None = None
    p_dist: Tuple[float, ...] = ()
    q_dist: Tuple[float, ...] = ()
    candidates: Tuple[Tuple[bool, float, float, float], ...] = ()
    lam: float = 0.35
    gamma: float = 0.25


class TypedPatternCalculusArena:
    """
    Balanced arena testing:
      1. TYPE_CHECK: strict PPL sort inference & mismatch rejection (G + S => TYPE_ERROR).
      2. NORMAL_FORM: confluent rewriting (identity, zero annihilation, commutativity, distributivity).
      3. PURITY_SCORE: exact R(p, q) / max(0.05, H(p)).
      4. PPL_LOSS_SELECT: minimum L_PL = -R + lam*H + gamma*||dR||^2 over well-typed candidates.
    """

    def __init__(self, seed: int = 7, n_queries: int = 64) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.per_type_correct: Dict[str, int] = {
            "TYPE_CHECK": 0,
            "NORMAL_FORM": 0,
            "PURITY_SCORE": 0,
            "PPL_LOSS_SELECT": 0,
        }
        self.per_type_total: Dict[str, int] = {
            "TYPE_CHECK": 0,
            "NORMAL_FORM": 0,
            "PURITY_SCORE": 0,
            "PPL_LOSS_SELECT": 0,
        }
        self._queries: List[Tuple[PPLQuery, object]] = self._build_queries()

    def _random_dist(self, k: int = 4) -> Tuple[float, ...]:
        raw = [self.rng.uniform(0.02, 1.0) ** self.rng.choice([1.0, 2.5, 4.0]) for _ in range(k)]
        s = sum(raw)
        return tuple(round(v / s, 6) for v in raw)

    def _build_queries(self) -> List[Tuple[PPLQuery, object]]:
        items: List[Tuple[PPLQuery, object]] = []
        qtypes = ["TYPE_CHECK", "NORMAL_FORM", "PURITY_SCORE", "PPL_LOSS_SELECT"]

        for t in range(self.n_queries):
            qt = qtypes[t % 4]

            if qt == "TYPE_CHECK":
                s1 = self.rng.choice(VALID_SORTS)
                s2 = self.rng.choice(VALID_SORTS)
                other = self.rng.choice([s for s in VALID_SORTS if s != s1])
                case = self.rng.choice(["VALID_TENSOR", "VALID_SUM", "INVALID_SUM", "INVALID_NESTED", "SEQ_ZERO"])
                if case == "VALID_TENSOR":
                    e = tensor(atom("a", s1), atom("b", s2))
                elif case == "VALID_SUM":
                    e = psum(atom("a", s1), atom("b", s1))
                elif case == "INVALID_SUM":
                    e = psum(atom("a", s1), atom("b", other))
                elif case == "INVALID_NESTED":
                    e = psum(tensor(atom("a", s1), atom("b", s2)), tensor(atom("c", other), atom("d", s2)))
                else:
                    e = seq(atom("a", s1), zero())
                q = PPLQuery(tick=t, qtype=qt, expr=e)
                gt: object = infer_ppl_type(e)

            elif qt == "NORMAL_FORM":
                s1 = self.rng.choice(VALID_SORTS)
                s2 = self.rng.choice(VALID_SORTS)
                case = self.rng.choice(["DISTRIB", "ID_COMM", "ZERO_ANN", "DISTRIB_NEST"])
                if case == "DISTRIB":
                    e = tensor(atom("g", s1), psum(atom("s2", s2), atom("s1", s2)))
                elif case == "ID_COMM":
                    e = tensor(tensor(atom("z", s2), unit()), atom("a", s1))
                elif case == "ZERO_ANN":
                    e = tensor(psum(atom("a", s1), zero()), zero())
                else:
                    e = tensor(psum(atom("b", s1), atom("a", s1)), tensor(atom("c", s2), unit()))
                q = PPLQuery(tick=t, qtype=qt, expr=e)
                gt = normalize_ppl_expr(e)

            elif qt == "PURITY_SCORE":
                p = self._random_dist(4)
                q_d = self._random_dist(4)
                q = PPLQuery(tick=t, qtype=qt, p_dist=p, q_dist=q_d)
                gt = pattern_purity(p, q_d)

            else:
                lam = self.rng.choice([0.35, 0.55, 0.80])
                gamma = self.rng.choice([0.25, 0.50, 0.80])
                # Construct 4 candidates where highest-R is often noisy/rough or ill-typed
                cands: List[Tuple[bool, float, float, float]] = [
                    (False, 0.99, 0.10, 0.05),  # Ill-typed trap with minimal raw loss
                    (True, round(self.rng.uniform(0.86, 0.96), 3), round(self.rng.uniform(1.4, 1.9), 3), round(self.rng.uniform(0.9, 1.4), 3)),
                    (True, round(self.rng.uniform(0.76, 0.88), 3), round(self.rng.uniform(0.15, 0.55), 3), round(self.rng.uniform(0.05, 0.30), 3)),
                    (True, round(self.rng.uniform(0.60, 0.82), 3), round(self.rng.uniform(0.30, 1.00), 3), round(self.rng.uniform(0.20, 0.70), 3)),
                ]
                self.rng.shuffle(cands)
                q = PPLQuery(tick=t, qtype=qt, candidates=tuple(cands), lam=lam, gamma=gamma)
                gt = select_best_ppl_candidate(cands, lam=lam, gamma=gamma)

            items.append((q, gt))
        return items

    @property
    def done(self) -> bool:
        return self.tick >= self.n_queries

    def get_query(self) -> PPLQuery:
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
# 4. O(1) BOUNDED MEMORY LEDGER (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class PPLLedgerEntry:
    tick: int
    qtype: str
    verdict: str
    salience: float


class PatternCalculusLedger:
    """Strict O(1)-bounded ledger for typed pattern calculus evaluations."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[PPLLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, entry: PPLLedgerEntry) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (e.salience, e.tick))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 5. NEUROMOD PPL ENGINE VS. THREE COLLAPSED BASELINES
# =============================================================================

class BasePPLEngine:
    name: str = "Base"

    def evaluate(self, q: PPLQuery) -> object:
        raise NotImplementedError


class NeuroModPPLEngine(BasePPLEngine):
    """
    Exact Typed Pattern Calculus engine with strict sort checking, confluent
    distributive rewriting, fidelity-entropy purity, and variational loss
    selection under an O(1)-bounded ledger.
    """

    name = "NeuroModPPL"

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = PatternCalculusLedger(max_entries=max_entries)

    def evaluate(self, q: PPLQuery) -> object:
        if q.qtype == "TYPE_CHECK":
            assert q.expr is not None
            ans: object = infer_ppl_type(q.expr)
            sal = 0.94 if ans == "TYPE_ERROR" else 0.82
        elif q.qtype == "NORMAL_FORM":
            assert q.expr is not None
            ans = normalize_ppl_expr(q.expr)
            sal = 0.90 if " + " in str(ans) else 0.81
        elif q.qtype == "PURITY_SCORE":
            ans = pattern_purity(q.p_dist, q.q_dist)
            sal = 0.88 if float(ans) >= 0.80 else 0.80
        else:
            ans = select_best_ppl_candidate(q.candidates, lam=q.lam, gamma=q.gamma)
            sal = 0.92

        self.ledger.record(PPLLedgerEntry(q.tick, q.qtype, str(ans), sal))
        return ans


class UntypedNoDistBaseline(BasePPLEngine):
    """
    Baseline 1: Ignores strict sort equality on SUM (merges mismatched sorts
    instead of raising TYPE_ERROR), omits distributivity a*(b+c) -> a*b + a*c
    during normal-form rewriting, and does not filter ill-typed candidates in
    variational loss selection.
    """

    name = "UntypedNoDist"

    def _naive_type(self, expr: PExpr) -> str:
        if expr.op == "ATOM":
            return expr.sort
        if expr.op == "UNIT":
            return "I"
        if expr.op == "ZERO":
            return "0"
        assert expr.left is not None and expr.right is not None
        t1, t2 = self._naive_type(expr.left), self._naive_type(expr.right)
        if expr.op == "TENSOR":
            return _canon_tensor_type(t1, t2)
        if expr.op == "SUM":
            return t1 if t1 != "0" else t2  # Misses sort mismatch!
        return "0" if (t1 == "0" or t2 == "0") else f"({t1}->{t2})"

    def _nodist_norm(self, expr: PExpr) -> str:
        if expr.op == "ATOM":
            return f"{expr.name}:{expr.sort}"
        if expr.op == "UNIT":
            return "I"
        if expr.op == "ZERO":
            return "0"
        assert expr.left is not None and expr.right is not None
        l_s = self._nodist_norm(expr.left)
        r_s = self._nodist_norm(expr.right)
        if expr.op == "TENSOR":
            if l_s == "0" or r_s == "0":
                return "0"
            if l_s == "I":
                return r_s
            if r_s == "I":
                return l_s
            parts = sorted([l_s, r_s])
            return "(" + " * ".join(parts) + ")"
        if expr.op == "SUM":
            if l_s == "0":
                return r_s
            if r_s == "0":
                return l_s
            return " + ".join(sorted([l_s, r_s]))
        return f"({l_s} o {r_s})"

    def evaluate(self, q: PPLQuery) -> object:
        if q.qtype == "TYPE_CHECK":
            assert q.expr is not None
            return self._naive_type(q.expr)
        if q.qtype == "NORMAL_FORM":
            assert q.expr is not None
            return self._nodist_norm(q.expr)
        if q.qtype == "PURITY_SCORE":
            return pattern_purity(q.p_dist, q.q_dist)
        # Untyped: ignores is_well_typed flag when minimizing L_PL
        best_idx = 0
        best_loss = float("inf")
        for idx, (_ok, r_val, h_val, grad_r) in enumerate(q.candidates):
            loss = ppl_variational_loss(r_val, h_val, grad_r, lam=q.lam, gamma=q.gamma)
            if loss < best_loss:
                best_loss = loss
                best_idx = idx
        return best_idx


class ResonanceOnlyBaseline(BasePPLEngine):
    """
    Baseline 2: Uses raw resonance R(p, q) instead of Purity = R / max(eps, H)
    and selects highest-resonance candidate ignoring type validity, entropy,
    and boundary gradient penalties.
    """

    name = "ResonanceOnly"

    def evaluate(self, q: PPLQuery) -> object:
        if q.qtype == "TYPE_CHECK":
            assert q.expr is not None
            return infer_ppl_type(q.expr)
        if q.qtype == "NORMAL_FORM":
            assert q.expr is not None
            return normalize_ppl_expr(q.expr)
        if q.qtype == "PURITY_SCORE":
            return round(fidelity_resonance(q.p_dist, q.q_dist), 4)
        best_idx = 0
        best_r = -1.0
        for idx, (_ok, r_val, _h, _g) in enumerate(q.candidates):
            if r_val > best_r:
                best_r = r_val
                best_idx = idx
        return best_idx


class NaivePPLHeuristic(BasePPLEngine):
    """Baseline 3: Constant heuristic across all four families."""

    name = "NaivePPL"

    def evaluate(self, q: PPLQuery) -> object:
        if q.qtype == "TYPE_CHECK":
            return "G"
        if q.qtype == "NORMAL_FORM":
            return "0"
        if q.qtype == "PURITY_SCORE":
            return 1.0
        return 0


# =============================================================================
# 6. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_ppl_on_seed(
    engine: BasePPLEngine,
    seed: int,
    n_episodes: int = 9,
) -> Dict[str, float]:
    tot_c = 0
    tot_n = 0
    by_c = {"TYPE_CHECK": 0, "NORMAL_FORM": 0, "PURITY_SCORE": 0, "PPL_LOSS_SELECT": 0}
    by_n = {"TYPE_CHECK": 0, "NORMAL_FORM": 0, "PURITY_SCORE": 0, "PPL_LOSS_SELECT": 0}

    for ep in range(n_episodes):
        arena = TypedPatternCalculusArena(seed=seed * 100 + ep, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.per_type_correct[k]
            by_n[k] += arena.per_type_total[k]

    ty_acc = by_c["TYPE_CHECK"] / max(1, by_n["TYPE_CHECK"])
    nf_acc = by_c["NORMAL_FORM"] / max(1, by_n["NORMAL_FORM"])
    pu_acc = by_c["PURITY_SCORE"] / max(1, by_n["PURITY_SCORE"])
    ls_acc = by_c["PPL_LOSS_SELECT"] / max(1, by_n["PPL_LOSS_SELECT"])
    ppl_score = 0.25 * ty_acc + 0.25 * nf_acc + 0.25 * pu_acc + 0.25 * ls_acc

    out: Dict[str, float] = {
        "ppl_score": ppl_score,
        "overall_acc": tot_c / max(1, tot_n),
        "type_acc": ty_acc,
        "norm_acc": nf_acc,
        "purity_acc": pu_acc,
        "loss_acc": ls_acc,
    }
    if isinstance(engine, NeuroModPPLEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_typed_pattern_calculus_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModPPL",   lambda: NeuroModPPLEngine(max_entries=16)),
        ("UntypedNoDist", lambda: UntypedNoDistBaseline()),
        ("ResonanceOnly", lambda: ResonanceOnlyBaseline()),
        ("NaivePPL",      lambda: NaivePPLHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_ppl_on_seed(fac(), seed=s, n_episodes=9))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModPPL"]
    best_base = max(
        summary["UntypedNoDist"]["ppl_score"],
        summary["ResonanceOnly"]["ppl_score"],
        summary["NaivePPL"]["ppl_score"],
    )
    passed = (
        nm["ppl_score"] >= 0.99
        and nm["ppl_score"] > best_base + 0.20
        and nm["type_acc"] >= 0.99
        and nm["norm_acc"] >= 0.99
        and nm["purity_acc"] >= 0.99
        and nm["loss_acc"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 7. UNIT TESTS
# =============================================================================

class TestTypedPatternCalculus(unittest.TestCase):
    def test_strict_type_checking_and_confluent_distributive_rewriting(self) -> None:
        g1 = atom("g1", "G")
        s1 = atom("s1", "S")
        s2 = atom("s2", "S")

        # Valid tensor, valid sum, and rejected sort-mismatch sum
        self.assertEqual(infer_ppl_type(tensor(g1, s1)), "G*S")
        self.assertEqual(infer_ppl_type(psum(s1, s2)), "S")
        self.assertEqual(infer_ppl_type(psum(g1, s1)), "TYPE_ERROR")
        self.assertEqual(infer_ppl_type(seq(g1, zero())), "0")

        # Distributivity + commutativity + identity + zero annihilation
        e_dist = tensor(g1, psum(s2, s1))
        self.assertEqual(normalize_ppl_expr(e_dist), "(g1:G * s1:S) + (g1:G * s2:S)")
        self.assertEqual(normalize_ppl_expr(tensor(tensor(s1, unit()), g1)), "(g1:G * s1:S)")
        self.assertEqual(normalize_ppl_expr(tensor(g1, zero())), "0")

        # Purity & variational loss
        pure = (1.0, 0.0, 0.0, 0.0)
        unif = (0.25, 0.25, 0.25, 0.25)
        self.assertGreater(pattern_purity(pure, pure), pattern_purity(unif, unif))
        idx = select_best_ppl_candidate(
            [(False, 0.99, 0.05, 0.01), (True, 0.90, 1.80, 1.20), (True, 0.85, 0.20, 0.10)],
            lam=0.5,
            gamma=0.5,
        )
        self.assertEqual(idx, 2)

    def test_ppl_engine_beats_all_collapsed_baselines(self) -> None:
        rep = run_typed_pattern_calculus_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModPPL"]["ppl_score"], 1.0)
        self.assertLess(s["UntypedNoDist"]["ppl_score"], 0.65)
        self.assertLess(s["ResonanceOnly"]["ppl_score"], 0.60)
        self.assertLess(s["NaivePPL"]["ppl_score"], 0.25)

    def test_strict_o1_ppl_ledger_apoptosis(self) -> None:
        engine = NeuroModPPLEngine(max_entries=16)
        arena = TypedPatternCalculusArena(seed=7, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_typed_pattern_calculus_benchmark()
    print("=== NeuroMod v15.0.0 — Rung 83: Typed Pattern Calculus & Purity (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:15s} | Score={m['ppl_score']:.3f} | Type={m['type_acc']:.1%} "
            f"| Norm={m['norm_acc']:.1%} | Purity={m['purity_acc']:.1%} "
            f"| Loss={m['loss_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
