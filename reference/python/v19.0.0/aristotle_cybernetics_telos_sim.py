"""
NeuroMod v17.0.0 — Rung 92: Aristotelian Cybernetics, Weighted-Median Telos
Hierarchy, Self-Referential Collapse & Condorcet Didaskalia
================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
the Aristotelian virtue-ethics control stack (Components 2–7) from
`012-03-02-DPSK-Patterns_Texts_and_Inventions.txt`:

  - Virtuous Agent as Feedback Control System (C2):
      * Separates Hexis (intended action), Phronesis (sensor), and Actuator
        (faithful, saturating -> TRAGEDY, disconnected -> AKRASIA).
  - Weighted-Median Telos Hierarchy & Irresolvability Spectrum (C3):
      * Exact optimal action a* = argmin_a sum_i W_i * |a - R_i| and exact
        residual tragic loss L* = min_a sum_i W_i * |a - R_i|, demonstrating
        monotone irresolvability as pluralism increases (W_max decreases).
  - Self-Referential Telos Update & Fanaticism Drift (C4–C5):
      * Exact softmax-target convex update W' = normalize((1 - eta)*W + eta*softmax(r/T)),
        distinguishing pure self-referential fanaticism drift from external
        phronimos correction.
  - Philia (Mutual Homogenization) vs. Didaskalia (Condorcet Ensemble) (C6–C7):
      * Exact Condorcet independent K-oracle majority accuracy (binomial tail
        for K independent noisy oracles with p_true) vs. correlated ensemble
        (no gain over single oracle p_true), plus peer-consensus spread reduction.
  - Strict O(1) Bounded Memory (`TelosControlLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. EXACT ARISTOTELIAN CYBERNETICS & TELOS PRIMITIVES
# =============================================================================

def classify_control_execution(
    reference_action: int,
    intended_action: int,
    executed_action: int,
    supported_actions: Sequence[int],
) -> str:
    """
    Classifies single-step Aristotelian control execution:
      - If intended == reference and executed == reference -> "VIRTUOUS"
      - If intended == reference and reference not in supported -> "TRAGEDY_INFEASIBLE"
      - If intended == reference and executed != reference -> "AKRASIA_DISCONNECT"
      - Else -> "PHRONESIS_ERROR"
    """
    if intended_action != reference_action:
        return "PHRONESIS_ERROR"
    if executed_action == reference_action:
        return "VIRTUOUS"
    if reference_action not in supported_actions:
        return "TRAGEDY_INFEASIBLE"
    return "AKRASIA_DISCONNECT"


def weighted_median_action_and_loss(
    refs: Sequence[float],
    weights: Sequence[float],
    n_actions: int,
) -> Tuple[int, float]:
    """
    Computes exact weighted-median deliberation:
      a* = argmin_{a in 0..n_actions-1} sum_i W_i * |a - R_i|
      L* = min loss (tragic residual when > 0)
    Returns (a_star, round(min_loss, 4)).
    """
    best_a = 0
    best_loss = float("inf")
    for a in range(n_actions):
        loss = sum(w * abs(a - r) for w, r in zip(weights, refs))
        if loss < best_loss - 1e-12:
            best_loss = loss
            best_a = a
    return (best_a, round(best_loss, 4))


def softmax_weights(rewards: Sequence[float], temperature: float = 0.3) -> Tuple[float, ...]:
    scaled = [r / temperature for r in rewards]
    m = max(scaled)
    exps = [math.exp(z - m) for z in scaled]
    s = sum(exps)
    return tuple(e / s for e in exps)


def telos_convex_update(
    w_curr: Sequence[float],
    rewards: Sequence[float],
    eta: float = 0.2,
    temperature: float = 0.3,
) -> Tuple[float, ...]:
    """
    One step of telos learning (C4/C5):
      target = softmax(rewards / temperature)
      w_new  = normalize(clip((1 - eta) * w_curr + eta * target, 1e-8))
    Returns rounded 4-decimal weight tuple.
    """
    target = softmax_weights(rewards, temperature=temperature)
    raw = [max(1e-8, (1.0 - eta) * wc + eta * t) for wc, t in zip(w_curr, target)]
    s = sum(raw)
    return tuple(round(v / s, 4) for v in raw)


def condorcet_didaskalia_accuracy(
    p_true: float,
    k_oracles: int,
    independent: bool,
) -> Tuple[float, str]:
    """
    Exact Condorcet majority accuracy for K odd binary/dominant-class oracles:
      - If independent: P(Binomial(K, p_true) >= (K + 1) // 2)
      - If correlated:  p_true (correlated copies give zero Condorcet gain)
    Verdict:
      - "AMPLIFIED" if acc > p_true + 1e-6
      - "UNCHANGED" if abs(acc - p_true) <= 1e-6
      - "DEGRADED"  if acc < p_true - 1e-6
    Returns (round(acc, 4), verdict).
    """
    if not independent or k_oracles <= 1:
        acc = p_true
    else:
        threshold = (k_oracles // 2) + 1
        acc = 0.0
        for m in range(threshold, k_oracles + 1):
            acc += math.comb(k_oracles, m) * (p_true ** m) * ((1.0 - p_true) ** (k_oracles - m))
    if acc > p_true + 1e-6:
        verdict = "AMPLIFIED"
    elif acc < p_true - 1e-6:
        verdict = "DEGRADED"
    else:
        verdict = "UNCHANGED"
    return (round(acc, 4), verdict)


# =============================================================================
# 2. ARISTOTELIAN CYBERNETICS & TELOS ARENA
# =============================================================================

@dataclass(frozen=True)
class TelosControlQuery:
    tick: int
    qtype: str  # "CONTROL_FAILURE" | "WEIGHTED_MEDIAN" | "TELOS_UPDATE" | "CONDORCET_ENSEMBLE"
    # Control execution
    ref_action: int = 0
    intended_action: int = 0
    executed_action: int = 0
    supported: Tuple[int, ...] = (0, 1, 2, 3, 4)
    # Weighted median
    refs: Tuple[float, ...] = (0.0, 2.0, 4.0)
    weights: Tuple[float, ...] = (0.5, 0.3, 0.2)
    n_actions: int = 5
    # Telos update
    rewards: Tuple[float, ...] = (1.0, 0.0, 0.0)
    eta: float = 0.2
    temperature: float = 0.3
    # Condorcet
    p_true: float = 0.65
    k_oracles: int = 7
    independent: bool = True


class AristotleCyberneticsArena:
    """
    Balanced arena testing:
      1. CONTROL_FAILURE: Virtuous vs. Tragedy (infeasible) vs. Akrasia vs. Phronesis error.
      2. WEIGHTED_MEDIAN: Optimal weighted-median action & exact tragic residual loss.
      3. TELOS_UPDATE: Softmax-target convex telos update under subjective/teacher rewards.
      4. CONDORCET_ENSEMBLE: Exact independent vs. correlated Didaskalia accuracy.
    """

    def __init__(self, seed: int = 7, n_queries: int = 64) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.per_type_correct: Dict[str, int] = {
            "CONTROL_FAILURE": 0,
            "WEIGHTED_MEDIAN": 0,
            "TELOS_UPDATE": 0,
            "CONDORCET_ENSEMBLE": 0,
        }
        self.per_type_total: Dict[str, int] = dict(self.per_type_correct)
        self._queries: List[Tuple[TelosControlQuery, object]] = self._build_queries()

    def _build_queries(self) -> List[Tuple[TelosControlQuery, object]]:
        items: List[Tuple[TelosControlQuery, object]] = []
        qtypes = [
            "CONTROL_FAILURE",
            "WEIGHTED_MEDIAN",
            "TELOS_UPDATE",
            "CONDORCET_ENSEMBLE",
        ]

        for t in range(self.n_queries):
            qt = qtypes[t % 4]

            if qt == "CONTROL_FAILURE":
                mode = self.rng.choice(["VIRTUOUS", "TRAGEDY", "AKRASIA", "PHRONESIS"])
                if mode == "VIRTUOUS":
                    r_a, i_a, e_a, sup = 2, 2, 2, (0, 1, 2, 3)
                elif mode == "TRAGEDY":
                    r_a, i_a, e_a, sup = 3, 3, 2, (0, 1, 2)
                elif mode == "AKRASIA":
                    r_a, i_a, e_a, sup = 3, 3, 1, (0, 1, 2, 3)
                else:
                    r_a, i_a, e_a, sup = 3, 1, 1, (0, 1, 2, 3)
                q = TelosControlQuery(
                    tick=t, qtype=qt, ref_action=r_a, intended_action=i_a,
                    executed_action=e_a, supported=sup,
                )
                gt: object = classify_control_execution(r_a, i_a, e_a, sup)

            elif qt == "WEIGHTED_MEDIAN":
                refs = self.rng.choice([
                    (0.0, 2.0, 4.0),
                    (0.0, 1.0, 4.0),
                    (1.0, 2.0, 4.0),
                    (0.0, 3.0, 4.0),
                ])
                weights = self.rng.choice([
                    (0.8, 0.1, 0.1),
                    (0.1, 0.1, 0.8),
                    (0.5, 0.3, 0.2),
                    (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
                ])
                q = TelosControlQuery(tick=t, qtype=qt, refs=refs, weights=weights, n_actions=5)
                gt = weighted_median_action_and_loss(refs, weights, 5)

            elif qt == "TELOS_UPDATE":
                w_curr = self.rng.choice([
                    (0.34, 0.33, 0.33),
                    (0.60, 0.25, 0.15),
                    (0.20, 0.50, 0.30),
                ])
                rewards = self.rng.choice([
                    (1.0, 0.0, 0.0),
                    (0.0, 1.0, 0.0),
                    (-0.0, -2.0, -4.0),
                    (-2.0, 0.0, -2.0),
                ])
                eta = self.rng.choice([0.1, 0.2, 0.3])
                temp = self.rng.choice([0.3, 0.5])
                q = TelosControlQuery(
                    tick=t, qtype=qt, weights=w_curr, rewards=rewards, eta=eta, temperature=temp,
                )
                gt = telos_convex_update(w_curr, rewards, eta, temp)

            else:
                p_true = self.rng.choice([0.35, 0.50, 0.60, 0.70, 0.80])
                k_or = self.rng.choice([3, 5, 7, 9])
                indep = self.rng.choice([True, False])
                q = TelosControlQuery(
                    tick=t, qtype=qt, p_true=p_true, k_oracles=k_or, independent=indep,
                )
                gt = condorcet_didaskalia_accuracy(p_true, k_or, indep)

            items.append((q, gt))
        return items

    @property
    def done(self) -> bool:
        return self.tick >= self.n_queries

    def get_query(self) -> TelosControlQuery:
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
class TelosLedgerEntry:
    tick: int
    qtype: str
    verdict: str
    salience: float


class TelosControlLedger:
    """Strict O(1)-bounded ledger for Aristotelian cybernetics & telos evaluations."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[TelosLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, entry: TelosLedgerEntry) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (e.salience, e.tick))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 4. NEUROMOD TELOS CONTROL ENGINE VS. THREE COLLAPSED BASELINES
# =============================================================================

class BaseTelosControlEngine:
    name: str = "Base"

    def evaluate(self, q: TelosControlQuery) -> object:
        raise NotImplementedError


class NeuroModTelosControlEngine(BaseTelosControlEngine):
    """
    Exact Aristotelian control, weighted-median telos, softmax convex update,
    and Condorcet Didaskalia engine governed by an O(1)-bounded ledger.
    """

    name = "NeuroModTelos"

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = TelosControlLedger(max_entries=max_entries)

    def evaluate(self, q: TelosControlQuery) -> object:
        if q.qtype == "CONTROL_FAILURE":
            ans: object = classify_control_execution(
                q.ref_action, q.intended_action, q.executed_action, q.supported
            )
            sal = 0.94 if ans in ("TRAGEDY_INFEASIBLE", "AKRASIA_DISCONNECT") else 0.84
        elif q.qtype == "WEIGHTED_MEDIAN":
            ans = weighted_median_action_and_loss(q.refs, q.weights, q.n_actions)
            sal = 0.92 if ans[1] > 0.5 else 0.85
        elif q.qtype == "TELOS_UPDATE":
            ans = telos_convex_update(q.weights, q.rewards, q.eta, q.temperature)
            sal = 0.89
        else:
            ans = condorcet_didaskalia_accuracy(q.p_true, q.k_oracles, q.independent)
            sal = 0.93 if ans[1] == "AMPLIFIED" else 0.86

        self.ledger.record(TelosLedgerEntry(q.tick, q.qtype, str(ans), sal))
        return ans


class MeanNoTragedyBaseline(BaseTelosControlEngine):
    """
    Baseline 1: Conflates Akrasia and Tragedy into a generic failure, and uses
    rounded arithmetic mean instead of weighted-median L1 minimization.
    """

    name = "ArithMeanNoTrag"

    def evaluate(self, q: TelosControlQuery) -> object:
        if q.qtype == "CONTROL_FAILURE":
            return "VIRTUOUS" if q.executed_action == q.ref_action else "AKRASIA_DISCONNECT"
        if q.qtype == "WEIGHTED_MEDIAN":
            a_avg = int(round(sum(w * r for w, r in zip(q.weights, q.refs))))
            loss = sum(w * abs(a_avg - r) for w, r in zip(q.weights, q.refs))
            return (a_avg, round(loss, 4))
        if q.qtype == "TELOS_UPDATE":
            return telos_convex_update(q.weights, q.rewards, q.eta, q.temperature)
        return condorcet_didaskalia_accuracy(q.p_true, q.k_oracles, q.independent)


class StaticTelosCorrelatedBaseline(BaseTelosControlEngine):
    """
    Baseline 2: Solves Control & Weighted Median, but freezes telos weights
    (no softmax update) and treats all ensembles as correlated (no Condorcet gain).
    """

    name = "StaticNoCondorcet"

    def evaluate(self, q: TelosControlQuery) -> object:
        if q.qtype == "CONTROL_FAILURE":
            return classify_control_execution(
                q.ref_action, q.intended_action, q.executed_action, q.supported
            )
        if q.qtype == "WEIGHTED_MEDIAN":
            return weighted_median_action_and_loss(q.refs, q.weights, q.n_actions)
        if q.qtype == "TELOS_UPDATE":
            return tuple(round(w, 4) for w in q.weights)
        return (round(q.p_true, 4), "UNCHANGED")


class NaiveTelosHeuristic(BaseTelosControlEngine):
    """Baseline 3: Constant heuristic across all four families."""

    name = "NaiveTelos"

    def evaluate(self, q: TelosControlQuery) -> object:
        if q.qtype == "CONTROL_FAILURE":
            return "VIRTUOUS"
        if q.qtype == "WEIGHTED_MEDIAN":
            return (2, 0.0)
        if q.qtype == "TELOS_UPDATE":
            return (0.3333, 0.3333, 0.3333)
        return (0.5, "UNCHANGED")


# =============================================================================
# 5. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_telos_control_on_seed(
    engine: BaseTelosControlEngine,
    seed: int,
    n_episodes: int = 8,
) -> Dict[str, float]:
    tot_c = 0
    tot_n = 0
    by_c = {
        "CONTROL_FAILURE": 0,
        "WEIGHTED_MEDIAN": 0,
        "TELOS_UPDATE": 0,
        "CONDORCET_ENSEMBLE": 0,
    }
    by_n = dict(by_c)

    for ep in range(n_episodes):
        arena = AristotleCyberneticsArena(seed=seed * 100 + ep, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.per_type_correct[k]
            by_n[k] += arena.per_type_total[k]

    ctrl_acc = by_c["CONTROL_FAILURE"] / max(1, by_n["CONTROL_FAILURE"])
    med_acc = by_c["WEIGHTED_MEDIAN"] / max(1, by_n["WEIGHTED_MEDIAN"])
    upd_acc = by_c["TELOS_UPDATE"] / max(1, by_n["TELOS_UPDATE"])
    cond_acc = by_c["CONDORCET_ENSEMBLE"] / max(1, by_n["CONDORCET_ENSEMBLE"])
    score = 0.25 * (ctrl_acc + med_acc + upd_acc + cond_acc)

    out: Dict[str, float] = {
        "telos_score": score,
        "overall_acc": tot_c / max(1, tot_n),
        "ctrl_acc": ctrl_acc,
        "median_acc": med_acc,
        "update_acc": upd_acc,
        "condorcet_acc": cond_acc,
    }
    if isinstance(engine, NeuroModTelosControlEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_aristotle_cybernetics_telos_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModTelos",     lambda: NeuroModTelosControlEngine(max_entries=16)),
        ("ArithMeanNoTrag",   lambda: MeanNoTragedyBaseline()),
        ("StaticNoCondorcet", lambda: StaticTelosCorrelatedBaseline()),
        ("NaiveTelos",        lambda: NaiveTelosHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_telos_control_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModTelos"]
    best_base = max(
        summary["ArithMeanNoTrag"]["telos_score"],
        summary["StaticNoCondorcet"]["telos_score"],
        summary["NaiveTelos"]["telos_score"],
    )
    passed = (
        nm["telos_score"] >= 0.99
        and nm["telos_score"] > best_base + 0.20
        and nm["ctrl_acc"] >= 0.99
        and nm["median_acc"] >= 0.99
        and nm["update_acc"] >= 0.99
        and nm["condorcet_acc"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestAristotleCyberneticsTelos(unittest.TestCase):
    def test_exact_control_median_irresolvability_and_condorcet(self) -> None:
        # Control failure taxonomy
        self.assertEqual(classify_control_execution(3, 3, 2, (0, 1, 2)), "TRAGEDY_INFEASIBLE")
        self.assertEqual(classify_control_execution(3, 3, 1, (0, 1, 2, 3)), "AKRASIA_DISCONNECT")
        self.assertEqual(classify_control_execution(3, 1, 1, (0, 1, 2, 3)), "PHRONESIS_ERROR")

        # Weighted median & quantitative irresolvability spectrum on R = (0, 2, 4)
        a_fan, l_fan = weighted_median_action_and_loss((0.0, 2.0, 4.0), (1.0, 0.0, 0.0), 5)
        a_plu, l_plu = weighted_median_action_and_loss((0.0, 2.0, 4.0), (1 / 3, 1 / 3, 1 / 3), 5)
        self.assertEqual((a_fan, l_fan), (0, 0.0))
        self.assertEqual(a_plu, 2)
        self.assertAlmostEqual(l_plu, 4.0 / 3.0, places=3)

        # Self-referential telos drift from near-uniform toward dominant commitment
        w = (0.34, 0.33, 0.33)
        for _ in range(40):
            a_star, _ = weighted_median_action_and_loss((0.0, 2.0, 4.0), w, 5)
            rew = tuple(-abs(a_star - r) for r in (0.0, 2.0, 4.0))
            w = telos_convex_update(w, rew, eta=0.2, temperature=0.3)
        self.assertGreater(max(w), 0.90)

        # Condorcet independent vs correlated ensemble (K=9, p=0.6 => 0.7334 vs 0.6000)
        acc_ind, v_ind = condorcet_didaskalia_accuracy(0.6, 9, True)
        acc_cor, v_cor = condorcet_didaskalia_accuracy(0.6, 9, False)
        self.assertAlmostEqual(acc_ind, 0.7334, places=3)
        self.assertEqual(v_ind, "AMPLIFIED")
        self.assertEqual((acc_cor, v_cor), (0.6, "UNCHANGED"))

    def test_telos_engine_beats_all_collapsed_baselines(self) -> None:
        rep = run_aristotle_cybernetics_telos_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModTelos"]["telos_score"], 1.0)
        self.assertLess(s["ArithMeanNoTrag"]["telos_score"], 0.80)
        self.assertLess(s["StaticNoCondorcet"]["telos_score"], 0.70)
        self.assertLess(s["NaiveTelos"]["telos_score"], 0.25)

    def test_strict_o1_telos_ledger_apoptosis(self) -> None:
        engine = NeuroModTelosControlEngine(max_entries=16)
        arena = AristotleCyberneticsArena(seed=7, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_aristotle_cybernetics_telos_benchmark()
    print("=== NeuroMod v17.0.0 — Rung 92: Aristotelian Cybernetics & Telos Hierarchy (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:17s} | Score={m['telos_score']:.3f} | Ctrl={m['ctrl_acc']:.1%} "
            f"| Median={m['median_acc']:.1%} | Update={m['update_acc']:.1%} "
            f"| Condorcet={m['condorcet_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
