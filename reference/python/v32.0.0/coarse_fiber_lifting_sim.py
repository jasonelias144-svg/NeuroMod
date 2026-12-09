"""
NeuroMod v11.0.0 — Rung 65: Exact Coarse Dynamics Fiber Criterion,
Stitched-Path Refutation & Information-State Memory
================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
Part V (Chapters 20.5, 29.3, 29.9, 44–46; EX05; Results G08–G10) of
*A Mathematical Theory of Opposites* (`A_Mathematical_Theory_of_Opposites_20.md`):

  - Exact Coarse Dynamics Fiber Criterion (G08, Ch. 20.5 & 45.2):
      For total F: X -> X and surjective h: X -> Y, a unique total coarse
      update T: Y -> Y with h o F = T o h exists iff h o F is constant on
      every fiber of h:  h(x) = h(x') => h(F(x)) = h(F(x')).
  - Stitched-Path Refutation in Existential Quotients (G09, Ch. 29.9 & 45.9, EX05):
      When closure fails (e.g. F(a)=b, F(b)=b, F(c)=d, F(d)=d with h(a)=0,
      h(b)=h(c)=1, h(d)=2), separate edges witness 0 ~> 1 and 1 ~> 2, yet
      the stitched path 0 -> 1 -> 2 has NO fine lift (a -> b -> b gives 0 -> 1 -> 1).
      Computes exact fine-state lifting via subset/belief propagation:
        B_0 = h^-1(y_0),  B_{t+1} = F(B_t) ∩ h^-1(y_{t+1}).
  - Relation Reflection & Isomorphism Criterion (G10, Ch. 29.3):
      A bijective relation-preserving map h: (X, R_X) -> (Y, R_Y) is an
      isomorphism iff it ALSO reflects R_Y (R_Y(h(u), h(v)) => R_X(u, v)).
  - Information-State Memory for Non-Exact Observations (Ch. 45–46):
      Tracks the fine belief set B_t ⊆ h^-1(y_t) from the observation history
      (y_0, ..., y_t) to resolve hidden fiber ambiguity and predict y_{t+1}.
  - Strict O(1) Bounded Memory (`FiberBeliefLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import random
import unittest
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple


# =============================================================================
# 1. EXACT PART V PRIMITIVES (FIBER CRITERION, LIFTING, REFLECTION, BELIEF)
# =============================================================================

def check_fiber_criterion(
    f_map: Dict[str, str],
    h_map: Dict[str, int],
) -> Tuple[bool, Optional[Dict[int, int]]]:
    """
    G08: Returns (True, T) if h o F is constant on every fiber of h,
    else (False, None).
    """
    coarse_t: Dict[int, int] = {}
    for x, y in h_map.items():
        next_y = h_map[f_map[x]]
        if y in coarse_t:
            if coarse_t[y] != next_y:
                return (False, None)
        else:
            coarse_t[y] = next_y
    return (True, coarse_t)


def existential_quotient_edges(
    f_map: Dict[str, str],
    h_map: Dict[str, int],
) -> Set[Tuple[int, int]]:
    """Existential coarse edges y ~> y' iff exists x with h(x)=y and h(F(x))=y'."""
    return {(h_map[x], h_map[f_map[x]]) for x in f_map}


def path_has_fine_lift(
    f_map: Dict[str, str],
    h_map: Dict[str, int],
    coarse_path: Sequence[int],
) -> bool:
    """
    G09: Exact subset/belief-state lifting check.
    B_0 = h^-1(y_0);  B_{t+1} = {F(x) : x in B_t} ∩ h^-1(y_{t+1}).
    A fine lift exists iff B_k is nonempty.
    """
    if not coarse_path:
        return True
    belief: Set[str] = {x for x, y in h_map.items() if y == coarse_path[0]}
    for y_next in coarse_path[1:]:
        if not belief:
            return False
        belief = {f_map[x] for x in belief if h_map[f_map[x]] == y_next}
    return len(belief) > 0


def belief_next_coarse_states(
    f_map: Dict[str, str],
    h_map: Dict[str, int],
    obs_prefix: Sequence[int],
) -> FrozenSet[int]:
    """
    Ch. 45–46 information-state memory: propagates exact belief set B_t from
    coarse observation prefix (y_0, ..., y_t) and returns possible next coarse
    observations {h(F(x)) : x in B_t}.
    """
    if not obs_prefix:
        return frozenset()
    belief: Set[str] = {x for x, y in h_map.items() if y == obs_prefix[0]}
    for y_step in obs_prefix[1:]:
        belief = {f_map[x] for x in belief if h_map[f_map[x]] == y_step}
    return frozenset(h_map[f_map[x]] for x in belief)


def is_relation_isomorphism(
    rel_x: FrozenSet[Tuple[int, int]],
    rel_y: FrozenSet[Tuple[int, int]],
    bijection: Dict[int, int],
) -> bool:
    """
    G10: A bijection h: X -> Y is a relation isomorphism iff it BOTH preserves
    (u R_X v => h(u) R_Y h(v)) AND reflects (h(u) R_Y h(v) => u R_X v).
    """
    mapped_x = frozenset((bijection[u], bijection[v]) for u, v in rel_x)
    return mapped_x == rel_y


# =============================================================================
# 2. COARSE FIBER & INFORMATION-STATE ARENA
# =============================================================================

@dataclass
class FiberQuery:
    query_idx: int
    kind: str                                      # FIBER_CRIT, STITCHED_LIFT, ISO_REFLECT, BELIEF_PRED
    f_map: Dict[str, str]
    h_map: Dict[str, int]
    coarse_path: Tuple[int, ...]                   # For STITCHED_LIFT / BELIEF_PRED
    rel_x: FrozenSet[Tuple[int, int]]              # For ISO_REFLECT
    rel_y: FrozenSet[Tuple[int, int]]              # For ISO_REFLECT
    bijection: Dict[int, int]                      # For ISO_REFLECT


class CoarseFiberArena:
    """
    48-query benchmark covering all four pillars of Part V:
      - FIBER_CRIT (G08): Exact fiber-constancy test for existence of T with h o F = T o h.
      - STITCHED_LIFT (G09 / EX05): Coarse paths whose EVERY individual edge exists
        in the existential quotient, testing whether a true fine lift exists.
      - ISO_REFLECT (G10): Bijective relation-preserving maps that may or may not
        reflect extra target edges (like discrete -> chain order on {0, 1}).
      - BELIEF_PRED (Ch. 45–46): Predicting next coarse state from a 2-step history
        in a non-exact fiber where memoryless coarse state is ambiguous.
    """

    def __init__(self, seed: int = 7, n_queries: int = 48) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.query_idx: int = 0
        self.done: bool = False

        self.total = 0
        self.correct = 0
        self.fiber_total = 0
        self.fiber_correct = 0
        self.lift_total = 0
        self.lift_correct = 0
        self.iso_total = 0
        self.iso_correct = 0
        self.belief_total = 0
        self.belief_correct = 0

        self._current: FiberQuery = self._spawn_query()
        self._truth: object = self._compute_truth(self._current)

    @staticmethod
    def _compute_truth(q: FiberQuery) -> object:
        if q.kind == "FIBER_CRIT":
            ok, _ = check_fiber_criterion(q.f_map, q.h_map)
            return ok
        if q.kind == "STITCHED_LIFT":
            return path_has_fine_lift(q.f_map, q.h_map, q.coarse_path)
        if q.kind == "ISO_REFLECT":
            return is_relation_isomorphism(q.rel_x, q.rel_y, q.bijection)
        # BELIEF_PRED: unique next coarse state given history
        nxt = belief_next_coarse_states(q.f_map, q.h_map, q.coarse_path)
        return min(nxt) if nxt else -1

    def _spawn_query(self) -> FiberQuery:
        r = self.rng.random()

        if r < 0.25:
            kind = "FIBER_CRIT"
            # Build 6 fine states mapped onto 3 coarse labels {0, 1, 2}
            states = ("s0", "s1", "s2", "s3", "s4", "s5")
            h_map = {"s0": 0, "s1": 0, "s2": 1, "s3": 1, "s4": 2, "s5": 2}
            exact = self.rng.random() < 0.50
            # Choose coarse target per fiber
            t_coarse = {0: self.rng.randrange(3), 1: self.rng.randrange(3), 2: self.rng.randrange(3)}
            by_fiber = {0: ("s0", "s1"), 1: ("s2", "s3"), 2: ("s4", "s5")}
            f_map: Dict[str, str] = {}
            for s in states:
                target_y = t_coarse[h_map[s]]
                f_map[s] = self.rng.choice(by_fiber[target_y])
            if not exact:
                # Break fiber constancy on one chosen fiber
                bad_y = self.rng.randrange(3)
                s_break = by_fiber[bad_y][1]
                other_y = (t_coarse[bad_y] + self.rng.choice((1, 2))) % 3
                f_map[s_break] = self.rng.choice(by_fiber[other_y])
            return FiberQuery(self.query_idx, kind, f_map, h_map, (), frozenset(), frozenset(), {})

        if r < 0.55:
            kind = "STITCHED_LIFT"
            # EX05 family: fiber 1 splits into {b, c} with b -> b (1->1) and c -> d (1->2)
            # Permute coarse labels so baselines cannot hardcode (0, 1, 2)
            labels = [0, 1, 2]
            self.rng.shuffle(labels)
            y0, y1, y2 = labels
            h_map = {"a": y0, "b": y1, "c": y1, "d": y2}
            if self.rng.random() < 0.65:
                # Stitched non-liftable path y0 -> y1 -> y2 (G09 counterexample!)
                f_map = {"a": "b", "b": "b", "c": "d", "d": "d"}
                path = (y0, y1, y2)
            else:
                # Genuinely liftable path y0 -> y1 -> y2 (a -> c -> d)
                f_map = {"a": "c", "b": "b", "c": "d", "d": "d"}
                path = (y0, y1, y2)
            return FiberQuery(self.query_idx, kind, f_map, h_map, path, frozenset(), frozenset(), {})

        if r < 0.78:
            kind = "ISO_REFLECT"
            # G10 family: bijection h on {0, 1, 2} that ALWAYS preserves rel_x
            perm = [0, 1, 2]
            self.rng.shuffle(perm)
            bij = {0: perm[0], 1: perm[1], 2: perm[2]}
            # Start with reflexive discrete order + 0..1 extra edge
            rel_x_set: Set[Tuple[int, int]] = {(0, 0), (1, 1), (2, 2)}
            if self.rng.random() < 0.5:
                rel_x_set.add((0, 1))
            rel_y_set: Set[Tuple[int, int]] = {(bij[u], bij[v]) for u, v in rel_x_set}
            is_iso = self.rng.random() < 0.40
            if not is_iso:
                # Add an extra target comparison that is NOT reflected in X (G10)
                candidates = [
                    (u, v) for u in range(3) for v in range(3)
                    if (u, v) not in rel_y_set
                ]
                rel_y_set.add(self.rng.choice(candidates))
            return FiberQuery(
                self.query_idx, kind, {}, {}, (), frozenset(rel_x_set), frozenset(rel_y_set), bij
            )

        # BELIEF_PRED (Ch. 45–46): Non-exact fiber 2 has two fine states (m1, m2)
        # reachable from distinct priors (p0 -> m1 -> out_A, p1 -> m2 -> out_B).
        # Memoryless coarse state y_mid cannot distinguish out_A vs out_B,
        # but the 2-step prefix (y_prior, y_mid) uniquely resolves the fiber!
        kind = "BELIEF_PRED"
        labels = [0, 1, 2, 3, 4]
        self.rng.shuffle(labels)
        y_p0, y_p1, y_mid, y_out_a, y_out_b = labels
        h_map = {
            "p0": y_p0,
            "p1": y_p1,
            "m1": y_mid,
            "m2": y_mid,
            "oA": y_out_a,
            "oB": y_out_b,
        }
        f_map = {
            "p0": "m1",
            "p1": "m2",
            "m1": "oA",
            "m2": "oB",
            "oA": "oA",
            "oB": "oB",
        }
        # Randomly pick which branch was traversed
        if self.rng.random() < 0.5:
            prefix = (y_p0, y_mid)
        else:
            prefix = (y_p1, y_mid)
        return FiberQuery(self.query_idx, kind, f_map, h_map, prefix, frozenset(), frozenset(), {})

    def get_query(self) -> FiberQuery:
        return self._current

    def step(self, prediction: object) -> bool:
        if self.done:
            return False
        ok = (prediction == self._truth)
        self.total += 1
        if ok:
            self.correct += 1
        if self._current.kind == "FIBER_CRIT":
            self.fiber_total += 1
            if ok:
                self.fiber_correct += 1
        elif self._current.kind == "STITCHED_LIFT":
            self.lift_total += 1
            if ok:
                self.lift_correct += 1
        elif self._current.kind == "ISO_REFLECT":
            self.iso_total += 1
            if ok:
                self.iso_correct += 1
        else:
            self.belief_total += 1
            if ok:
                self.belief_correct += 1

        self.query_idx += 1
        if self.query_idx >= self.n_queries:
            self.done = True
        else:
            self._current = self._spawn_query()
            self._truth = self._compute_truth(self._current)
        return ok


# =============================================================================
# 3. O(1) BOUNDED FIBER BELIEF LEDGER (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class FiberLedgerEntry:
    query_idx: int
    kind: str
    tag: str
    salience: float


class FiberBeliefLedger:
    """Strict O(1)-bounded ledger of fiber diagnostics and belief resolutions."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[FiberLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, entry: FiberLedgerEntry) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (e.salience, e.query_idx))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 4. NEUROMOD COARSE-FIBER ENGINE VS. THREE BASELINES
# =============================================================================

class BaseFiberEngine:
    name: str = "Base"

    def evaluate(self, q: FiberQuery) -> object:
        raise NotImplementedError


class NeuroModCoarseFiberEngine(BaseFiberEngine):
    """
    Operationalizes Part V of *A Mathematical Theory of Opposites*:
      1. Enforces exact fiber constancy h(x)=h(x') => h(F(x))=h(F(x')) (G08).
      2. Refutes non-liftable stitched paths via exact belief propagation (G09).
      3. Verifies both relation preservation AND reflection for isomorphisms (G10).
      4. Tracks exact information-state belief sets B_t over coarse histories (Ch. 46).
      5. Maintains strict O(1) `FiberBeliefLedger` (`max_entries=16`).
    """

    name = "NeuroModFiber"

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = FiberBeliefLedger(max_entries=max_entries)

    def evaluate(self, q: FiberQuery) -> object:
        if q.kind == "FIBER_CRIT":
            ok, _ = check_fiber_criterion(q.f_map, q.h_map)
            self.ledger.record(FiberLedgerEntry(q.query_idx, q.kind, f"G08:{int(ok)}", 0.85))
            return ok
        if q.kind == "STITCHED_LIFT":
            ok = path_has_fine_lift(q.f_map, q.h_map, q.coarse_path)
            self.ledger.record(FiberLedgerEntry(q.query_idx, q.kind, f"G09:{int(ok)}", 0.95))
            return ok
        if q.kind == "ISO_REFLECT":
            ok = is_relation_isomorphism(q.rel_x, q.rel_y, q.bijection)
            self.ledger.record(FiberLedgerEntry(q.query_idx, q.kind, f"G10:{int(ok)}", 0.80))
            return ok
        nxt = belief_next_coarse_states(q.f_map, q.h_map, q.coarse_path)
        ans = min(nxt) if nxt else -1
        self.ledger.record(FiberLedgerEntry(q.query_idx, q.kind, f"BEL:{ans}", 0.90))
        return ans


class ExistentialQuotientBaseline(BaseFiberEngine):
    """
    Baseline 1 (Violates G09 & Ch. 46):
      - Checks coarse paths only edge-by-edge in the existential quotient graph
        (falsely accepting stitched paths like 0 -> 1 -> 2!).
      - Predicts next coarse state memorylessly from the LAST coarse symbol only.
    """

    name = "ExistentialQuotient"

    def evaluate(self, q: FiberQuery) -> object:
        if q.kind == "FIBER_CRIT":
            ok, _ = check_fiber_criterion(q.f_map, q.h_map)
            return ok
        if q.kind == "STITCHED_LIFT":
            edges = existential_quotient_edges(q.f_map, q.h_map)
            return all(
                (q.coarse_path[i], q.coarse_path[i + 1]) in edges
                for i in range(len(q.coarse_path) - 1)
            )
        if q.kind == "ISO_REFLECT":
            return is_relation_isomorphism(q.rel_x, q.rel_y, q.bijection)
        # Memoryless: look only at last coarse state y_t and pick min coarse successor
        last_y = q.coarse_path[-1]
        succs = sorted({q.h_map[q.f_map[x]] for x, y in q.h_map.items() if y == last_y})
        return succs[0] if succs else -1


class BijectionOnlyBaseline(BaseFiberEngine):
    """
    Baseline 2 (Violates G08 & G10):
      - Checks only forward relation preservation + bijectivity (ignores reflection!).
      - Checks only surjectivity of h rather than fiber constancy for G08.
    """

    name = "BijectionOnly"

    def evaluate(self, q: FiberQuery) -> object:
        if q.kind == "FIBER_CRIT":
            return len(set(q.h_map.values())) > 0  # Always assumes coarse map exists
        if q.kind == "STITCHED_LIFT":
            return path_has_fine_lift(q.f_map, q.h_map, q.coarse_path)
        if q.kind == "ISO_REFLECT":
            # Checks preservation only, ignoring reflection (violates G10)
            return all((q.bijection[u], q.bijection[v]) in q.rel_y for u, v in q.rel_x)
        nxt = belief_next_coarse_states(q.f_map, q.h_map, q.coarse_path)
        return min(nxt) if nxt else -1


class MemorylessCoarseBaseline(BaseFiberEngine):
    """Baseline 3 (Violates G08, G09, G10, and Ch. 46 simultaneously)."""

    name = "MemorylessCoarse"

    def evaluate(self, q: FiberQuery) -> object:
        if q.kind == "FIBER_CRIT":
            return True
        if q.kind == "STITCHED_LIFT":
            return True
        if q.kind == "ISO_REFLECT":
            return True
        last_y = q.coarse_path[-1]
        succs = sorted({q.h_map[q.f_map[x]] for x, y in q.h_map.items() if y == last_y})
        return succs[0] if succs else -1


# =============================================================================
# 5. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_fiber_engine_on_seed(
    engine: BaseFiberEngine,
    seed: int,
    n_episodes: int = 12,
) -> Dict[str, float]:
    acc_sum = 0.0
    fib_sum = 0.0
    lft_sum = 0.0
    iso_sum = 0.0
    bel_sum = 0.0

    for ep in range(n_episodes):
        arena = CoarseFiberArena(seed=seed * 100 + ep, n_queries=48)
        while not arena.done:
            q = arena.get_query()
            pred = engine.evaluate(q)
            arena.step(pred)
        acc_sum += arena.correct / max(1, arena.total)
        fib_sum += arena.fiber_correct / max(1, arena.fiber_total)
        lft_sum += arena.lift_correct / max(1, arena.lift_total)
        iso_sum += arena.iso_correct / max(1, arena.iso_total)
        bel_sum += arena.belief_correct / max(1, arena.belief_total)

    n = max(1, n_episodes)
    overall = acc_sum / n
    fib_acc = fib_sum / n
    lft_acc = lft_sum / n
    iso_acc = iso_sum / n
    bel_acc = bel_sum / n

    fiber_score = 0.25 * fib_acc + 0.25 * lft_acc + 0.25 * iso_acc + 0.25 * bel_acc
    out: Dict[str, float] = {
        "fiber_score": fiber_score,
        "overall_acc": overall,
        "fiber_acc": fib_acc,
        "lift_acc": lft_acc,
        "iso_acc": iso_acc,
        "belief_acc": bel_acc,
    }
    if isinstance(engine, NeuroModCoarseFiberEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_coarse_fiber_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModFiber",       lambda: NeuroModCoarseFiberEngine(max_entries=16)),
        ("ExistentialQuotient", lambda: ExistentialQuotientBaseline()),
        ("BijectionOnly",       lambda: BijectionOnlyBaseline()),
        ("MemorylessCoarse",    lambda: MemorylessCoarseBaseline()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_fiber_engine_on_seed(fac(), seed=s, n_episodes=12))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModFiber"]
    best_base = max(
        summary["ExistentialQuotient"]["fiber_score"],
        summary["BijectionOnly"]["fiber_score"],
        summary["MemorylessCoarse"]["fiber_score"],
    )
    passed = (
        nm["fiber_score"] >= 0.99
        and nm["fiber_score"] > best_base + 0.20
        and nm["fiber_acc"] >= 0.99
        and nm["lift_acc"] >= 0.99
        and nm["iso_acc"] >= 0.99
        and nm["belief_acc"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestCoarseFiberLifting(unittest.TestCase):
    def test_exact_ex05_stitched_path_and_g10_counterexample(self) -> None:
        # EX05 / G09 canonical stitched-path counterexample: 0 -> 1 -> 2 fails to lift
        f_map = {"a": "b", "b": "b", "c": "d", "d": "d"}
        h_map = {"a": 0, "b": 1, "c": 1, "d": 2}
        ok, t_map = check_fiber_criterion(f_map, h_map)
        self.assertFalse(ok)
        self.assertIsNone(t_map)
        edges = existential_quotient_edges(f_map, h_map)
        self.assertIn((0, 1), edges)
        self.assertIn((1, 2), edges)
        self.assertFalse(path_has_fine_lift(f_map, h_map, (0, 1, 2)))
        self.assertTrue(path_has_fine_lift(f_map, h_map, (0, 1, 1)))

        # G10 canonical counterexample: discrete -> chain order on {0, 1}
        rel_x = frozenset(((0, 0), (1, 1)))
        rel_y = frozenset(((0, 0), (1, 1), (0, 1)))
        self.assertFalse(is_relation_isomorphism(rel_x, rel_y, {0: 0, 1: 1}))

    def test_fiber_engine_beats_quotient_and_bijection_baselines(self) -> None:
        rep = run_coarse_fiber_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModFiber"]["fiber_score"], 1.0)
        self.assertLess(s["ExistentialQuotient"]["lift_acc"], 0.45)
        self.assertLess(s["ExistentialQuotient"]["belief_acc"], 0.65)
        self.assertLess(s["BijectionOnly"]["iso_acc"], 0.55)
        self.assertLess(s["BijectionOnly"]["fiber_acc"], 0.65)

    def test_strict_o1_fiber_belief_ledger_apoptosis(self) -> None:
        led = FiberBeliefLedger(max_entries=12)
        for i in range(48):
            led.record(FiberLedgerEntry(i, "STITCHED_LIFT", "G09:0", 0.95))
        self.assertLessEqual(len(led.entries), 12)
        self.assertEqual(led.pruned_count, 36)


if __name__ == "__main__":
    report = run_coarse_fiber_benchmark()
    print("=== NeuroMod v11.0.0 — Rung 65: Coarse Dynamics Fiber Criterion, Stitched Paths & Belief Memory (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:19s} | Score={m['fiber_score']:.3f} | Fiber={m['fiber_acc']:.1%} "
            f"| Lift={m['lift_acc']:.1%} | Iso={m['iso_acc']:.1%} "
            f"| Belief={m['belief_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
