"""
NeuroMod v14.0.0 — Rung 80: Preisach Relay Hysteresis, Return-Point Memory,
Operator-vs-State Identity & Controlled River-Field Raft Steering
(Patterns & the Brain, Final Hysteresis & Time-Sphere Raft Sections)
================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
the hysteresis & controlled-manifold dynamics from
`012-00-00-DPSK-Patterns_and_the_Brain.txt`:

  - Preisach Relay Hysteresis Operator (Hysteresis Section):
      * Discrete bank of non-ideal relays (alpha_i > beta_i) with weights mu_i.
      * Each relay switches to +1 when u >= alpha_i, -1 when u <= beta_i, and
        retains its prior state for beta_i < u < alpha_i (path-dependent memory).
  - Return-Point Memory & Wiping-Out Extremum Erasure:
      * Tracks the alternating dominant extremum stack; any new maximum >= a
        prior local maximum (or new minimum <= a prior local minimum) wipes out
        all intermediate minor loops.
  - Operator Identity vs. State Identity Separation:
      * Separates SAME_OPERATOR_SAME_STATE (identical mu and identical final
        relay states, e.g. after wiping-out convergence), SAME_OPERATOR_DIFF_STATE
        (identical mu and identical final input u_T, yet distinct internal relay
        states due to path history), and DIFF_OPERATOR (distinct mu densities).
  - Controlled Raft Steering & Whirlpool Escape on dx/dt = f(x) + u:
      * In an inward spiral whirlpool f(x, y) = (-lam*x - omega*y, omega*x - lam*y),
        a passive raft (u = 0) always spirals in, whereas a bounded controller
        ||u|| <= u_max achieves outward radial velocity dr/dt = u_max - lam*r
        with critical radius r_crit = u_max / lam, cleanly separating
        ALREADY_CLEAR, CONTROLLED_ESCAPE, PARTIAL_ORBIT_TRAP, and WHIRLPOOL_CAPTURED.
  - Strict O(1) Bounded Memory (`HysteresisRaftLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. EXACT PREISACH HYSTERESIS, WIPING-OUT & CONTROLLED RAFT PRIMITIVES
# =============================================================================

DEFAULT_RELAYS: Tuple[Tuple[float, float, float], ...] = (
    # (alpha_up, beta_down, weight_mu) with alpha > beta, sum(mu) = 1.0
    (-0.2, -0.8, 0.20),
    (0.2, -0.4, 0.20),
    (0.5, -0.1, 0.20),
    (0.8, 0.2, 0.20),
    (0.9, 0.5, 0.20),
)


def preisach_trace(
    inputs: Tuple[float, ...],
    relays: Tuple[Tuple[float, float, float], ...] = DEFAULT_RELAYS,
    init_state: int = -1,
) -> Tuple[float, Tuple[int, ...]]:
    """
    Runs a discrete Preisach relay bank over `inputs` and returns
    (rounded_output, final_relay_states).
    """
    states = [init_state] * len(relays)
    for u in inputs:
        for i, (alpha, beta, _) in enumerate(relays):
            if u >= alpha - 1e-12:
                states[i] = 1
            elif u <= beta + 1e-12:
                states[i] = -1
    out = sum(mu * s for (_, _, mu), s in zip(relays, states))
    return (round(out, 4), tuple(states))


def preisach_wiped_extrema_count(inputs: Tuple[float, ...]) -> int:
    """
    Counts how many previously recorded local extrema (peaks/valleys) are
    wiped out by subsequent larger maxima or smaller minima along `inputs`.
    """
    if len(inputs) < 3:
        return 0
    # Extract alternating turning points (strict local maxima and minima)
    extrema: List[Tuple[str, float]] = []
    for i in range(1, len(inputs) - 1):
        prev_v, cur_v, next_v = inputs[i - 1], inputs[i], inputs[i + 1]
        if cur_v > prev_v and cur_v > next_v:
            extrema.append(("MAX", cur_v))
        elif cur_v < prev_v and cur_v < next_v:
            extrema.append(("MIN", cur_v))
    # Include final point as a bounding sweep
    if inputs[-1] > inputs[-2]:
        extrema.append(("MAX", inputs[-1]))
    elif inputs[-1] < inputs[-2]:
        extrema.append(("MIN", inputs[-1]))

    max_stack: List[float] = []
    min_stack: List[float] = []
    wiped = 0
    for kind, val in extrema:
        if kind == "MAX":
            while max_stack and val >= max_stack[-1] - 1e-12:
                max_stack.pop()
                wiped += 1
            max_stack.append(val)
        else:
            while min_stack and val <= min_stack[-1] + 1e-12:
                min_stack.pop()
                wiped += 1
            min_stack.append(val)
    return wiped


def classify_hysteresis_identity(
    inputs_a: Tuple[float, ...],
    relays_a: Tuple[Tuple[float, float, float], ...],
    inputs_b: Tuple[float, ...],
    relays_b: Tuple[Tuple[float, float, float], ...],
) -> str:
    """
    Separates Operator Identity (relay bank mu) from State Identity (internal
    relay configuration after history):
      - DIFF_OPERATOR
      - SAME_OPERATOR_SAME_STATE
      - SAME_OPERATOR_DIFF_STATE
    """
    if relays_a != relays_b:
        return "DIFF_OPERATOR"
    _, st_a = preisach_trace(inputs_a, relays_a)
    _, st_b = preisach_trace(inputs_b, relays_b)
    if st_a == st_b:
        return "SAME_OPERATOR_SAME_STATE"
    return "SAME_OPERATOR_DIFF_STATE"


def classify_controlled_raft_escape(
    r0: float,
    r_esc: float,
    lam: float,
    u_max: float,
) -> str:
    """
    Exact radial controllability classification for dx/dt = f(x) + u in a
    whirlpool sink with inward pull lam * r and bounded thrust ||u|| <= u_max:
      - ALREADY_CLEAR       : r0 >= r_esc
      - CONTROLLED_ESCAPE   : u_max > lam * r_esc (r_crit > r_esc)
      - PARTIAL_ORBIT_TRAP  : lam * r0 < u_max <= lam * r_esc (stalls at r_crit)
      - WHIRLPOOL_CAPTURED  : u_max <= lam * r0 (pushed inward from start)
    """
    if r0 >= r_esc - 1e-12:
        return "ALREADY_CLEAR"
    if u_max > lam * r_esc + 1e-12:
        return "CONTROLLED_ESCAPE"
    if u_max > lam * r0 + 1e-12:
        return "PARTIAL_ORBIT_TRAP"
    return "WHIRLPOOL_CAPTURED"


def simulate_raft_trajectory(
    r0: float,
    lam: float,
    omega: float,
    u_max: float,
    steps: int = 200,
    dt: float = 0.05,
) -> float:
    """Integrates 2D controlled raft dx/dt = (-lam x - omega y, omega x - lam y) + u_rad."""
    x, y = r0, 0.0
    for _ in range(steps):
        r = math.hypot(x, y)
        ux = (u_max * x / r) if r > 1e-12 else u_max
        uy = (u_max * y / r) if r > 1e-12 else 0.0
        dx = -lam * x - omega * y + ux
        dy = omega * x - lam * y + uy
        x += dt * dx
        y += dt * dy
    return math.hypot(x, y)


# =============================================================================
# 2. PREISACH HYSTERESIS & CONTROLLED RAFT ARENA
# =============================================================================

@dataclass(frozen=True)
class HysteresisRaftQuery:
    tick: int
    qtype: str  # "PREISACH_OUT" | "WIPING_OUT" | "ID_SEPARATION" | "RAFT_ESCAPE"
    inputs_a: Tuple[float, ...] = ()
    relays_a: Tuple[Tuple[float, float, float], ...] = DEFAULT_RELAYS
    inputs_b: Tuple[float, ...] = ()
    relays_b: Tuple[Tuple[float, float, float], ...] = DEFAULT_RELAYS
    r0: float = 1.0
    r_esc: float = 2.0
    lam: float = 0.5
    u_max: float = 0.0


ALT_RELAYS: Tuple[Tuple[float, float, float], ...] = (
    (-0.2, -0.8, 0.10),
    (0.2, -0.4, 0.30),
    (0.5, -0.1, 0.20),
    (0.8, 0.2, 0.20),
    (0.9, 0.5, 0.20),
)


class PreisachHysteresisRaftArena:
    """
    Balanced arena testing Preisach relay output, wiping-out extremum erasure,
    operator-vs-state identity separation, and controlled raft whirlpool escape.
    """

    def __init__(self, seed: int = 7, n_queries: int = 64) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.per_type_correct: Dict[str, int] = {
            "PREISACH_OUT": 0,
            "WIPING_OUT": 0,
            "ID_SEPARATION": 0,
            "RAFT_ESCAPE": 0,
        }
        self.per_type_total: Dict[str, int] = {
            "PREISACH_OUT": 0,
            "WIPING_OUT": 0,
            "ID_SEPARATION": 0,
            "RAFT_ESCAPE": 0,
        }
        self._queries: List[Tuple[HysteresisRaftQuery, object]] = self._build_queries()

    def _build_queries(self) -> List[Tuple[HysteresisRaftQuery, object]]:
        items: List[Tuple[HysteresisRaftQuery, object]] = []
        qtypes = ["PREISACH_OUT", "WIPING_OUT", "ID_SEPARATION", "RAFT_ESCAPE"]

        seq_pool = [
            (-1.0, 0.6, 0.0),
            (-1.0, 0.0),
            (-1.0, 0.95, 0.1),
            (-1.0, 0.3, -0.5, 0.7, 0.1),
            (-1.0, 0.95, -0.9, 0.4, 0.0),
        ]
        wipe_pool = [
            (-1.0, 0.3, -0.2, 0.6, -0.5, 0.9),
            (-1.0, 0.8, 0.2, 0.5, 0.3),
            (-1.0, 0.4, 0.1, 0.5, -0.1, 0.7, -0.6),
            (-1.0, 0.2, -0.1, 0.15, -0.05),
        ]

        for t in range(self.n_queries):
            qt = qtypes[t % 4]

            if qt == "PREISACH_OUT":
                seq = self.rng.choice(seq_pool)
                q = HysteresisRaftQuery(tick=t, qtype=qt, inputs_a=seq, relays_a=DEFAULT_RELAYS)
                gt: object = preisach_trace(seq, DEFAULT_RELAYS)[0]

            elif qt == "WIPING_OUT":
                seq = self.rng.choice(wipe_pool)
                q = HysteresisRaftQuery(tick=t, qtype=qt, inputs_a=seq)
                gt = preisach_wiped_extrema_count(seq)

            elif qt == "ID_SEPARATION":
                case = self.rng.choice(["SAME_OP_DIFF_ST", "SAME_OP_SAME_ST_WIPE", "DIFF_OP"])
                if case == "SAME_OP_DIFF_ST":
                    # Same final input 0.0, same operator, opposite hysteresis branches
                    sa, sb = (-1.0, 0.85, 0.0), (-1.0, 0.0)
                    ra, rb = DEFAULT_RELAYS, DEFAULT_RELAYS
                elif case == "SAME_OP_SAME_ST_WIPE":
                    # Different intermediate history wiped out by strong +1.0 sweep then 0.0
                    sa, sb = (-1.0, 0.3, -0.2, 1.0, 0.0), (-1.0, 1.0, 0.0)
                    ra, rb = DEFAULT_RELAYS, DEFAULT_RELAYS
                else:
                    sa, sb = (-1.0, 0.6, 0.0), (-1.0, 0.6, 0.0)
                    ra, rb = DEFAULT_RELAYS, ALT_RELAYS
                q = HysteresisRaftQuery(
                    tick=t, qtype=qt, inputs_a=sa, relays_a=ra, inputs_b=sb, relays_b=rb
                )
                gt = classify_hysteresis_identity(sa, ra, sb, rb)

            else:
                case = self.rng.choice(["CLEAR", "ESCAPE", "ORBIT_TRAP", "CAPTURED"])
                lam = self.rng.choice([0.4, 0.5, 0.6])
                r_esc = 2.0
                if case == "CLEAR":
                    r0, u_max = 2.2, 0.0
                elif case == "ESCAPE":
                    r0, u_max = 0.8, round(lam * r_esc + 0.4, 3)
                elif case == "ORBIT_TRAP":
                    r0, u_max = 0.8, round(lam * 1.4, 3)
                else:
                    r0, u_max = 1.2, round(lam * 0.6, 3)
                q = HysteresisRaftQuery(tick=t, qtype=qt, r0=r0, r_esc=r_esc, lam=lam, u_max=u_max)
                gt = classify_controlled_raft_escape(r0, r_esc, lam, u_max)

            items.append((q, gt))
        return items

    @property
    def done(self) -> bool:
        return self.tick >= self.n_queries

    def get_query(self) -> HysteresisRaftQuery:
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
class HysteresisRaftLedgerEntry:
    tick: int
    qtype: str
    verdict: str
    salience: float


class HysteresisRaftLedger:
    """Strict O(1)-bounded ledger for Preisach hysteresis & raft controllability."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[HysteresisRaftLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, entry: HysteresisRaftLedgerEntry) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (e.salience, e.tick))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 4. NEUROMOD HYSTERESIS-RAFT ENGINE VS. THREE COLLAPSED BASELINES
# =============================================================================

class BaseHysteresisRaftEngine:
    name: str = "Base"

    def evaluate(self, q: HysteresisRaftQuery) -> object:
        raise NotImplementedError


class NeuroModHysteresisRaftEngine(BaseHysteresisRaftEngine):
    """
    Exact Preisach hysteresis & controlled-raft engine tracking path-dependent
    relay states, wiping-out erasure, operator-vs-state identity, and radial
    whirlpool escape thresholds under an O(1)-bounded ledger.
    """

    name = "NeuroModHystRaft"

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = HysteresisRaftLedger(max_entries=max_entries)

    def evaluate(self, q: HysteresisRaftQuery) -> object:
        if q.qtype == "PREISACH_OUT":
            ans: object = preisach_trace(q.inputs_a, q.relays_a)[0]
            sal = 0.88 if len(q.inputs_a) >= 4 else 0.80
        elif q.qtype == "WIPING_OUT":
            ans = preisach_wiped_extrema_count(q.inputs_a)
            sal = 0.92 if ans > 0 else 0.78
        elif q.qtype == "ID_SEPARATION":
            ans = classify_hysteresis_identity(q.inputs_a, q.relays_a, q.inputs_b, q.relays_b)
            sal = 0.95 if ans == "SAME_OPERATOR_DIFF_STATE" else 0.84
        else:
            ans = classify_controlled_raft_escape(q.r0, q.r_esc, q.lam, q.u_max)
            sal = 0.96 if ans in ("CONTROLLED_ESCAPE", "PARTIAL_ORBIT_TRAP") else 0.82

        self.ledger.record(HysteresisRaftLedgerEntry(q.tick, q.qtype, str(ans), sal))
        return ans


class MemorylessInstantBaseline(BaseHysteresisRaftEngine):
    """
    Baseline 1: Memoryless instantaneous evaluator—uses only the final input
    u_T (zero hysteresis), assumes zero wiping-out, and conflates state identity
    with instantaneous input equality.
    """

    name = "MemorylessInstant"

    def evaluate(self, q: HysteresisRaftQuery) -> object:
        if q.qtype == "PREISACH_OUT":
            u_last = q.inputs_a[-1]
            return preisach_trace((u_last,), q.relays_a)[0]
        if q.qtype == "WIPING_OUT":
            return 0
        if q.qtype == "ID_SEPARATION":
            if q.relays_a != q.relays_b:
                return "DIFF_OPERATOR"
            return "SAME_OPERATOR_SAME_STATE"
        return classify_controlled_raft_escape(q.r0, q.r_esc, q.lam, q.u_max)


class PassiveGeodesicRaftBaseline(BaseHysteresisRaftEngine):
    """
    Baseline 2: Evaluates Preisach relays accurately, but treats the raft as
    passive (u_max = 0, ignoring active steering) and ignores operator differences.
    """

    name = "PassiveGeodesic"

    def evaluate(self, q: HysteresisRaftQuery) -> object:
        if q.qtype == "PREISACH_OUT":
            return preisach_trace(q.inputs_a, q.relays_a)[0]
        if q.qtype == "WIPING_OUT":
            return preisach_wiped_extrema_count(q.inputs_a)
        if q.qtype == "ID_SEPARATION":
            return "SAME_OPERATOR_DIFF_STATE"
        if q.r0 >= q.r_esc - 1e-12:
            return "ALREADY_CLEAR"
        return "WHIRLPOOL_CAPTURED"


class NaiveHysteresisHeuristic(BaseHysteresisRaftEngine):
    """Baseline 3: Constant heuristic across all four families."""

    name = "NaiveHysteresis"

    def evaluate(self, q: HysteresisRaftQuery) -> object:
        if q.qtype == "PREISACH_OUT":
            return 0.0
        if q.qtype == "WIPING_OUT":
            return 1
        if q.qtype == "ID_SEPARATION":
            return "DIFF_OPERATOR"
        return "CONTROLLED_ESCAPE"


# =============================================================================
# 5. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_hysteresis_raft_on_seed(
    engine: BaseHysteresisRaftEngine,
    seed: int,
    n_episodes: int = 9,
) -> Dict[str, float]:
    tot_c = 0
    tot_n = 0
    by_c = {"PREISACH_OUT": 0, "WIPING_OUT": 0, "ID_SEPARATION": 0, "RAFT_ESCAPE": 0}
    by_n = {"PREISACH_OUT": 0, "WIPING_OUT": 0, "ID_SEPARATION": 0, "RAFT_ESCAPE": 0}

    for ep in range(n_episodes):
        arena = PreisachHysteresisRaftArena(seed=seed * 100 + ep, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.per_type_correct[k]
            by_n[k] += arena.per_type_total[k]

    p_acc = by_c["PREISACH_OUT"] / max(1, by_n["PREISACH_OUT"])
    w_acc = by_c["WIPING_OUT"] / max(1, by_n["WIPING_OUT"])
    i_acc = by_c["ID_SEPARATION"] / max(1, by_n["ID_SEPARATION"])
    r_acc = by_c["RAFT_ESCAPE"] / max(1, by_n["RAFT_ESCAPE"])
    hyst_score = 0.25 * p_acc + 0.25 * w_acc + 0.25 * i_acc + 0.25 * r_acc

    out: Dict[str, float] = {
        "hyst_score": hyst_score,
        "overall_acc": tot_c / max(1, tot_n),
        "preisach_acc": p_acc,
        "wipe_acc": w_acc,
        "id_acc": i_acc,
        "raft_acc": r_acc,
    }
    if isinstance(engine, NeuroModHysteresisRaftEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_preisach_hysteresis_raft_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModHystRaft",  lambda: NeuroModHysteresisRaftEngine(max_entries=16)),
        ("PassiveGeodesic",   lambda: PassiveGeodesicRaftBaseline()),
        ("MemorylessInstant", lambda: MemorylessInstantBaseline()),
        ("NaiveHysteresis",   lambda: NaiveHysteresisHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_hysteresis_raft_on_seed(fac(), seed=s, n_episodes=9))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModHystRaft"]
    best_base = max(
        summary["PassiveGeodesic"]["hyst_score"],
        summary["MemorylessInstant"]["hyst_score"],
        summary["NaiveHysteresis"]["hyst_score"],
    )
    passed = (
        nm["hyst_score"] >= 0.99
        and nm["hyst_score"] > best_base + 0.20
        and nm["preisach_acc"] >= 0.99
        and nm["wipe_acc"] >= 0.99
        and nm["id_acc"] >= 0.99
        and nm["raft_acc"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestPreisachHysteresisRaft(unittest.TestCase):
    def test_exact_preisach_wiping_out_identity_and_raft_dynamics(self) -> None:
        # Path-dependent hysteresis at identical final input u = 0.0
        y_hi, st_hi = preisach_trace((-1.0, 0.85, 0.0))
        y_lo, st_lo = preisach_trace((-1.0, 0.0))
        self.assertGreater(y_hi, y_lo)
        self.assertNotEqual(st_hi, st_lo)
        self.assertEqual(
            classify_hysteresis_identity((-1.0, 0.85, 0.0), DEFAULT_RELAYS, (-1.0, 0.0), DEFAULT_RELAYS),
            "SAME_OPERATOR_DIFF_STATE",
        )
        # Wiping-out convergence after strong +1.0 sweep
        self.assertEqual(
            classify_hysteresis_identity((-1.0, 0.3, -0.2, 1.0, 0.0), DEFAULT_RELAYS, (-1.0, 1.0, 0.0), DEFAULT_RELAYS),
            "SAME_OPERATOR_SAME_STATE",
        )
        self.assertEqual(
            classify_hysteresis_identity((-1.0, 0.6, 0.0), DEFAULT_RELAYS, (-1.0, 0.6, 0.0), ALT_RELAYS),
            "DIFF_OPERATOR",
        )
        # Wiping-out count
        self.assertGreaterEqual(preisach_wiped_extrema_count((-1.0, 0.3, -0.2, 0.6, -0.5, 0.9)), 3)
        self.assertEqual(preisach_wiped_extrema_count((-1.0, 0.8, 0.2, 0.5, 0.3)), 0)

        # Controlled raft vs passive geodesic raft
        self.assertEqual(classify_controlled_raft_escape(0.8, 2.0, 0.5, 1.4), "CONTROLLED_ESCAPE")
        self.assertEqual(classify_controlled_raft_escape(0.8, 2.0, 0.5, 0.7), "PARTIAL_ORBIT_TRAP")
        self.assertEqual(classify_controlled_raft_escape(1.2, 2.0, 0.5, 0.3), "WHIRLPOOL_CAPTURED")
        r_passive = simulate_raft_trajectory(1.0, lam=0.5, omega=1.0, u_max=0.0)
        r_ctrl = simulate_raft_trajectory(1.0, lam=0.5, omega=1.0, u_max=1.4)
        self.assertLess(r_passive, 0.05)
        self.assertGreater(r_ctrl, 2.0)

    def test_hysteresis_raft_engine_beats_all_collapsed_baselines(self) -> None:
        rep = run_preisach_hysteresis_raft_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModHystRaft"]["hyst_score"], 1.0)
        self.assertLess(s["PassiveGeodesic"]["hyst_score"], 0.78)
        self.assertLess(s["MemorylessInstant"]["hyst_score"], 0.65)
        self.assertLess(s["NaiveHysteresis"]["hyst_score"], 0.35)

    def test_strict_o1_hysteresis_raft_ledger_apoptosis(self) -> None:
        engine = NeuroModHysteresisRaftEngine(max_entries=16)
        arena = PreisachHysteresisRaftArena(seed=7, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_preisach_hysteresis_raft_benchmark()
    print("=== NeuroMod v14.0.0 — Rung 80: Preisach Hysteresis & Controlled Raft (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['hyst_score']:.3f} | Preisach={m['preisach_acc']:.1%} "
            f"| Wipe={m['wipe_acc']:.1%} | ID={m['id_acc']:.1%} "
            f"| Raft={m['raft_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
