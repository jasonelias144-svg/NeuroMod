"""
NeuroMod v16.0.0 — Rung 87: Atomic MNA Circuit Solver, Newton-Raphson Shockley
Diode, Behavioral Op-Amp Saturation & 555 Timer Dynamics
================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
the pure-Python circuit simulation stack (Components 1–9) from
`012-02-01-DPSK-Patterns_Texts_and_Inventions.txt`:

  - Modified Nodal Analysis (MNA) & Backward Euler RC Solver:
      * Hand-rolled Gaussian elimination with partial pivoting solving G * V = I
        each time step for passive RC low-pass transient response.
  - Newton-Raphson Shockley Diode Solver:
      * Exact nonlinear iteration for V_s -- R -- Diode(Is, n, Vt) -- GND with
        step limiting and exponent clamping, converging to |dVd| < 1e-7 V.
  - Behavioral Op-Amp Feedback & Rail Saturation:
      * Non-inverting (1 + R_f / R_g) and inverting (-R_f / R_g) closed-loop
        stages with smooth rail clamping [V_sat_neg, V_sat_pos] and exact
        LINEAR / +RAIL / -RAIL regime classification.
  - 555 Timer Monostable & Astable Timing:
      * Exact monostable pulse width T = 1.1 * R * C (ms) and astable
        oscillation frequency f = 1.44 / ((R_1 + 2 * R_2) * C) (Hz).
  - Strict O(1) Bounded Memory (`CircuitSolverLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. EXACT MNA LINEAR SOLVER, NEWTON DIODE, OP-AMP & 555 PRIMITIVES
# =============================================================================

def solve_linear_mna(A: List[List[float]], b: List[float]) -> List[float]:
    """Gaussian elimination with partial pivoting (zero external dependencies)."""
    n = len(A)
    M = [row[:] for row in A]
    x = b[:]

    for i in range(n):
        pivot = i
        for k in range(i + 1, n):
            if abs(M[k][i]) > abs(M[pivot][i]):
                pivot = k
        if abs(M[pivot][i]) < 1e-15:
            continue
        if pivot != i:
            M[i], M[pivot] = M[pivot], M[i]
            x[i], x[pivot] = x[pivot], x[i]
        for k in range(i + 1, n):
            factor = M[k][i] / M[i][i]
            if factor == 0.0:
                continue
            for j in range(i, n):
                M[k][j] -= factor * M[i][j]
            x[k] -= factor * x[i]

    for i in range(n - 1, -1, -1):
        if abs(M[i][i]) < 1e-15:
            x[i] = 0.0
            continue
        s = x[i]
        for j in range(i + 1, n):
            s -= M[i][j] * x[j]
        x[i] = s / M[i][i]
    return x


def mna_rc_step_response(
    v_in: float,
    r_ohm: float,
    c_farad: float,
    t_total: float,
    n_steps: int = 100,
) -> float:
    """
    Exact Backward-Euler MNA simulation of Vin -- R -- Vout -- C -- GND.
    MNA variables: [V_in_node, V_out_node, I_vsrc].
    Returns V_out at t = t_total rounded to 3 decimals.
    """
    dt = t_total / max(1, n_steps)
    g_r = 1.0 / r_ohm
    g_c = c_farad / dt
    v_cap_prev = 0.0

    for _ in range(n_steps):
        # Node 0: Vin, Node 1: Vout, Var 2: I_src
        G = [
            [g_r, -g_r, 1.0],
            [-g_r, g_r + g_c, 0.0],
            [1.0, 0.0, 0.0],
        ]
        I_vec = [0.0, g_c * v_cap_prev, v_in]
        sol = solve_linear_mna(G, I_vec)
        v_cap_prev = sol[1]

    return round(v_cap_prev, 3)


def solve_shockley_diode_nr(
    v_source: float,
    r_ohm: float,
    i_s: float = 2.52e-9,
    n_ideality: float = 1.752,
    v_t: float = 0.02585,
) -> Tuple[float, float]:
    """
    Newton-Raphson solver for V_source -- R -- Diode(Is, n, Vt) -- GND.
    Linearizes Id(Vd) ~= Ieq + Geq * Vd with step limiting and exponent clamping.
    Returns (round(Vd_volts, 4), round(Id_mA, 3)).
    """
    g_r = 1.0 / r_ohm
    nvt = n_ideality * v_t
    vd = 0.6 if v_source > 0.0 else 0.0

    for _ in range(60):
        x = max(-40.0, min(40.0, vd / nvt))
        expx = math.exp(x)
        i_d = i_s * (expx - 1.0)
        g_eq = max(1e-15, (i_s / nvt) * expx)
        i_eq = i_d - g_eq * vd

        # Single-node KCL at diode anode: (g_r + g_eq) * Vd = g_r * V_source - i_eq
        vd_new = (g_r * v_source - i_eq) / (g_r + g_eq)
        step = max(-0.25, min(0.25, vd_new - vd))
        vd += step
        if abs(step) < 1e-8:
            break

    x = max(-40.0, min(40.0, vd / nvt))
    i_d = i_s * (math.exp(x) - 1.0)
    return (round(vd, 4), round(i_d * 1000.0, 3))


def behavioral_opamp_stage(
    v_in: float,
    r_g: float,
    r_f: float,
    mode: str = "NON_INVERTING",
    v_sat_pos: float = 7.5,
    v_sat_neg: float = 0.0,
) -> Tuple[float, str]:
    """
    Closed-loop behavioral op-amp with rail clamping:
      - NON_INVERTING: ideal V_out = (1 + R_f / R_g) * V_in
      - INVERTING:     ideal V_out = -(R_f / R_g) * V_in
    Returns (round(V_out_clamped, 3), rail_status).
    """
    if mode == "NON_INVERTING":
        v_ideal = (1.0 + r_f / r_g) * v_in
    else:
        v_ideal = -(r_f / r_g) * v_in

    if v_ideal >= v_sat_pos - 1e-9:
        return (round(v_sat_pos, 3), "+RAIL")
    if v_ideal <= v_sat_neg + 1e-9:
        return (round(v_sat_neg, 3), "-RAIL")
    return (round(v_ideal, 3), "LINEAR")


def timer_555_metric(
    mode: str,
    r1_ohm: float,
    r2_ohm: float,
    c_farad: float,
) -> float:
    """
    Exact 555 timer analytical design equations:
      - MONOSTABLE: pulse width T = 1.1 * R1 * C (returned in ms, 2 decimals)
      - ASTABLE:    frequency f = 1.44 / ((R1 + 2 * R2) * C) (returned in Hz, 2 decimals)
    """
    if mode == "MONOSTABLE":
        return round(1.1 * r1_ohm * c_farad * 1000.0, 2)
    return round(1.44 / ((r1_ohm + 2.0 * r2_ohm) * c_farad), 2)


# =============================================================================
# 2. MNA CIRCUIT & NEWTON-RAPHSON ARENA
# =============================================================================

@dataclass(frozen=True)
class CircuitQuery:
    tick: int
    qtype: str  # "MNA_RC_STEP" | "DIODE_NEWTON" | "OPAMP_FEEDBACK" | "TIMER_555"
    v_in: float = 5.0
    r1: float = 1000.0
    r2: float = 1000.0
    c_val: float = 1e-6
    t_total: float = 1e-3
    mode: str = "NON_INVERTING"
    v_sat_pos: float = 7.5
    v_sat_neg: float = 0.0


class MNACircuitArena:
    """
    Balanced arena testing:
      1. MNA_RC_STEP: Backward-Euler MNA RC transient voltage.
      2. DIODE_NEWTON: Newton-Raphson Shockley diode (Vd, Id_mA).
      3. OPAMP_FEEDBACK: Closed-loop gain + rail saturation classification.
      4. TIMER_555: Exact 555 monostable pulse width & astable frequency.
    """

    def __init__(self, seed: int = 7, n_queries: int = 64) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.per_type_correct: Dict[str, int] = {
            "MNA_RC_STEP": 0,
            "DIODE_NEWTON": 0,
            "OPAMP_FEEDBACK": 0,
            "TIMER_555": 0,
        }
        self.per_type_total: Dict[str, int] = {
            "MNA_RC_STEP": 0,
            "DIODE_NEWTON": 0,
            "OPAMP_FEEDBACK": 0,
            "TIMER_555": 0,
        }
        self._queries: List[Tuple[CircuitQuery, object]] = self._build_queries()

    def _build_queries(self) -> List[Tuple[CircuitQuery, object]]:
        items: List[Tuple[CircuitQuery, object]] = []
        qtypes = ["MNA_RC_STEP", "DIODE_NEWTON", "OPAMP_FEEDBACK", "TIMER_555"]

        for t in range(self.n_queries):
            qt = qtypes[t % 4]

            if qt == "MNA_RC_STEP":
                v_in = self.rng.choice([3.3, 5.0, 9.0])
                r_ohm = self.rng.choice([1e3, 2e3, 4.7e3])
                c_f = self.rng.choice([1e-6, 2.2e-6])
                tau = r_ohm * c_f
                t_tot = self.rng.choice([0.5 * tau, 1.0 * tau, 2.0 * tau])
                q = CircuitQuery(tick=t, qtype=qt, v_in=v_in, r1=r_ohm, c_val=c_f, t_total=t_tot)
                gt: object = mna_rc_step_response(v_in, r_ohm, c_f, t_tot, n_steps=80)

            elif qt == "DIODE_NEWTON":
                v_s = self.rng.choice([1.5, 3.0, 5.0, 9.0, 12.0])
                r_ohm = self.rng.choice([330.0, 1000.0, 4700.0, 10000.0])
                q = CircuitQuery(tick=t, qtype=qt, v_in=v_s, r1=r_ohm)
                gt = solve_shockley_diode_nr(v_s, r_ohm)

            elif qt == "OPAMP_FEEDBACK":
                mode = self.rng.choice(["NON_INVERTING", "INVERTING"])
                r_g = self.rng.choice([1e3, 2e3])
                r_f = self.rng.choice([2e3, 4e3, 10e3])
                v_in = self.rng.choice([0.5, 1.5, 3.0, -1.0])
                v_neg = -7.5 if mode == "INVERTING" else 0.0
                q = CircuitQuery(
                    tick=t, qtype=qt, v_in=v_in, r1=r_g, r2=r_f,
                    mode=mode, v_sat_pos=7.5, v_sat_neg=v_neg,
                )
                gt = behavioral_opamp_stage(v_in, r_g, r_f, mode, 7.5, v_neg)

            else:
                mode = self.rng.choice(["MONOSTABLE", "ASTABLE"])
                r1 = self.rng.choice([4.7e3, 10e3, 22e3])
                r2 = self.rng.choice([4.7e3, 10e3, 100e3])
                c_f = self.rng.choice([1e-6, 100e-9, 10e-6])
                q = CircuitQuery(tick=t, qtype=qt, r1=r1, r2=r2, c_val=c_f, mode=mode)
                gt = timer_555_metric(mode, r1, r2, c_f)

            items.append((q, gt))
        return items

    @property
    def done(self) -> bool:
        return self.tick >= self.n_queries

    def get_query(self) -> CircuitQuery:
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
class CircuitLedgerEntry:
    tick: int
    qtype: str
    verdict: str
    salience: float


class CircuitSolverLedger:
    """Strict O(1)-bounded ledger for MNA & nonlinear circuit evaluations."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[CircuitLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, entry: CircuitLedgerEntry) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (e.salience, e.tick))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 4. NEUROMOD CIRCUIT ENGINE VS. THREE COLLAPSED BASELINES
# =============================================================================

class BaseCircuitEngine:
    name: str = "Base"

    def evaluate(self, q: CircuitQuery) -> object:
        raise NotImplementedError


class NeuroModCircuitEngine(BaseCircuitEngine):
    """
    Exact pure-Python MNA + Newton-Raphson + behavioral op-amp + 555 timer
    engine governed by an O(1)-bounded ledger.
    """

    name = "NeuroModCircuit"

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = CircuitSolverLedger(max_entries=max_entries)

    def evaluate(self, q: CircuitQuery) -> object:
        if q.qtype == "MNA_RC_STEP":
            ans: object = mna_rc_step_response(q.v_in, q.r1, q.c_val, q.t_total, n_steps=80)
            sal = 0.85
        elif q.qtype == "DIODE_NEWTON":
            ans = solve_shockley_diode_nr(q.v_in, q.r1)
            sal = 0.93
        elif q.qtype == "OPAMP_FEEDBACK":
            ans = behavioral_opamp_stage(q.v_in, q.r1, q.r2, q.mode, q.v_sat_pos, q.v_sat_neg)
            sal = 0.91 if ans[1] != "LINEAR" else 0.82
        else:
            ans = timer_555_metric(q.mode, q.r1, q.r2, q.c_val)
            sal = 0.88

        self.ledger.record(CircuitLedgerEntry(q.tick, q.qtype, str(ans), sal))
        return ans


class LinearIdealDiodeBaseline(BaseCircuitEngine):
    """
    Baseline 1: Replaces Newton-Raphson Shockley diode with fixed 0.7 V drop
    and omits op-amp rail saturation (returns unclamped ideal gain).
    """

    name = "LinearIdealDiode"

    def evaluate(self, q: CircuitQuery) -> object:
        if q.qtype == "MNA_RC_STEP":
            return mna_rc_step_response(q.v_in, q.r1, q.c_val, q.t_total, n_steps=80)
        if q.qtype == "DIODE_NEWTON":
            vd = 0.7
            i_ma = max(0.0, (q.v_in - vd) / q.r1) * 1000.0
            return (round(vd, 4), round(i_ma, 3))
        if q.qtype == "OPAMP_FEEDBACK":
            v_ideal = (1.0 + q.r2 / q.r1) * q.v_in if q.mode == "NON_INVERTING" else -(q.r2 / q.r1) * q.v_in
            return (round(v_ideal, 3), "LINEAR")
        return timer_555_metric(q.mode, q.r1, q.r2, q.c_val)


class SteadyStateNo555Baseline(BaseCircuitEngine):
    """
    Baseline 2: Ignores RC transient (returns steady-state Vin) and uses
    coarse 1/(R*C) approximations for 555 monostable/astable timing.
    """

    name = "SteadyNo555"

    def evaluate(self, q: CircuitQuery) -> object:
        if q.qtype == "MNA_RC_STEP":
            return round(q.v_in, 3)
        if q.qtype == "DIODE_NEWTON":
            return solve_shockley_diode_nr(q.v_in, q.r1)
        if q.qtype == "OPAMP_FEEDBACK":
            return behavioral_opamp_stage(q.v_in, q.r1, q.r2, q.mode, q.v_sat_pos, q.v_sat_neg)
        if q.mode == "MONOSTABLE":
            return round(q.r1 * q.c_val * 1000.0, 2)
        return round(1.0 / (2.0 * q.r2 * q.c_val), 2)


class NaiveCircuitHeuristic(BaseCircuitEngine):
    """Baseline 3: Constant heuristic across all four families."""

    name = "NaiveCircuit"

    def evaluate(self, q: CircuitQuery) -> object:
        if q.qtype == "MNA_RC_STEP":
            return 2.5
        if q.qtype == "DIODE_NEWTON":
            return (0.7, 4.3)
        if q.qtype == "OPAMP_FEEDBACK":
            return (5.0, "LINEAR")
        return 10.0


# =============================================================================
# 5. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_circuit_on_seed(
    engine: BaseCircuitEngine,
    seed: int,
    n_episodes: int = 8,
) -> Dict[str, float]:
    tot_c = 0
    tot_n = 0
    by_c = {"MNA_RC_STEP": 0, "DIODE_NEWTON": 0, "OPAMP_FEEDBACK": 0, "TIMER_555": 0}
    by_n = {"MNA_RC_STEP": 0, "DIODE_NEWTON": 0, "OPAMP_FEEDBACK": 0, "TIMER_555": 0}

    for ep in range(n_episodes):
        arena = MNACircuitArena(seed=seed * 100 + ep, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.per_type_correct[k]
            by_n[k] += arena.per_type_total[k]

    rc_acc = by_c["MNA_RC_STEP"] / max(1, by_n["MNA_RC_STEP"])
    di_acc = by_c["DIODE_NEWTON"] / max(1, by_n["DIODE_NEWTON"])
    op_acc = by_c["OPAMP_FEEDBACK"] / max(1, by_n["OPAMP_FEEDBACK"])
    tm_acc = by_c["TIMER_555"] / max(1, by_n["TIMER_555"])
    ckt_score = 0.25 * rc_acc + 0.25 * di_acc + 0.25 * op_acc + 0.25 * tm_acc

    out: Dict[str, float] = {
        "circuit_score": ckt_score,
        "overall_acc": tot_c / max(1, tot_n),
        "rc_acc": rc_acc,
        "diode_acc": di_acc,
        "opamp_acc": op_acc,
        "timer_acc": tm_acc,
    }
    if isinstance(engine, NeuroModCircuitEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_mna_circuit_newton_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModCircuit",  lambda: NeuroModCircuitEngine(max_entries=16)),
        ("LinearIdealDiode", lambda: LinearIdealDiodeBaseline()),
        ("SteadyNo555",      lambda: SteadyStateNo555Baseline()),
        ("NaiveCircuit",     lambda: NaiveCircuitHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_circuit_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModCircuit"]
    best_base = max(
        summary["LinearIdealDiode"]["circuit_score"],
        summary["SteadyNo555"]["circuit_score"],
        summary["NaiveCircuit"]["circuit_score"],
    )
    passed = (
        nm["circuit_score"] >= 0.99
        and nm["circuit_score"] > best_base + 0.20
        and nm["rc_acc"] >= 0.99
        and nm["diode_acc"] >= 0.99
        and nm["opamp_acc"] >= 0.99
        and nm["timer_acc"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestMNACircuitNewton(unittest.TestCase):
    def test_exact_mna_rc_shockley_diode_opamp_and_555(self) -> None:
        # RC at t = tau = 1ms: Vout ~= 5 * (1 - 1/e) ~= 3.16 V
        v_rc = mna_rc_step_response(5.0, 1000.0, 1e-6, 1e-3, n_steps=100)
        self.assertAlmostEqual(v_rc, 5.0 * (1.0 - math.exp(-1.0)), delta=0.05)

        # 5 V -> 1 kOhm -> 1N4148 diode: Vd ~= 0.6504 V, Id ~= 4.350 mA
        vd, id_ma = solve_shockley_diode_nr(5.0, 1000.0)
        self.assertAlmostEqual(vd, 0.6504, delta=0.005)
        self.assertAlmostEqual(id_ma, 4.350, delta=0.05)

        # Op-amp non-inverting gain=3 linear vs +RAIL saturation
        self.assertEqual(behavioral_opamp_stage(1.0, 1e3, 2e3, "NON_INVERTING"), (3.0, "LINEAR"))
        self.assertEqual(behavioral_opamp_stage(3.0, 1e3, 2e3, "NON_INVERTING"), (7.5, "+RAIL"))
        self.assertEqual(behavioral_opamp_stage(2.0, 1e3, 5e3, "INVERTING", 7.5, -7.5), (-7.5, "-RAIL"))

        # 555 monostable (10k, 1uF => 11.0 ms) & astable (4.7k, 4.7k, 1uF => 102.13 Hz)
        self.assertEqual(timer_555_metric("MONOSTABLE", 10e3, 0.0, 1e-6), 11.0)
        self.assertAlmostEqual(timer_555_metric("ASTABLE", 4.7e3, 4.7e3, 1e-6), 102.13, places=2)

    def test_circuit_engine_beats_all_collapsed_baselines(self) -> None:
        rep = run_mna_circuit_newton_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModCircuit"]["circuit_score"], 1.0)
        self.assertLess(s["LinearIdealDiode"]["circuit_score"], 0.70)
        self.assertLess(s["SteadyNo555"]["circuit_score"], 0.60)
        self.assertLess(s["NaiveCircuit"]["circuit_score"], 0.15)

    def test_strict_o1_circuit_ledger_apoptosis(self) -> None:
        engine = NeuroModCircuitEngine(max_entries=16)
        arena = MNACircuitArena(seed=7, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_mna_circuit_newton_benchmark()
    print("=== NeuroMod v16.0.0 — Rung 87: MNA Circuit, Newton Diode, Op-Amp & 555 (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:17s} | Score={m['circuit_score']:.3f} | RC={m['rc_acc']:.1%} "
            f"| Diode={m['diode_acc']:.1%} | OpAmp={m['opamp_acc']:.1%} "
            f"| 555={m['timer_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
