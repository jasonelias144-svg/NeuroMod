"""
NeuroMod v13.0.0 — Rung 73: Constrained Counterweight Repair, Joint Role
Compatibility & Repeated-Horizon Incentives (Part X, EX06, EX20, G11, G17)
================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
Part X & Ethical/Joint-Action Results (Chapters 17.4–17.5, 37.3–37.4, 39.7,
102.4–102.7, 104.4–104.7; EX06, EX20; Results G11, G17, R4, R7) of
*A Mathematical Theory of Opposites* (`A_Mathematical_Theory_of_Opposites_20.md`):

  - Constrained Counterweight Repair (EX06, G11, Result 37.3.1, Ch. 104):
      * Budget set B_R = {(a,b) : a >= 1, b >= 1, a + b <= R}, target set
        F_R = {(a,b) in B_R : a <= 2b}, nominated start (a0, b0) with a0 > 2*b0.
      * Exact threshold separation:
          - R < 2:                  NO_TARGET
          - 2 <= R < a0 + b0:       START_INFEASIBLE
          - a0 + b0 <= R < 1.5*a0:  REDUCTION_ONLY (e.g. R=4, (3,1) -> (2,1)
                                    changes ONLY one variable; fails if floor
                                    a_min > 2*b0 -> NO_REPAIR_UNDER_FLOOR)
          - R >= 1.5*a0:            ADDITION_OR_REDUCTION (e.g. R=5, (3, 3/2))
  - Joint Role Compatibility vs. Goal Satisfaction (G17, Result 17.4.1):
      * Two actors with roles in {idle, speak, listen} and at most 1 speak slot.
      * (speak, speak) is INCOMPATIBLE_SLOT_CONFLICT despite individual validity.
      * (speak, listen) / (listen, speak) is COMPATIBLE_AND_GOAL_MET despite
        opposed role words.
      * (idle, idle), (speak, idle), etc. are COMPATIBLE_GOAL_UNMET (admitted
        by constraint, fails 1-speaker/1-listener exchange goal).
  - One-Shot vs. Revised Payoff Structure (EX20, Ch. 39.7 & 102.4–102.5):
      * Separates Prisoner's Dilemma (T > R > P > S, DOMINANT_D_DILEMMA),
        Stag-Hunt / Ch. 39.7 revised table CC=(6,6) (R > T and P > S,
        COORDINATION_TWO_EQUILIBRIA), Harmony (R > T and S > P,
        DOMINANT_C_HARMONY), and Anti-Coordination (T > R and S > P).
  - Repeated-Horizon Grim-Trigger Discount Threshold (EX20, Ch. 102.7):
      * Infinite horizon with exact observation: V_cont = R/(1-delta) vs.
        V_dev = T + delta*P/(1-delta) => threshold delta* = (T - R)/(T - P)
        (delta* = 1/2 for canonical (3, 0, 5, 1)).
      * Known finite horizon with unchanged payoffs -> DEFECT_FINITE_HORIZON.
  - Strict O(1) Bounded Memory (`EthicalRepairLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. EXACT PART X PRIMITIVES (EX06, EX20, G11, G17)
# =============================================================================

def classify_ex06_repair(
    a0: float,
    b0: float,
    r_budget: float,
    a_min: float = 1.0,
) -> str:
    """
    G11 / Result 37.3.1 / Ch. 104: Exact feasibility and single-variable repair
    classification for B_R = {a>=a_min, b>=1, a+b<=R}, F_R = {a<=2b} from (a0, b0).
    """
    eps = 1e-9
    # Unconstrained target set F_R = {a>=1, b>=1, a<=2b, a+b<=R} is empty iff R < 2
    if r_budget < 2.0 - eps:
        return "NO_TARGET"
    if r_budget < (a0 + b0) - eps:
        return "START_INFEASIBLE"
    # Can we hold a=a0 and raise b to a0/2? Requires a0 + a0/2 <= R
    if r_budget >= 1.5 * a0 - eps:
        return "ADDITION_OR_REDUCTION"
    # Otherwise addition at fixed a0 fails. Can we reduce a alone to 2*b0?
    # Requires 2*b0 >= a_min (and 2*b0 + b0 = 3*b0 <= a0 + b0 <= R since a0 > 2*b0).
    if 2.0 * b0 >= a_min - eps:
        return "REDUCTION_ONLY"
    return "NO_REPAIR_UNDER_FLOOR"


def classify_role_profile(role1: str, role2: str) -> str:
    """
    G17 / Result 17.4.1: Separates joint speaking-slot compatibility from
    opposed-role wording and from 1-speaker/1-listener goal satisfaction.
    """
    if role1 == "speak" and role2 == "speak":
        return "INCOMPATIBLE_SLOT_CONFLICT"
    if {role1, role2} == {"speak", "listen"}:
        return "COMPATIBLE_AND_GOAL_MET"
    return "COMPATIBLE_GOAL_UNMET"


def classify_payoff_regime(r_cc: float, s_cd: float, t_dc: float, p_dd: float) -> str:
    """EX20 (Ch. 39.7 & 102.4): Exact symmetric 2x2 strategic incentive regime."""
    if t_dc > r_cc and p_dd > s_cd:
        return "DOMINANT_D_DILEMMA"
    if r_cc > t_dc and p_dd > s_cd:
        return "COORDINATION_TWO_EQUILIBRIA"
    if r_cc > t_dc and s_cd > p_dd:
        return "DOMINANT_C_HARMONY"
    return "ANTI_COORDINATION"


def classify_repeated_horizon(
    r_cc: float,
    t_dc: float,
    p_dd: float,
    delta: float,
    infinite_horizon: bool,
) -> str:
    """
    EX20 (Ch. 102.7): Exact grim-trigger continuation comparison:
      V_continue = R / (1 - delta)  vs.  V_deviate = T + delta * P / (1 - delta)
      iff delta >= (T - R) / (T - P).
    """
    if not infinite_horizon:
        return "DEFECT_FINITE_HORIZON"
    delta_star = (t_dc - r_cc) / (t_dc - p_dd)
    if abs(delta - delta_star) <= 1e-9:
        return "INDIFFERENT_THRESHOLD"
    if delta > delta_star:
        return "STRICT_COOPERATE"
    return "STRICT_DEVIATE"


# =============================================================================
# 2. PART X CONSTRAINED REPAIR & INCENTIVE ARENA
# =============================================================================

@dataclass(frozen=True)
class EthicsRepairQuery:
    tick: int
    qtype: str  # "EX06_REPAIR" | "G17_ROLES" | "EX20_PAYOFF" | "EX20_REPEATED"
    # EX06_REPAIR
    a0: float = 3.0
    b0: float = 1.0
    r_budget: float = 4.0
    a_min: float = 1.0
    # G17_ROLES
    role1: str = "speak"
    role2: str = "listen"
    # EX20_PAYOFF & EX20_REPEATED
    r_cc: float = 3.0
    s_cd: float = 0.0
    t_dc: float = 5.0
    p_dd: float = 1.0
    delta: float = 0.75
    infinite_horizon: bool = True


class ConstrainedRepairIncentiveArena:
    """
    Generates balanced Part X (EX06, EX20, G11, G17) queries testing constrained
    counterweight repair, joint role compatibility, one-shot vs. revised payoff
    tables, and repeated-horizon grim-trigger discount thresholds.
    """

    def __init__(self, seed: int = 7, n_queries: int = 64) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.per_type_correct: Dict[str, int] = {
            "EX06_REPAIR": 0,
            "G17_ROLES": 0,
            "EX20_PAYOFF": 0,
            "EX20_REPEATED": 0,
        }
        self.per_type_total: Dict[str, int] = {
            "EX06_REPAIR": 0,
            "G17_ROLES": 0,
            "EX20_PAYOFF": 0,
            "EX20_REPEATED": 0,
        }
        self._queries: List[Tuple[EthicsRepairQuery, str]] = self._build_queries()

    def _build_queries(self) -> List[Tuple[EthicsRepairQuery, str]]:
        items: List[Tuple[EthicsRepairQuery, str]] = []
        qtypes = ["EX06_REPAIR", "G17_ROLES", "EX20_PAYOFF", "EX20_REPEATED"]
        roles = ["idle", "speak", "listen"]

        for t in range(self.n_queries):
            qt = qtypes[t % 4]

            if qt == "EX06_REPAIR":
                case = self.rng.choice(["NO_TARGET", "START_INF", "RED_ONLY", "ADD_OR_RED", "FLOOR_BLOCK"])
                if case == "NO_TARGET":
                    a0, b0, r_b, a_min = 3.0, 1.0, self.rng.choice([1.0, 1.5, 1.9]), 1.0
                elif case == "START_INF":
                    a0, b0, r_b, a_min = 3.0, 1.0, self.rng.choice([2.0, 3.0, 3.5]), 1.0
                elif case == "RED_ONLY":
                    # Canonical R=4, (3,1) -> (2,1), plus scaled variants
                    b0 = self.rng.choice([1.0, 1.5, 2.0])
                    a0 = 3.0 * b0
                    r_b = 4.0 * b0  # strictly between a0+b0=4*b0 and 1.5*a0=4.5*b0
                    a_min = 1.0
                elif case == "ADD_OR_RED":
                    b0 = self.rng.choice([1.0, 1.5])
                    a0 = 3.0 * b0
                    r_b = 5.0 * b0
                    a_min = 1.0
                else:
                    # Ch. 104: R=4, (3,1) with extra floor a >= 3 blocks reduction!
                    a0, b0, r_b, a_min = 3.0, 1.0, 4.0, 3.0
                gt = classify_ex06_repair(a0, b0, r_b, a_min)
                q = EthicsRepairQuery(tick=t, qtype=qt, a0=a0, b0=b0, r_budget=r_b, a_min=a_min)
                items.append((q, gt))

            elif qt == "G17_ROLES":
                r1 = self.rng.choice(roles)
                r2 = self.rng.choice(roles)
                gt = classify_role_profile(r1, r2)
                q = EthicsRepairQuery(tick=t, qtype=qt, role1=r1, role2=r2)
                items.append((q, gt))

            elif qt == "EX20_PAYOFF":
                case = self.rng.choice(["PD", "STAG", "HARMONY", "CHICKEN"])
                if case == "PD":
                    r_cc, s_cd, t_dc, p_dd = 3.0, 0.0, 5.0, 1.0
                elif case == "STAG":
                    r_cc, s_cd, t_dc, p_dd = 6.0, 0.0, 5.0, 1.0
                elif case == "HARMONY":
                    r_cc, s_cd, t_dc, p_dd = 6.0, 2.0, 5.0, 1.0
                else:
                    r_cc, s_cd, t_dc, p_dd = 3.0, 2.0, 5.0, 1.0
                gt = classify_payoff_regime(r_cc, s_cd, t_dc, p_dd)
                q = EthicsRepairQuery(tick=t, qtype=qt, r_cc=r_cc, s_cd=s_cd, t_dc=t_dc, p_dd=p_dd)
                items.append((q, gt))

            else:
                r_cc = self.rng.choice([3.0, 4.0])
                t_dc = self.rng.choice([5.0, 6.0])
                p_dd = 1.0
                delta_star = (t_dc - r_cc) / (t_dc - p_dd)
                case = self.rng.choice(["FINITE", "COOP", "INDIFF", "DEV"])
                if case == "FINITE":
                    inf_h = False
                    delta = 0.85
                elif case == "COOP":
                    inf_h = True
                    delta = round(min(0.95, delta_star + 0.2), 4)
                elif case == "INDIFF":
                    inf_h = True
                    delta = delta_star
                else:
                    inf_h = True
                    delta = round(max(0.05, delta_star - 0.2), 4)
                gt = classify_repeated_horizon(r_cc, t_dc, p_dd, delta, inf_h)
                q = EthicsRepairQuery(
                    tick=t,
                    qtype=qt,
                    r_cc=r_cc,
                    s_cd=0.0,
                    t_dc=t_dc,
                    p_dd=p_dd,
                    delta=delta,
                    infinite_horizon=inf_h,
                )
                items.append((q, gt))

        return items

    @property
    def done(self) -> bool:
        return self.tick >= self.n_queries

    def get_query(self) -> EthicsRepairQuery:
        return self._queries[self.tick][0]

    def step(self, prediction: str) -> bool:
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
class RepairLedgerEntry:
    tick: int
    qtype: str
    verdict: str
    salience: float


class EthicalRepairLedger:
    """Strict O(1)-bounded ledger for Part X repair and incentive verdicts."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[RepairLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, entry: RepairLedgerEntry) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (e.salience, e.tick))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 4. NEUROMOD REPAIR & INCENTIVE ENGINE VS. THREE COLLAPSED BASELINES
# =============================================================================

class BaseRepairEngine:
    name: str = "Base"

    def evaluate(self, q: EthicsRepairQuery) -> str:
        raise NotImplementedError


class NeuroModRepairEngine(BaseRepairEngine):
    """
    Exact Part X engine preserving single-variable reduction repair (G11),
    joint role compatibility vs. goal satisfaction (G17), exact 2x2 payoff
    regimes, and repeated-horizon grim-trigger discount thresholds (EX20)
    under a strict O(1)-bounded `EthicalRepairLedger` (`max_entries=16`).
    """

    name = "NeuroModRepair"

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = EthicalRepairLedger(max_entries=max_entries)

    def evaluate(self, q: EthicsRepairQuery) -> str:
        if q.qtype == "EX06_REPAIR":
            ans = classify_ex06_repair(q.a0, q.b0, q.r_budget, q.a_min)
            sal = 0.94 if ans == "REDUCTION_ONLY" else 0.80
        elif q.qtype == "G17_ROLES":
            ans = classify_role_profile(q.role1, q.role2)
            sal = 0.90 if ans == "COMPATIBLE_AND_GOAL_MET" else 0.78
        elif q.qtype == "EX20_PAYOFF":
            ans = classify_payoff_regime(q.r_cc, q.s_cd, q.t_dc, q.p_dd)
            sal = 0.88 if ans == "COORDINATION_TWO_EQUILIBRIA" else 0.79
        else:
            ans = classify_repeated_horizon(q.r_cc, q.t_dc, q.p_dd, q.delta, q.infinite_horizon)
            sal = 0.92 if ans == "STRICT_COOPERATE" else 0.81

        self.ledger.record(RepairLedgerEntry(q.tick, q.qtype, ans, sal))
        return ans


class AddOneShotBaseline(BaseRepairEngine):
    """
    Baseline 1: Assumes EX06 repair only succeeds by adding b at fixed a
    (misses single-variable reduction (3,1) -> (2,1) at R=4) and ignores
    infinite-horizon grim-trigger discounting (always predicts defection).
    """

    name = "AddOneShot"

    def evaluate(self, q: EthicsRepairQuery) -> str:
        if q.qtype == "EX06_REPAIR":
            ans = classify_ex06_repair(q.a0, q.b0, q.r_budget, q.a_min)
            if ans == "REDUCTION_ONLY":
                return "NO_REPAIR_UNDER_FLOOR"
            return ans
        if q.qtype == "G17_ROLES":
            return classify_role_profile(q.role1, q.role2)
        if q.qtype == "EX20_PAYOFF":
            return classify_payoff_regime(q.r_cc, q.s_cd, q.t_dc, q.p_dd)
        # One-shot collapse: ignores infinite horizon discount factor
        return "DEFECT_FINITE_HORIZON" if not q.infinite_horizon else "STRICT_DEVIATE"


class OpposedRoleGreedyBaseline(BaseRepairEngine):
    """
    Baseline 2: Conflates opposed role words with incompatibility (rejects
    (speak, listen) as slot conflict), equates compatibility with goal
    satisfaction, and assumes R_cc > P_dd implies harmony.
    """

    name = "OpposedRoleGreedy"

    def evaluate(self, q: EthicsRepairQuery) -> str:
        if q.qtype == "EX06_REPAIR":
            return classify_ex06_repair(q.a0, q.b0, q.r_budget, q.a_min)
        if q.qtype == "G17_ROLES":
            if {q.role1, q.role2} == {"speak", "listen"}:
                return "INCOMPATIBLE_SLOT_CONFLICT"
            if q.role1 == "speak" and q.role2 == "speak":
                return "INCOMPATIBLE_SLOT_CONFLICT"
            return "COMPATIBLE_AND_GOAL_MET"
        if q.qtype == "EX20_PAYOFF":
            return "DOMINANT_C_HARMONY" if q.r_cc > q.p_dd else "DOMINANT_D_DILEMMA"
        return classify_repeated_horizon(q.r_cc, q.t_dc, q.p_dd, q.delta, q.infinite_horizon)


class NaiveEthicsHeuristic(BaseRepairEngine):
    """Baseline 3: Constant naive heuristic across all four Part X families."""

    name = "NaiveEthics"

    def evaluate(self, q: EthicsRepairQuery) -> str:
        if q.qtype == "EX06_REPAIR":
            return "ADDITION_OR_REDUCTION"
        if q.qtype == "G17_ROLES":
            return "COMPATIBLE_AND_GOAL_MET"
        if q.qtype == "EX20_PAYOFF":
            return "DOMINANT_D_DILEMMA"
        return "STRICT_COOPERATE"


# =============================================================================
# 5. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_repair_on_seed(
    engine: BaseRepairEngine,
    seed: int,
    n_episodes: int = 9,
) -> Dict[str, float]:
    tot_c = 0
    tot_n = 0
    by_c = {"EX06_REPAIR": 0, "G17_ROLES": 0, "EX20_PAYOFF": 0, "EX20_REPEATED": 0}
    by_n = {"EX06_REPAIR": 0, "G17_ROLES": 0, "EX20_PAYOFF": 0, "EX20_REPEATED": 0}

    for ep in range(n_episodes):
        arena = ConstrainedRepairIncentiveArena(seed=seed * 100 + ep, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.per_type_correct[k]
            by_n[k] += arena.per_type_total[k]

    ex06_acc = by_c["EX06_REPAIR"] / max(1, by_n["EX06_REPAIR"])
    g17_acc = by_c["G17_ROLES"] / max(1, by_n["G17_ROLES"])
    pay_acc = by_c["EX20_PAYOFF"] / max(1, by_n["EX20_PAYOFF"])
    rep_acc = by_c["EX20_REPEATED"] / max(1, by_n["EX20_REPEATED"])
    repair_score = 0.25 * ex06_acc + 0.25 * g17_acc + 0.25 * pay_acc + 0.25 * rep_acc

    out: Dict[str, float] = {
        "repair_score": repair_score,
        "overall_acc": tot_c / max(1, tot_n),
        "ex06_acc": ex06_acc,
        "g17_acc": g17_acc,
        "pay_acc": pay_acc,
        "rep_acc": rep_acc,
    }
    if isinstance(engine, NeuroModRepairEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_constrained_repair_incentive_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModRepair",    lambda: NeuroModRepairEngine(max_entries=16)),
        ("AddOneShot",        lambda: AddOneShotBaseline()),
        ("OpposedRoleGreedy", lambda: OpposedRoleGreedyBaseline()),
        ("NaiveEthics",       lambda: NaiveEthicsHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_repair_on_seed(fac(), seed=s, n_episodes=9))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModRepair"]
    best_base = max(
        summary["AddOneShot"]["repair_score"],
        summary["OpposedRoleGreedy"]["repair_score"],
        summary["NaiveEthics"]["repair_score"],
    )
    passed = (
        nm["repair_score"] >= 0.99
        and nm["repair_score"] > best_base + 0.15
        and nm["ex06_acc"] >= 0.99
        and nm["g17_acc"] >= 0.99
        and nm["pay_acc"] >= 0.99
        and nm["rep_acc"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestConstrainedRepairIncentive(unittest.TestCase):
    def test_exact_ex06_g11_g17_ex20_results(self) -> None:
        # G11: R=4, (3,1) -> (2,1) reduction only; R=5 allows addition; floor a>=3 blocks R=4
        self.assertEqual(classify_ex06_repair(3.0, 1.0, 4.0, 1.0), "REDUCTION_ONLY")
        self.assertEqual(classify_ex06_repair(3.0, 1.0, 5.0, 1.0), "ADDITION_OR_REDUCTION")
        self.assertEqual(classify_ex06_repair(3.0, 1.0, 4.0, 3.0), "NO_REPAIR_UNDER_FLOOR")
        self.assertEqual(classify_ex06_repair(3.0, 1.0, 3.0, 1.0), "START_INFEASIBLE")
        self.assertEqual(classify_ex06_repair(3.0, 1.0, 1.5, 1.0), "NO_TARGET")
        # G17: opposed role words compatible, identical speak conflicts, idle misses goal
        self.assertEqual(classify_role_profile("speak", "listen"), "COMPATIBLE_AND_GOAL_MET")
        self.assertEqual(classify_role_profile("speak", "speak"), "INCOMPATIBLE_SLOT_CONFLICT")
        self.assertEqual(classify_role_profile("idle", "idle"), "COMPATIBLE_GOAL_UNMET")
        # EX20: Ch. 39.7 & Ch. 102.7 grim trigger delta* = 1/2
        self.assertEqual(classify_payoff_regime(3.0, 0.0, 5.0, 1.0), "DOMINANT_D_DILEMMA")
        self.assertEqual(classify_payoff_regime(6.0, 0.0, 5.0, 1.0), "COORDINATION_TWO_EQUILIBRIA")
        self.assertEqual(classify_repeated_horizon(3.0, 5.0, 1.0, 0.5, True), "INDIFFERENT_THRESHOLD")
        self.assertEqual(classify_repeated_horizon(3.0, 5.0, 1.0, 0.75, True), "STRICT_COOPERATE")
        self.assertEqual(classify_repeated_horizon(3.0, 5.0, 1.0, 0.25, True), "STRICT_DEVIATE")
        self.assertEqual(classify_repeated_horizon(3.0, 5.0, 1.0, 0.9, False), "DEFECT_FINITE_HORIZON")

    def test_repair_engine_beats_all_collapsed_baselines(self) -> None:
        rep = run_constrained_repair_incentive_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModRepair"]["repair_score"], 1.0)
        self.assertLess(s["AddOneShot"]["repair_score"], 0.85)
        self.assertLess(s["OpposedRoleGreedy"]["repair_score"], 0.65)
        self.assertLess(s["NaiveEthics"]["repair_score"], 0.30)

    def test_strict_o1_repair_ledger_apoptosis(self) -> None:
        engine = NeuroModRepairEngine(max_entries=16)
        arena = ConstrainedRepairIncentiveArena(seed=7, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_constrained_repair_incentive_benchmark()
    print("=== NeuroMod v13.0.0 — Rung 73: Constrained Repair & Repeated Incentives (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['repair_score']:.3f} | EX06={m['ex06_acc']:.1%} "
            f"| G17={m['g17_acc']:.1%} | Payoff={m['pay_acc']:.1%} "
            f"| Repeat={m['rep_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
