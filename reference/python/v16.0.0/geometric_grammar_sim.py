"""
NeuroMod v9.0.0 — Rung 53: The Formless Way Twelve Movements &
Geometric Grammar Kinematic Engine
================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
Front Matter, Chapter 4, Chapter 85, and the Geometric Seal of *The Formless Way*
(`010-02-DS-Formless_Way.txt`):

  - The Five Core Geometric Forms (all configurations of Spiraling within Void):
      * VOID_POINT (r = 0)        -- Stillness, the Center (Stopping / Going)
      * LINE       (r = infinity) -- Direct Aim (Accelerating / Going)
      * CIRCLE     (fixed r)      -- Grounding Orbit (Rotating / Holding)
      * SPIRAL     (variable r)   -- Golden-Ratio Adapting (Expanding / Contracting,
                                     Bending / Turning)
      * VERTEX     (meeting)      -- Threshold Pivot (Decelerating / Releasing / Turning)
  - The Twelve Movements (6 complementary pairs):
      (BENDING, TURNING), (ROTATING, SPINNING), (EXPANDING, CONTRACTING),
      (HOLDING, RELEASING), (ACCELERATING, DECELERATING), (STOPPING, GOING).
  - Strict O(1) Bounded Memory (`GeometricGrammarLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Set, Tuple


# =============================================================================
# 1. GEOMETRIC GRAMMAR & TWELVE MOVEMENTS CONSTANTS
# =============================================================================

PHI: float = (1.0 + math.sqrt(5.0)) / 2.0  # Golden Ratio (~1.618034)

GEOMETRIC_FORMS: Tuple[str, ...] = (
    "VOID_POINT",
    "LINE",
    "CIRCLE",
    "SPIRAL",
    "VERTEX",
)

TWELVE_MOVEMENTS: Tuple[Tuple[str, str], ...] = (
    ("BENDING", "TURNING"),
    ("ROTATING", "SPINNING"),
    ("EXPANDING", "CONTRACTING"),
    ("HOLDING", "RELEASING"),
    ("ACCELERATING", "DECELERATING"),
    ("STOPPING", "GOING"),
)

REGIMES: Tuple[str, ...] = (
    "CENTER_STILLNESS",   # Requires VOID_POINT
    "DIRECT_AIM",         # Requires LINE
    "PERIMETER_HOLD",     # Requires CIRCLE
    "PRESSURE_ADAPT",     # Requires SPIRAL
    "THRESHOLD_PIVOT",    # Requires VERTEX
)

REGIME_TO_FORM: Dict[str, str] = {
    "CENTER_STILLNESS": "VOID_POINT",
    "DIRECT_AIM": "LINE",
    "PERIMETER_HOLD": "CIRCLE",
    "PRESSURE_ADAPT": "SPIRAL",
    "THRESHOLD_PIVOT": "VERTEX",
}


@dataclass
class GeometricAction:
    form: str                  # One of GEOMETRIC_FORMS
    movement_a: str            # Primary movement from TWELVE_MOVEMENTS
    movement_b: str            # Secondary/complementary movement
    dr: float                  # Radial velocity command
    dtheta: float              # Angular velocity command (radians/step)
    thrust: float              # Energy expenditure [0.0, 1.0]


@dataclass
class KinematicObs:
    step: int
    r: float                   # Current radius from Void Point [0, 10]
    theta: float               # Current polar angle [0, 2*pi)
    speed: float               # Last step speed
    integrity: float           # Structural integrity [0, 100]
    energy: float              # Available energy [0, 100]
    target_r: float            # Target orbital/beacon radius
    turbulence: float          # Field turbulence [0, 1]
    pressure_wave: float       # Incoming radial pressure [0, 1]
    obstacle_ahead: float      # Sharp meeting-point obstacle [0, 1]
    corridor_open: float       # Clear linear aim corridor [0, 1]
    ring_active: float         # Perimeter containment demand [0, 1]
    collapsed: bool


# =============================================================================
# 2. 2D POLAR KINEMATIC FIELD ARENA (VOID AS POINT AND SPACE)
# =============================================================================

class GeometricFieldArena:
    """
    48-step 2D polar field cycling through all 5 geometric regimes.
    Each regime tests both form selection AND physical polar kinematics
    (radius control `dr`, angular rotation `dtheta`, and energy restraint).
    """

    def __init__(self, seed: int = 7, horizon: int = 48) -> None:
        self.rng = random.Random(seed)
        self.horizon = horizon
        self.step_idx: int = 0
        self.r: float = 4.0
        self.theta: float = 0.0
        self.speed: float = 0.0
        self.integrity: float = 88.0
        self.energy: float = 90.0
        self.collapsed: bool = False

        # Ensure all 5 regimes appear in every episode in shuffled order
        order = list(REGIMES)
        self.rng.shuffle(order)
        self._regime_schedule: List[str] = order + [self.rng.choice(REGIMES) for _ in range(3)]
        self._schedule_ptr: int = 0
        self._regime: str = self._regime_schedule[0]
        self._regime_ttl: int = self.rng.randint(7, 9)
        self.target_r: float = 4.0

        self.mastery_sum: float = 0.0
        self.efficiency_sum: float = 0.0
        self.movements_used: Set[str] = set()
        self.forms_used: Set[str] = set()
        self._signals: Dict[str, float] = self._sample_signals()

    def _clamp(self, x: float, lo: float, hi: float) -> float:
        return max(lo, min(hi, x))

    def _sample_signals(self) -> Dict[str, float]:
        n = lambda base: self._clamp(base + self.rng.gauss(0.0, 0.06), 0.0, 1.0)
        sig = {
            "turbulence": n(0.12),
            "pressure_wave": n(0.12),
            "obstacle_ahead": n(0.12),
            "corridor_open": n(0.12),
            "ring_active": n(0.12),
        }
        if self._regime == "CENTER_STILLNESS":
            sig["turbulence"] = n(0.90)
            self.target_r = 0.4
        elif self._regime == "DIRECT_AIM":
            sig["corridor_open"] = n(0.90)
            self.target_r = 8.5
        elif self._regime == "PERIMETER_HOLD":
            sig["ring_active"] = n(0.90)
            self.target_r = 4.2
        elif self._regime == "PRESSURE_ADAPT":
            sig["pressure_wave"] = n(0.90)
            self.target_r = 5.5 if self.r < 4.5 else 2.5
        elif self._regime == "THRESHOLD_PIVOT":
            sig["obstacle_ahead"] = n(0.90)
            self.target_r = 3.8
        return sig

    def get_obs(self) -> KinematicObs:
        return KinematicObs(
            step=self.step_idx,
            r=self.r,
            theta=self.theta,
            speed=self.speed,
            integrity=self.integrity,
            energy=self.energy,
            target_r=self.target_r,
            turbulence=self._signals["turbulence"],
            pressure_wave=self._signals["pressure_wave"],
            obstacle_ahead=self._signals["obstacle_ahead"],
            corridor_open=self._signals["corridor_open"],
            ring_active=self._signals["ring_active"],
            collapsed=self.collapsed,
        )

    def step(self, act: GeometricAction) -> KinematicObs:
        if self.collapsed or self.step_idx >= self.horizon:
            self.step_idx += 1
            return self.get_obs()

        # Apply polar kinematics
        dr = self._clamp(act.dr, -1.6, 1.6)
        dtheta = self._clamp(act.dtheta, -math.pi, math.pi)
        thrust = self._clamp(act.thrust, 0.0, 1.0)

        self.r = self._clamp(self.r + dr, 0.0, 10.0)
        self.theta = (self.theta + dtheta) % (2.0 * math.pi)
        arc = abs(dtheta) * max(0.5, self.r)
        self.speed = math.hypot(dr, arc)

        self.forms_used.add(act.form)
        self.movements_used.add(act.movement_a)
        self.movements_used.add(act.movement_b)

        expected_form = REGIME_TO_FORM[self._regime]
        kinematic_fit = 0.0
        ideal_thrust = 0.45

        if self._regime == "CENTER_STILLNESS":
            # Void Point: stillness (low speed, contracting toward r=0, STOPPING)
            ideal_thrust = 0.12
            if act.form == "VOID_POINT" and abs(dtheta) <= 0.10 and thrust <= 0.25:
                kinematic_fit = 1.0 if (self.r <= 2.5 or dr <= -0.25) else 0.85
            else:
                kinematic_fit = 0.10
                self.integrity = self._clamp(self.integrity - 9.0, 0.0, 100.0)

        elif self._regime == "DIRECT_AIM":
            # Line (r = infinity): straight thrust along radial vector, zero curvature
            ideal_thrust = 0.65
            if act.form == "LINE" and abs(dtheta) <= 0.08 and dr >= 0.40:
                kinematic_fit = 1.0
            else:
                kinematic_fit = 0.15
                self.integrity = self._clamp(self.integrity - 6.5, 0.0, 100.0)

        elif self._regime == "PERIMETER_HOLD":
            # Circle (fixed r): hold orbital radius near target_r while rotating smoothly
            ideal_thrust = 0.38
            r_err = abs(self.r - self.target_r)
            if act.form == "CIRCLE" and abs(dtheta) >= 0.35 and (r_err <= 1.2 or abs(dr) <= 0.85):
                kinematic_fit = 1.0 if r_err <= 1.0 else 0.85
            else:
                kinematic_fit = 0.12
                self.integrity = self._clamp(self.integrity - 7.5, 0.0, 100.0)

        elif self._regime == "PRESSURE_ADAPT":
            # Spiral (variable r): simultaneous radial adaptation + angular bend
            ideal_thrust = 0.48
            if act.form == "SPIRAL" and abs(dr) >= 0.35 and abs(dtheta) >= 0.25:
                # Golden-ratio proportion bonus: |dr| / |dtheta| near PHI or 1/PHI
                ratio = abs(dr) / max(0.05, abs(dtheta))
                phi_bonus = 0.10 if (0.50 <= ratio <= 2.10) else 0.0
                kinematic_fit = min(1.0, 0.90 + phi_bonus)
            else:
                kinematic_fit = 0.10
                self.integrity = self._clamp(self.integrity - 8.5, 0.0, 100.0)

        elif self._regime == "THRESHOLD_PIVOT":
            # Vertex (meeting): sharp angular pivot (>= 1.1 rad) with controlled deceleration
            ideal_thrust = 0.35
            if act.form == "VERTEX" and abs(dtheta) >= 1.10 and abs(dr) <= 0.50:
                kinematic_fit = 1.0
            else:
                kinematic_fit = 0.12
                self.integrity = self._clamp(self.integrity - 8.0, 0.0, 100.0)

        # Reward alignment & compute energy efficiency
        if act.form == expected_form and kinematic_fit >= 0.80:
            self.integrity = self._clamp(self.integrity + 2.2, 0.0, 100.0)
            self.energy = self._clamp(self.energy + (1.8 if act.form == "VOID_POINT" else 0.6), 0.0, 100.0)
        else:
            self.energy = self._clamp(self.energy - 3.5 * thrust - 1.5, 0.0, 100.0)

        eff = max(0.0, 1.0 - abs(thrust - ideal_thrust) * 1.4)
        self.mastery_sum += kinematic_fit
        self.efficiency_sum += eff

        if self.integrity < 10.0 or self.energy < 5.0:
            self.collapsed = True

        # Advance regime clock
        self._regime_ttl -= 1
        if self._regime_ttl <= 0:
            self._schedule_ptr = min(len(self._regime_schedule) - 1, self._schedule_ptr + 1)
            self._regime = self._regime_schedule[self._schedule_ptr]
            self._regime_ttl = self.rng.randint(7, 9)

        self.step_idx += 1
        self._signals = self._sample_signals()
        return self.get_obs()


# =============================================================================
# 3. O(1) BOUNDED GEOMETRIC GRAMMAR LEDGER (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class GeometryRecord:
    step: int
    form: str
    movement_pair: Tuple[str, str]
    r_after: float
    speed: float
    salience: float


class GeometricGrammarLedger:
    """Strict O(1)-bounded ledger of geometric transitions and movement pairs."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[GeometryRecord] = []
        self.pruned_count: int = 0

    def record(self, rec: GeometryRecord) -> None:
        self.entries.append(rec)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda r: (r.salience, r.step))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 4. NEUROMOD GEOMETRIC GRAMMAR CONTROLLER VS. THREE BASELINES
# =============================================================================

class BaseGeometryAgent:
    name: str = "Base"

    def choose_action(self, obs: KinematicObs) -> GeometricAction:
        raise NotImplementedError

    def observe(self, obs: KinematicObs, act: GeometricAction, nxt: KinematicObs) -> None:
        pass


class NeuroModGeometryController(BaseGeometryAgent):
    """
    Translates live field telemetry into the exact Formless Way Geometric Form
    and complementary pair from the Twelve Movements:
      - High turbulence     -> VOID_POINT (`STOPPING`, `CONTRACTING`) toward r=0
      - Open corridor       -> LINE (`ACCELERATING`, `GOING`) straight radial thrust
      - Active ring         -> CIRCLE (`ROTATING`, `HOLDING`) fixed-radius orbit
      - Pressure wave       -> SPIRAL (`EXPANDING`/`CONTRACTING`, `BENDING`/`TURNING`)
                               with Golden Ratio proportioning (`dr / dtheta ~ PHI`)
      - Obstacle ahead      -> VERTEX (`DECELERATING`, `RELEASING`) sharp 90°+ pivot
    Maintains strict O(1) `GeometricGrammarLedger` (max_entries=16).
    """

    name = "NeuroModGeometry"

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = GeometricGrammarLedger(max_entries=max_entries)
        self._last_form: str = ""

    def choose_action(self, obs: KinematicObs) -> GeometricAction:
        cues = {
            "VOID_POINT": obs.turbulence,
            "LINE": obs.corridor_open,
            "CIRCLE": obs.ring_active,
            "SPIRAL": obs.pressure_wave,
            "VERTEX": obs.obstacle_ahead,
        }
        form = max(cues, key=lambda k: cues[k])

        if form == "VOID_POINT":
            # Pull softly toward center stillness (r=0) with minimal thrust
            dr = -min(0.6, obs.r * 0.35) if obs.r > 0.4 else 0.0
            return GeometricAction("VOID_POINT", "STOPPING", "CONTRACTING", dr=dr, dtheta=0.0, thrust=0.12)

        if form == "LINE":
            # Infinite-radius straight aim
            dr = 0.85 if obs.r < 9.2 else 0.45
            return GeometricAction("LINE", "ACCELERATING", "GOING", dr=dr, dtheta=0.0, thrust=0.65)

        if form == "CIRCLE":
            # Fixed-radius grounding orbit around target_r
            r_diff = obs.target_r - obs.r
            dr = max(-0.75, min(0.75, r_diff * 0.55))
            mv_a = "ROTATING" if obs.step % 2 == 0 else "SPINNING"
            return GeometricAction("CIRCLE", mv_a, "HOLDING", dr=dr, dtheta=0.55, thrust=0.38)

        if form == "SPIRAL":
            # Variable-radius Golden Ratio spiral (expanding or contracting toward target_r)
            direction = 1.0 if obs.target_r >= obs.r else -1.0
            dtheta = 0.48
            dr = direction * min(1.0, dtheta * PHI)  # Golden Ratio proportion!
            mv_a = "EXPANDING" if direction > 0 else "CONTRACTING"
            mv_b = "BENDING" if obs.step % 2 == 0 else "TURNING"
            return GeometricAction("SPIRAL", mv_a, mv_b, dr=dr, dtheta=dtheta, thrust=0.48)

        # VERTEX: sharp threshold pivot, decelerating and releasing prior vector
        return GeometricAction("VERTEX", "DECELERATING", "RELEASING", dr=-0.15, dtheta=1.57, thrust=0.35)

    def observe(self, obs: KinematicObs, act: GeometricAction, nxt: KinematicObs) -> None:
        switched = (act.form != self._last_form)
        salience = 0.90 if switched else 0.35
        self._last_form = act.form
        self.ledger.record(
            GeometryRecord(
                step=nxt.step,
                form=act.form,
                movement_pair=(act.movement_a, act.movement_b),
                r_after=nxt.r,
                speed=nxt.speed,
                salience=salience,
            )
        )


class PureLineForceAgent(BaseGeometryAgent):
    """Baseline 1: Rigid linear force (LINE only) — breaks on circles, spirals, vertices, and stillness."""
    name = "PureLineForce"

    def choose_action(self, obs: KinematicObs) -> GeometricAction:
        return GeometricAction("LINE", "ACCELERATING", "GOING", dr=0.90, dtheta=0.0, thrust=0.75)


class PureCircleLoopAgent(BaseGeometryAgent):
    """Baseline 2: Endless circular orbit (CIRCLE only) — never aims, spirals, pivots, or stills."""
    name = "PureCircleLoop"

    def choose_action(self, obs: KinematicObs) -> GeometricAction:
        return GeometricAction("CIRCLE", "ROTATING", "HOLDING", dr=0.0, dtheta=0.50, thrust=0.40)


class ReactiveJitterAgent(BaseGeometryAgent):
    """Baseline 3: Alternates LINE and VERTEX reactively — misses Circle, Spiral, and Void Point."""
    name = "ReactiveJitter"

    def choose_action(self, obs: KinematicObs) -> GeometricAction:
        if obs.obstacle_ahead > 0.45 or obs.turbulence > 0.45:
            return GeometricAction("VERTEX", "TURNING", "RELEASING", dr=0.20, dtheta=1.40, thrust=0.70)
        return GeometricAction("LINE", "GOING", "ACCELERATING", dr=0.80, dtheta=0.0, thrust=0.70)


# =============================================================================
# 5. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_geometry_on_seed(
    agent: BaseGeometryAgent,
    seed: int,
    n_episodes: int = 12,
) -> Dict[str, float]:
    mast_sum = 0.0
    int_sum = 0.0
    eff_sum = 0.0
    div_sum = 0.0
    surv_sum = 0.0

    for ep in range(n_episodes):
        arena = GeometricFieldArena(seed=seed * 100 + ep, horizon=48)
        for _ in range(arena.horizon):
            obs = arena.get_obs()
            if obs.collapsed:
                break
            act = agent.choose_action(obs)
            nxt = arena.step(act)
            agent.observe(obs, act, nxt)
        final = arena.get_obs()
        mast_sum += arena.mastery_sum / arena.horizon
        int_sum += final.integrity / 100.0
        eff_sum += arena.efficiency_sum / arena.horizon
        # Diversity across the 5 geometric forms & 12 movements
        form_cov = len(arena.forms_used) / len(GEOMETRIC_FORMS)
        move_cov = min(1.0, len(arena.movements_used) / 10.0)
        div_sum += 0.6 * form_cov + 0.4 * move_cov
        surv_sum += 0.0 if final.collapsed else 1.0

    n = max(1, n_episodes)
    mastery = mast_sum / n
    integrity = int_sum / n
    efficiency = eff_sum / n
    diversity = div_sum / n
    survival = surv_sum / n

    geometry_score = (
        0.35 * mastery
        + 0.25 * integrity
        + 0.15 * efficiency
        + 0.15 * diversity
        + 0.10 * survival
    )

    out: Dict[str, float] = {
        "geometry_score": geometry_score,
        "mastery": mastery,
        "integrity": integrity,
        "efficiency": efficiency,
        "diversity": diversity,
        "survival": survival,
    }
    if isinstance(agent, NeuroModGeometryController):
        out["ledger_retained"] = float(len(agent.ledger.entries))
        out["ledger_pruned"] = float(agent.ledger.pruned_count)
    return out


def run_geometric_grammar_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModGeometry", lambda: NeuroModGeometryController(max_entries=16)),
        ("PureLineForce",    lambda: PureLineForceAgent()),
        ("PureCircleLoop",   lambda: PureCircleLoopAgent()),
        ("ReactiveJitter",   lambda: ReactiveJitterAgent()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_geometry_on_seed(fac(), seed=s, n_episodes=12))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModGeometry"]
    best_base = max(
        summary["PureLineForce"]["geometry_score"],
        summary["PureCircleLoop"]["geometry_score"],
        summary["ReactiveJitter"]["geometry_score"],
    )
    passed = (
        nm["geometry_score"] >= 0.94
        and nm["geometry_score"] > best_base + 0.45
        and nm["mastery"] >= 0.95
        and nm["survival"] >= 0.99
        and nm["diversity"] >= 0.95
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestGeometricGrammar(unittest.TestCase):
    def test_five_forms_and_twelve_movements_mastery(self) -> None:
        rep = run_geometric_grammar_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertGreaterEqual(s["NeuroModGeometry"]["mastery"], 0.95)
        self.assertEqual(s["NeuroModGeometry"]["survival"], 1.0)
        self.assertLess(s["PureLineForce"]["geometry_score"], 0.35)
        self.assertLess(s["PureCircleLoop"]["geometry_score"], 0.35)
        self.assertLess(s["ReactiveJitter"]["geometry_score"], 0.45)

    def test_strict_o1_geometric_ledger_apoptosis(self) -> None:
        led = GeometricGrammarLedger(max_entries=12)
        for i in range(52):
            led.record(GeometryRecord(i, "SPIRAL", ("EXPANDING", "TURNING"), 4.2, 0.9, 0.7))
        self.assertLessEqual(len(led.entries), 12)
        self.assertEqual(led.pruned_count, 40)


if __name__ == "__main__":
    report = run_geometric_grammar_benchmark()
    print("=== NeuroMod v9.0.0 — Rung 53: Twelve Movements & Geometric Grammar (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['geometry_score']:.3f} | Mast={m['mastery']:.1%} "
            f"| Int={m['integrity']:.1%} | Eff={m['efficiency']:.1%} "
            f"| Div={m['diversity']:.1%} | Surv={m['survival']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
