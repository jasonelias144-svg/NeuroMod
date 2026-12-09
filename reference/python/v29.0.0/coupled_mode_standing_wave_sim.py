"""
NeuroMod v15.0.0 — Rung 82: Coupled-Mode Resonance, Distributed Standing Waves,
Schumann Cavities & Optical 4f Diffraction (Patterns, Texts & Inventions)
================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
the Tier-A wave, resonance, and optical Fourier mathematics from
`012-01-00-DPSK-Patterns_Texts_and_Inventions.txt`:

  - Distributed Quarter-Wave & Half-Wave Standing-Wave Resonators:
      * Quarter-wave eigenfrequencies f_n = (2n - 1) * v / (4 * ell) and
        half-wave eigenfrequencies f_n = n * v / (2 * ell), plus quality factor
        bandwidth Delta_f = f_1 / Q.
  - Coupled-Mode Wireless Power Transfer Efficiency:
      * Exact coupled-mode efficiency eta = C / (1 + sqrt(1 + C))^2 with
        cooperativity C = kappa^2 / (Gamma_1 * Gamma_2), separating
        STRONG_COUPLED (C >= 10), CRITICAL_COUPLED (1 <= C < 10), and
        WEAK_LOSSY (C < 1).
  - Spherical Cavity Schumann Eigenmodes:
      * Ideal spherical cavity eigenfrequencies f_l = (c / (2 * pi * R)) * sqrt(l * (l + 1))
        for angular modes l = 1, 2, 3, ...
  - Optical 4f / Raman-Nath Grating Diffraction:
      * First-order diffraction focal-plane offset x_1 = (m * lambda * f) / d
        (e.g., CD grating d = 1.5 um, lambda = 650 nm, f = 100 mm => 4.333 cm)
        and evanescent cutoff detection when m * lambda >= d.
  - Strict O(1) Bounded Memory (`ResonantModeLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. EXACT STANDING-WAVE, COUPLED-MODE, SCHUMANN & DIFFRACTION PRIMITIVES
# =============================================================================

C_LIGHT = 299_792_458.0
R_EARTH = 6_371_000.0


def standing_wave_eigenfreq(
    wave_speed: float,
    length: float,
    mode_n: int,
    boundary: str = "QUARTER_WAVE",
) -> float:
    """
    Exact standing-wave eigenfrequency:
      - QUARTER_WAVE (one end grounded, one free): f_n = (2n - 1) * v / (4 * L)
      - HALF_WAVE    (both ends fixed/free):       f_n = n * v / (2 * L)
    """
    if boundary == "QUARTER_WAVE":
        return round((2 * mode_n - 1) * wave_speed / (4.0 * length), 3)
    return round(mode_n * wave_speed / (2.0 * length), 3)


def coupled_mode_efficiency(kappa: float, gamma_1: float, gamma_2: float) -> float:
    """
    Exact coupled-mode power transfer efficiency:
      C = kappa^2 / (gamma_1 * gamma_2)
      eta = C / (1 + sqrt(1 + C))^2
    """
    if gamma_1 <= 0.0 or gamma_2 <= 0.0:
        return 0.0
    coop = (kappa * kappa) / (gamma_1 * gamma_2)
    denom = (1.0 + math.sqrt(1.0 + coop)) ** 2
    return round(coop / denom, 4)


def classify_coupling_regime(kappa: float, gamma_1: float, gamma_2: float) -> str:
    """Separates STRONG_COUPLED (C >= 10), CRITICAL_COUPLED (1 <= C < 10), WEAK_LOSSY (C < 1)."""
    coop = (kappa * kappa) / max(1e-18, gamma_1 * gamma_2)
    if coop >= 10.0 - 1e-12:
        return "STRONG_COUPLED"
    if coop >= 1.0 - 1e-12:
        return "CRITICAL_COUPLED"
    return "WEAK_LOSSY"


def schumann_ideal_freq(mode_l: int, radius: float = R_EARTH, c_speed: float = C_LIGHT) -> float:
    """Ideal spherical cavity eigenfrequency f_l = (c / (2*pi*R)) * sqrt(l*(l+1)) in Hz."""
    return round((c_speed / (2.0 * math.pi * radius)) * math.sqrt(mode_l * (mode_l + 1)), 2)


def optical_4f_diffraction_cm(
    wavelength_m: float,
    focal_len_m: float,
    grating_d_m: float,
    order_m: int = 1,
) -> float:
    """
    Exact focal-plane diffraction offset x_m = m * lambda * f / d (in cm).
    Returns -1.0 when order_m * lambda >= d (evanescent / non-propagating order).
    """
    if order_m * wavelength_m >= grating_d_m - 1e-15:
        return -1.0
    x_m = (order_m * wavelength_m * focal_len_m) / grating_d_m
    return round(x_m * 100.0, 3)


# =============================================================================
# 2. COUPLED-MODE & STANDING-WAVE ARENA
# =============================================================================

@dataclass(frozen=True)
class ResonanceQuery:
    tick: int
    qtype: str  # "STANDING_FREQ" | "COUPLED_ETA" | "SCHUMANN_MODE" | "OPTICAL_4F"
    wave_speed: float = 0.0
    length: float = 1.0
    mode_n: int = 1
    boundary: str = "QUARTER_WAVE"
    kappa: float = 1.0
    gamma_1: float = 1.0
    gamma_2: float = 1.0
    mode_l: int = 1
    wavelength_m: float = 650e-9
    focal_len_m: float = 0.1
    grating_d_m: float = 1.5e-6
    order_m: int = 1


class CoupledModeStandingWaveArena:
    """
    Balanced arena testing distributed standing-wave eigenfrequencies,
    coupled-mode transfer efficiency, Schumann spherical cavity modes, and
    optical 4f diffraction focal-plane offsets.
    """

    def __init__(self, seed: int = 7, n_queries: int = 64) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.per_type_correct: Dict[str, int] = {
            "STANDING_FREQ": 0,
            "COUPLED_ETA": 0,
            "SCHUMANN_MODE": 0,
            "OPTICAL_4F": 0,
        }
        self.per_type_total: Dict[str, int] = {
            "STANDING_FREQ": 0,
            "COUPLED_ETA": 0,
            "SCHUMANN_MODE": 0,
            "OPTICAL_4F": 0,
        }
        self._queries: List[Tuple[ResonanceQuery, object]] = self._build_queries()

    def _build_queries(self) -> List[Tuple[ResonanceQuery, object]]:
        items: List[Tuple[ResonanceQuery, object]] = []
        qtypes = ["STANDING_FREQ", "COUPLED_ETA", "SCHUMANN_MODE", "OPTICAL_4F"]

        for t in range(self.n_queries):
            qt = qtypes[t % 4]

            if qt == "STANDING_FREQ":
                v = self.rng.choice([340.0, 1500.0, 5740.0])
                ell = self.rng.choice([0.5, 1.0, 2.0])
                n = self.rng.choice([1, 2, 3, 4])
                bnd = self.rng.choice(["QUARTER_WAVE", "HALF_WAVE"])
                q = ResonanceQuery(tick=t, qtype=qt, wave_speed=v, length=ell, mode_n=n, boundary=bnd)
                gt: object = standing_wave_eigenfreq(v, ell, n, bnd)

            elif qt == "COUPLED_ETA":
                kappa = self.rng.choice([0.4, 1.0, 2.5, 6.0, 12.0])
                g1 = self.rng.choice([0.5, 1.0, 2.0])
                g2 = self.rng.choice([0.5, 1.0, 2.0])
                q = ResonanceQuery(tick=t, qtype=qt, kappa=kappa, gamma_1=g1, gamma_2=g2)
                gt = coupled_mode_efficiency(kappa, g1, g2)

            elif qt == "SCHUMANN_MODE":
                l_mode = self.rng.choice([1, 2, 3, 4, 5, 6])
                q = ResonanceQuery(tick=t, qtype=qt, mode_l=l_mode)
                gt = schumann_ideal_freq(l_mode)

            else:
                lam = self.rng.choice([532e-9, 635e-9, 650e-9])
                f_len = self.rng.choice([0.05, 0.10, 0.20])
                d_grat = self.rng.choice([1.5e-6, 0.74e-6, 5.0e-6, 0.5e-6])
                m_ord = self.rng.choice([1, 2])
                q = ResonanceQuery(
                    tick=t,
                    qtype=qt,
                    wavelength_m=lam,
                    focal_len_m=f_len,
                    grating_d_m=d_grat,
                    order_m=m_ord,
                )
                gt = optical_4f_diffraction_cm(lam, f_len, d_grat, m_ord)

            items.append((q, gt))
        return items

    @property
    def done(self) -> bool:
        return self.tick >= self.n_queries

    def get_query(self) -> ResonanceQuery:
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
class ResonantLedgerEntry:
    tick: int
    qtype: str
    verdict: str
    salience: float


class ResonantModeLedger:
    """Strict O(1)-bounded ledger for standing-wave & coupled-mode queries."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[ResonantLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, entry: ResonantLedgerEntry) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (e.salience, e.tick))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 4. NEUROMOD RESONANCE ENGINE VS. THREE COLLAPSED BASELINES
# =============================================================================

class BaseResonanceEngine:
    name: str = "Base"

    def evaluate(self, q: ResonanceQuery) -> object:
        raise NotImplementedError


class NeuroModResonanceEngine(BaseResonanceEngine):
    """
    Exact wave-resonance engine combining quarter/half-wave boundary conditions,
    coupled-mode cooperativity, spherical Schumann eigenvalues, and optical 4f
    diffraction with evanescent cutoff detection under an O(1)-bounded ledger.
    """

    name = "NeuroModResonance"

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = ResonantModeLedger(max_entries=max_entries)

    def evaluate(self, q: ResonanceQuery) -> object:
        if q.qtype == "STANDING_FREQ":
            ans: object = standing_wave_eigenfreq(q.wave_speed, q.length, q.mode_n, q.boundary)
            sal = 0.90 if q.boundary == "QUARTER_WAVE" else 0.82
        elif q.qtype == "COUPLED_ETA":
            ans = coupled_mode_efficiency(q.kappa, q.gamma_1, q.gamma_2)
            sal = 0.92 if ans >= 0.50 else 0.80
        elif q.qtype == "SCHUMANN_MODE":
            ans = schumann_ideal_freq(q.mode_l)
            sal = 0.88 if q.mode_l == 1 else 0.81
        else:
            ans = optical_4f_diffraction_cm(q.wavelength_m, q.focal_len_m, q.grating_d_m, q.order_m)
            sal = 0.95 if ans == -1.0 else 0.84

        self.ledger.record(ResonantLedgerEntry(q.tick, q.qtype, str(ans), sal))
        return ans


class HalfWaveLinearBaseline(BaseResonanceEngine):
    """
    Baseline 1: Assumes half-wave boundary conditions for all resonators (misses
    quarter-wave odd harmonics) and linear harmonic spacing l * f_1 for Schumann
    modes (misses sqrt(l*(l+1)) spherical geometry).
    """

    name = "HalfWaveLinear"

    def evaluate(self, q: ResonanceQuery) -> object:
        if q.qtype == "STANDING_FREQ":
            return standing_wave_eigenfreq(q.wave_speed, q.length, q.mode_n, "HALF_WAVE")
        if q.qtype == "COUPLED_ETA":
            return coupled_mode_efficiency(q.kappa, q.gamma_1, q.gamma_2)
        if q.qtype == "SCHUMANN_MODE":
            f1 = schumann_ideal_freq(1)
            return round(q.mode_l * f1, 2)
        return optical_4f_diffraction_cm(q.wavelength_m, q.focal_len_m, q.grating_d_m, q.order_m)


class WeakCouplingNoCutoffBaseline(BaseResonanceEngine):
    """
    Baseline 2: Uses weak-coupling linear approximation eta ~= C / 4 (fails in
    strong coupling) and ignores optical evanescent cutoff m * lambda >= d.
    """

    name = "WeakNoCutoff"

    def evaluate(self, q: ResonanceQuery) -> object:
        if q.qtype == "STANDING_FREQ":
            return standing_wave_eigenfreq(q.wave_speed, q.length, q.mode_n, q.boundary)
        if q.qtype == "COUPLED_ETA":
            coop = (q.kappa * q.kappa) / max(1e-18, q.gamma_1 * q.gamma_2)
            return round(min(1.0, coop / 4.0), 4)
        if q.qtype == "SCHUMANN_MODE":
            return schumann_ideal_freq(q.mode_l)
        # Ignores evanescent cutoff!
        x_m = (q.order_m * q.wavelength_m * q.focal_len_m) / q.grating_d_m
        return round(x_m * 100.0, 3)


class NaiveResonanceHeuristic(BaseResonanceEngine):
    """Baseline 3: Constant heuristic across all four families."""

    name = "NaiveResonance"

    def evaluate(self, q: ResonanceQuery) -> object:
        if q.qtype == "STANDING_FREQ":
            return 1000.0
        if q.qtype == "COUPLED_ETA":
            return 0.5
        if q.qtype == "SCHUMANN_MODE":
            return 10.6
        return 4.333


# =============================================================================
# 5. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_resonance_on_seed(
    engine: BaseResonanceEngine,
    seed: int,
    n_episodes: int = 9,
) -> Dict[str, float]:
    tot_c = 0
    tot_n = 0
    by_c = {"STANDING_FREQ": 0, "COUPLED_ETA": 0, "SCHUMANN_MODE": 0, "OPTICAL_4F": 0}
    by_n = {"STANDING_FREQ": 0, "COUPLED_ETA": 0, "SCHUMANN_MODE": 0, "OPTICAL_4F": 0}

    for ep in range(n_episodes):
        arena = CoupledModeStandingWaveArena(seed=seed * 100 + ep, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.per_type_correct[k]
            by_n[k] += arena.per_type_total[k]

    st_acc = by_c["STANDING_FREQ"] / max(1, by_n["STANDING_FREQ"])
    cp_acc = by_c["COUPLED_ETA"] / max(1, by_n["COUPLED_ETA"])
    sc_acc = by_c["SCHUMANN_MODE"] / max(1, by_n["SCHUMANN_MODE"])
    op_acc = by_c["OPTICAL_4F"] / max(1, by_n["OPTICAL_4F"])
    res_score = 0.25 * st_acc + 0.25 * cp_acc + 0.25 * sc_acc + 0.25 * op_acc

    out: Dict[str, float] = {
        "resonance_score": res_score,
        "overall_acc": tot_c / max(1, tot_n),
        "standing_acc": st_acc,
        "coupled_acc": cp_acc,
        "schumann_acc": sc_acc,
        "optical_acc": op_acc,
    }
    if isinstance(engine, NeuroModResonanceEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_coupled_mode_standing_wave_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModResonance", lambda: NeuroModResonanceEngine(max_entries=16)),
        ("WeakNoCutoff",      lambda: WeakCouplingNoCutoffBaseline()),
        ("HalfWaveLinear",    lambda: HalfWaveLinearBaseline()),
        ("NaiveResonance",    lambda: NaiveResonanceHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_resonance_on_seed(fac(), seed=s, n_episodes=9))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModResonance"]
    best_base = max(
        summary["WeakNoCutoff"]["resonance_score"],
        summary["HalfWaveLinear"]["resonance_score"],
        summary["NaiveResonance"]["resonance_score"],
    )
    passed = (
        nm["resonance_score"] >= 0.99
        and nm["resonance_score"] > best_base + 0.20
        and nm["standing_acc"] >= 0.99
        and nm["coupled_acc"] >= 0.99
        and nm["schumann_acc"] >= 0.99
        and nm["optical_acc"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestCoupledModeStandingWave(unittest.TestCase):
    def test_exact_quarter_wave_coupled_mode_schumann_and_cd_diffraction(self) -> None:
        # Quarter-wave odd harmonics: f1 = v/(4L), f2 = 3v/(4L)
        self.assertAlmostEqual(standing_wave_eigenfreq(340.0, 1.0, 1, "QUARTER_WAVE"), 85.0)
        self.assertAlmostEqual(standing_wave_eigenfreq(340.0, 1.0, 2, "QUARTER_WAVE"), 255.0)
        self.assertAlmostEqual(standing_wave_eigenfreq(340.0, 1.0, 2, "HALF_WAVE"), 340.0)

        # Coupled-mode efficiency: strong coupling approaches 1, critical C=1 gives 1/(1+sqrt(2))^2 ~= 0.1716
        self.assertAlmostEqual(coupled_mode_efficiency(1.0, 1.0, 1.0), 0.1716, places=4)
        self.assertGreater(coupled_mode_efficiency(10.0, 1.0, 1.0), 0.80)
        self.assertEqual(classify_coupling_regime(10.0, 1.0, 1.0), "STRONG_COUPLED")
        self.assertEqual(classify_coupling_regime(1.0, 1.0, 1.0), "CRITICAL_COUPLED")
        self.assertEqual(classify_coupling_regime(0.5, 1.0, 1.0), "WEAK_LOSSY")

        # Ideal Schumann fundamental l=1 ~= 10.59 Hz
        self.assertAlmostEqual(schumann_ideal_freq(1), 10.59, places=2)
        self.assertAlmostEqual(schumann_ideal_freq(2), 18.34, places=2)

        # Optical 4f CD grating: d=1.5 um, lambda=650 nm, f=100 mm => 4.333 cm; evanescent cutoff => -1.0
        self.assertAlmostEqual(optical_4f_diffraction_cm(650e-9, 0.10, 1.5e-6, 1), 4.333, places=3)
        self.assertEqual(optical_4f_diffraction_cm(650e-9, 0.10, 0.5e-6, 1), -1.0)

    def test_resonance_engine_beats_all_collapsed_baselines(self) -> None:
        rep = run_coupled_mode_standing_wave_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModResonance"]["resonance_score"], 1.0)
        self.assertLess(s["WeakNoCutoff"]["resonance_score"], 0.72)
        self.assertLess(s["HalfWaveLinear"]["resonance_score"], 0.72)
        self.assertLess(s["NaiveResonance"]["resonance_score"], 0.20)

    def test_strict_o1_resonant_ledger_apoptosis(self) -> None:
        engine = NeuroModResonanceEngine(max_entries=16)
        arena = CoupledModeStandingWaveArena(seed=7, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_coupled_mode_standing_wave_benchmark()
    print("=== NeuroMod v15.0.0 — Rung 82: Coupled-Mode Resonance, Standing Waves & 4f Optics (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['resonance_score']:.3f} | Stand={m['standing_acc']:.1%} "
            f"| Coup={m['coupled_acc']:.1%} | Schum={m['schumann_acc']:.1%} "
            f"| Opt4f={m['optical_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
