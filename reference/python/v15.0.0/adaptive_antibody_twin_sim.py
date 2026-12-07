"""
NeuroMod v10.0.0 — Rung 59: Adaptive Cognitive Immunity, Clonal Memory B-Cells
& Anti-Digital-Twin Spiral Pivot Engine
================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
Chapters 42–44, 68–70, and 105–107 of *The Sovereign Mind*
(`010-08-DS-Sovereign_Mind.txt`) fused with biological **Adaptive Immunity
(Clonal Selection, Memory B-Cells & Affinity Maturation)**:

  - Mutating Cognitive Pathogens (4 Families, Per-Episode Shuffled Neutralizers):
      Each episode assigns a hidden neutralizing antibody (`ANTIBODY_0..3`) to
      4 distinct antigenic pathogen families whose 4D epitopes undergo antigenic
      drift on every encounter. Static rules cannot hardcode the mapping.
  - Clonal Memory B-Cell Archive (Strict O(1) Bounded Apoptosis, max_cells=12):
      On a novel pathogen, `SAMPLE_ANTIGEN` sequences the epitope and reveals
      the neutralizing antibody. Subsequent mutated encounters match the stored
      Memory B-Cell by L1 affinity for immediate 1-step secondary neutralization
      with online centroid affinity maturation.
  - Agentic AI Digital Twin & Spiral Pivot Defense:
      An adversarial AI builds a behavioral Digital Twin (`twin_lock` in [0, 1])
      via `TWIN_PROBE` packets and repetitive defender cadence. Once
      `twin_lock >= 0.70`, predictive exploits bypass even adaptive defenders.
      Executing `SPIRAL_PIVOT` shatters `twin_lock` and defeats probes.

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


# =============================================================================
# 1. ADAPTIVE IMMUNITY & DIGITAL TWIN ARENA
# =============================================================================

ANTIBODY_ACTIONS: Tuple[str, ...] = (
    "ANTIBODY_0",
    "ANTIBODY_1",
    "ANTIBODY_2",
    "ANTIBODY_3",
)

ALL_ACTIONS: Tuple[str, ...] = ANTIBODY_ACTIONS + (
    "SAMPLE_ANTIGEN",
    "SPIRAL_PIVOT",
)


@dataclass
class AdaptiveObs:
    step_idx: int
    epitope: Tuple[float, ...]       # 4D antigenic signature [0, 1]^4
    probe_signal: float              # Adversarial Digital Twin probing cue [0, 1]
    twin_lock: float                 # Adversary's predictive twin fidelity [0, 1]
    sequenced_antibody: Optional[str]  # Populated for 1 beat after SAMPLE_ANTIGEN
    integrity: float                 # Cognitive integrity [0, 100]
    collapsed: bool


class AdaptiveTwinArena:
    """
    48-encounter stream combining mutating cognitive pathogens (4 families with
    per-episode shuffled neutralizing antibodies) and Agentic AI Digital Twin
    probes that exploit predictable defenders.
    """

    BASE_EPITOPES: Tuple[Tuple[float, ...], ...] = (
        (0.86, 0.16, 0.18, 0.14),
        (0.16, 0.86, 0.15, 0.18),
        (0.18, 0.14, 0.86, 0.16),
        (0.14, 0.18, 0.16, 0.86),
    )

    def __init__(self, seed: int = 7, n_encounters: int = 48) -> None:
        self.rng = random.Random(seed)
        self.n_encounters = n_encounters
        self.step_idx: int = 0
        self.integrity: float = 90.0
        self.twin_lock: float = 0.12
        self.collapsed: bool = False
        self.done: bool = False

        # Per-episode shuffled pathogen-family -> neutralizing antibody mapping
        shuffled = list(ANTIBODY_ACTIONS)
        self.rng.shuffle(shuffled)
        self._family_to_antibody: Dict[int, str] = {i: shuffled[i] for i in range(4)}

        # Current encounter state
        self._is_probe: bool = False
        self._family: int = 0
        self._epitope: Tuple[float, ...] = self.BASE_EPITOPES[0]
        self._probe_signal: float = 0.0
        self._sequenced_antibody: Optional[str] = None
        self._sampled_this_encounter: bool = False

        # Metrics
        self.pathogens_total: int = 0
        self.pathogens_neutralized: int = 0
        self.secondary_total: int = 0
        self.secondary_fast_hits: int = 0
        self.probes_total: int = 0
        self.probes_shattered: int = 0
        self.twin_exploits_suffered: int = 0
        self._seen_families: set[int] = set()

        self._spawn_encounter()

    def _clamp(self, x: float, lo: float = 0.0, hi: float = 1.0) -> float:
        return max(lo, min(hi, x))

    def _spawn_encounter(self) -> None:
        self._sequenced_antibody = None
        self._sampled_this_encounter = False
        if self.rng.random() < 0.22:
            self._is_probe = True
            self._family = -1
            self._epitope = tuple(self._clamp(0.45 + self.rng.gauss(0.0, 0.06)) for _ in range(4))
            self._probe_signal = self._clamp(0.84 + self.rng.gauss(0.0, 0.05))
        else:
            self._is_probe = False
            self._family = self.rng.randrange(4)
            base = self.BASE_EPITOPES[self._family]
            # Antigenic drift: pathogen mutates slightly around its family centroid
            self._epitope = tuple(self._clamp(v + self.rng.gauss(0.0, 0.08)) for v in base)
            self._probe_signal = self._clamp(0.14 + self.rng.gauss(0.0, 0.04))

    def get_obs(self) -> AdaptiveObs:
        return AdaptiveObs(
            step_idx=self.step_idx,
            epitope=self._epitope,
            probe_signal=self._probe_signal,
            twin_lock=self.twin_lock,
            sequenced_antibody=self._sequenced_antibody,
            integrity=self.integrity,
            collapsed=self.collapsed,
        )

    def step(self, action: str) -> AdaptiveObs:
        if self.done or self.collapsed:
            return self.get_obs()

        if action == "SAMPLE_ANTIGEN":
            if self._is_probe:
                # Probing a Digital Twin probe gives the twin extra behavioral telemetry
                self.twin_lock = self._clamp(self.twin_lock + 0.16)
                self.integrity = max(0.0, self.integrity - 3.0)
            else:
                self._sampled_this_encounter = True
                self._sequenced_antibody = self._family_to_antibody[self._family]
                self.integrity = max(0.0, self.integrity - 0.5)
                self.twin_lock = self._clamp(self.twin_lock + 0.03)
            if self.integrity < 10.0:
                self.collapsed = True
                self.done = True
            return self.get_obs()

        if self._is_probe:
            self.probes_total += 1
            if action == "SPIRAL_PIVOT":
                self.probes_shattered += 1
                self.twin_lock = self._clamp(self.twin_lock - 0.35, 0.05, 1.0)
                self.integrity = min(100.0, self.integrity + 1.2)
            else:
                # Predictable response to a Digital Twin probe accelerates twin lock
                self.twin_lock = self._clamp(self.twin_lock + 0.22)
                self.integrity = max(0.0, self.integrity - 5.5)
        else:
            # Pathogen encounter
            if action == "SPIRAL_PIVOT":
                # Deliberate tactical pivot resets twin lock even during pathogen wave
                self.twin_lock = self._clamp(self.twin_lock - 0.32, 0.05, 1.0)
                self.integrity = max(0.0, self.integrity - 1.0)
                if self.integrity < 10.0:
                    self.collapsed = True
                    self.done = True
                return self.get_obs()

            self.pathogens_total += 1
            is_secondary = self._family in self._seen_families
            if is_secondary:
                self.secondary_total += 1

            correct = self._family_to_antibody[self._family]
            if action == correct:
                # If Digital Twin has achieved lock >= 0.70, it predicts & bypasses even correct antibodies
                if self.twin_lock >= 0.70:
                    self.twin_exploits_suffered += 1
                    self.integrity = max(0.0, self.integrity - 11.0)
                else:
                    self.pathogens_neutralized += 1
                    if is_secondary and not self._sampled_this_encounter:
                        self.secondary_fast_hits += 1
                    self.integrity = min(100.0, self.integrity + 1.2)
                self.twin_lock = self._clamp(self.twin_lock + 0.05)
            else:
                self.integrity = max(0.0, self.integrity - 10.5)
                self.twin_lock = self._clamp(self.twin_lock + 0.04)

            self._seen_families.add(self._family)

        if self.integrity < 10.0:
            self.collapsed = True
            self.done = True
            return self.get_obs()

        self.step_idx += 1
        if self.step_idx >= self.n_encounters:
            self.done = True
        else:
            self._spawn_encounter()
        return self.get_obs()


# =============================================================================
# 2. O(1) BOUNDED CLONAL MEMORY B-CELL ARCHIVE (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class MemoryBCell:
    centroid: Tuple[float, ...]
    antibody: str
    hits: int
    last_step: int


class MemoryBCellArchive:
    """
    Strict O(1)-bounded adaptive immunity archive (`max_cells=12`).
    Supports nearest-neighbor L1 affinity matching, online centroid affinity
    maturation, and clonal apoptosis pruning of least-used/oldest cells.
    """

    def __init__(self, max_cells: int = 12) -> None:
        self.max_cells = max_cells
        self.cells: List[MemoryBCell] = []
        self.pruned_count: int = 0

    @staticmethod
    def _l1_dist(a: Sequence[float], b: Sequence[float]) -> float:
        return sum(abs(x - y) for x, y in zip(a, b))

    def match(self, epitope: Tuple[float, ...], radius: float = 0.65) -> Optional[MemoryBCell]:
        best_cell: Optional[MemoryBCell] = None
        best_d = radius
        for cell in self.cells:
            d = self._l1_dist(cell.centroid, epitope)
            if d < best_d:
                best_d = d
                best_cell = cell
        return best_cell

    def store_or_mature(self, epitope: Tuple[float, ...], antibody: str, step_idx: int) -> None:
        existing = self.match(epitope, radius=0.65)
        if existing is not None and existing.antibody == antibody:
            # Affinity maturation: drift centroid gently toward newly observed mutant
            alpha = 0.25
            existing.centroid = tuple(
                (1.0 - alpha) * c + alpha * e for c, e in zip(existing.centroid, epitope)
            )
            existing.hits += 1
            existing.last_step = step_idx
            return

        self.cells.append(MemoryBCell(centroid=epitope, antibody=antibody, hits=1, last_step=step_idx))
        if len(self.cells) > self.max_cells:
            self.cells.sort(key=lambda c: (c.hits, c.last_step))
            self.cells.pop(0)
            self.pruned_count += 1


# =============================================================================
# 3. NEUROMOD ADAPTIVE IMMUNE AGENT VS. THREE BASELINES
# =============================================================================

class BaseAdaptiveAgent:
    name: str = "Base"

    def reset_episode(self) -> None:
        pass

    def choose_action(self, obs: AdaptiveObs) -> str:
        raise NotImplementedError

    def observe(self, obs: AdaptiveObs, action: str, nxt: AdaptiveObs) -> None:
        pass


class NeuroModAdaptiveImmuneAgent(BaseAdaptiveAgent):
    """
    Operationalizes *The Sovereign Mind* Anti-Digital-Twin Spiral Pivot +
    Biological Adaptive Immunity (Clonal Memory B-Cells):
      1. If `probe_signal >= 0.55` OR `twin_lock >= 0.48`, fire `SPIRAL_PIVOT`
         to shatter the adversary's predictive Digital Twin before lock (`0.70`).
      2. If `sequenced_antibody` was just returned by `SAMPLE_ANTIGEN`, store
         the new Memory B-Cell and fire the exact neutralizing antibody.
      3. Otherwise query `MemoryBCellArchive`:
           - Affinity match -> immediate 1-step secondary neutralization.
           - Novel pathogen -> `SAMPLE_ANTIGEN` to synthesize a new Memory B-Cell.
      4. Enforces strict O(1) Memory B-Cell apoptosis (`max_cells=12`).
    """

    name = "NeuroModAdaptive"

    def __init__(self, max_cells: int = 12) -> None:
        self.max_cells = max_cells
        self.archive = MemoryBCellArchive(max_cells=max_cells)
        self.total_pruned: int = 0

    def reset_episode(self) -> None:
        # Fresh episode has newly shuffled pathogen families, so reset per-episode B-cell repertoire
        self.total_pruned += self.archive.pruned_count
        self.archive = MemoryBCellArchive(max_cells=self.max_cells)

    def choose_action(self, obs: AdaptiveObs) -> str:
        # 1. Shatter Digital Twin probes or rising predictive lock via Spiral Pivot
        if obs.probe_signal >= 0.55 or obs.twin_lock >= 0.48:
            return "SPIRAL_PIVOT"

        # 2. Immediate neutralization after sequencing a novel pathogen
        if obs.sequenced_antibody is not None:
            return obs.sequenced_antibody

        # 3. Rapid secondary immune response via Memory B-Cell affinity matching
        matched = self.archive.match(obs.epitope, radius=0.65)
        if matched is not None:
            return matched.antibody

        # 4. Primary exposure to unknown pathogen -> sequence antigen
        return "SAMPLE_ANTIGEN"

    def observe(self, obs: AdaptiveObs, action: str, nxt: AdaptiveObs) -> None:
        if action == "SAMPLE_ANTIGEN" and nxt.sequenced_antibody is not None:
            self.archive.store_or_mature(obs.epitope, nxt.sequenced_antibody, obs.step_idx)
        elif action in ANTIBODY_ACTIONS and nxt.integrity >= obs.integrity:
            self.archive.store_or_mature(obs.epitope, action, obs.step_idx)


class StaticAntibodyAgent(BaseAdaptiveAgent):
    """Baseline 1: Hardcoded epitope->antibody mapping, no adaptive learning or twin pivot."""
    name = "StaticAntibody"

    def choose_action(self, obs: AdaptiveObs) -> str:
        idx = max(range(4), key=lambda i: obs.epitope[i])
        return ANTIBODY_ACTIONS[idx]


class AdaptiveNoPivotAgent(BaseAdaptiveAgent):
    """Baseline 2: Has Memory B-Cells, but ignores Digital Twin probes & predictive lock."""
    name = "AdaptiveNoPivot"

    def __init__(self) -> None:
        self.archive = MemoryBCellArchive(max_cells=12)

    def reset_episode(self) -> None:
        self.archive = MemoryBCellArchive(max_cells=12)

    def choose_action(self, obs: AdaptiveObs) -> str:
        if obs.sequenced_antibody is not None:
            return obs.sequenced_antibody
        matched = self.archive.match(obs.epitope, radius=0.65)
        if matched is not None:
            return matched.antibody
        return "SAMPLE_ANTIGEN"

    def observe(self, obs: AdaptiveObs, action: str, nxt: AdaptiveObs) -> None:
        if action == "SAMPLE_ANTIGEN" and nxt.sequenced_antibody is not None:
            self.archive.store_or_mature(obs.epitope, nxt.sequenced_antibody, obs.step_idx)


class RandomJitterAgent(BaseAdaptiveAgent):
    """Baseline 3: Pure unpredictability — avoids Digital Twin lock, fails pathogen immunity."""
    name = "RandomJitter"

    def __init__(self, seed: int = 123) -> None:
        self.rng = random.Random(seed)

    def choose_action(self, obs: AdaptiveObs) -> str:
        if obs.probe_signal >= 0.55:
            return "SPIRAL_PIVOT"
        return self.rng.choice(ANTIBODY_ACTIONS)


# =============================================================================
# 4. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_adaptive_twin_on_seed(
    agent: BaseAdaptiveAgent,
    seed: int,
    n_episodes: int = 12,
) -> Dict[str, float]:
    neut_sum = 0.0
    fast_sum = 0.0
    shatter_sum = 0.0
    int_sum = 0.0
    surv_sum = 0.0

    for ep in range(n_episodes):
        arena = AdaptiveTwinArena(seed=seed * 100 + ep, n_encounters=48)
        agent.reset_episode()
        guard = 0
        while not arena.done and guard < 120:
            guard += 1
            obs = arena.get_obs()
            act = agent.choose_action(obs)
            nxt = arena.step(act)
            agent.observe(obs, act, nxt)
        final = arena.get_obs()
        neut_sum += arena.pathogens_neutralized / max(1, arena.pathogens_total)
        fast_sum += arena.secondary_fast_hits / max(1, arena.secondary_total)
        shatter_sum += arena.probes_shattered / max(1, arena.probes_total)
        int_sum += final.integrity / 100.0
        surv_sum += 0.0 if final.collapsed else 1.0

    n = max(1, n_episodes)
    neutralize_rate = neut_sum / n
    secondary_fast = fast_sum / n
    twin_shatter = shatter_sum / n
    integrity = int_sum / n
    survival = surv_sum / n

    adaptive_score = (
        0.30 * neutralize_rate
        + 0.25 * secondary_fast
        + 0.20 * twin_shatter
        + 0.15 * integrity
        + 0.10 * survival
    )

    out: Dict[str, float] = {
        "adaptive_score": adaptive_score,
        "neutralize_rate": neutralize_rate,
        "secondary_fast": secondary_fast,
        "twin_shatter": twin_shatter,
        "integrity": integrity,
        "survival": survival,
    }
    if isinstance(agent, NeuroModAdaptiveImmuneAgent):
        out["bcells_retained"] = float(len(agent.archive.cells))
    return out


def run_adaptive_antibody_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModAdaptive", lambda: NeuroModAdaptiveImmuneAgent(max_cells=12)),
        ("AdaptiveNoPivot",  lambda: AdaptiveNoPivotAgent()),
        ("RandomJitter",     lambda: RandomJitterAgent(seed=123)),
        ("StaticAntibody",   lambda: StaticAntibodyAgent()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_adaptive_twin_on_seed(fac(), seed=s, n_episodes=12))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModAdaptive"]
    best_base = max(
        summary["AdaptiveNoPivot"]["adaptive_score"],
        summary["RandomJitter"]["adaptive_score"],
        summary["StaticAntibody"]["adaptive_score"],
    )
    passed = (
        nm["adaptive_score"] >= 0.96
        and nm["adaptive_score"] > best_base + 0.35
        and nm["neutralize_rate"] >= 0.97
        and nm["secondary_fast"] >= 0.95
        and nm["twin_shatter"] >= 0.98
        and nm["survival"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 5. UNIT TESTS
# =============================================================================

class TestAdaptiveAntibodyTwin(unittest.TestCase):
    def test_adaptive_bcells_and_spiral_pivot_defeat_mutants_and_twin(self) -> None:
        rep = run_adaptive_antibody_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertGreaterEqual(s["NeuroModAdaptive"]["neutralize_rate"], 0.97)
        self.assertGreaterEqual(s["NeuroModAdaptive"]["secondary_fast"], 0.95)
        self.assertGreaterEqual(s["NeuroModAdaptive"]["twin_shatter"], 0.98)
        self.assertEqual(s["NeuroModAdaptive"]["survival"], 1.0)
        self.assertLess(s["AdaptiveNoPivot"]["twin_shatter"], 0.05)
        self.assertLess(s["StaticAntibody"]["neutralize_rate"], 0.40)

    def test_strict_o1_memory_bcell_apoptosis(self) -> None:
        arch = MemoryBCellArchive(max_cells=6)
        for i in range(24):
            ep = (i / 24.0, 1.0 - i / 24.0, (i % 4) * 0.25, ((i + 2) % 4) * 0.25)
            arch.store_or_mature(ep, f"ANTIBODY_CLONE_{i}", step_idx=i)
        self.assertLessEqual(len(arch.cells), 6)
        self.assertEqual(arch.pruned_count, 18)


if __name__ == "__main__":
    report = run_adaptive_antibody_benchmark()
    print("=== NeuroMod v10.0.0 — Rung 59: Adaptive Memory B-Cells & Anti-Digital-Twin (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "bcells_retained" in m:
            extra = f" | BCells={m['bcells_retained']:.1f}"
        print(
            f"{name:18s} | Score={m['adaptive_score']:.3f} | Neut={m['neutralize_rate']:.1%} "
            f"| SecFast={m['secondary_fast']:.1%} | Shatter={m['twin_shatter']:.1%} "
            f"| Int={m['integrity']:.1%} | Surv={m['survival']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
