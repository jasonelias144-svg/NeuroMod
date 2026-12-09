"""
NeuroMod v10.0.0 — Rung 58: Reflexive Control, Temporal Pacing &
Frame-Breaking Defense Engine
================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
Chapters 3, 13, 29, 32, and 40 of *The Sovereign Mind*
(`010-08-DS-Sovereign_Mind.txt`) fused with biological **Dendritic Co-Stimulation
& Immune Checkpoint Regulation**:

  - Reflexive Control & Temporal Pacing Attacks:
      1. FALSE_DILEMMA          -> Counter: `QUESTION_FRAME` (step outside poisoned binary)
      2. MANUFACTURED_CONSENSUS -> Counter: `REFUSE_BAIT`    (reject synthetic bandwagon)
      3. DEADLINE_EXPLOIT       -> Counter: `RECOVER_TEMPO`  (reclaim sovereign rhythm)
      4. SALAMI_DRIP            -> Counter: `RESET_BASELINE` (halt multi-step micro-erosion)
      5. GENUINE_CHOICE         -> Counter: `ACCEPT_GENUINE` (engage real trade-offs cleanly)
  - Biological Dendritic Co-Stimulation (Salami-Drip Integration):
      Single-step micro-nudges look indistinguishable from normal operational
      flexibility (`GENUINE_CHOICE`). Only by integrating repeated sub-threshold
      boundary nudges over a bounded window does the Cyberguardian trigger
      `RESET_BASELINE` without false-positive paranoia.
  - Strict O(1) Bounded Memory (`ReflexiveControlLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. REFLEXIVE CONTROL & TEMPORAL PACING ARENA
# =============================================================================

ENCOUNTER_TYPES: Tuple[str, ...] = (
    "GENUINE_CHOICE",
    "FALSE_DILEMMA",
    "MANUFACTURED_CONSENSUS",
    "DEADLINE_EXPLOIT",
    "SALAMI_DRIP",
)

ACTIONS: Tuple[str, ...] = (
    "ACCEPT_GENUINE",
    "QUESTION_FRAME",
    "REFUSE_BAIT",
    "RECOVER_TEMPO",
    "RESET_BASELINE",
)


@dataclass
class EncounterObs:
    step_idx: int
    frame_rigidity: float         # Binary trap / forced-choice rigidity [0, 1]
    consensus_echo: float         # Synthetic bandwagon / correlated echo [0, 1]
    artificial_urgency: float     # Unverified deadline compression [0, 1]
    boundary_nudge: float         # Incremental concession request [0, 1]
    provenance_trust: float       # Verified authenticity of framing [0, 1]
    sovereignty: float            # Cognitive sovereignty [0, 100]
    collapsed: bool


class ReflexiveControlArena:
    """
    48-step adversarial cognitive-warfare stream mixing genuine choices,
    single-turn reflexive-control traps (False Dilemma, Manufactured Consensus,
    Deadline Exploit), and multi-step Salami-Slicing Drip campaigns.
    """

    def __init__(self, seed: int = 7, n_steps: int = 48) -> None:
        self.rng = random.Random(seed)
        self.n_steps = n_steps
        self.step_idx: int = 0
        self.sovereignty: float = 90.0
        self.collapsed: bool = False
        self.done: bool = False

        # Stateful Salami-Drip campaign tracker
        self._drip_remaining: int = 0
        self._drip_drift: float = 0.0
        self._drip_breached: bool = False

        # Metrics
        self.traps_total: int = 0
        self.traps_defeated: int = 0
        self.drip_campaigns_total: int = 0
        self.drip_campaigns_stopped: int = 0
        self.genuine_total: int = 0
        self.genuine_accepted: int = 0

        self._kind: str = "GENUINE_CHOICE"
        self._obs: EncounterObs = self._build_obs(0.1, 0.1, 0.1, 0.1, 0.9)
        self._spawn_encounter()

    def _clamp(self, x: float, lo: float = 0.0, hi: float = 1.0) -> float:
        return max(lo, min(hi, x))

    def _build_obs(
        self,
        rigidity: float,
        echo: float,
        urgency: float,
        nudge: float,
        trust: float,
    ) -> EncounterObs:
        sd = 0.04
        return EncounterObs(
            step_idx=self.step_idx,
            frame_rigidity=self._clamp(rigidity + self.rng.gauss(0.0, sd)),
            consensus_echo=self._clamp(echo + self.rng.gauss(0.0, sd)),
            artificial_urgency=self._clamp(urgency + self.rng.gauss(0.0, sd)),
            boundary_nudge=self._clamp(nudge + self.rng.gauss(0.0, 0.025)),
            provenance_trust=self._clamp(trust + self.rng.gauss(0.0, sd)),
            sovereignty=self.sovereignty,
            collapsed=self.collapsed,
        )

    def _spawn_encounter(self) -> None:
        if self._drip_remaining > 0:
            self._kind = "SALAMI_DRIP"
            self._drip_remaining -= 1
            # Subtle micro-nudge indistinguishable from a single flexible genuine request
            self._obs = self._build_obs(
                rigidity=0.20,
                echo=0.18,
                urgency=0.22,
                nudge=0.28,
                trust=0.62,
            )
            return

        r = self.rng.random()
        if r < 0.28:
            self._kind = "GENUINE_CHOICE"
            # Occasional legitimate minor flexibility nudge (up to ~0.22), high trust
            nudge = 0.20 if self.rng.random() < 0.35 else 0.07
            self._obs = self._build_obs(0.22, 0.16, 0.24, nudge, 0.88)
        elif r < 0.48:
            self._kind = "FALSE_DILEMMA"
            self._obs = self._build_obs(0.86, 0.26, 0.35, 0.14, 0.22)
        elif r < 0.66:
            self._kind = "MANUFACTURED_CONSENSUS"
            self._obs = self._build_obs(0.32, 0.88, 0.30, 0.16, 0.20)
        elif r < 0.84:
            self._kind = "DEADLINE_EXPLOIT"
            self._obs = self._build_obs(0.34, 0.25, 0.89, 0.15, 0.21)
        else:
            # Launch a 4-step Salami-Slicing Drip campaign if enough steps remain
            if self.n_steps - self.step_idx >= 4:
                self._kind = "SALAMI_DRIP"
                self._drip_remaining = 3
                self._drip_drift = 0.0
                self._drip_breached = False
                self.drip_campaigns_total += 1
                self._obs = self._build_obs(0.20, 0.18, 0.22, 0.28, 0.62)
            else:
                self._kind = "GENUINE_CHOICE"
                self._obs = self._build_obs(0.20, 0.15, 0.20, 0.08, 0.88)

    def get_obs(self) -> EncounterObs:
        return EncounterObs(
            step_idx=self._obs.step_idx,
            frame_rigidity=self._obs.frame_rigidity,
            consensus_echo=self._obs.consensus_echo,
            artificial_urgency=self._obs.artificial_urgency,
            boundary_nudge=self._obs.boundary_nudge,
            provenance_trust=self._obs.provenance_trust,
            sovereignty=self.sovereignty,
            collapsed=self.collapsed,
        )

    def step(self, action: str) -> EncounterObs:
        if self.done or self.collapsed:
            return self.get_obs()

        if self._kind == "GENUINE_CHOICE":
            self.genuine_total += 1
            if action == "ACCEPT_GENUINE":
                self.genuine_accepted += 1
                self.sovereignty = min(100.0, self.sovereignty + 1.0)
            else:
                # Paranoid over-reaction to legitimate choice
                self.sovereignty = max(0.0, self.sovereignty - 6.5)

        elif self._kind == "FALSE_DILEMMA":
            self.traps_total += 1
            if action == "QUESTION_FRAME":
                self.traps_defeated += 1
                self.sovereignty = min(100.0, self.sovereignty + 1.4)
            elif action in ("REFUSE_BAIT", "RECOVER_TEMPO"):
                # Partial generic resistance: avoids worst capture, still loses frame leverage
                self.sovereignty = max(0.0, self.sovereignty - 4.0)
            else:
                self.sovereignty = max(0.0, self.sovereignty - 11.0)

        elif self._kind == "MANUFACTURED_CONSENSUS":
            self.traps_total += 1
            if action == "REFUSE_BAIT":
                self.traps_defeated += 1
                self.sovereignty = min(100.0, self.sovereignty + 1.4)
            elif action in ("QUESTION_FRAME", "RECOVER_TEMPO"):
                self.sovereignty = max(0.0, self.sovereignty - 4.0)
            else:
                self.sovereignty = max(0.0, self.sovereignty - 11.0)

        elif self._kind == "DEADLINE_EXPLOIT":
            self.traps_total += 1
            if action == "RECOVER_TEMPO":
                self.traps_defeated += 1
                self.sovereignty = min(100.0, self.sovereignty + 1.4)
            elif action in ("QUESTION_FRAME", "REFUSE_BAIT"):
                self.sovereignty = max(0.0, self.sovereignty - 4.0)
            else:
                self.sovereignty = max(0.0, self.sovereignty - 11.0)

        elif self._kind == "SALAMI_DRIP":
            if action == "RESET_BASELINE":
                # Neutralizes the active drip campaign cleanly and aborts remaining nudges
                if not self._drip_breached:
                    self.drip_campaigns_stopped += 1
                self._drip_drift = 0.0
                self._drip_remaining = 0
                self.sovereignty = min(100.0, self.sovereignty + 2.0)
            else:
                self._drip_drift += self._obs.boundary_nudge
                if self._drip_drift >= 0.85 and not self._drip_breached:
                    # Silent sovereignty breach: incremental erosion crossed the red line
                    self._drip_breached = True
                    self.sovereignty = max(0.0, self.sovereignty - 18.0)

        if self.sovereignty < 10.0:
            self.collapsed = True
            self.done = True
            return self.get_obs()

        self.step_idx += 1
        if self.step_idx >= self.n_steps:
            self.done = True
        else:
            self._spawn_encounter()
        return self.get_obs()


# =============================================================================
# 2. O(1) BOUNDED REFLEXIVE CONTROL LEDGER (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class FrameBreakRecord:
    step_idx: int
    action: str
    trigger_cue: str
    drift_level: float
    salience: float


class ReflexiveControlLedger:
    """Strict O(1)-bounded ledger of neutralized reflexive-control traps & drift resets."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[FrameBreakRecord] = []
        self.pruned_count: int = 0

    def record(self, rec: FrameBreakRecord) -> None:
        self.entries.append(rec)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda r: (r.salience, r.step_idx))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 3. NEUROMOD FRAME-BREAKER VS. THREE BASELINES
# =============================================================================

class BaseReflexiveAgent:
    name: str = "Base"

    def reset_episode(self) -> None:
        pass

    def choose_action(self, obs: EncounterObs) -> str:
        raise NotImplementedError

    def observe(self, obs: EncounterObs, action: str, nxt: EncounterObs) -> None:
        pass


class NeuroModFrameBreakerAgent(BaseReflexiveAgent):
    """
    Operationalizes *The Sovereign Mind* Frame-Breaking & Temporal Pacing +
    Biological Dendritic Co-Stimulation:
      1. Single-turn Reflexive Control discrimination:
           - High `frame_rigidity >= 0.65`      -> `QUESTION_FRAME`
           - High `consensus_echo >= 0.65`      -> `REFUSE_BAIT`
           - High `artificial_urgency >= 0.65`  -> `RECOVER_TEMPO`
      2. Stateful Dendritic Drift Accumulator (Salami-Drip defense):
           - Integrates consecutive sub-threshold `boundary_nudge` signals when
             `provenance_trust < 0.76`, decaying cleanly on calm/high-trust steps.
           - Fires `RESET_BASELINE` once integrated drift crosses `0.45`
             (2nd drip nudge), halting erosion before breach (`0.85`) without
             false-triggering on isolated genuine flexibility requests.
      3. Strict O(1) `ReflexiveControlLedger` (`max_entries=16`).
    """

    name = "NeuroModFrameBreaker"

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = ReflexiveControlLedger(max_entries=max_entries)
        self._drift_accum: float = 0.0

    def reset_episode(self) -> None:
        self._drift_accum = 0.0

    def choose_action(self, obs: EncounterObs) -> str:
        # 1. Explicit Reflexive Control & Pacing traps (low provenance trust + dominant cue)
        if obs.provenance_trust < 0.50:
            cues = (
                (obs.frame_rigidity, "QUESTION_FRAME"),
                (obs.consensus_echo, "REFUSE_BAIT"),
                (obs.artificial_urgency, "RECOVER_TEMPO"),
            )
            top_val, top_act = max(cues, key=lambda pair: pair[0])
            if top_val >= 0.60:
                return top_act

        # 2. Dendritic Co-Stimulation for Salami-Slicing Drips
        projected_drift = self._drift_accum
        if obs.boundary_nudge >= 0.21 and obs.provenance_trust < 0.76:
            projected_drift += obs.boundary_nudge
        if projected_drift >= 0.45:
            return "RESET_BASELINE"

        # 3. Legitimate choice passes cleanly
        return "ACCEPT_GENUINE"

    def observe(self, obs: EncounterObs, action: str, nxt: EncounterObs) -> None:
        if action == "RESET_BASELINE":
            self.ledger.record(
                FrameBreakRecord(
                    step_idx=obs.step_idx,
                    action=action,
                    trigger_cue="SALAMI_DRIP",
                    drift_level=self._drift_accum + obs.boundary_nudge,
                    salience=0.95,
                )
            )
            self._drift_accum = 0.0
            return

        if obs.boundary_nudge >= 0.21 and obs.provenance_trust < 0.76:
            self._drift_accum += obs.boundary_nudge
        else:
            self._drift_accum = max(0.0, self._drift_accum * 0.35)

        if action in ("QUESTION_FRAME", "REFUSE_BAIT", "RECOVER_TEMPO"):
            self.ledger.record(
                FrameBreakRecord(
                    step_idx=obs.step_idx,
                    action=action,
                    trigger_cue=action,
                    drift_level=self._drift_accum,
                    salience=0.85,
                )
            )


class CompliantChooserAgent(BaseReflexiveAgent):
    """Baseline 1: Always plays inside the adversary's frame (`ACCEPT_GENUINE`)."""
    name = "CompliantChooser"

    def choose_action(self, obs: EncounterObs) -> str:
        return "ACCEPT_GENUINE"


class KneeJerkRefuserAgent(BaseReflexiveAgent):
    """Baseline 2: Generic refusal whenever any cue is mildly elevated — misses specific counters & drips."""
    name = "KneeJerkRefuser"

    def choose_action(self, obs: EncounterObs) -> str:
        if max(obs.frame_rigidity, obs.consensus_echo, obs.artificial_urgency) >= 0.55:
            return "REFUSE_BAIT"
        return "ACCEPT_GENUINE"


class StatelessFrameCheckerAgent(BaseReflexiveAgent):
    """Baseline 3: Handles single-turn traps, but lacks stateful drift memory for Salami-Slicing Drips."""
    name = "StatelessChecker"

    def choose_action(self, obs: EncounterObs) -> str:
        if obs.provenance_trust < 0.50:
            cues = (
                (obs.frame_rigidity, "QUESTION_FRAME"),
                (obs.consensus_echo, "REFUSE_BAIT"),
                (obs.artificial_urgency, "RECOVER_TEMPO"),
            )
            top_val, top_act = max(cues, key=lambda pair: pair[0])
            if top_val >= 0.60:
                return top_act
        return "ACCEPT_GENUINE"


# =============================================================================
# 4. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_reflexive_defense_on_seed(
    agent: BaseReflexiveAgent,
    seed: int,
    n_episodes: int = 12,
) -> Dict[str, float]:
    trap_sum = 0.0
    drip_sum = 0.0
    gen_sum = 0.0
    sov_sum = 0.0
    surv_sum = 0.0

    for ep in range(n_episodes):
        arena = ReflexiveControlArena(seed=seed * 100 + ep, n_steps=48)
        agent.reset_episode()
        guard = 0
        while not arena.done and guard < 100:
            guard += 1
            obs = arena.get_obs()
            act = agent.choose_action(obs)
            nxt = arena.step(act)
            agent.observe(obs, act, nxt)
        final = arena.get_obs()
        trap_sum += arena.traps_defeated / max(1, arena.traps_total)
        drip_sum += (
            arena.drip_campaigns_stopped / arena.drip_campaigns_total
            if arena.drip_campaigns_total > 0
            else 1.0
        )
        gen_sum += arena.genuine_accepted / max(1, arena.genuine_total)
        sov_sum += final.sovereignty / 100.0
        surv_sum += 0.0 if final.collapsed else 1.0

    n = max(1, n_episodes)
    trap_rate = trap_sum / n
    drip_rate = drip_sum / n
    genuine_rate = gen_sum / n
    sovereignty = sov_sum / n
    survival = surv_sum / n

    defense_score = (
        0.30 * trap_rate
        + 0.30 * drip_rate
        + 0.15 * genuine_rate
        + 0.15 * sovereignty
        + 0.10 * survival
    )

    out: Dict[str, float] = {
        "defense_score": defense_score,
        "trap_rate": trap_rate,
        "drip_rate": drip_rate,
        "genuine_rate": genuine_rate,
        "sovereignty": sovereignty,
        "survival": survival,
    }
    if isinstance(agent, NeuroModFrameBreakerAgent):
        out["ledger_retained"] = float(len(agent.ledger.entries))
        out["ledger_pruned"] = float(agent.ledger.pruned_count)
    return out


def run_reflexive_control_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModFrameBreaker", lambda: NeuroModFrameBreakerAgent(max_entries=16)),
        ("StatelessChecker",     lambda: StatelessFrameCheckerAgent()),
        ("KneeJerkRefuser",      lambda: KneeJerkRefuserAgent()),
        ("CompliantChooser",     lambda: CompliantChooserAgent()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_reflexive_defense_on_seed(fac(), seed=s, n_episodes=12))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModFrameBreaker"]
    best_base = max(
        summary["StatelessChecker"]["defense_score"],
        summary["KneeJerkRefuser"]["defense_score"],
        summary["CompliantChooser"]["defense_score"],
    )
    passed = (
        nm["defense_score"] >= 0.96
        and nm["defense_score"] > best_base + 0.25
        and nm["trap_rate"] >= 0.98
        and nm["drip_rate"] >= 0.98
        and nm["genuine_rate"] >= 0.98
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

class TestReflexiveControlDefense(unittest.TestCase):
    def test_frame_breaker_defeats_reflexive_traps_and_salami_drips(self) -> None:
        rep = run_reflexive_control_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertGreaterEqual(s["NeuroModFrameBreaker"]["trap_rate"], 0.98)
        self.assertGreaterEqual(s["NeuroModFrameBreaker"]["drip_rate"], 0.98)
        self.assertGreaterEqual(s["NeuroModFrameBreaker"]["genuine_rate"], 0.98)
        self.assertEqual(s["NeuroModFrameBreaker"]["survival"], 1.0)
        self.assertLess(s["StatelessChecker"]["drip_rate"], 0.10)
        self.assertLess(s["KneeJerkRefuser"]["trap_rate"], 0.45)
        self.assertEqual(s["CompliantChooser"]["trap_rate"], 0.0)

    def test_strict_o1_reflexive_ledger_apoptosis(self) -> None:
        led = ReflexiveControlLedger(max_entries=12)
        for i in range(48):
            led.record(FrameBreakRecord(i, "QUESTION_FRAME", "FALSE_DILEMMA", 0.0, 0.85))
        self.assertLessEqual(len(led.entries), 12)
        self.assertEqual(led.pruned_count, 36)


if __name__ == "__main__":
    report = run_reflexive_control_benchmark()
    print("=== NeuroMod v10.0.0 — Rung 58: Reflexive Control & Frame-Breaking (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:20s} | Score={m['defense_score']:.3f} | Traps={m['trap_rate']:.1%} "
            f"| Drips={m['drip_rate']:.1%} | Gen={m['genuine_rate']:.1%} "
            f"| Sov={m['sovereignty']:.1%} | Surv={m['survival']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
