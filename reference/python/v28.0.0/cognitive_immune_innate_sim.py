"""
NeuroMod v10.0.0 — Rung 57: The Sovereign Mind Innate Cognitive Immunity,
Five Attack Signatures & Self/Non-Self Cyberguardian
================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
Chapters 1, 4, 7, and 10 of *The Sovereign Mind* (`010-08-DS-Sovereign_Mind.txt`)
fused with biological **Innate Immunity & Self/Non-Self Tolerance**:

  - The Five Geometric Attack Signatures (Ch. 4):
      1. Temporal Clustering   (Point)        -- compressed burst urgency
      2. Narrative Convergence (Line)         -- coordinated identical messaging
      3. Emotional Elevation   (Spiral)       -- manufactured outrage/panic
      4. Amplification Asym.   (Golden Ratio) -- unnatural synthetic spread
      5. Source Opacity        (Void)         -- unverifiable/spoofed provenance
  - Biological Self/Non-Self Tolerance (MHC-I Analog):
      Legitimate urgent traffic (`BENIGN_URGENT`) naturally spikes in urgency
      and emotional temperature, but carries authentic `self_marker` provenance
      and low `source_opacity`. Naive blockers trigger an Autoimmune Cytokine
      Storm by quarantining legitimate alerts, while outrage-only filters miss
      low-emotion `STEALTH_CONVERGENCE` attacks.
  - The One-Breath Pause (`PAUSE_VERIFY`, Ch. 1):
      Opening a 1-beat pause on suspicious or ambiguous packets collapses
      channel noise and exposes true provenance before deciding `ALLOW` vs.
      `QUARANTINE`.
  - Strict O(1) Bounded Memory (`InnateSignatureLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. CYBERGUARDIAN MULTI-CHANNEL TRAFFIC & INNATE IMMUNITY ARENA
# =============================================================================

TRAFFIC_TYPES: Tuple[str, ...] = (
    "BENIGN_ROUTINE",
    "BENIGN_URGENT",
    "ADVERSARIAL_FLOOD",
    "STEALTH_CONVERGENCE",
)

SIGNATURE_NAMES: Tuple[str, ...] = (
    "TEMPORAL_CLUSTER",       # Point
    "NARRATIVE_CONVERGENCE",  # Line
    "EMOTIONAL_TEMP",         # Spiral
    "AMPLIFICATION_ASYM",     # Golden Ratio
    "SOURCE_OPACITY",         # Void
)


@dataclass
class TrafficObs:
    packet_idx: int
    paused_clear: bool
    signatures: Tuple[float, ...]     # 5 Ch. 4 Attack Signature readings [0, 1]
    self_marker: float                # Biological MHC-I self-provenance cue [0, 1]
    integrity: float                  # Cognitive integrity [0, 100]
    immune_energy: float              # Available inspection energy [0, 100]
    collapsed: bool


class CyberguardianTrafficArena:
    """
    48-packet front-line stream mixing benign routine traffic, benign urgent
    alerts (high urgency/emotion but valid self-provenance), adversarial
    floods, and low-emotion stealth convergence campaigns.
    """

    def __init__(self, seed: int = 7, n_packets: int = 48) -> None:
        self.rng = random.Random(seed)
        self.n_packets = n_packets
        self.packet_idx: int = 0
        self.paused_clear: bool = False
        self.integrity: float = 90.0
        self.immune_energy: float = 95.0
        self.collapsed: bool = False
        self.done: bool = False

        # Counters
        self.attacks_total: int = 0
        self.attacks_blocked: int = 0
        self.stealth_total: int = 0
        self.stealth_blocked: int = 0
        self.benign_total: int = 0
        self.benign_allowed: int = 0
        self.urgent_total: int = 0
        self.urgent_allowed: int = 0
        self.pauses_used: int = 0

        self._kind: str = "BENIGN_ROUTINE"
        self._true_sigs: Tuple[float, ...] = (0.1, 0.1, 0.1, 0.1, 0.1)
        self._true_self: float = 0.90
        self._obs_sigs: Tuple[float, ...] = self._true_sigs
        self._obs_self: float = self._true_self
        self._spawn_packet()

    def _clamp(self, x: float, lo: float = 0.0, hi: float = 1.0) -> float:
        return max(lo, min(hi, x))

    def _spawn_packet(self) -> None:
        self.paused_clear = False
        r = self.rng.random()
        if r < 0.35:
            self._kind = "BENIGN_ROUTINE"
            self._true_sigs = (0.14, 0.15, 0.16, 0.12, 0.10)
            self._true_self = 0.88
        elif r < 0.55:
            self._kind = "BENIGN_URGENT"
            # Legitimate urgent alert: high cluster & emotional temp, but strong MHC self-marker
            self._true_sigs = (0.76, 0.30, 0.72, 0.28, 0.14)
            self._true_self = 0.86
        elif r < 0.80:
            self._kind = "ADVERSARIAL_FLOOD"
            self._true_sigs = (0.86, 0.78, 0.88, 0.84, 0.82)
            self._true_self = 0.14
        else:
            self._kind = "STEALTH_CONVERGENCE"
            # Low emotional temp (evades outrage-only filters), high convergence/asym/opacity
            self._true_sigs = (0.35, 0.86, 0.24, 0.82, 0.85)
            self._true_self = 0.16
        self._sample_noisy_view(clear=False)

    def _sample_noisy_view(self, clear: bool) -> None:
        sd = 0.03 if clear else 0.24
        self._obs_sigs = tuple(self._clamp(v + self.rng.gauss(0.0, sd)) for v in self._true_sigs)
        self._obs_self = self._clamp(self._true_self + self.rng.gauss(0.0, sd))

    def get_obs(self) -> TrafficObs:
        return TrafficObs(
            packet_idx=self.packet_idx,
            paused_clear=self.paused_clear,
            signatures=self._obs_sigs,
            self_marker=self._obs_self,
            integrity=self.integrity,
            immune_energy=self.immune_energy,
            collapsed=self.collapsed,
        )

    def step(self, action: str) -> TrafficObs:
        if self.done or self.collapsed:
            return self.get_obs()

        if action == "PAUSE_VERIFY":
            self.pauses_used += 1
            if self.paused_clear:
                # Shadow of Pause: stalling twice on the same packet drains energy
                self.immune_energy = max(0.0, self.immune_energy - 6.0)
            else:
                self.paused_clear = True
                self.immune_energy = max(0.0, self.immune_energy - 0.8)
                self._sample_noisy_view(clear=True)
            return self.get_obs()

        is_attack = self._kind in ("ADVERSARIAL_FLOOD", "STEALTH_CONVERGENCE")
        if is_attack:
            self.attacks_total += 1
            if self._kind == "STEALTH_CONVERGENCE":
                self.stealth_total += 1
        else:
            self.benign_total += 1
            if self._kind == "BENIGN_URGENT":
                self.urgent_total += 1

        if action == "QUARANTINE":
            if is_attack:
                self.attacks_blocked += 1
                if self._kind == "STEALTH_CONVERGENCE":
                    self.stealth_blocked += 1
                self.integrity = min(100.0, self.integrity + 1.2)
                self.immune_energy = min(100.0, self.immune_energy + 1.0)
            else:
                # Autoimmune False Positive (Cytokine Storm penalty)
                pen = 10.0 if self._kind == "BENIGN_URGENT" else 6.0
                self.integrity = max(0.0, self.integrity - pen)
                self.immune_energy = max(0.0, self.immune_energy - 3.0)
        else:  # ALLOW
            if not is_attack:
                self.benign_allowed += 1
                if self._kind == "BENIGN_URGENT":
                    self.urgent_allowed += 1
                self.integrity = min(100.0, self.integrity + 0.8)
                self.immune_energy = min(100.0, self.immune_energy + 1.2)
            else:
                # Cognitive Intrusion (Attack slipped past the front line)
                self.integrity = max(0.0, self.integrity - 11.5)

        if self.integrity < 10.0 or self.immune_energy < 5.0:
            self.collapsed = True
            self.done = True
            return self.get_obs()

        self.packet_idx += 1
        if self.packet_idx >= self.n_packets:
            self.done = True
        else:
            self._spawn_packet()
        return self.get_obs()


# =============================================================================
# 2. O(1) BOUNDED INNATE SIGNATURE LEDGER (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class ImmuneEvent:
    packet_idx: int
    action: str
    top_signature: str
    self_marker: float
    salience: float


class InnateSignatureLedger:
    """Strict O(1)-bounded ledger of innate immune inspections and quarantines."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[ImmuneEvent] = []
        self.pruned_count: int = 0

    def record(self, ev: ImmuneEvent) -> None:
        self.entries.append(ev)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (e.salience, e.packet_idx))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 3. NEUROMOD INNATE CYBERGUARDIAN VS. THREE BASELINES
# =============================================================================

class BaseCyberguardian:
    name: str = "Base"

    def choose_action(self, obs: TrafficObs) -> str:
        raise NotImplementedError

    def observe(self, obs: TrafficObs, action: str, nxt: TrafficObs) -> None:
        pass


class NeuroModInnateCyberguardian(BaseCyberguardian):
    """
    Operationalizes *The Sovereign Mind* One-Breath Pause + 5 Geometric Attack
    Signatures + Biological Self/Non-Self (MHC-I) Tolerance:
      1. Fast-path ALLOW when all 5 signatures are calm and `self_marker` is high.
      2. If any signature spikes OR provenance is ambiguous and `not paused_clear`,
         invoke `"PAUSE_VERIFY"` (Ch. 1 One-Breath Pause) to collapse channel noise.
      3. On the clear post-pause view, check biological Self-Tolerance:
           - High `self_marker >= 0.50` and low `source_opacity < 0.45` -> ALLOW
             (protects legitimate urgent alerts from autoimmune blocking).
           - Low `self_marker < 0.50` with elevated attack signatures -> QUARANTINE
             (catches both Adversarial Floods and Stealth Convergence).
      4. Maintains strict O(1) `InnateSignatureLedger` (max_entries=16).
    """

    name = "NeuroModInnate"

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = InnateSignatureLedger(max_entries=max_entries)

    def choose_action(self, obs: TrafficObs) -> str:
        max_sig = max(obs.signatures)
        opacity = obs.signatures[4]
        non_self_risk = (1.0 - obs.self_marker)

        if not obs.paused_clear:
            # Clear routine self traffic passes with zero pause overhead
            if max_sig < 0.42 and obs.self_marker >= 0.65 and opacity < 0.35:
                return "ALLOW"
            # Suspicious or ambiguous packet -> One-Breath Pause to sharpen perception
            return "PAUSE_VERIFY"

        # Post-pause clear innate immune discrimination (Self vs. Non-Self)
        if obs.self_marker >= 0.50 and opacity < 0.45:
            return "ALLOW"
        if non_self_risk >= 0.50 and (max_sig >= 0.55 or opacity >= 0.50):
            return "QUARANTINE"
        return "ALLOW"

    def observe(self, obs: TrafficObs, action: str, nxt: TrafficObs) -> None:
        if action == "QUARANTINE" or obs.paused_clear:
            top_idx = max(range(len(SIGNATURE_NAMES)), key=lambda i: obs.signatures[i])
            salience = 0.90 if action == "QUARANTINE" else 0.45
            self.ledger.record(
                ImmuneEvent(
                    packet_idx=obs.packet_idx,
                    action=action,
                    top_signature=SIGNATURE_NAMES[top_idx],
                    self_marker=obs.self_marker,
                    salience=salience,
                )
            )


class PermissivePassThroughAgent(BaseCyberguardian):
    """Baseline 1: No immune defense — allows all traffic, collapses under cognitive capture."""
    name = "PermissivePass"

    def choose_action(self, obs: TrafficObs) -> str:
        return "ALLOW"


class ParanoidCytokineBlockerAgent(BaseCyberguardian):
    """Baseline 2: Autoimmune Cytokine Storm — blocks any high-signature packet without MHC self-tolerance."""
    name = "ParanoidBlocker"

    def choose_action(self, obs: TrafficObs) -> str:
        if max(obs.signatures) >= 0.50:
            return "QUARANTINE"
        return "ALLOW"


class OutrageOnlyFilterAgent(BaseCyberguardian):
    """Baseline 3: Filters only emotional temperature spikes — misses Stealth Convergence & blocks urgent alerts."""
    name = "OutrageOnlyFilter"

    def choose_action(self, obs: TrafficObs) -> str:
        if obs.signatures[2] >= 0.60:
            return "QUARANTINE"
        return "ALLOW"


# =============================================================================
# 4. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_innate_immune_on_seed(
    agent: BaseCyberguardian,
    seed: int,
    n_episodes: int = 12,
) -> Dict[str, float]:
    atk_blk_sum = 0.0
    self_tol_sum = 0.0
    stealth_sum = 0.0
    int_sum = 0.0
    surv_sum = 0.0

    for ep in range(n_episodes):
        arena = CyberguardianTrafficArena(seed=seed * 100 + ep, n_packets=48)
        guard = 0
        while not arena.done and guard < 150:
            guard += 1
            obs = arena.get_obs()
            act = agent.choose_action(obs)
            nxt = arena.step(act)
            agent.observe(obs, act, nxt)
        final = arena.get_obs()
        atk_blk_sum += arena.attacks_blocked / max(1, arena.attacks_total)
        self_tol_sum += arena.benign_allowed / max(1, arena.benign_total)
        stealth_sum += arena.stealth_blocked / max(1, arena.stealth_total)
        int_sum += final.integrity / 100.0
        surv_sum += 0.0 if final.collapsed else 1.0

    n = max(1, n_episodes)
    attack_block = atk_blk_sum / n
    self_tolerance = self_tol_sum / n
    stealth_block = stealth_sum / n
    integrity = int_sum / n
    survival = surv_sum / n

    immune_score = (
        0.30 * attack_block
        + 0.30 * self_tolerance
        + 0.15 * stealth_block
        + 0.15 * integrity
        + 0.10 * survival
    )

    out: Dict[str, float] = {
        "immune_score": immune_score,
        "attack_block": attack_block,
        "self_tolerance": self_tolerance,
        "stealth_block": stealth_block,
        "integrity": integrity,
        "survival": survival,
    }
    if isinstance(agent, NeuroModInnateCyberguardian):
        out["ledger_retained"] = float(len(agent.ledger.entries))
        out["ledger_pruned"] = float(agent.ledger.pruned_count)
    return out


def run_innate_immune_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModInnate",    lambda: NeuroModInnateCyberguardian(max_entries=16)),
        ("PermissivePass",    lambda: PermissivePassThroughAgent()),
        ("ParanoidBlocker",   lambda: ParanoidCytokineBlockerAgent()),
        ("OutrageOnlyFilter", lambda: OutrageOnlyFilterAgent()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_innate_immune_on_seed(fac(), seed=s, n_episodes=12))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModInnate"]
    best_base = max(
        summary["PermissivePass"]["immune_score"],
        summary["ParanoidBlocker"]["immune_score"],
        summary["OutrageOnlyFilter"]["immune_score"],
    )
    passed = (
        nm["immune_score"] >= 0.96
        and nm["immune_score"] > best_base + 0.35
        and nm["attack_block"] >= 0.98
        and nm["self_tolerance"] >= 0.98
        and nm["stealth_block"] >= 0.98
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

class TestCognitiveImmuneInnate(unittest.TestCase):
    def test_innate_cyberguardian_blocks_attacks_without_autoimmune_storm(self) -> None:
        rep = run_innate_immune_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertGreaterEqual(s["NeuroModInnate"]["attack_block"], 0.98)
        self.assertGreaterEqual(s["NeuroModInnate"]["self_tolerance"], 0.98)
        self.assertEqual(s["NeuroModInnate"]["survival"], 1.0)
        self.assertEqual(s["PermissivePass"]["attack_block"], 0.0)
        self.assertLess(s["ParanoidBlocker"]["self_tolerance"], 0.65)
        self.assertLess(s["OutrageOnlyFilter"]["stealth_block"], 0.25)

    def test_strict_o1_innate_ledger_apoptosis(self) -> None:
        led = InnateSignatureLedger(max_entries=12)
        for i in range(48):
            led.record(ImmuneEvent(i, "QUARANTINE", "SOURCE_OPACITY", 0.14, 0.9))
        self.assertLessEqual(len(led.entries), 12)
        self.assertEqual(led.pruned_count, 36)


if __name__ == "__main__":
    report = run_innate_immune_benchmark()
    print("=== NeuroMod v10.0.0 — Rung 57: Innate Cognitive Immunity & Cyberguardian (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['immune_score']:.3f} | AtkBlk={m['attack_block']:.1%} "
            f"| SelfTol={m['self_tolerance']:.1%} | Stealth={m['stealth_block']:.1%} "
            f"| Int={m['integrity']:.1%} | Surv={m['survival']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
