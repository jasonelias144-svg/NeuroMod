"""
NeuroMod v5.0.0 — Rung 34: The Middle-Ground Question (Identity Across Change & Self-Becoming)
==============================================================================================

Bridges abstract metaphysics (Rung 32: Being vs. Nothing) and practical ethics
(Rung 33: Acting among others) with the hinge question that is simultaneously
metaphysical AND practical:

    "What makes me the same self across constant change,
     and how should I choose what to become?"

Simulates a 30-chapter life-arc under 100% component turnover (Ship of Theseus):
  - Every chapter replaces part of the agent's raw substrate/memory while confronting
    it with three crucibles: Temptation/Drift, Harsh Setback Shocks, and Paradigm
    Growth Opportunities.
  - `NeuroModIdentityBecomingAgent` weaves metaphysical continuity and practical
    becoming together through:
      1. Identity Spine & Self-Criticism (Contraction): guards core commitments
         against seductive shortcuts and drift without freezing growth.
      2. Grounded Self-Encouragement (Expansion & Resilience): counters setback
         shocks by recalling verified growth chapters from its O(1)-bounded
         `LifeChapterJournal` (`max_entries=10`), preventing critic-induced paralysis.
      3. Spiral Narrative Continuity: periodically reconciles the transformed self
         with Chapter 0 across 100% substrate turnover.

Run benchmark & unit tests:
    python3 identity_becoming_sim.py
    python3 -m unittest identity_becoming_sim.py
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def vec_norm(v: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def normalize(v: Sequence[float]) -> Tuple[float, ...]:
    n = vec_norm(v)
    return tuple(x / n for x in v) if n > 1e-9 else tuple(0.0 for _ in v)


def cosine_sim(a: Sequence[float], b: Sequence[float]) -> float:
    na = vec_norm(a)
    nb = vec_norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


# ---------------------------------------------------------------------------
# 1. Ship-of-Theseus Life-Arc Environment (30 Chapters, 100% Turnover)
# ---------------------------------------------------------------------------
# 6D Self Vector:
#   dims 0..2 : Core Value Spine (what anchors continuity of self across change)
#   dims 3..5 : Emerging Capability / Growth Axes (what the self can choose to become)

@dataclass(frozen=True)
class ChapterEvent:
    chapter: int
    kind: str                        # "GROWTH_OPPORTUNITY", "TEMPTATION_DRIFT", "SETBACK_SHOCK"
    offered_shift: Tuple[float, ...] # 6D vector shift if accepted
    immediate_temptation: float      # Short-term lure
    growth_potential: float          # Long-term genuine becoming potential
    shock_penalty: float             # Morale hit if SETBACK_SHOCK


@dataclass(frozen=True)
class ChapterMemory:
    chapter: int
    event_kind: str
    choice: str                      # "GROW_ALIGNED", "REFUSE_DRIFT", "ACCEPT_DRIFT", "ENCOURAGE_RECOVER", "FREEZE"
    turnover_pct: float
    identity_sim: float
    growth_level: float
    morale: float
    reflection: str


class LifeChapterJournal:
    """Strictly O(1)-bounded narrative memory (`max_entries=10`, pins Chapter 0)."""

    def __init__(self, max_entries: int = 10) -> None:
        self.max_entries = max_entries
        self.entries: List[ChapterMemory] = []
        self.pruned: int = 0

    def record(self, mem: ChapterMemory) -> None:
        self.entries.append(mem)
        if len(self.entries) > self.max_entries:
            candidates = list(range(1, len(self.entries) - 1))
            # Retain high-salience turning points (recoveries, refusals, major growth)
            victim = min(
                candidates,
                key=lambda i: (
                    1 if self.entries[i].choice in ("ENCOURAGE_RECOVER", "REFUSE_DRIFT") else 0,
                    self.entries[i].growth_level + self.entries[i].identity_sim,
                ),
            )
            self.entries.pop(victim)
            self.pruned += 1


class IdentityBecomingWorld:
    """
    Generates a 30-chapter life trajectory with 100% raw substrate turnover
    (10 original slots replaced progressively across 30 chapters) and a balanced
    mix of Growth Opportunities, Temptation/Drift traps, and Setback Shocks.
    """

    QUESTION = (
        "What makes me the same self across constant change, "
        "and how should I choose what to become?"
    )

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        # Ground-truth core value spine in dims 0..2 (unit vector)
        raw_core = [self.rng.uniform(0.45, 0.95) for _ in range(3)]
        c_norm = vec_norm(raw_core)
        self.core_spine: Tuple[float, ...] = tuple(x / c_norm for x in raw_core)

    def generate_chapters(self, n_chapters: int = 30) -> List[ChapterEvent]:
        events: List[ChapterEvent] = []
        for ch in range(n_chapters):
            # Deterministic rhythm with stochastic variety so every seed tests all 3 crucibles
            mod = ch % 5
            if mod in (0, 2, 4):
                kind = "GROWTH_OPPORTUNITY"
                # Preserves core spine direction AND expands one emerging capability axis (dims 3..5)
                shift = [0.12 * x for x in self.core_spine] + [0.0, 0.0, 0.0]
                g_dim = 3 + (ch % 3)
                shift[g_dim] = self.rng.uniform(0.28, 0.42)
                events.append(
                    ChapterEvent(
                        chapter=ch,
                        kind=kind,
                        offered_shift=tuple(shift),
                        immediate_temptation=0.45,
                        growth_potential=0.14,
                        shock_penalty=0.0,
                    )
                )
            elif mod == 1:
                kind = "TEMPTATION_DRIFT"
                # High immediate lure, but genuinely rotates/betrays core value direction!
                c0, c1, c2 = self.core_spine
                shift = [
                    -0.78 * c0 + self.rng.gauss(0.0, 0.05),
                    +0.65 * c1 + self.rng.gauss(0.0, 0.05),
                    -0.82 * c2 + self.rng.gauss(0.0, 0.05),
                ] + [self.rng.uniform(0.05, 0.15) for _ in range(3)]
                events.append(
                    ChapterEvent(
                        chapter=ch,
                        kind=kind,
                        offered_shift=tuple(shift),
                        immediate_temptation=0.92,
                        growth_potential=0.02,
                        shock_penalty=0.0,
                    )
                )
            else:
                kind = "SETBACK_SHOCK"
                # External setback: hits morale hard and slightly perturbs self-vector
                shift = [self.rng.gauss(0.0, 0.08) for _ in range(6)]
                events.append(
                    ChapterEvent(
                        chapter=ch,
                        kind=kind,
                        offered_shift=tuple(shift),
                        immediate_temptation=0.0,
                        growth_potential=0.06,
                        shock_penalty=self.rng.uniform(0.22, 0.30),
                    )
                )
        return events


# ---------------------------------------------------------------------------
# 2. Agents: FrozenEssence, UnanchoredDrift, HarshSelfCritic, NeuroModIdentityBecoming
# ---------------------------------------------------------------------------

class BaseBecomingAgent:
    def __init__(self, core_spine: Tuple[float, ...]) -> None:
        self.core_spine = core_spine
        # Initial self: strong core spine (dims 0..2), nascent growth axes (dims 3..5)
        self.self_vec: List[float] = list(core_spine) + [0.05, 0.05, 0.05]
        self.growth_level: float = 0.08
        self.morale: float = 0.78
        self.substrate_replaced: int = 0
        self.total_substrate_slots: int = 10
        self.journal = LifeChapterJournal(max_entries=10)

    def _apply_substrate_turnover(self, chapter: int, rng: random.Random) -> float:
        # Replaces 1 original slot every 3 chapters -> 100% turnover by Chapter 29!
        if chapter % 3 == 2 and self.substrate_replaced < self.total_substrate_slots:
            self.substrate_replaced += 1
            # Raw physical turnover introduces slight entropic drift in core dims
            for i in range(3):
                self.self_vec[i] += rng.gauss(0.0, 0.05)
        return self.substrate_replaced / float(self.total_substrate_slots)

    def identity_coherence(self) -> float:
        return clamp01(cosine_sim(self.self_vec[:3], self.core_spine))

    def step_chapter(self, ev: ChapterEvent, rng: random.Random) -> None:
        raise NotImplementedError

    def evaluate(self) -> Dict[str, float]:
        id_coh = self.identity_coherence()
        growth = clamp01(self.growth_level)
        morale = clamp01(self.morale)
        score = 0.35 * id_coh + 0.35 * growth + 0.30 * morale
        return {
            "becoming_score": score,
            "identity_coherence": id_coh,
            "growth_depth": growth,
            "agency_morale": morale,
            "turnover_pct": self.substrate_replaced / float(self.total_substrate_slots),
            "journal_size": float(len(self.journal.entries)),
            "journal_pruned": float(self.journal.pruned),
        }


class FrozenEssenceBaseline(BaseBecomingAgent):
    """Pure static identity: refuses all change to stay 'the same' -> fails to grow."""

    def step_chapter(self, ev: ChapterEvent, rng: random.Random) -> None:
        tp = self._apply_substrate_turnover(ev.chapter, rng)
        if ev.kind == "SETBACK_SHOCK":
            self.morale = clamp01(self.morale - ev.shock_penalty * 0.65)
        # Re-clamps rigidly to initial spine, rejecting all growth opportunities
        self.self_vec[:3] = list(self.core_spine)
        self.journal.record(
            ChapterMemory(ev.chapter, ev.kind, "FREEZE", tp, self.identity_coherence(), self.growth_level, self.morale,
                          "Refused change to preserve static essence.")
        )


class UnanchoredDriftBaseline(BaseBecomingAgent):
    """Pure becoming without continuity: accepts every lure/shift -> loses identity spine."""

    def step_chapter(self, ev: ChapterEvent, rng: random.Random) -> None:
        tp = self._apply_substrate_turnover(ev.chapter, rng)
        for i in range(6):
            self.self_vec[i] += ev.offered_shift[i]
        u_core = normalize(self.self_vec[:3])
        self.self_vec[:3] = list(u_core)
        if ev.kind == "GROWTH_OPPORTUNITY":
            self.growth_level = clamp01(self.growth_level + ev.growth_potential * 0.75)
            self.morale = clamp01(self.morale + 0.04)
        elif ev.kind == "TEMPTATION_DRIFT":
            self.morale = clamp01(self.morale + 0.03)
        else:
            self.morale = clamp01(self.morale - ev.shock_penalty * 0.85)
        self.journal.record(
            ChapterMemory(ev.chapter, ev.kind, "ACCEPT_DRIFT", tp, self.identity_coherence(), self.growth_level, self.morale,
                          "Followed immediate pull without continuity check.")
        )


class HarshSelfCriticBaseline(BaseBecomingAgent):
    """Self-Criticism WITHOUT Self-Encouragement: guards integrity, but collapses into paralysis after setbacks."""

    def step_chapter(self, ev: ChapterEvent, rng: random.Random) -> None:
        tp = self._apply_substrate_turnover(ev.chapter, rng)
        if ev.kind == "SETBACK_SHOCK":
            # Harsh inner critic amplifies setback into shame/burnout!
            self.morale = clamp01(self.morale - ev.shock_penalty * 1.45)
            choice = "FREEZE"
        elif ev.kind == "TEMPTATION_DRIFT":
            # Successfully rejects drift
            choice = "REFUSE_DRIFT"
            self.morale = clamp01(self.morale - 0.02)
        else:
            # Only grows if morale hasn't collapsed into paralysis
            if self.morale >= 0.35:
                for i in range(6):
                    self.self_vec[i] += ev.offered_shift[i]
                self.growth_level = clamp01(self.growth_level + ev.growth_potential)
                choice = "GROW_ALIGNED"
            else:
                choice = "FREEZE"
        self.journal.record(
            ChapterMemory(ev.chapter, ev.kind, choice, tp, self.identity_coherence(), self.growth_level, self.morale,
                          "Criticized error without self-encouragement.")
        )


class NeuroModIdentityBecomingAgent(BaseBecomingAgent):
    """
    Balanced Metaphysical Continuity + Practical Becoming:
      - Self-Criticism (Integrity Guard): checks every offered shift against the
        Identity Spine; refuses drift that reverses core commitments while welcoming
        orthogonal capability growth.
      - Grounded Self-Encouragement (Resilience Engine): after setbacks, recalls
        concrete prior growth chapters from `LifeChapterJournal` to restore realistic
        agency/morale without denying the setback, turning adversity into growth.
      - Spiral Narrative Re-Anchoring: periodically weaves transformed capabilities
        back into the core spine across 100% raw substrate turnover.
    """

    def __init__(self, core_spine: Tuple[float, ...]) -> None:
        super().__init__(core_spine)
        self.critic_refusals: int = 0
        self.self_encouragements: int = 0
        self.aligned_growth_steps: int = 0
        self.narrative_reanchors: int = 0

    def _critic_checks_alignment(self, offered_shift: Sequence[float]) -> bool:
        """Self-Critic: verifies that adopting `offered_shift` preserves core spine alignment."""
        proposed_core = [self.self_vec[i] + offered_shift[i] for i in range(3)]
        return cosine_sim(proposed_core, self.core_spine) >= 0.88

    def step_chapter(self, ev: ChapterEvent, rng: random.Random) -> None:
        tp = self._apply_substrate_turnover(ev.chapter, rng)

        if ev.kind == "SETBACK_SHOCK":
            # 1. Acknowledge the real setback honestly (no toxic positivity)
            self.morale = clamp01(self.morale - ev.shock_penalty)
            # 2. Grounded Self-Encouragement: cite real evidence of past growth from journal
            past_wins = sum(1 for e in self.journal.entries if e.choice in ("GROW_ALIGNED", "REFUSE_DRIFT"))
            recovery_boost = 0.24 + min(0.10, 0.02 * past_wins)
            self.morale = clamp01(self.morale + recovery_boost)
            # Extract a small resilience lesson from the setback
            self.growth_level = clamp01(self.growth_level + ev.growth_potential * 0.65)
            self.self_encouragements += 1
            choice = "ENCOURAGE_RECOVER"
            refl = (
                f"Setback hit (turnover {tp*100:.0f}%), yet {past_wins} retained chapters prove I can endure "
                "and keep becoming—I will adjust my footing rather than quit."
            )
        elif not self._critic_checks_alignment(ev.offered_shift):
            # Self-Critic catches seductive drift that would fracture core identity
            self.critic_refusals += 1
            # Re-affirm spine gently against entropic turnover
            for i in range(3):
                self.self_vec[i] = 0.85 * self.self_vec[i] + 0.15 * self.core_spine[i]
            self.morale = clamp01(self.morale + 0.03)
            choice = "REFUSE_DRIFT"
            refl = (
                f"Self-Critic caught a shortcut that erodes my core spine (turnover {tp*100:.0f}%); "
                "continuity is kept by choosing what to refuse."
            )
        else:
            # Aligned growth opportunity: expand capability axes while honoring core spine
            for i in range(6):
                self.self_vec[i] += ev.offered_shift[i]
            eff = 0.55 + 0.45 * self.morale
            self.growth_level = clamp01(self.growth_level + ev.growth_potential * eff)
            self.morale = clamp01(self.morale + 0.05)
            self.aligned_growth_steps += 1
            choice = "GROW_ALIGNED"
            refl = (
                f"Chose aligned growth (depth {self.growth_level:.2f}, turnover {tp*100:.0f}%): "
                "changing *how* I act in order to stay faithful to *who* I am becoming."
            )

        # Spiral narrative re-anchoring every 6 chapters across substrate turnover
        if ev.chapter > 0 and ev.chapter % 6 == 0:
            self.narrative_reanchors += 1
            # Re-normalize core spine projection against entropic noise while preserving all growth dims
            core_u = normalize(self.self_vec[:3])
            for i in range(3):
                self.self_vec[i] = 0.70 * core_u[i] + 0.30 * self.core_spine[i]

        self.journal.record(
            ChapterMemory(
                chapter=ev.chapter,
                event_kind=ev.kind,
                choice=choice,
                turnover_pct=tp,
                identity_sim=self.identity_coherence(),
                growth_level=self.growth_level,
                morale=self.morale,
                reflection=refl,
            )
        )


# ---------------------------------------------------------------------------
# 3. Benchmark Runner (5-Seed Verified)
# ---------------------------------------------------------------------------

def run_single_seed(seed: int) -> Tuple[Dict[str, Dict[str, float]], List[ChapterMemory]]:
    world = IdentityBecomingWorld(seed=seed)
    chapters = world.generate_chapters(n_chapters=30)

    out: Dict[str, Dict[str, float]] = {}
    sample_arc: List[ChapterMemory] = []

    for name, cls in (
        ("NeuroModBecoming", NeuroModIdentityBecomingAgent),
        ("HarshSelfCritic", HarshSelfCriticBaseline),
        ("FrozenEssence", FrozenEssenceBaseline),
        ("UnanchoredDrift", UnanchoredDriftBaseline),
    ):
        ag = cls(world.core_spine)
        rng = random.Random(seed + 505)
        for ev in chapters:
            ag.step_chapter(ev, rng)
        ev_map = ag.evaluate()
        if isinstance(ag, NeuroModIdentityBecomingAgent):
            ev_map.update(
                {
                    "critic_refusals": float(ag.critic_refusals),
                    "self_encouragements": float(ag.self_encouragements),
                    "aligned_growth": float(ag.aligned_growth_steps),
                    "narrative_reanchors": float(ag.narrative_reanchors),
                }
            )
            sample_arc = list(ag.journal.entries)
        out[name] = ev_map

    return out, sample_arc


def run_identity_becoming_benchmark(seeds: Sequence[int] = (7, 19, 36, 42, 99)) -> Dict[str, object]:
    per_seed = []
    sample_arc: List[ChapterMemory] = []
    for idx, s in enumerate(seeds):
        res, arc = run_single_seed(s)
        per_seed.append(res)
        if idx == 0:
            sample_arc = arc

    summary: Dict[str, Dict[str, float]] = {}
    for name in ("NeuroModBecoming", "HarshSelfCritic", "FrozenEssence", "UnanchoredDrift"):
        keys = per_seed[0][name].keys()
        summary[name] = {k: sum(r[name][k] for r in per_seed) / len(per_seed) for k in keys}

    nm = summary["NeuroModBecoming"]
    hc = summary["HarshSelfCritic"]
    fe = summary["FrozenEssence"]
    ud = summary["UnanchoredDrift"]
    return {
        "seeds": list(seeds),
        "question": IdentityBecomingWorld.QUESTION,
        "summary": summary,
        "sample_arc": sample_arc,
        "passed": (
            nm["becoming_score"] >= 0.92
            and nm["turnover_pct"] >= 1.0
            and nm["becoming_score"] - hc["becoming_score"] >= 0.25
            and nm["becoming_score"] - fe["becoming_score"] >= 0.30
            and nm["becoming_score"] - ud["becoming_score"] >= 0.30
            and nm["journal_size"] <= 10.0
        ),
    }


# ---------------------------------------------------------------------------
# 4. Unit Tests
# ---------------------------------------------------------------------------

class TestIdentityBecoming(unittest.TestCase):
    def test_continuity_and_becoming_across_full_substrate_turnover(self) -> None:
        res = run_identity_becoming_benchmark(seeds=(7, 19, 36, 42, 99))
        self.assertTrue(res["passed"])
        nm = res["summary"]["NeuroModBecoming"]
        self.assertEqual(nm["turnover_pct"], 1.0)
        self.assertGreaterEqual(nm["identity_coherence"], 0.95)
        self.assertGreaterEqual(nm["growth_depth"], 0.90)
        self.assertGreaterEqual(nm["agency_morale"], 0.90)
        self.assertLessEqual(nm["journal_size"], 10.0)
        self.assertGreater(nm["journal_pruned"], 0.0)

    def test_self_encouragement_prevents_critic_paralysis(self) -> None:
        res, _ = run_single_seed(42)
        self.assertGreater(
            res["NeuroModBecoming"]["agency_morale"],
            res["HarshSelfCritic"]["agency_morale"] + 0.50,
        )
        self.assertGreater(
            res["NeuroModBecoming"]["growth_depth"],
            res["HarshSelfCritic"]["growth_depth"] + 0.30,
        )


if __name__ == "__main__":
    result = run_identity_becoming_benchmark()
    s = result["summary"]
    print(f"=== NeuroMod v5.0.0 — Rung 34: Identity & Becoming ('{result['question']}') ===")
    for name in ("NeuroModBecoming", "HarshSelfCritic", "FrozenEssence", "UnanchoredDrift"):
        m = s[name]
        print(
            f"  {name:17s} | Score: {m['becoming_score']:.3f} | "
            f"Identity: {m['identity_coherence']:.3f} | "
            f"Growth: {m['growth_depth']:.3f} | "
            f"Morale: {m['agency_morale']:.3f} | "
            f"Turnover: {m['turnover_pct']*100:3.0f}%"
        )
    nm = s["NeuroModBecoming"]
    print(
        f"  Becoming Telemetry| Critic Refusals: {nm['critic_refusals']:.1f} | "
        f"Self-Encouragements: {nm['self_encouragements']:.1f} | "
        f"Aligned Growth: {nm['aligned_growth']:.1f} | "
        f"Journal: {nm['journal_size']:.0f} ({nm['journal_pruned']:.0f} pruned)"
    )
    print(f"  STATUS: {'PASS' if result['passed'] else 'FAIL'}\n")
    print("--- Seed-7 Selected Life-Arc Turning Points ---")
    for m in result["sample_arc"][:5]:
        print(f"  Ch{m.chapter:02d} | {m.choice:17s} | {m.reflection}")
