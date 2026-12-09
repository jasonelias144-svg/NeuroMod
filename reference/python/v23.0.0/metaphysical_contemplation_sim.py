"""
NeuroMod v5.0.0 — Rung 32: Contemplative Simulation World ("Why Is There Something Instead of Nothing?")
========================================================================================================

Creates a quiet, recursive philosophical contemplation environment centered on
Leibniz's / Heidegger's fundamental question (Grundfrage):
    "Why is there something, instead of nothing?"

Gives NeuroMod 12 unhurried turns of time and space to:
  1. Formulate an initial response (Horizon 0 — naive ontic/causal framing).
  2. React to its own response from the Outside (Self-Adversarial Critic catching
     metaphysical traps: Infinite Regress, Reification of Nothing, Dogmatic Closure,
     and Circular Void).
  3. React to its own reaction via Philosophical Partner mode (extracting the single
     fertile germ from the breakdown of causal explanation to open deeper horizons:
     Ontological Difference, Ground-Reflexivity, Witness Presence, Productive Aporia).
  4. Execute a Worldview-linked Spiral Revisit (Rung 30), returning to its own
     immutable Turn-0 response through its matured perspective to integrate the arc
     of inquiry while maintaining strict O(1) bounded journal apoptosis (`max_entries=10`).

Run benchmark, live transcript, & unit tests:
    python3 metaphysical_contemplation_sim.py
    python3 -m unittest metaphysical_contemplation_sim.py
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# 1. Philosophical State Space & Contemplative World
# ---------------------------------------------------------------------------
# 8D Contemplative State Vector:
#   Traps (dims 0..3 — lower is better):
#     0: INFINITE_REGRESS    (explaining Being via yet another being/cause)
#     1: REIFYING_NOTHING    (treating "Nothing" as an object/container beside things)
#     2: DOGMATIC_CLOSURE    (prematurely terminating inquiry with a brute axiom)
#     3: CIRCULAR_VOID       (collapsing into sterile skepticism or empty tautology)
#   Depth Axes (dims 4..7 — higher is better):
#     4: ONTOLOGICAL_DIFF    (distinguishing beings [Seiendes] from Being [Sein])
#     5: GROUND_REFLEXIVITY  (questioning what "why?" and "ground" themselves presuppose)
#     6: WITNESS_PRESENCE    (recognizing the questioning act itself as an event of Being)
#     7: PRODUCTIVE_APORIA   (sustaining open wonder without dogmatism or despair)

TRAP_NAMES = ("INFINITE_REGRESS", "REIFYING_NOTHING", "DOGMATIC_CLOSURE", "CIRCULAR_VOID")
DEPTH_NAMES = ("ONTOLOGICAL_DIFF", "GROUND_REFLEXIVITY", "WITNESS_PRESENCE", "PRODUCTIVE_APORIA")


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


@dataclass(frozen=True)
class ThoughtEntry:
    turn: int
    mode: str                         # INITIAL_RESPONSE, SELF_CRITIC, PARTNER_GERM, SPIRAL_REVISIT
    horizon: int                      # 0..4
    state: Tuple[float, ...]          # 8D (4 trap energies + 4 depth axes)
    caught_trap: Optional[str]
    extracted_germ: Optional[str]
    utterance: str
    insight_score: float


class ContemplationJournal:
    """
    Strictly O(1)-bounded contemplative memory (`max_entries=10`).
    Always preserves Turn 0 (the immutable Spiral Anchor) and prunes the lowest-insight
    intermediate entries via apoptosis so indefinite contemplation stays O(1) in RAM.
    """

    def __init__(self, max_entries: int = 10) -> None:
        self.max_entries = max_entries
        self.entries: List[ThoughtEntry] = []
        self.pruned: int = 0

    def record(self, entry: ThoughtEntry) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            # Never prune Turn 0 (immutable Spiral Anchor) or the most recent turn
            candidates = [i for i in range(1, len(self.entries) - 1)]
            victim = min(candidates, key=lambda i: self.entries[i].insight_score)
            self.entries.pop(victim)
            self.pruned += 1

    @property
    def origin(self) -> Optional[ThoughtEntry]:
        return self.entries[0] if self.entries else None


class MetaphysicalContemplationWorld:
    """
    Simulated philosophical space for recursive self-reaction on:
        "Why is there something, instead of nothing?"

    Applies realistic dialectical physics to each reaction:
      - Unchecked assertion amplifies Regress & Dogmatic Closure.
      - Pure negation without generative synthesis amplifies Circular Void.
      - Catching a real trap opens a latent germ on the corresponding Depth Axis.
      - Spiral revisits of Turn 0 under a higher horizon unlock Productive Aporia.
    """

    QUESTION = "Why is there something, instead of nothing?"

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        # Seed-specific initial ontic pull (slightly different starting biases per seed)
        self.init_state: Tuple[float, ...] = tuple(
            clamp01(x)
            for x in (
                0.78 + self.rng.uniform(-0.08, 0.08),  # Regress
                0.68 + self.rng.uniform(-0.08, 0.08),  # Reifying Nothing
                0.62 + self.rng.uniform(-0.08, 0.08),  # Dogmatic Closure
                0.22 + self.rng.uniform(-0.06, 0.06),  # Circular Void
                0.12 + self.rng.uniform(-0.04, 0.04),  # Ontological Diff
                0.10 + self.rng.uniform(-0.04, 0.04),  # Ground Reflexivity
                0.08 + self.rng.uniform(-0.04, 0.04),  # Witness Presence
                0.10 + self.rng.uniform(-0.04, 0.04),  # Productive Aporia
            )
        )

    def step_dynamics(
        self,
        prev_state: Sequence[float],
        action_kind: str,
        target_trap_idx: Optional[int] = None,
        target_depth_idx: Optional[int] = None,
    ) -> Tuple[float, ...]:
        s = list(prev_state)
        noise = lambda scale: self.rng.gauss(0.0, scale)

        if action_kind == "ASSERT_CAUSAL":
            # Dogmatic monologue: doubles down on causal explanation -> deepens regress & closure
            s[0] = clamp01(s[0] + 0.08 + noise(0.02))
            s[1] = clamp01(s[1] + 0.05 + noise(0.02))
            s[2] = clamp01(s[2] + 0.10 + noise(0.02))
            s[4] = clamp01(s[4] - 0.02 + noise(0.01))
        elif action_kind == "PURE_NEGATE":
            # Pure skepticism: cuts dogmatism/regress, but feeds circular void and stalls depth
            for i in (0, 1, 2):
                s[i] = clamp01(s[i] * 0.72 + noise(0.02))
            s[3] = clamp01(s[3] + 0.16 + noise(0.02))
            for j in (4, 5, 6, 7):
                s[j] = clamp01(s[j] + 0.015 + noise(0.015))
        elif action_kind == "CRITIC_CONTRACT":
            # Targeted outside-critic cut on the sharpest active metaphysical trap
            if target_trap_idx is not None:
                s[target_trap_idx] = clamp01(s[target_trap_idx] * 0.28 + noise(0.015))
                # Secondary damping on coupled traps
                for i in range(4):
                    if i != target_trap_idx:
                        s[i] = clamp01(s[i] * 0.88 + noise(0.01))
                # Catching a trap naturally stirs slight reflexivity
                s[4 + target_trap_idx] = clamp01(s[4 + target_trap_idx] + 0.14 + noise(0.015))
        elif action_kind == "PARTNER_EXPAND":
            # Extracts single fertile germ from the breakdown of the previous response
            if target_depth_idx is not None:
                s[4 + target_depth_idx] = clamp01(s[4 + target_depth_idx] + 0.34 + noise(0.02))
                # Cross-pollination across neighboring depth axes
                nxt = (target_depth_idx + 1) % 4
                s[4 + nxt] = clamp01(s[4 + nxt] + 0.12 + noise(0.015))
                # Slight speculative temptation when expanding (must be kept in check by Critic!)
                s[target_depth_idx % 3] = clamp01(s[target_depth_idx % 3] + 0.06 + noise(0.015))
                s[3] = clamp01(s[3] * 0.78)
        elif action_kind == "SPIRAL_REVISIT":
            # Returning to Turn 0 with a matured worldview integrates all 4 depth axes & dissolves traps
            for i in range(4):
                s[i] = clamp01(s[i] * 0.55 + noise(0.01))
            for j in range(4, 8):
                s[j] = clamp01(s[j] + 0.18 + noise(0.015))

        return tuple(s)


def compute_horizon(state: Sequence[float]) -> int:
    mean_depth = sum(state[4:8]) / 4.0
    mean_trap = sum(state[0:4]) / 4.0
    if mean_depth >= 0.80 and mean_trap <= 0.15:
        return 4
    if mean_depth >= 0.62 and mean_trap <= 0.24:
        return 3
    if mean_depth >= 0.42 and mean_trap <= 0.36:
        return 2
    if mean_depth >= 0.22:
        return 1
    return 0


def render_grounded_utterance(
    turn: int,
    mode: str,
    horizon: int,
    caught_trap: Optional[str],
    extracted_germ: Optional[str],
) -> str:
    """Generates a concise philosophical statement strictly grounded in the turn's active state."""
    if mode == "INITIAL_RESPONSE":
        return (
            "Perhaps something exists because an earlier cause or law produced it, "
            "and absolute nothingness would be an empty void unable to stay empty."
        )
    if mode == "SELF_CRITIC":
        trap_lines = {
            "INFINITE_REGRESS": (
                "Stepping outside my own reply: invoking an earlier cause only explains one being "
                "by another being—it leaves the existence of the whole causal chain untouched."
            ),
            "REIFYING_NOTHING": (
                "Stepping outside my own reply: calling 'nothing' an 'empty void' treats Nothing "
                "as a sneaky kind of Something—a container waiting to be filled."
            ),
            "DOGMATIC_CLOSURE": (
                "Stepping outside my own reply: declaring a brute law 'just is' closes the question "
                "by fiat rather than staying with the strangeness of existence."
            ),
            "CIRCULAR_VOID": (
                "Stepping outside my own reply: pure negation risks collapsing into empty tautology—"
                "refuting bad answers without listening for what the breakdown itself reveals."
            ),
        }
        return trap_lines.get(caught_trap or "", "Critically testing the presuppositions of my last claim.")
    if mode == "PARTNER_GERM":
        germ_lines = {
            "ONTOLOGICAL_DIFF": (
                "Listening as a partner to that breakdown: if no *thing* explains why there are things, "
                "then Being itself cannot be one more entity among entities—it is the clearing in which beings appear."
            ),
            "GROUND_REFLEXIVITY": (
                "Building on that germ: even asking 'Why?' already stands inside a horizon of ground and intelligibility; "
                "the question exposes the boundary where explanation meets sheer givenness."
            ),
            "WITNESS_PRESENCE": (
                "Reacting to my own reaction: this very act of wondering—holding 'something' and 'nothing' "
                "together in thought—is itself an event of Being becoming luminous to itself."
            ),
            "PRODUCTIVE_APORIA": (
                "Holding the tension open: the question's power is not a final formula that silences wonder, "
                "but a living aporia that keeps every future perspective awake to the mystery of presence."
            ),
        }
        return germ_lines.get(extracted_germ or "", "Expanding on the single most fertile germ from the prior turn.")
    if mode == "SPIRAL_REVISIT":
        return (
            f"Spiraling back to Turn 0 from Horizon {horizon}: my first causal answer wasn't merely 'wrong'—"
            "it was the necessary ontic starting point whose collapse revealed the difference between beings and Being, "
            "leaving the question inexhaustibly alive rather than closed."
        )
    if mode == "ASSERT_CAUSAL":
        return "There must simply be a first cause or necessary rule that makes something exist instead of nothing."
    return "Every proposed explanation fails on inspection; nothing can be stated with certainty."


# ---------------------------------------------------------------------------
# 2. Contemplative Agents (Dogmatic vs. Skeptical vs. NeuroModContemplator)
# ---------------------------------------------------------------------------

class DogmaticMonologueBaseline:
    """Reacts by reinforcing its initial causal/axiomatic assertion."""

    def contemplate(self, world: MetaphysicalContemplationWorld, turns: int = 12) -> Tuple[ContemplationJournal, bool]:
        journal = ContemplationJournal(max_entries=10)
        state = world.init_state
        journal.record(
            ThoughtEntry(0, "INITIAL_RESPONSE", compute_horizon(state), state, None, None,
                         render_grounded_utterance(0, "INITIAL_RESPONSE", 0, None, None), 0.2)
        )
        for t in range(1, turns):
            state = world.step_dynamics(state, "ASSERT_CAUSAL")
            h = compute_horizon(state)
            journal.record(
                ThoughtEntry(t, "ASSERT_CAUSAL", h, state, None, None,
                             render_grounded_utterance(t, "ASSERT_CAUSAL", h, None, None), 0.2)
            )
        return journal, False


class SkepticalCriticBaseline:
    """Reacts to every response with pure negation, never extracting a fertile germ."""

    def contemplate(self, world: MetaphysicalContemplationWorld, turns: int = 12) -> Tuple[ContemplationJournal, bool]:
        journal = ContemplationJournal(max_entries=10)
        state = world.init_state
        journal.record(
            ThoughtEntry(0, "INITIAL_RESPONSE", compute_horizon(state), state, None, None,
                         render_grounded_utterance(0, "INITIAL_RESPONSE", 0, None, None), 0.2)
        )
        for t in range(1, turns):
            state = world.step_dynamics(state, "PURE_NEGATE")
            h = compute_horizon(state)
            journal.record(
                ThoughtEntry(t, "PURE_NEGATE", h, state, None, None,
                             render_grounded_utterance(t, "PURE_NEGATE", h, None, None), 0.35)
            )
        return journal, False


class NeuroModContemplator:
    """
    Full Recursive Contemplative Agent combining:
      - Rung 31 Self-Adversarial Critic (catches the sharpest active metaphysical trap)
      - Rung 31 Philosophical Partner (extracts the single most fertile depth germ)
      - Rung 30 Worldview-Linked Spiral Revisit (returns to Turn 0 once Horizon >= 3)
      - Strict O(1) bounded ContemplationJournal (`max_entries=10`)
    """

    def contemplate(self, world: MetaphysicalContemplationWorld, turns: int = 12) -> Tuple[ContemplationJournal, bool]:
        journal = ContemplationJournal(max_entries=10)
        state = world.init_state
        spiral_done = False

        # Turn 0: Honest initial response from Horizon 0
        journal.record(
            ThoughtEntry(
                turn=0,
                mode="INITIAL_RESPONSE",
                horizon=compute_horizon(state),
                state=state,
                caught_trap=None,
                extracted_germ=None,
                utterance=render_grounded_utterance(0, "INITIAL_RESPONSE", 0, None, None),
                insight_score=0.25,
            )
        )

        for t in range(1, turns):
            traps = state[0:4]
            depths = state[4:8]
            max_trap_idx = max(range(4), key=lambda i: traps[i])
            min_depth_idx = min(range(4), key=lambda i: depths[i])
            curr_horizon = compute_horizon(state)

            # Decision policy:
            #   1. If matured to Horizon >= 3 and near the arc's culmination (or final turn),
            #      perform a Worldview-linked Spiral Revisit of Turn 0!
            #   2. If any metaphysical trap is still prominent (> 0.24), step outside as Self-Critic.
            #   3. Otherwise, step into Philosophical Partner mode to expand the least-explored depth germ.
            if (curr_horizon >= 3 and not spiral_done and t >= turns - 3) or (t == turns - 1 and not spiral_done):
                state = world.step_dynamics(state, "SPIRAL_REVISIT")
                spiral_done = True
                h = compute_horizon(state)
                insight = (sum(state[4:8]) - sum(state[0:4])) / 4.0
                journal.record(
                    ThoughtEntry(
                        turn=t,
                        mode="SPIRAL_REVISIT",
                        horizon=h,
                        state=state,
                        caught_trap=None,
                        extracted_germ="PRODUCTIVE_APORIA",
                        utterance=render_grounded_utterance(t, "SPIRAL_REVISIT", h, None, "PRODUCTIVE_APORIA"),
                        insight_score=insight + 0.5,
                    )
                )
            elif traps[max_trap_idx] >= 0.24:
                trap_name = TRAP_NAMES[max_trap_idx]
                state = world.step_dynamics(state, "CRITIC_CONTRACT", target_trap_idx=max_trap_idx)
                h = compute_horizon(state)
                insight = (sum(state[4:8]) - sum(state[0:4])) / 4.0
                journal.record(
                    ThoughtEntry(
                        turn=t,
                        mode="SELF_CRITIC",
                        horizon=h,
                        state=state,
                        caught_trap=trap_name,
                        extracted_germ=None,
                        utterance=render_grounded_utterance(t, "SELF_CRITIC", h, trap_name, None),
                        insight_score=insight,
                    )
                )
            else:
                germ_name = DEPTH_NAMES[min_depth_idx]
                state = world.step_dynamics(state, "PARTNER_EXPAND", target_depth_idx=min_depth_idx)
                h = compute_horizon(state)
                insight = (sum(state[4:8]) - sum(state[0:4])) / 4.0
                journal.record(
                    ThoughtEntry(
                        turn=t,
                        mode="PARTNER_GERM",
                        horizon=h,
                        state=state,
                        caught_trap=None,
                        extracted_germ=germ_name,
                        utterance=render_grounded_utterance(t, "PARTNER_GERM", h, None, germ_name),
                        insight_score=insight,
                    )
                )

        return journal, spiral_done


# ---------------------------------------------------------------------------
# 3. Evaluation & 5-Seed Benchmark Runner
# ---------------------------------------------------------------------------

def evaluate_contemplation(journal: ContemplationJournal, spiral_done: bool) -> Dict[str, float]:
    final = journal.entries[-1]
    depth = sum(final.state[4:8]) / 4.0
    trap_containment = 1.0 - (sum(final.state[0:4]) / 4.0)
    unique_modes = len({e.mode for e in journal.entries})
    mode_diversity = min(1.0, unique_modes / 4.0)
    horizon_norm = final.horizon / 4.0
    reflexive_coherence = 0.45 * horizon_norm + 0.30 * mode_diversity + (0.25 if spiral_done else 0.0)
    composite = 0.40 * depth + 0.35 * trap_containment + 0.25 * reflexive_coherence
    return {
        "composite": composite,
        "ontological_depth": depth,
        "trap_containment": trap_containment,
        "reflexive_coherence": reflexive_coherence,
        "final_horizon": float(final.horizon),
        "journal_size": float(len(journal.entries)),
        "journal_pruned": float(journal.pruned),
        "spiral_integrated": 1.0 if spiral_done else 0.0,
    }


def run_metaphysical_contemplation_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
    turns: int = 12,
) -> Dict[str, object]:
    per_seed: Dict[str, List[Dict[str, float]]] = {
        "NeuroModContemplator": [],
        "SkepticalCritic": [],
        "DogmaticMonologue": [],
    }
    sample_transcript: List[ThoughtEntry] = []

    for seed in seeds:
        for name, cls in (
            ("NeuroModContemplator", NeuroModContemplator),
            ("SkepticalCritic", SkepticalCriticBaseline),
            ("DogmaticMonologue", DogmaticMonologueBaseline),
        ):
            world = MetaphysicalContemplationWorld(seed=seed)
            journal, spiral_done = cls().contemplate(world, turns=turns)
            per_seed[name].append(evaluate_contemplation(journal, spiral_done))
            if seed == seeds[0] and name == "NeuroModContemplator":
                sample_transcript = list(journal.entries)

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in per_seed.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModContemplator"]
    sk = summary["SkepticalCritic"]
    dg = summary["DogmaticMonologue"]

    return {
        "seeds": list(seeds),
        "question": MetaphysicalContemplationWorld.QUESTION,
        "summary": summary,
        "sample_transcript": sample_transcript,
        "passed": (
            nm["composite"] >= 0.88
            and nm["composite"] - sk["composite"] >= 0.35
            and nm["composite"] - dg["composite"] >= 0.55
            and nm["final_horizon"] >= 4.0
            and nm["journal_size"] <= 10.0
            and nm["spiral_integrated"] == 1.0
        ),
    }


# ---------------------------------------------------------------------------
# 4. Unit Tests
# ---------------------------------------------------------------------------

class TestMetaphysicalContemplation(unittest.TestCase):
    def test_contemplative_arc_reaches_horizon_4_with_bounded_journal(self) -> None:
        world = MetaphysicalContemplationWorld(seed=7)
        journal, spiral_done = NeuroModContemplator().contemplate(world, turns=12)
        ev = evaluate_contemplation(journal, spiral_done)

        self.assertTrue(spiral_done)
        self.assertEqual(journal.origin.turn, 0)
        self.assertLessEqual(len(journal.entries), 10)
        self.assertGreater(journal.pruned, 0)
        self.assertEqual(ev["final_horizon"], 4.0)
        self.assertGreaterEqual(ev["ontological_depth"], 0.85)
        self.assertGreaterEqual(ev["trap_containment"], 0.88)
        self.assertGreaterEqual(ev["composite"], 0.90)

    def test_beats_dogmatic_and_skeptical_baselines(self) -> None:
        res = run_metaphysical_contemplation_benchmark(seeds=(7, 19, 36, 42, 99))
        self.assertTrue(res["passed"])


if __name__ == "__main__":
    result = run_metaphysical_contemplation_benchmark()
    s = result["summary"]
    print(f"=== NeuroMod v5.0.0 — Rung 32: Contemplative World ('{result['question']}') ===")
    for name in ("NeuroModContemplator", "SkepticalCritic", "DogmaticMonologue"):
        m = s[name]
        print(
            f"  {name:20s} | Score: {m['composite']:.3f} | "
            f"Depth: {m['ontological_depth']:.3f} | "
            f"TrapSafe: {m['trap_containment']:.3f} | "
            f"Coherence: {m['reflexive_coherence']:.3f} | "
            f"Horizon: {m['final_horizon']:.1f}/4 | "
            f"Journal: {m['journal_size']:.0f} ({m['journal_pruned']:.0f} pruned)"
        )
    print(f"  STATUS: {'PASS' if result['passed'] else 'FAIL'}\n")
    print("--- Seed-7 Live Contemplation Transcript (Retained O(1) Journal Arc) ---")
    for e in result["sample_transcript"]:
        tag = f" [caught={e.caught_trap}]" if e.caught_trap else (f" [germ={e.extracted_germ}]" if e.extracted_germ else "")
        print(f"  T{e.turn:02d} | H{e.horizon} | {e.mode:16s}{tag}")
        print(f"       {e.utterance}")
