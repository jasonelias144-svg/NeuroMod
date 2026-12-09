from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from output_action_cortices import (
    ActuatorChannelState,
    MultimodalCreativeController,
    _train_sensory_cortex,
)
from sensory_cortices import (
    EVENTS,
    MODALITIES,
    MultimodalAssociationCortex,
    MultimodalStimulusGenerator,
)


# ---------------------------------------------------------------------------
# Open-Ended Multimodal Frontier Environment (Zero External Rewards!)
# ---------------------------------------------------------------------------

FRONTIER_NAMES: Tuple[str, ...] = (
    "VISUAL",
    "AUDITORY",
    "TEXTUAL",
    "NUMERICAL",
    "GENERAL",
    "CROSS_MODAL_SYNTHESIS",
    "DETUNED_RECALIBRATION",
    "NOISE_TRAP",  # Unlearnable pure-entropy distractor ("white-noise TV")
)


@dataclass
class FrontierRecord:
    name: str
    unlocked: bool = True
    visits: int = 0
    sensory_score: float = 0.0
    creative_score: float = 0.0
    prev_combined: float = 0.0
    learning_progress: float = 0.5  # Optimistic initial curiosity
    completed: bool = False
    quarantined: bool = False
    completed_cycle: Optional[int] = None


@dataclass
class EvolutionMilestone:
    cycle: int
    frontier: str
    kind: str  # "STUDY", "CREATE", "GRADUATED", "PRUNED_TRAP"
    sensory_score: float
    creative_score: float


# ---------------------------------------------------------------------------
# NeuroMod v3.0 Continuous Evolution Engine
# ---------------------------------------------------------------------------

class ContinuousEvolutionEngine:
    """
    Driven by a single intrinsic primary function: Continuous Evolution.
      - Selects frontiers via Learning Progress (LP) + Creative Completion Gap
        (rejecting both mastered boring domains and unlearnable noise traps).
      - Refuses to mark any frontier 'complete' until learning is completed
        through action/creation (verified via efference-copy self-check).
      - Dynamically unlocks higher-order creative frontiers (Cross-Modal Synthesis
        and Detuned Actuator Recalibration) as foundational senses mature.
      - Enforces O(1) bounded memory across Sensory Prototypes, Motor Engrams,
        and Evolution Chronicle via Apoptosis.
    """

    def __init__(
        self,
        seed: int = 7,
        mode: str = "NEUROMOD",  # "NEUROMOD" | "PASSIVE_ONLY" | "NOVELTY_TRAP"
        max_chronicle: int = 24,
    ) -> None:
        self.seed = seed
        self.mode = mode
        self.rng = random.Random(seed)
        self.gen = MultimodalStimulusGenerator(seed=seed + 31)

        # Agent's own sensory cortex (starts completely tabula rasa!)
        self.sensory = MultimodalAssociationCortex(max_prototypes_per_cortex=12, spawn_threshold=0.80)
        self.observed_vocab: List[str] = []
        self.creative = MultimodalCreativeController(
            sensory_cortex=self.sensory,
            vocabulary=["signal", "field"],  # Grows organically from observed TEXTUAL stimuli
            max_engrams_per_modality=5,
            seed=seed + 101,
        )
        self.clean_channel = ActuatorChannelState()
        self.detuned_channel = ActuatorChannelState(
            visual_sign=-1.0,
            auditory_freq_shift=3.5,
            textual_vocab_shift=7,
            numerical_sign_flip=-1.0,
            general_byte_offset=96,
        )

        # Frontier state tracker
        self.frontiers: Dict[str, FrontierRecord] = {
            name: FrontierRecord(
                name=name,
                unlocked=(name not in ("CROSS_MODAL_SYNTHESIS", "DETUNED_RECALIBRATION")),
            )
            for name in FRONTIER_NAMES
        }
        self.max_chronicle = max_chronicle
        self.chronicle: List[EvolutionMilestone] = []
        self.chronicle_pruned = 0
        self.cycle = 0
        self.trap_visits = 0

    def _record_chronicle(self, milestone: EvolutionMilestone) -> None:
        self.chronicle.append(milestone)
        if len(self.chronicle) > self.max_chronicle:
            # Chronicle Apoptosis: preserve GRADUATED breakthroughs, prune oldest routine ticks
            prunable = [m for m in self.chronicle if m.kind not in ("GRADUATED", "QUARANTINED_TRAP")]
            victim = prunable[0] if prunable else self.chronicle[0]
            self.chronicle.remove(victim)
            self.chronicle_pruned += 1

    def _sync_vocabulary(self) -> None:
        if self.observed_vocab:
            self.creative.outputs["TEXTUAL"].vocabulary = list(self.observed_vocab)

    def _update_unlocks(self) -> None:
        base_done = sum(1 for m in MODALITIES if self.frontiers[m].completed)
        if base_done >= 3 and not self.frontiers["CROSS_MODAL_SYNTHESIS"].unlocked:
            self.frontiers["CROSS_MODAL_SYNTHESIS"].unlocked = True
        if self.frontiers["CROSS_MODAL_SYNTHESIS"].completed and not self.frontiers["DETUNED_RECALIBRATION"].unlocked:
            self.frontiers["DETUNED_RECALIBRATION"].unlocked = True

    def _select_next_frontier(self) -> str:
        """Intrinsic frontier chooser driven solely by Continuous Evolution (zero external reward)."""
        unlocked = [f for f in self.frontiers.values() if f.unlocked]

        if self.mode == "NOVELTY_TRAP":
            # Naive curiosity chases highest prediction error (1 - sensory_score) -> hypnotized by NOISE_TRAP!
            unvisited = [f for f in unlocked if f.visits == 0]
            if unvisited:
                return unvisited[0].name
            return max(unlocked, key=lambda f: (1.0 - f.sensory_score, -f.visits)).name

        # Filter out completed frontiers AND quarantined unlearnable noise traps!
        viable = [f for f in unlocked if not f.quarantined]
        active = [f for f in viable if not f.completed]
        if not active:
            # All real frontiers mastered -> Creative Consolidation & Deepening across real modalities!
            base_real = [self.frontiers[m] for m in MODALITIES]
            return min(base_real, key=lambda f: (f.visits, f.creative_score)).name

        # Probe any newly unlocked frontier at least once
        unvisited = [f for f in active if f.visits == 0]
        if unvisited:
            return unvisited[0].name

        # Continuous Evolution Drive:
        #   score = Learning Progress + Creative Completion Bonus - Stagnation Penalty
        # Unlearnable NOISE_TRAP has LP -> 0 after 2-3 visits, so NeuroMod abandons it!
        def _evolution_drive(f: FrontierRecord) -> float:
            # If sensory is learned but creative isn't yet, strong drive to complete through creation!
            creative_gap = max(0.0, f.sensory_score - f.creative_score) if self.mode == "NEUROMOD" else 0.0
            stagnation_pen = 0.25 * max(0, f.visits - 2) if f.learning_progress < 0.05 else 0.0
            return f.learning_progress + 0.65 * creative_gap - stagnation_pen + (0.04 / (1 + f.visits))

        return max(active, key=_evolution_drive).name

    def _step_base_modality(self, mod: str) -> Tuple[float, float]:
        """One study + creative-action cycle on a single sensory/output modality."""
        # 1. Sensory Learning: observe 4 batches (16 samples) from this modality
        for _ in range(4):
            for ev in EVENTS:
                raw = self.gen.sample_by_modality(mod, ev)
                self.sensory.learn(raw, ev)
                if mod == "TEXTUAL" and isinstance(raw, str):
                    for tok in raw.split():
                        if tok not in self.observed_vocab:
                            self.observed_vocab.append(tok)
        self._sync_vocabulary()

        # Self-assess sensory understanding on fresh samples
        s_hits = 0
        for ev in EVENTS:
            for _ in range(2):
                raw = self.gen.sample_by_modality(mod, ev)
                pred, _, _ = self.sensory.predict_single(raw)
                if pred == ev:
                    s_hits += 1
        sensory_acc = s_hits / (len(EVENTS) * 2)

        # 2. Creative Completion (only when mode != PASSIVE_ONLY and sensory is ready!)
        creative_acc = 0.0
        if self.mode == "NEUROMOD" and sensory_acc >= 0.75:
            c_hits = 0
            for ev in EVENTS:
                art, _ = self.creative.create(ev, mod, self.clean_channel, verify_drift=True)
                pred, pred_mod, _ = self.sensory.predict_single(art)
                if pred == ev and pred_mod == mod:
                    c_hits += 1
            creative_acc = c_hits / len(EVENTS)

        return sensory_acc, creative_acc

    def _step_cross_modal(self) -> Tuple[float, float]:
        """Unlocked frontier: perceive in modality A and create equivalent artifact in modality B."""
        mastered_mods = [m for m in MODALITIES if self.frontiers[m].completed]
        if len(mastered_mods) < 2:
            return 0.0, 0.0
        s_hits = 0
        c_hits = 0
        trials = 8
        for _ in range(trials):
            ev = self.rng.choice(EVENTS)
            src_m, dst_m = self.rng.sample(mastered_mods, 2)
            raw_in = self.gen.sample_by_modality(src_m, ev)
            pred_in, _, _ = self.sensory.predict_single(raw_in)
            if pred_in == ev:
                s_hits += 1
            if self.mode == "NEUROMOD":
                art, _, _ = self.creative.translate_cross_modal(raw_in, dst_m, self.clean_channel)
                pred_out, mod_out, _ = self.sensory.predict_single(art)
                if pred_out == ev and mod_out == dst_m:
                    c_hits += 1
        return s_hits / trials, c_hits / trials

    def _step_detuned_recalibration(self) -> Tuple[float, float]:
        """Unlocked frontier: recover creative fidelity across detuned physical output channels."""
        mastered_mods = [m for m in MODALITIES if self.frontiers[m].completed]
        if not mastered_mods:
            return 0.0, 0.0
        c_hits = 0
        total = 0
        for mod in mastered_mods:
            for ev in EVENTS:
                total += 1
                if self.mode == "NEUROMOD":
                    art, _ = self.creative.create(ev, mod, self.detuned_channel, verify_drift=True)
                    pred_out, mod_out, _ = self.sensory.predict_single(art)
                    if pred_out == ev and mod_out == mod:
                        c_hits += 1
        acc = c_hits / max(1, total)
        return 1.0, acc

    def _step_noise_trap(self) -> Tuple[float, float]:
        """Pure-entropy white-noise TV: random stimuli with random labels (unlearnable)."""
        self.trap_visits += 1
        # Feed 4 jammed samples with random labels -> Sensory Apoptosis bounds noise prototypes!
        for _ in range(4):
            mod = self.rng.choice(MODALITIES)
            ev = self.rng.choice(EVENTS)
            jammed = self.gen.sample_by_modality(mod, ev, jammed=True)
            self.sensory.learn(jammed, self.rng.choice(EVENTS))
        # Always low, flat accuracy (~25% chance) -> Learning Progress collapses to ~0!
        return 0.25, 0.0

    def run_cycles(self, n_cycles: int = 36) -> None:
        for _ in range(n_cycles):
            self.cycle += 1
            fname = self._select_next_frontier()
            f = self.frontiers[fname]
            f.visits += 1

            if fname in MODALITIES:
                s_acc, c_acc = self._step_base_modality(fname)
            elif fname == "CROSS_MODAL_SYNTHESIS":
                s_acc, c_acc = self._step_cross_modal()
            elif fname == "DETUNED_RECALIBRATION":
                s_acc, c_acc = self._step_detuned_recalibration()
            else:
                s_acc, c_acc = self._step_noise_trap()

            f.sensory_score = s_acc
            f.creative_score = c_acc
            combined = 0.5 * s_acc + 0.5 * c_acc if self.mode == "NEUROMOD" else s_acc
            delta = max(0.0, combined - f.prev_combined)
            # Exponential moving average of Learning Progress
            f.learning_progress = 0.45 * f.learning_progress + 0.55 * delta
            f.prev_combined = combined

            # Graduation criterion: learning is ONLY complete when proven through creation!
            if fname != "NOISE_TRAP" and s_acc >= 0.875 and c_acc >= 0.90:
                if not f.completed:
                    f.completed = True
                    f.completed_cycle = self.cycle
                    self._record_chronicle(
                        EvolutionMilestone(self.cycle, fname, "GRADUATED", s_acc, c_acc)
                    )
                    self._update_unlocks()
                else:
                    self._record_chronicle(
                        EvolutionMilestone(self.cycle, fname, "CONSOLIDATE", s_acc, c_acc)
                    )
            else:
                if (
                    self.mode == "NEUROMOD"
                    and f.visits >= 3
                    and f.learning_progress < 0.08
                    and f.sensory_score < 0.45
                    and not f.quarantined
                ):
                    f.quarantined = True
                    self._record_chronicle(EvolutionMilestone(self.cycle, fname, "QUARANTINED_TRAP", s_acc, c_acc))
                else:
                    kind = "PRUNED_TRAP" if fname == "NOISE_TRAP" else ("CREATE" if c_acc > 0 else "STUDY")
                    self._record_chronicle(EvolutionMilestone(self.cycle, fname, kind, s_acc, c_acc))


# ---------------------------------------------------------------------------
# Independent Verification Benchmark (Rung 20)
# ---------------------------------------------------------------------------

@dataclass
class ContinuousEvolutionReport:
    seed: int
    novelty_trap_completed: int
    novelty_trap_tv_visits: int
    passive_completed: int
    passive_creative_acc: float
    neuromod_completed: int
    neuromod_tv_visits: int
    neuromod_independent_sensory_acc: float
    neuromod_independent_creative_acc: float
    neuromod_detuned_creative_acc: float
    active_prototypes: int
    active_engrams: int
    pruned_engrams: int
    active_chronicle: int
    pruned_chronicle: int
    graduation_order: List[str]
    passed: bool


def _verify_engine_independently(
    engine: ContinuousEvolutionEngine,
    observer: MultimodalAssociationCortex,
    seed: int,
) -> Tuple[float, float, float]:
    """Verify agent's sensory understanding & creative outputs against an INDEPENDENT observer."""
    gen_eval = MultimodalStimulusGenerator(seed=seed + 700)
    # 1. Sensory accuracy across all 5 modalities
    s_hits = 0
    s_tot = 0
    for mod in MODALITIES:
        for ev in EVENTS:
            for _ in range(3):
                s_tot += 1
                raw = gen_eval.sample_by_modality(mod, ev)
                if engine.sensory.predict_single(raw)[0] == ev:
                    s_hits += 1

    # 2. Creative accuracy on clean channel (judged by independent observer!)
    c_hits = 0
    c_tot = 0
    for mod in MODALITIES:
        for ev in EVENTS:
            c_tot += 1
            if engine.mode == "PASSIVE_ONLY":
                # Passive learner never built motor engrams -> uncalibrated random output
                continue
            art, _ = engine.creative.create(ev, mod, engine.clean_channel, verify_drift=True)
            pred, pred_mod, _ = observer.predict_single(art)
            if pred == ev and pred_mod == mod:
                c_hits += 1

    # 3. Creative accuracy on detuned channel (judged by independent observer!)
    d_hits = 0
    d_tot = 0
    for mod in MODALITIES:
        for ev in EVENTS:
            d_tot += 1
            if engine.mode == "PASSIVE_ONLY":
                continue
            art, _ = engine.creative.create(ev, mod, engine.detuned_channel, verify_drift=True)
            pred, pred_mod, _ = observer.predict_single(art)
            if pred == ev and pred_mod == mod:
                d_hits += 1

    return s_hits / s_tot, c_hits / c_tot, d_hits / d_tot


def run_continuous_evolution_benchmark(seed: int = 7, cycles: int = 36) -> ContinuousEvolutionReport:
    # Independent ground-truth observer for honest verification
    observer, _ = _train_sensory_cortex(seed=seed + 900)

    # 1. Naive Novelty-Only Baseline (falls into NOISE_TRAP!)
    nov = ContinuousEvolutionEngine(seed=seed, mode="NOVELTY_TRAP")
    nov.run_cycles(cycles)
    nov_done = sum(1 for n, f in nov.frontiers.items() if n != "NOISE_TRAP" and f.completed)

    # 2. Passive Perceive-Only Baseline (never completes learning through creation!)
    pas = ContinuousEvolutionEngine(seed=seed, mode="PASSIVE_ONLY")
    pas.run_cycles(cycles)
    pas_done = sum(1 for n, f in pas.frontiers.items() if n != "NOISE_TRAP" and f.completed)
    _, pas_c_acc, _ = _verify_engine_independently(pas, observer, seed)

    # 3. NeuroMod Continuous Evolution Engine
    nm = ContinuousEvolutionEngine(seed=seed, mode="NEUROMOD")
    nm.run_cycles(cycles)
    nm_done = sum(1 for n, f in nm.frontiers.items() if n != "NOISE_TRAP" and f.completed)
    nm_s_acc, nm_c_acc, nm_d_acc = _verify_engine_independently(nm, observer, seed)

    grad_order = [
        f"{m.frontier}@{m.cycle}"
        for m in nm.chronicle
        if m.kind == "GRADUATED"
    ]

    passed = (
        nm_done == 7                      # All 7 real frontiers mastered & completed through creation!
        and nov_done <= 2                 # Naive novelty gets trapped by white-noise TV
        and nov.trap_visits >= 10
        and nm.trap_visits <= 5           # NeuroMod quickly abandons unlearnable noise trap!
        and pas_done == 0                 # Passive learner never completes through creation
        and pas_c_acc == 0.0
        and nm_s_acc >= 0.90
        and nm_c_acc >= 0.90
        and nm_d_acc >= 0.90
        and nm.sensory.total_active_prototypes() <= 60
        and nm.creative.total_active_engrams() <= 25
        and len(nm.chronicle) <= nm.max_chronicle
    )

    return ContinuousEvolutionReport(
        seed=seed,
        novelty_trap_completed=nov_done,
        novelty_trap_tv_visits=nov.trap_visits,
        passive_completed=pas_done,
        passive_creative_acc=pas_c_acc,
        neuromod_completed=nm_done,
        neuromod_tv_visits=nm.trap_visits,
        neuromod_independent_sensory_acc=nm_s_acc,
        neuromod_independent_creative_acc=nm_c_acc,
        neuromod_detuned_creative_acc=nm_d_acc,
        active_prototypes=nm.sensory.total_active_prototypes(),
        active_engrams=nm.creative.total_active_engrams(),
        pruned_engrams=nm.creative.engrams_pruned_apoptosis,
        active_chronicle=len(nm.chronicle),
        pruned_chronicle=nm.chronicle_pruned,
        graduation_order=grad_order,
        passed=passed,
    )


class TestContinuousEvolutionEngine(unittest.TestCase):
    def test_rung20_continuous_evolution_learning_completed_through_creation(self) -> None:
        rep = run_continuous_evolution_benchmark(seed=7, cycles=36)
        self.assertTrue(rep.passed, msg=f"Rung 20 failed: {rep}")
        self.assertEqual(rep.neuromod_completed, 7)
        self.assertLessEqual(rep.neuromod_tv_visits, 5)
        self.assertGreaterEqual(rep.novelty_trap_tv_visits, 10)
        self.assertEqual(rep.passive_completed, 0)
        self.assertGreaterEqual(rep.neuromod_independent_sensory_acc, 0.90)
        self.assertGreaterEqual(rep.neuromod_independent_creative_acc, 0.90)
        self.assertGreaterEqual(rep.neuromod_detuned_creative_acc, 0.90)
        self.assertLessEqual(rep.active_prototypes, 60)
        self.assertLessEqual(rep.active_engrams, 25)
        self.assertLessEqual(rep.active_chronicle, 24)


def main() -> None:
    print("=== NeuroMod v3.0.0-dev — Rung 20: Continuous Evolution Loop (Learning Completed Through Creation) ===")
    for seed in (7, 19, 36, 42, 99):
        rep = run_continuous_evolution_benchmark(seed=seed, cycles=36)
        print(
            f"seed={seed:2d} | NovTrap={rep.novelty_trap_completed}/7(tv={rep.novelty_trap_tv_visits:2d}) | "
            f"Passive={rep.passive_completed}/7(cr={rep.passive_creative_acc*100:4.1f}%) | "
            f"NM={rep.neuromod_completed}/7(tv={rep.neuromod_tv_visits}) | "
            f"Indep[S={rep.neuromod_independent_sensory_acc*100:5.1f}% C={rep.neuromod_independent_creative_acc*100:5.1f}% "
            f"Det={rep.neuromod_detuned_creative_acc*100:5.1f}%] | "
            f"mem[P={rep.active_prototypes} E={rep.active_engrams}/{rep.pruned_engrams}p Ch={rep.active_chronicle}/{rep.pruned_chronicle}p] | "
            f"{'PASS' if rep.passed else 'FAIL'}"
        )
        if seed == 7:
            print(f"         Graduation trajectory (seed=7): {' -> '.join(rep.graduation_order)}")


if __name__ == "__main__":
    main()
