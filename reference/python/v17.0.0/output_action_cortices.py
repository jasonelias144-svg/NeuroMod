from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sensory_cortices import (
    EVENTS,
    MODALITIES,
    MultimodalAssociationCortex,
    MultimodalStimulusGenerator,
    _cosine,
)


# ---------------------------------------------------------------------------
# Actuator Drift / Detuning Channel (Physical World Perturbation)
# ---------------------------------------------------------------------------

@dataclass
class ActuatorChannelState:
    """Simulates physical actuator drift/detuning between motor command and real world output."""

    visual_sign: float = 1.0
    auditory_freq_shift: float = 0.0
    textual_vocab_shift: int = 0
    numerical_sign_flip: float = 1.0
    general_byte_offset: int = 0


# ---------------------------------------------------------------------------
# The 5 Dedicated Output / Creative Action Cortices (Tabula Rasa Motor Spaces)
# ---------------------------------------------------------------------------

class VisualMotorCortex:
    """Synthesizes 6x6 spatial grids from 4 continuous motor weights (no label knowledge)."""

    modality = "VISUAL"

    def random_params(self, rng: random.Random) -> Tuple[float, ...]:
        return tuple(rng.uniform(-2.0, 2.0) for _ in range(4))

    def mutate(self, params: Tuple[float, ...], rng: random.Random, scale: float = 0.8) -> Tuple[float, ...]:
        return tuple(max(-3.0, min(3.0, p + rng.gauss(0.0, scale))) for p in params)

    def synthesize(self, params: Tuple[float, ...], channel: ActuatorChannelState) -> List[List[float]]:
        w_v, w_h, w_c, w_d = params
        sgn = channel.visual_sign
        grid: List[List[float]] = []
        for r in range(6):
            row: List[float] = []
            for c in range(6):
                val = (
                    (w_v * sgn) * (1.0 if c % 2 == 0 else -1.0)
                    + (w_h * sgn) * (1.0 if r % 2 == 0 else -1.0)
                    + (w_c * sgn) * (1.0 if (1 <= r <= 4 and 1 <= c <= 4) else -1.0)
                    + (w_d * sgn) * (1.0 if abs(r - c) <= 1 else -1.0)
                )
                row.append(val)
            grid.append(row)
        return grid


class AuditoryMotorCortex:
    """Synthesizes 32-sample waveforms from (frequency, envelope_slope) motor parameters."""

    modality = "AUDITORY"

    def random_params(self, rng: random.Random) -> Tuple[float, ...]:
        return (rng.uniform(1.0, 14.0), rng.uniform(-2.0, 2.0))

    def mutate(self, params: Tuple[float, ...], rng: random.Random, scale: float = 1.5) -> Tuple[float, ...]:
        freq = max(1.0, min(15.0, params[0] + rng.gauss(0.0, scale)))
        slope = max(-2.5, min(2.5, params[1] + rng.gauss(0.0, scale * 0.4)))
        return (freq, slope)

    def synthesize(self, params: Tuple[float, ...], channel: ActuatorChannelState) -> List[float]:
        n = 32
        freq = max(1.0, min(15.0, params[0] + channel.auditory_freq_shift))
        slope = params[1]
        sig: List[float] = []
        for t in range(n):
            u = t / n
            env = max(0.05, 1.0 + slope * (u - 0.5))
            sig.append(1.5 * env * math.sin(2.0 * math.pi * freq * u))
        return sig


class TextualExpressionCortex:
    """Composes 4-word utterances from observed vocabulary (zero hardcoded label-word mapping)."""

    modality = "TEXTUAL"

    def __init__(self, vocabulary: Sequence[str]) -> None:
        self.vocabulary: List[str] = list(dict.fromkeys(vocabulary)) or ["signal", "status", "field", "event"]

    def random_params(self, rng: random.Random) -> Tuple[float, ...]:
        m = len(self.vocabulary)
        return tuple(float(rng.randrange(m)) for _ in range(4))

    def mutate(self, params: Tuple[float, ...], rng: random.Random, scale: float = 1.0) -> Tuple[float, ...]:
        m = len(self.vocabulary)
        out = list(params)
        n_mut = 1 if scale < 1.0 else 2
        for _ in range(n_mut):
            idx = rng.randrange(len(out))
            out[idx] = float(rng.randrange(m))
        return tuple(out)

    def synthesize(self, params: Tuple[float, ...], channel: ActuatorChannelState) -> str:
        m = len(self.vocabulary)
        words = [self.vocabulary[(int(p) + channel.textual_vocab_shift) % m] for p in params]
        return " ".join(words)


class NumericalActuatorCortex:
    """Emits structured numeric telemetry dicts from 3 continuous signed-log setpoints."""

    modality = "NUMERICAL"

    def random_params(self, rng: random.Random) -> Tuple[float, ...]:
        return tuple(rng.uniform(-6.2, 6.2) for _ in range(3))

    def mutate(self, params: Tuple[float, ...], rng: random.Random, scale: float = 1.2) -> Tuple[float, ...]:
        return tuple(max(-6.5, min(6.5, p + rng.gauss(0.0, scale))) for p in params)

    def synthesize(self, params: Tuple[float, ...], channel: ActuatorChannelState) -> Dict[str, float]:
        sgn = channel.numerical_sign_flip
        def _inv_slog(u: float) -> float:
            return math.copysign(math.expm1(abs(u)), u)
        return {
            "temp": _inv_slog(params[0] * sgn),
            "pressure": _inv_slog(params[1] * sgn),
            "flux": _inv_slog(params[2] * sgn),
        }


class GeneralSynthesisCortex:
    """5th Catch-All Output Cortex: synthesizes raw binary packets (bytes) from byte-profile params."""

    modality = "GENERAL"

    def random_params(self, rng: random.Random) -> Tuple[float, ...]:
        return (rng.uniform(0.0, 255.0), rng.uniform(0.0, 255.0), float(rng.randint(0, 1)))

    def mutate(self, params: Tuple[float, ...], rng: random.Random, scale: float = 28.0) -> Tuple[float, ...]:
        b1 = (params[0] + rng.gauss(0.0, scale)) % 256.0
        b2 = (params[1] + rng.gauss(0.0, scale)) % 256.0
        alt = params[2] if rng.random() > 0.25 else (1.0 - params[2])
        return (b1, b2, alt)

    def synthesize(self, params: Tuple[float, ...], channel: ActuatorChannelState) -> bytes:
        b1 = int(params[0]) % 256
        b2 = int(params[1]) % 256
        alt = int(params[2]) == 1
        off = channel.general_byte_offset
        out = bytearray(24)
        if alt:
            for i in range(24):
                out[i] = ((b1 if i % 2 == 0 else b2) + off) % 256
        else:
            lo, hi = min(b1, b2), max(b1, b2)
            span = max(1, hi - lo)
            for i in range(24):
                val = lo + ((i * 7) % span)
                out[i] = (val + off) % 256
        return bytes(out)


# ---------------------------------------------------------------------------
# Motor Engram + Closed-Loop Creative Action Controller (with Motor Apoptosis)
# ---------------------------------------------------------------------------

@dataclass
class MotorEngram:
    target_event: str
    modality: str
    params: Tuple[float, ...]
    alignment_score: float
    uses: int = 1
    last_tick: int = 0


class MultimodalCreativeController:
    """
    NeuroMod v3.0 Output & Creative Action System:
      - Couples 5 dedicated output cortices to Rung 18's Sensory Cortices via an
        Efference-Copy Self-Check loop (perceiving its own creations before committing).
      - Maintains a bounded MotorEngram store per modality with Motor Apoptosis.
      - Supports Cross-Modal Translation: sense(mod_A) -> understand -> create(mod_B).
      - Automatically detects Actuator Drift / Instrument Detuning via efference-copy
        mismatch and recalibrates on the fly.
    """

    def __init__(
        self,
        sensory_cortex: MultimodalAssociationCortex,
        vocabulary: Sequence[str],
        max_engrams_per_modality: int = 6,
        seed: int = 7,
    ) -> None:
        self.sensory = sensory_cortex
        self.rng = random.Random(seed)
        self.max_engrams_per_modality = max_engrams_per_modality
        self.outputs: Dict[str, Any] = {
            "VISUAL": VisualMotorCortex(),
            "AUDITORY": AuditoryMotorCortex(),
            "TEXTUAL": TextualExpressionCortex(vocabulary),
            "NUMERICAL": NumericalActuatorCortex(),
            "GENERAL": GeneralSynthesisCortex(),
        }
        self.engrams: Dict[str, List[MotorEngram]] = {m: [] for m in MODALITIES}
        self.tick = 0
        self.engrams_spawned = 0
        self.engrams_pruned_apoptosis = 0
        self.drift_recalibrations = 0

    def _efference_score(self, artifact: Any, target_event: str, expected_modality: str) -> float:
        """
        Efference-Copy Self-Check: perceive our own synthesized artifact through Rung 18's
        sensory cortices and measure how cleanly it evokes target_event over competing events.
        """
        percept = self.sensory.router.sense(artifact)
        if percept.modality != expected_modality:
            return -1.0
        scores = self.sensory._score_percept(percept)
        target_s = scores.get(target_event, -1.0)
        best_other = max(v for k, v in scores.items() if k != target_event)
        # Reward both absolute resonance with target_event AND separation margin from other events
        return target_s + 0.85 * (target_s - best_other) + 0.15 * percept.signal_clarity

    def _store_engram(self, modality: str, target_event: str, params: Tuple[float, ...], score: float) -> None:
        bucket = self.engrams[modality]
        bucket.append(
            MotorEngram(
                target_event=target_event,
                modality=modality,
                params=params,
                alignment_score=score,
                uses=1,
                last_tick=self.tick,
            )
        )
        self.engrams_spawned += 1

        # Motor Apoptosis: keep motor engram store strictly O(1) bounded per modality
        if len(bucket) > self.max_engrams_per_modality:
            ev_counts: Dict[str, int] = {}
            for e in bucket:
                ev_counts[e.target_event] = ev_counts.get(e.target_event, 0) + 1
            prunable = [e for e in bucket if ev_counts[e.target_event] > 1]
            victim = min(prunable if prunable else bucket, key=lambda e: (e.alignment_score, e.last_tick))
            bucket.remove(victim)
            self.engrams_pruned_apoptosis += 1

    def _synthesize_with_efference_search(
        self,
        target_event: str,
        modality: str,
        channel: ActuatorChannelState,
        seed_params: Optional[Tuple[float, ...]] = None,
        n_explore: int = 36,
        n_refine: int = 24,
    ) -> Tuple[Any, Tuple[float, ...], float]:
        motor = self.outputs[modality]
        best_params = seed_params if seed_params is not None else motor.random_params(self.rng)
        best_art = motor.synthesize(best_params, channel)
        best_score = self._efference_score(best_art, target_event, modality)

        # Phase A: Broad exploratory motor babbling
        for _ in range(n_explore):
            cand = motor.random_params(self.rng)
            art = motor.synthesize(cand, channel)
            sc = self._efference_score(art, target_event, modality)
            if sc > best_score:
                best_score = sc
                best_params = cand
                best_art = art

        # Phase B: Local evolutionary refinement around best motor program
        for step in range(n_refine):
            decay = 1.0 - 0.6 * (step / max(1, n_refine))
            scale = (0.7 if modality == "VISUAL" else 1.4 if modality == "AUDITORY" else 1.0 if modality == "TEXTUAL" else 1.0 if modality == "NUMERICAL" else 22.0) * decay
            cand = motor.mutate(best_params, self.rng, scale=scale)
            art = motor.synthesize(cand, channel)
            sc = self._efference_score(art, target_event, modality)
            if sc > best_score:
                best_score = sc
                best_params = cand
                best_art = art

        return best_art, best_params, best_score

    def create(
        self,
        target_event: str,
        target_modality: str,
        channel: ActuatorChannelState,
        verify_drift: bool = True,
    ) -> Tuple[Any, float]:
        """
        Create an artifact expressing `target_event` in `target_modality`.
        Uses cached MotorEngram if efference-copy confirms it still evokes target_event;
        otherwise triggers closed-loop efference-copy search & Motor Apoptosis.
        """
        self.tick += 1
        motor = self.outputs[target_modality]
        existing = [e for e in self.engrams[target_modality] if e.target_event == target_event]

        if existing:
            best_e = max(existing, key=lambda e: (e.alignment_score, e.last_tick))
            art = motor.synthesize(best_e.params, channel)
            if not verify_drift:
                best_e.uses += 1
                best_e.last_tick = self.tick
                return art, best_e.alignment_score

            # Efference-Copy Self-Check on cached motor program
            pred_ev, _, _ = self.sensory.predict_single(art)
            live_score = self._efference_score(art, target_event, target_modality)
            if pred_ev == target_event and live_score >= 0.55:
                best_e.uses += 1
                best_e.last_tick = self.tick
                best_e.alignment_score = live_score
                return art, live_score

            # Drift detected! Re-adapt motor parameters online and let Apoptosis prune stale engram
            best_e.alignment_score = live_score  # Mark stale engram weak for apoptosis
            self.drift_recalibrations += 1
            art, params, score = self._synthesize_with_efference_search(
                target_event, target_modality, channel, seed_params=None
            )
            self._store_engram(target_modality, target_event, params, score)
            return art, score

        # First-time creation for (target_event, target_modality): learn by self-perception!
        art, params, score = self._synthesize_with_efference_search(
            target_event, target_modality, channel
        )
        self._store_engram(target_modality, target_event, params, score)
        return art, score

    def translate_cross_modal(
        self,
        raw_input: Any,
        target_modality: str,
        channel: ActuatorChannelState,
    ) -> Tuple[Any, str, str]:
        """Full perception-to-creation loop: sense(mod_A) -> understand -> create(mod_B)."""
        perceived_event, src_modality, _ = self.sensory.predict_single(raw_input)
        artifact, _ = self.create(perceived_event, target_modality, channel, verify_drift=True)
        return artifact, src_modality, perceived_event

    def total_active_engrams(self) -> int:
        return sum(len(v) for v in self.engrams.values())


# ---------------------------------------------------------------------------
# Baseline: Open-Loop / Blind Motor Generator (No Efference-Copy Self-Check)
# ---------------------------------------------------------------------------

class OpenLoopMotorBaseline:
    """Emits fixed random uncalibrated motor parameters without perceiving its own output."""

    def __init__(self, vocabulary: Sequence[str], seed: int = 7) -> None:
        self.rng = random.Random(seed)
        self.outputs: Dict[str, Any] = {
            "VISUAL": VisualMotorCortex(),
            "AUDITORY": AuditoryMotorCortex(),
            "TEXTUAL": TextualExpressionCortex(vocabulary),
            "NUMERICAL": NumericalActuatorCortex(),
            "GENERAL": GeneralSynthesisCortex(),
        }
        self.fixed_params: Dict[Tuple[str, str], Tuple[float, ...]] = {}
        for mod in MODALITIES:
            for ev in EVENTS:
                self.fixed_params[(mod, ev)] = self.outputs[mod].random_params(self.rng)

    def create(self, target_event: str, target_modality: str, channel: ActuatorChannelState) -> Any:
        params = self.fixed_params[(target_modality, target_event)]
        return self.outputs[target_modality].synthesize(params, channel)


# ---------------------------------------------------------------------------
# Benchmark Runner (Rung 19)
# ---------------------------------------------------------------------------

@dataclass
class OutputActionReport:
    seed: int
    open_loop_creation_acc: float
    neuromod_creation_acc: float
    per_modality_creation_acc: Dict[str, float]
    cross_modal_translation_acc: float
    drifted_open_loop_acc: float
    drifted_neuromod_acc: float
    drift_recalibrations: int
    active_engrams: int
    pruned_engrams: int
    passed: bool


def _train_sensory_cortex(seed: int) -> Tuple[MultimodalAssociationCortex, List[str]]:
    gen = MultimodalStimulusGenerator(seed=seed)
    cortex = MultimodalAssociationCortex(max_prototypes_per_cortex=12, spawn_threshold=0.80)
    vocab: List[str] = []
    for _ in range(12):
        for mod in MODALITIES:
            for ev in EVENTS:
                raw = gen.sample_by_modality(mod, ev)
                cortex.learn(raw, ev)
                if mod == "TEXTUAL" and isinstance(raw, str):
                    vocab.extend(raw.split())
    return cortex, list(dict.fromkeys(vocab))


def run_output_action_benchmark(seed: int = 7) -> OutputActionReport:
    # 1. Train NeuroMod's own sensory cortex + an INDEPENDENT ground-truth observer cortex!
    agent_sensory, observed_vocab = _train_sensory_cortex(seed=seed)
    independent_observer, _ = _train_sensory_cortex(seed=seed + 500)

    controller = MultimodalCreativeController(
        sensory_cortex=agent_sensory,
        vocabulary=observed_vocab,
        max_engrams_per_modality=5,  # 4 events + 1 spare slot -> forces Motor Apoptosis on drift!
        seed=seed + 11,
    )
    open_loop = OpenLoopMotorBaseline(vocabulary=observed_vocab, seed=seed + 23)
    clean_channel = ActuatorChannelState()

    # Phase 1: Self-Supervised Creation across all 5 output modalities (verified by independent observer!)
    ol_hits = 0
    nm_hits = 0
    total_c = 0
    per_mod_hits = {m: 0 for m in MODALITIES}
    per_mod_tot = {m: 0 for m in MODALITIES}

    for mod in MODALITIES:
        for ev in EVENTS:
            total_c += 1
            per_mod_tot[mod] += 1
            ol_art = open_loop.create(ev, mod, clean_channel)
            ol_pred, _, _ = independent_observer.predict_single(ol_art)
            if ol_pred == ev:
                ol_hits += 1

            nm_art, _ = controller.create(ev, mod, clean_channel, verify_drift=True)
            nm_pred, _, _ = independent_observer.predict_single(nm_art)
            if nm_pred == ev:
                nm_hits += 1
                per_mod_hits[mod] += 1

    # Phase 2: Cross-Modal Translation (sense in mod_A -> translate & create in mod_B!)
    gen_eval = MultimodalStimulusGenerator(seed=seed + 77)
    rng_t = random.Random(seed + 88)
    trans_hits = 0
    trans_total = 30
    for _ in range(trans_total):
        ev = rng_t.choice(EVENTS)
        src_mod, dst_mod = rng_t.sample(MODALITIES, 2)
        raw_in = gen_eval.sample_by_modality(src_mod, ev)
        out_art, _, _ = controller.translate_cross_modal(raw_in, dst_mod, clean_channel)
        obs_pred, obs_mod, _ = independent_observer.predict_single(out_art)
        if obs_pred == ev and obs_mod == dst_mod:
            trans_hits += 1

    # Phase 3: Actuator Drift / Instrument Detuning!
    # Every physical output channel shifts/inverts; open-loop freezes, NeuroMod detects via
    # efference-copy mismatch, recalibrates, and Motor Apoptosis prunes stale engrams!
    drifted_channel = ActuatorChannelState(
        visual_sign=-1.0,          # Visual display inverted
        auditory_freq_shift=3.5,   # Audio synthesizer detuned upward
        textual_vocab_shift=7,     # Lexical output mapping shifted
        numerical_sign_flip=-1.0,  # Actuator polarity reversed
        general_byte_offset=96,    # Wire byte-stream offset shifted
    )

    # Frozen (non-efference) check on drifted channel vs. NeuroMod efference-copy self-check
    drifted_frozen_hits = 0
    drifted_nm_hits = 0
    drift_total = 0
    for mod in MODALITIES:
        for ev in EVENTS:
            drift_total += 1
            # What happens if you reuse old motor engrams without efference-copy check?
            frozen_art, _ = controller.create(ev, mod, drifted_channel, verify_drift=False)
            if independent_observer.predict_single(frozen_art)[0] == ev:
                drifted_frozen_hits += 1

            # Now run WITH efference-copy self-check & online motor recalibration!
            adapted_art, _ = controller.create(ev, mod, drifted_channel, verify_drift=True)
            if independent_observer.predict_single(adapted_art)[0] == ev:
                drifted_nm_hits += 1

    ol_acc = ol_hits / total_c
    nm_acc = nm_hits / total_c
    trans_acc = trans_hits / trans_total
    drifted_frozen_acc = drifted_frozen_hits / drift_total
    drifted_nm_acc = drifted_nm_hits / drift_total
    per_mod_acc = {m: round(per_mod_hits[m] / per_mod_tot[m], 3) for m in MODALITIES}

    passed = (
        nm_acc >= 0.90
        and nm_acc > ol_acc + 0.45
        and trans_acc >= 0.90
        and drifted_nm_acc >= 0.90
        and drifted_nm_acc > drifted_frozen_acc + 0.40
        and controller.engrams_pruned_apoptosis > 0
        and all(len(v) <= controller.max_engrams_per_modality for v in controller.engrams.values())
    )

    return OutputActionReport(
        seed=seed,
        open_loop_creation_acc=ol_acc,
        neuromod_creation_acc=nm_acc,
        per_modality_creation_acc=per_mod_acc,
        cross_modal_translation_acc=trans_acc,
        drifted_open_loop_acc=drifted_frozen_acc,
        drifted_neuromod_acc=drifted_nm_acc,
        drift_recalibrations=controller.drift_recalibrations,
        active_engrams=controller.total_active_engrams(),
        pruned_engrams=controller.engrams_pruned_apoptosis,
        passed=passed,
    )


class TestOutputActionCortices(unittest.TestCase):
    def test_rung19_five_output_cortices_translation_and_drift(self) -> None:
        rep = run_output_action_benchmark(seed=7)
        self.assertTrue(rep.passed, msg=f"Rung 19 failed: {rep}")
        self.assertGreaterEqual(rep.neuromod_creation_acc, 0.90)
        self.assertGreater(rep.neuromod_creation_acc, rep.open_loop_creation_acc + 0.45)
        self.assertGreaterEqual(rep.cross_modal_translation_acc, 0.90)
        self.assertGreaterEqual(rep.drifted_neuromod_acc, 0.90)
        self.assertGreater(rep.drifted_neuromod_acc, rep.drifted_open_loop_acc + 0.40)
        self.assertGreater(rep.pruned_engrams, 0)
        self.assertLessEqual(rep.active_engrams, 25)


def main() -> None:
    print("=== NeuroMod v3.0.0-dev — Rung 19: 5-Cortex Output, Cross-Modal Translation & Efference-Copy ===")
    for seed in (7, 19, 36, 42, 99):
        rep = run_output_action_benchmark(seed=seed)
        pm = " ".join(f"{k[:3]}={v*100:.0f}%" for k, v in rep.per_modality_creation_acc.items())
        print(
            f"seed={seed:2d} | OpenLoop={rep.open_loop_creation_acc*100:5.1f}% | "
            f"NM-Create={rep.neuromod_creation_acc*100:5.1f}% | Translate={rep.cross_modal_translation_acc*100:5.1f}% | "
            f"Drift(Frozen->NM)={rep.drifted_open_loop_acc*100:4.1f}%->{rep.drifted_neuromod_acc*100:5.1f}% | "
            f"[{pm}] | recal={rep.drift_recalibrations:2d} | engrams={rep.active_engrams}/{rep.pruned_engrams}p | "
            f"{'PASS' if rep.passed else 'FAIL'}"
        )


if __name__ == "__main__":
    main()
