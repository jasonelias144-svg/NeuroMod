"""
NeuroMod v5.0.0 — Rung 30: Data / Interpretation / Perspective & Worldview-Linked Spiral Learning
==================================================================================================

Formalizes the triad of Data, Interpretation, and Perspective connected directly
to a growing Worldview via the Spiral Method of Learning:
  1. Immutable `RawData` Records (O(1) bounded archive):
     - Preserves raw sensory/event observations untouched so they can be revisited
       under richer future perspectives without destructive overwriting.
  2. `Worldview` -> Immediate `PerspectiveLens`:
     - The macro `Worldview` (global structural laws, latent causal axes, relational
       invariants, and confidence weights) directly compiles the immediate
       `PerspectiveLens` of the moment: feature salience weights, relational basis
       operators, and version stamp.
  3. Versioned `Interpretation` & Spiral Reflection Loop:
     - Every interpretation is stamped with `perspective_version`.
     - When the `Worldview` assimilates a new macro-law, the `SpiralReflectionEngine`
       systematically revisits archived `RawData` whose interpretations are stale,
       re-projects them through the new `PerspectiveLens`, discovers previously
       unrecognized latent patterns, revises their interpretations, and feeds those
       retroactive discoveries back upward to sharpen the `Worldview`.

Run benchmark & unit tests:
    python3 spiral_perspective_sim.py
    python3 -m unittest spiral_perspective_sim.py
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# 1. Core Triad: RawData, Worldview -> PerspectiveLens, Versioned Interpretation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RawData:
    """Immutable raw observation stored so future perspectives can re-examine it."""
    data_id: str
    epoch: int
    context_tag: int                 # 0 or 1 environmental regime
    features: Tuple[float, ...]      # 12D raw sensory vector (dims 0..3 surface, 4..11 latent)
    true_label: int                  # Ground-truth latent class (0..3), hidden during inference
    true_patterns: Tuple[str, ...]   # Ground-truth latent patterns present in this raw record


@dataclass
class WorldviewLaw:
    """A macro-level structural principle stored in the Worldview."""
    law_id: str
    kind: str                        # "SURFACE", "PRECURSOR_AXIS", "RELATIONAL_PRODUCT", "CONTEXT_GATE"
    dims: Tuple[int, ...]
    weight_vec: Tuple[float, ...]    # Learned direction / operator weights
    confidence: float = 0.5
    evidence_count: int = 1
    epoch_discovered: int = 0


@dataclass(frozen=True)
class PerspectiveLens:
    """
    The immediate lens of perception of the moment, compiled DIRECTLY from the
    current Worldview and conditioned on immediate context.
    """
    worldview_version: int
    context_tag: int
    salience_weights: Tuple[float, ...]           # 12D attention mask over raw features
    active_laws: Tuple[WorldviewLaw, ...]         # Macro-laws active in this perceptual frame
    relational_focus: Tuple[str, ...]             # Pattern families visible through this lens


@dataclass
class Interpretation:
    """A revisable, perspective-stamped interpretation of a RawData record."""
    data_id: str
    predicted_label: int
    detected_patterns: Tuple[str, ...]
    confidence: float
    perspective_version: int
    revision_count: int = 0
    history: List[Tuple[int, int, Tuple[str, ...]]] = field(default_factory=list)


class EvolvingWorldview:
    """
    Large-picture understanding of the world that grows over time (strictly O(1)
    bounded at `max_laws=12`) and directly generates the immediate `PerspectiveLens`.
    """

    def __init__(self, max_laws: int = 12) -> None:
        self.max_laws = max_laws
        self.version: int = 1
        self.laws: Dict[str, WorldviewLaw] = {}
        self.apoptosis_pruned: int = 0

        # Class prototypes learned in the worldview's projected perceptual space
        # Mapping: class_id -> (running_mean_vec, count)
        self.class_centroids: Dict[int, List[float]] = {}
        self.class_counts: Dict[int, int] = {}

        # Bootstrap Law 0: Surface perception (dims 0..3) — what any naive observer sees on Day 1
        self.assimilate_law(
            WorldviewLaw(
                law_id="LAW_0_SURFACE",
                kind="SURFACE",
                dims=(0, 1, 2, 3),
                weight_vec=(1.0, 1.0, 1.0, 1.0),
                confidence=0.80,
                evidence_count=4,
                epoch_discovered=0,
            ),
            bump_version=False,
        )

    def assimilate_law(self, law: WorldviewLaw, bump_version: bool = True) -> bool:
        """Adds or strengthens a macro-law in the Worldview; enforces O(1) apoptosis."""
        is_new = law.law_id not in self.laws
        if is_new:
            self.laws[law.law_id] = law
            if len(self.laws) > self.max_laws:
                victim = min(
                    (lid for lid in self.laws if lid != "LAW_0_SURFACE"),
                    key=lambda lid: (self.laws[lid].confidence, self.laws[lid].evidence_count),
                )
                del self.laws[victim]
                self.apoptosis_pruned += 1
        else:
            old = self.laws[law.law_id]
            alpha = 0.35
            blended = tuple(
                (1.0 - alpha) * a + alpha * b for a, b in zip(old.weight_vec, law.weight_vec)
            )
            old.weight_vec = blended
            old.confidence = min(1.0, 0.7 * old.confidence + 0.3 * law.confidence + 0.03)
            old.evidence_count += law.evidence_count

        if bump_version and is_new:
            self.version += 1
            return True
        return False

    def derive_perspective(self, context_tag: int) -> PerspectiveLens:
        """
        Compiles the immediate `PerspectiveLens` directly from the current `Worldview`.
        Dimensions not yet understood by any Worldview law remain low-salience background
        noise; dimensions integrated into Worldview laws come into sharp focus.
        """
        salience = [0.05] * 12
        active: List[WorldviewLaw] = []
        focus: List[str] = []

        for law in self.laws.values():
            active.append(law)
            focus.append(law.kind)
            boost = 0.25 + 0.75 * law.confidence
            for d in law.dims:
                if 0 <= d < 12:
                    salience[d] = max(salience[d], boost)

        return PerspectiveLens(
            worldview_version=self.version,
            context_tag=context_tag,
            salience_weights=tuple(salience),
            active_laws=tuple(active),
            relational_focus=tuple(sorted(set(focus))),
        )

    def project_through_lens(self, raw: RawData, lens: PerspectiveLens) -> Tuple[List[float], Tuple[str, ...]]:
        """
        Projects immutable `RawData` through the `PerspectiveLens` into an interpretive
        feature representation + list of patterns brought into attention by this lens.
        """
        # 12 weighted base dims + 4 derived relational slots (one per macro-law)
        proj = [raw.features[i] * lens.salience_weights[i] for i in range(12)]
        derived = [0.0, 0.0, 0.0, 0.0]
        patterns: List[str] = ["SURFACE_SIGNAL"]

        for law in lens.active_laws:
            if law.kind == "SURFACE":
                derived[0] = sum(raw.features[d] * w for d, w in zip(law.dims, law.weight_vec)) * 0.25
            elif law.kind == "PRECURSOR_AXIS":
                # Hidden precursor axis (dims 4, 5)
                score = sum(raw.features[d] * w for d, w in zip(law.dims, law.weight_vec))
                derived[1] = score * 2.2
                if abs(score) >= 0.45:
                    patterns.append("LATENT_PRECURSOR")
            elif law.kind == "RELATIONAL_PRODUCT":
                # Non-linear cross-dimension relational parity: (f6*f8 + f7*f9)
                d0, d1, d2, d3 = law.dims
                rel = raw.features[d0] * raw.features[d2] + raw.features[d1] * raw.features[d3]
                derived[2] = rel * 2.6
                if abs(rel) >= 0.35:
                    patterns.append("RELATIONAL_PARITY")
            elif law.kind == "CONTEXT_GATE":
                # Context-modulated deep regime interaction (dims 10, 11 x context sign)
                sign = 1.0 if lens.context_tag == 1 else -1.0
                score = sign * sum(raw.features[d] * w for d, w in zip(law.dims, law.weight_vec))
                derived[3] = score * 2.5
                if abs(score) >= 0.45:
                    patterns.append("CONTEXT_MODULATION")

        return proj + derived, tuple(sorted(set(patterns)))

    def update_prototype(self, label: int, projected_vec: Sequence[float], weight: float = 1.0) -> None:
        if label not in self.class_centroids:
            self.class_centroids[label] = list(projected_vec)
            self.class_counts[label] = 1
        else:
            c = self.class_counts[label]
            lr = min(0.45, weight / (1.0 + 0.18 * c))
            cent = self.class_centroids[label]
            for i in range(len(cent)):
                cent[i] = (1.0 - lr) * cent[i] + lr * projected_vec[i]
            self.class_counts[label] = c + 1

    def classify_projected(self, projected_vec: Sequence[float]) -> Tuple[int, float]:
        if not self.class_centroids:
            return 0, 0.0
        best_lbl = 0
        best_sim = -1e9
        second_sim = -1e9
        norm_q = math.sqrt(sum(x * x for x in projected_vec)) + 1e-9
        for lbl, cent in self.class_centroids.items():
            norm_c = math.sqrt(sum(x * x for x in cent)) + 1e-9
            sim = sum(a * b for a, b in zip(projected_vec, cent)) / (norm_q * norm_c)
            if sim > best_sim:
                second_sim = best_sim
                best_sim = sim
                best_lbl = lbl
            elif sim > second_sim:
                second_sim = sim
        margin = max(0.0, best_sim - second_sim)
        conf = max(0.0, min(1.0, 0.5 * (best_sim + 1.0) * (0.5 + margin)))
        return best_lbl, conf


# ---------------------------------------------------------------------------
# 2. Spiral Discovery Environment (4 Seasons, 3 Hidden Macro-Laws)
# ---------------------------------------------------------------------------

class SpiralDiscoveryEnvironment:
    """
    Generates 12D raw observations where ALL latent signals exist in the data from
    Epoch 1 onward, but the macro-laws governing them are only revealed gradually
    across Epochs 1 -> 4:
      - Epoch 1 (Surface Era): Only surface observations + noisy surface hints.
      - Epoch 2 (Revelation 1): Macro-clue reveals Law 1 (Precursor Axis on dims 4, 5).
      - Epoch 3 (Revelation 2): Macro-clue reveals Law 2 (Relational Parity on dims 6,7,8,9).
      - Epoch 4 (Revelation 3 + Scarce-Label Mastery Test): Reveals Law 3 (Context Gate
        on dims 10, 11) and tests both retroactive re-interpretation of Epochs 1..3 AND
        forward prediction on unseen Epoch-4 records.
    """

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        self.seq = 0

        # True hidden class rules in latent space:
        #   class 0: base surface A, negative precursor, negative parity
        #   class 1: base surface A, POSITIVE precursor (hidden flip!)
        #   class 2: base surface B, POSITIVE relational parity (hidden flip!)
        #   class 3: base surface B, POSITIVE context-modulated gate (hidden flip!)
        # Notice: Classes 0 & 1 share the EXACT same surface dims (0..3)!
        #         Classes 2 & 3 share the EXACT same surface dims (0..3)!
        # Without the Worldview laws -> Perspective lens, surface dims alone CANNOT
        # separate (0 vs 1) or (2 vs 3)!
        self.surface_a = self._rand_unit(4)
        self.surface_b = tuple(-x for x in self.surface_a)
        self.precursor_dir = self._rand_unit(2)
        self.context_dir = self._rand_unit(2)

    def _rand_unit(self, dim: int) -> Tuple[float, ...]:
        v = [self.rng.gauss(0.0, 1.0) for _ in range(dim)]
        n = math.sqrt(sum(x * x for x in v)) + 1e-9
        return tuple(x / n for x in v)

    def _make_record(self, epoch: int, label: int) -> RawData:
        self.seq += 1
        ctx = self.rng.randrange(2)
        ctx_sign = 1.0 if ctx == 1 else -1.0
        patterns = ["SURFACE_SIGNAL"]

        # Dims 0..3: Surface features (deliberately ambiguous between 0/1 and 2/3!)
        base_s = self.surface_a if label in (0, 1) else self.surface_b
        f_surf = [x + self.rng.gauss(0.0, 0.32) for x in base_s]

        # Dims 4..5: Latent Precursor Axis (separates class 1 from class 0)
        prec_mag = 1.15 if label == 1 else (-0.85 if label == 0 else self.rng.uniform(-0.2, 0.2))
        f_prec = [prec_mag * x + self.rng.gauss(0.0, 0.42) for x in self.precursor_dir]
        if abs(prec_mag) >= 0.45:
            patterns.append("LATENT_PRECURSOR")

        # Dims 6..9: Latent Relational Parity (f6*f8 + f7*f9 > 0 for class 2, < 0 for class 3/0/1)
        u0, u1 = self.rng.choice([-0.85, 0.85]), self.rng.choice([-0.85, 0.85])
        rel_sign = 1.0 if label == 2 else -1.0
        f_rel = [
            u0 + self.rng.gauss(0.0, 0.34),
            u1 + self.rng.gauss(0.0, 0.34),
            rel_sign * u0 + self.rng.gauss(0.0, 0.34),
            rel_sign * u1 + self.rng.gauss(0.0, 0.34),
        ]
        patterns.append("RELATIONAL_PARITY")

        # Dims 10..11: Context-Modulated Gate (ctx_sign * dot(f_ctx, context_dir) > 0 for class 3)
        c_mag = 1.15 * ctx_sign if label == 3 else (-0.85 * ctx_sign if label == 2 else 0.0)
        f_ctx = [c_mag * x + self.rng.gauss(0.0, 0.42) for x in self.context_dir]
        if abs(c_mag) >= 0.45:
            patterns.append("CONTEXT_MODULATION")

        return RawData(
            data_id=f"DATA_{self.seq:04d}",
            epoch=epoch,
            context_tag=ctx,
            features=tuple(f_surf + f_prec + f_rel + f_ctx),
            true_label=label,
            true_patterns=tuple(sorted(set(patterns))),
        )

    def get_revelation_law(self, epoch: int) -> Optional[WorldviewLaw]:
        """Macro-structural discovery unlocked at the start of Epochs 2, 3, and 4."""
        if epoch == 2:
            return WorldviewLaw(
                law_id="LAW_1_PRECURSOR",
                kind="PRECURSOR_AXIS",
                dims=(4, 5),
                weight_vec=self.precursor_dir,
                confidence=0.88,
                evidence_count=3,
                epoch_discovered=2,
            )
        if epoch == 3:
            return WorldviewLaw(
                law_id="LAW_2_RELATIONAL",
                kind="RELATIONAL_PRODUCT",
                dims=(6, 7, 8, 9),
                weight_vec=(1.0, 1.0, 1.0, 1.0),
                confidence=0.90,
                evidence_count=3,
                epoch_discovered=3,
            )
        if epoch == 4:
            return WorldviewLaw(
                law_id="LAW_3_CONTEXT_GATE",
                kind="CONTEXT_GATE",
                dims=(10, 11),
                weight_vec=self.context_dir,
                confidence=0.90,
                evidence_count=3,
                epoch_discovered=4,
            )
        return None

    def generate_epoch_stream(self, epoch: int, n_records: int) -> List[RawData]:
        return [self._make_record(epoch, self.rng.randrange(4)) for _ in range(n_records)]


# ---------------------------------------------------------------------------
# 3. Agents: StaticLens vs. ForwardOnlyWorldview vs. NeuroModSpiralPerspective
# ---------------------------------------------------------------------------

class BasePerspectiveAgent:
    """Shared bounded storage & interpretation helpers."""

    def __init__(self, max_archive: int = 64) -> None:
        self.max_archive = max_archive
        self.worldview = EvolvingWorldview(max_laws=12)
        self.raw_archive: Dict[str, RawData] = {}
        self.archive_order: List[str] = []
        self.interpretations: Dict[str, Interpretation] = {}
        self.archive_pruned: int = 0
        self.spiral_revisions: int = 0
        self.new_patterns_discovered: int = 0

    def _store_raw(self, raw: RawData) -> None:
        if raw.data_id not in self.raw_archive:
            self.raw_archive[raw.data_id] = raw
            self.archive_order.append(raw.data_id)
            if len(self.archive_order) > self.max_archive:
                old_id = self.archive_order.pop(0)
                self.raw_archive.pop(old_id, None)
                self.interpretations.pop(old_id, None)
                self.archive_pruned += 1

    def interpret_record(self, raw: RawData, supervised_label: Optional[int] = None) -> Interpretation:
        lens = self.worldview.derive_perspective(raw.context_tag)
        proj, patterns = self.worldview.project_through_lens(raw, lens)
        pred, conf = self.worldview.classify_projected(proj)

        if supervised_label is not None:
            self.worldview.update_prototype(supervised_label, proj, weight=1.0)
            # Re-classify after prototype update for clean record
            pred, conf = self.worldview.classify_projected(proj)

        self._store_raw(raw)
        interp = Interpretation(
            data_id=raw.data_id,
            predicted_label=pred,
            detected_patterns=patterns,
            confidence=conf,
            perspective_version=lens.worldview_version,
            revision_count=0,
            history=[(lens.worldview_version, pred, patterns)],
        )
        self.interpretations[raw.data_id] = interp
        return interp

    def on_worldview_revelation(self, law: WorldviewLaw, anchor_examples: Sequence[RawData]) -> None:
        raise NotImplementedError

    def predict_unseen(self, raw: RawData) -> Tuple[int, Tuple[str, ...]]:
        lens = self.worldview.derive_perspective(raw.context_tag)
        proj, patterns = self.worldview.project_through_lens(raw, lens)
        pred, _ = self.worldview.classify_projected(proj)
        return pred, patterns


class StaticLensBaseline(BasePerspectiveAgent):
    """Fixed Pass-1 surface lens: ignores worldview evolution and never revisits old data."""

    def on_worldview_revelation(self, law: WorldviewLaw, anchor_examples: Sequence[RawData]) -> None:
        # Still sees the same anchor examples through its frozen surface lens
        for ex in anchor_examples:
            self.interpret_record(ex, supervised_label=ex.true_label)


class ForwardOnlyWorldviewBaseline(BasePerspectiveAgent):
    """
    Assimilates new Worldview laws and updates its PerspectiveLens for FUTURE data,
    but NEVER executes a Spiral Reflection Pass over archived RawData.
    """

    def on_worldview_revelation(self, law: WorldviewLaw, anchor_examples: Sequence[RawData]) -> None:
        self.worldview.assimilate_law(law, bump_version=True)
        # Re-seed prototypes ONLY from the tiny set of new revelation anchors (no spiral revisit)
        self.worldview.class_centroids.clear()
        self.worldview.class_counts.clear()
        for ex in anchor_examples:
            self.interpret_record(ex, supervised_label=ex.true_label)


class NeuroModSpiralPerspectiveAgent(BasePerspectiveAgent):
    """
    Full Worldview -> Perspective -> Spiral Re-Interpretation Loop:
      1. Assimilates new macro-laws into `Worldview`, bumping `worldview.version`.
      2. Derives a sharper `PerspectiveLens` directly from the evolved `Worldview`.
      3. Executes a systematic Spiral Reflection Pass over stale archived `RawData`:
         - Re-projects old `RawData` through the new `PerspectiveLens`.
         - Detects newly visible latent patterns missed on earlier passes.
         - Revises stale `Interpretation` records (tracking full revision history).
         - Feeds high-confidence retroactive discoveries back upward to sharpen
           the `Worldview` prototypes (self-reinforcing hermeneutic spiral!).
    """

    def on_worldview_revelation(self, law: WorldviewLaw, anchor_examples: Sequence[RawData]) -> None:
        bumped = self.worldview.assimilate_law(law, bump_version=True)
        # Re-anchor prototypes in the newly expanded perceptual space
        self.worldview.class_centroids.clear()
        self.worldview.class_counts.clear()
        for ex in anchor_examples:
            lens = self.worldview.derive_perspective(ex.context_tag)
            proj, _ = self.worldview.project_through_lens(ex, lens)
            self.worldview.update_prototype(ex.true_label, proj, weight=1.5)
            self.interpret_record(ex, supervised_label=ex.true_label)

        if bumped:
            self.run_spiral_reflection_pass(max_revisits=64)

    def run_spiral_reflection_pass(self, max_revisits: int = 64) -> int:
        """
        Systematically revisits archived `RawData` whose `perspective_version` lags
        behind the current `Worldview` version, revising interpretations and feeding
        high-confidence retroactive discoveries back into the `Worldview`.
        """
        stale_ids = [
            did for did in self.archive_order
            if did in self.interpretations
            and self.interpretations[did].perspective_version < self.worldview.version
        ][:max_revisits]

        revised_here = 0
        # Two micro-sweeps: first revise interpretations under the new lens,
        # then feed high-confidence discoveries back into Worldview prototypes and re-align.
        for sweep in range(2):
            for did in stale_ids:
                raw = self.raw_archive[did]
                old_interp = self.interpretations[did]
                lens = self.worldview.derive_perspective(raw.context_tag)
                proj, new_patterns = self.worldview.project_through_lens(raw, lens)
                new_pred, new_conf = self.worldview.classify_projected(proj)

                if sweep == 0:
                    newly_seen = set(new_patterns) - set(old_interp.detected_patterns)
                    self.new_patterns_discovered += len(newly_seen)
                    if new_pred != old_interp.predicted_label or newly_seen:
                        revised_here += 1
                        self.spiral_revisions += 1

                    # Hermeneutic feedback: high-confidence retroactive discoveries sharpen Worldview
                    if new_conf >= 0.58:
                        self.worldview.update_prototype(new_pred, proj, weight=0.65)
                else:
                    old_interp.predicted_label = new_pred
                    old_interp.detected_patterns = new_patterns
                    old_interp.confidence = new_conf
                    old_interp.perspective_version = lens.worldview_version
                    old_interp.revision_count += 1
                    old_interp.history.append((lens.worldview_version, new_pred, new_patterns))

        return revised_here


# ---------------------------------------------------------------------------
# 4. Benchmark Runner (5-Seed Verified)
# ---------------------------------------------------------------------------

def pattern_recall(detected: Sequence[str], truth: Sequence[str]) -> float:
    t = set(truth)
    if not t:
        return 1.0
    return len(set(detected) & t) / float(len(t))


def run_single_seed(seed: int) -> Dict[str, Dict[str, float]]:
    env = SpiralDiscoveryEnvironment(seed=seed)

    # Epoch 1: 40 raw records (24 unlabeled/uninterpreted + 16 noisy initial encounters)
    ep1_data = env.generate_epoch_stream(epoch=1, n_records=48)
    # Minimal revelation anchors (only 1 example per class = 4 records per revelation!)
    # Scarce anchors make spiral mining of old archived RawData crucial.
    ep2_anchors = [env._make_record(2, lbl) for lbl in range(4)]
    ep2_stream = env.generate_epoch_stream(epoch=2, n_records=8)

    ep3_anchors = [env._make_record(3, lbl) for lbl in range(4)]
    ep3_stream = env.generate_epoch_stream(epoch=3, n_records=8)

    ep4_anchors = [env._make_record(4, lbl) for lbl in range(4)]
    ep4_unseen_test = env.generate_epoch_stream(epoch=4, n_records=80)

    agents: Dict[str, BasePerspectiveAgent] = {
        "NeuroModSpiral": NeuroModSpiralPerspectiveAgent(max_archive=64),
        "ForwardOnlyWV": ForwardOnlyWorldviewBaseline(max_archive=64),
        "StaticLens": StaticLensBaseline(max_archive=64),
    }

    # --- Epoch 1: Initial Pass (Surface Perspective Only) ---
    for idx, rec in enumerate(ep1_data):
        sup = rec.true_label if idx < 8 else None
        for ag in agents.values():
            ag.interpret_record(rec, supervised_label=sup)

    # Record Pass-1 accuracy on archived Epoch 1 records for comparison
    pass1_acc = {
        name: sum(
            1 for r in ep1_data
            if r.data_id in ag.interpretations and ag.interpretations[r.data_id].predicted_label == r.true_label
        ) / len(ep1_data)
        for name, ag in agents.items()
    }

    # --- Epochs 2, 3, 4: Gradual Worldview Revelations & Spiral Reflection ---
    for ep, anchors, stream in (
        (2, ep2_anchors, ep2_stream),
        (3, ep3_anchors, ep3_stream),
        (4, ep4_anchors, []),
    ):
        law = env.get_revelation_law(ep)
        assert law is not None
        for ag in agents.values():
            ag.on_worldview_revelation(law, anchors)
            for rec in stream:
                ag.interpret_record(rec, supervised_label=None)

    # --- Final Audit: Retroactive Archive Accuracy + Forward Unseen Mastery ---
    out: Dict[str, Dict[str, float]] = {}
    for name, ag in agents.items():
        # 1. Retroactive accuracy across ALL archived RawData (Epochs 1..3)
        anchor_ids = {r.data_id for r in (ep2_anchors + ep3_anchors + ep4_anchors)}
        archived_ids = [did for did in ag.raw_archive.keys() if did not in anchor_ids]
        retro_correct = sum(
            1 for did in archived_ids
            if ag.interpretations[did].predicted_label == ag.raw_archive[did].true_label
        )
        retro_pattern = sum(
            pattern_recall(ag.interpretations[did].detected_patterns, ag.raw_archive[did].true_patterns)
            for did in archived_ids
        ) / max(1, len(archived_ids))

        # 2. Forward accuracy on 80 brand-new unseen Epoch-4 records
        fwd_correct = 0
        fwd_pat_sum = 0.0
        for rec in ep4_unseen_test:
            pred, pats = ag.predict_unseen(rec)
            fwd_correct += int(pred == rec.true_label)
            fwd_pat_sum += pattern_recall(pats, rec.true_patterns)

        out[name] = {
            "pass1_acc": pass1_acc[name],
            "retro_acc": retro_correct / max(1, len(archived_ids)),
            "retro_pattern_recall": retro_pattern,
            "forward_acc": fwd_correct / len(ep4_unseen_test),
            "forward_pattern_recall": fwd_pat_sum / len(ep4_unseen_test),
            "spiral_revisions": float(ag.spiral_revisions),
            "new_patterns_found": float(ag.new_patterns_discovered),
            "archive_size": float(len(ag.raw_archive)),
            "archive_pruned": float(ag.archive_pruned),
            "worldview_version": float(ag.worldview.version),
        }
    return out


def run_spiral_perspective_benchmark(seeds: Sequence[int] = (7, 19, 36, 42, 99)) -> Dict[str, object]:
    per_seed = [run_single_seed(s) for s in seeds]
    summary: Dict[str, Dict[str, float]] = {}
    for name in ("NeuroModSpiral", "ForwardOnlyWV", "StaticLens"):
        keys = per_seed[0][name].keys()
        summary[name] = {
            k: sum(r[name][k] for r in per_seed) / len(per_seed)
            for k in keys
        }
    sp = summary["NeuroModSpiral"]
    fw = summary["ForwardOnlyWV"]
    st = summary["StaticLens"]
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": (
            sp["retro_acc"] >= 0.90
            and sp["retro_acc"] - fw["retro_acc"] >= 0.30
            and sp["forward_acc"] >= 0.90
            and sp["forward_acc"] - st["forward_acc"] >= 0.35
            and sp["retro_pattern_recall"] >= 0.90
            and sp["archive_size"] <= 64.0
        ),
    }


# ---------------------------------------------------------------------------
# 5. Unit Tests
# ---------------------------------------------------------------------------

class TestSpiralPerspective(unittest.TestCase):
    def test_worldview_drives_perspective_and_revises_old_data(self) -> None:
        res = run_single_seed(7)
        sp = res["NeuroModSpiral"]
        fw = res["ForwardOnlyWV"]
        st = res["StaticLens"]

        self.assertEqual(sp["worldview_version"], 4.0)
        self.assertGreaterEqual(sp["spiral_revisions"], 40.0)
        self.assertGreaterEqual(sp["new_patterns_found"], 50.0)
        self.assertLessEqual(sp["archive_size"], 64.0)
        self.assertGreaterEqual(sp["retro_acc"], 0.88)
        self.assertGreater(sp["retro_acc"], fw["retro_acc"] + 0.30)
        self.assertGreater(sp["forward_acc"], st["forward_acc"] + 0.35)

    def test_raw_data_immutability_and_revision_history(self) -> None:
        env = SpiralDiscoveryEnvironment(seed=42)
        ag = NeuroModSpiralPerspectiveAgent(max_archive=16)
        rec = env._make_record(1, label=1)
        orig_features = rec.features
        ag.interpret_record(rec, supervised_label=None)
        self.assertEqual(ag.interpretations[rec.data_id].perspective_version, 1)

        law1 = env.get_revelation_law(2)
        assert law1 is not None
        anchors = [env._make_record(2, lbl) for lbl in range(4)]
        ag.on_worldview_revelation(law1, anchors)

        # Raw data unchanged; interpretation bumped to worldview version 2 with history
        self.assertEqual(ag.raw_archive[rec.data_id].features, orig_features)
        interp = ag.interpretations[rec.data_id]
        self.assertEqual(interp.perspective_version, 2)
        self.assertGreaterEqual(interp.revision_count, 1)
        self.assertGreaterEqual(len(interp.history), 2)
        self.assertIn("LATENT_PRECURSOR", interp.detected_patterns)


if __name__ == "__main__":
    result = run_spiral_perspective_benchmark()
    s = result["summary"]
    print("=== NeuroMod v5.0.0 — Rung 30: Worldview-Linked Spiral Perspective (5-Seed Mean) ===")
    for name in ("NeuroModSpiral", "ForwardOnlyWV", "StaticLens"):
        m = s[name]
        print(
            f"  {name:15s} | Pass-1: {m['pass1_acc']*100:5.1f}% | "
            f"Retro Acc: {m['retro_acc']*100:5.1f}% | "
            f"Retro Pat: {m['retro_pattern_recall']*100:5.1f}% | "
            f"Fwd Acc: {m['forward_acc']*100:5.1f}% | "
            f"Archive: {m['archive_size']:4.1f}"
        )
    sp = s["NeuroModSpiral"]
    print(
        f"  Spiral Telemetry| WV Ver: {sp['worldview_version']:.1f} | "
        f"Revisions: {sp['spiral_revisions']:.1f} | "
        f"New Patterns Discovered: {sp['new_patterns_found']:.1f} | "
        f"Archive Pruned: {sp['archive_pruned']:.1f}"
    )
    print(f"  STATUS: {'PASS' if result['passed'] else 'FAIL'}")
