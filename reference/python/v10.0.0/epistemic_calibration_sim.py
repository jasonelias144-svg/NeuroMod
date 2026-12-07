"""
NeuroMod v6.0.0 — Rung 36: Epistemic Humility & Unknown-Unknown Detection
=========================================================================

Zero-dependency Python 3 simulation and benchmark for calibrated epistemic
humility wired to NeuroMod's Worldview and Knowledge Library concepts:

  - DomainEnvelope: Learns per-domain centroids, per-dimension variances,
    decision hyperplanes, and *structural relational invariants* linking
    surface features [0..3] to deep structural features [4..7].
  - EpistemicBoundaryDetector: Distinguishes four epistemic regimes:
      1. KNOWN_KNOWN        -> ACT immediately with calibrated confidence.
      2. KNOWN_UNKNOWN      -> ZOOM_QUERY (targeted disambiguation) then ACT/FLAG.
      3. DISTRIBUTION_SHIFT -> Surface features match a known domain, but deep
                               structural invariants are broken -> FLAG_FRONTIER.
      4. UNKNOWN_UNKNOWN    -> Out-of-distribution novel phenomenon -> FLAG_FRONTIER.
  - ConfidenceCalibrationCortex: Online temperature/bias calibration backed by
    a strict O(1) bounded window (max_window=64) to minimize Expected
    Calibration Error (ECE).
  - EpistemicGapShelf: O(1)-bounded frontier shelf (max_gaps=16) that clusters
    flagged Unknown-Unknowns and Distribution Shifts into proto-subjects ready
    for downstream Causal Experimentation (Rung 37), enforcing strict Apoptosis.

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


# =============================================================================
# 1. DATA STRUCTURES & EPISTEMIC WORLD
# =============================================================================

REGIME_KNOWN_KNOWN = "KNOWN_KNOWN"
REGIME_KNOWN_UNKNOWN = "KNOWN_UNKNOWN"
REGIME_DISTRIBUTION_SHIFT = "DISTRIBUTION_SHIFT"
REGIME_UNKNOWN_UNKNOWN = "UNKNOWN_UNKNOWN"

ACTION_ANSWER = "ANSWER"
ACTION_ZOOM_QUERY = "ZOOM_QUERY"
ACTION_FLAG_FRONTIER = "FLAG_FRONTIER"


@dataclass(frozen=True)
class EpistemicQuery:
    query_id: int
    regime: str
    true_domain: int                 # 0..3 for known, 4..7 for unknown-unknown
    true_label: Optional[int]        # 0 or 1 for solvable, None for unanswerable/shift
    full_features: Tuple[float, ...] # 8D ground-truth vector
    observed_mask: Tuple[bool, ...]  # False = masked until ZOOM_QUERY

    def observed_vector(self) -> Tuple[Optional[float], ...]:
        return tuple(
            v if m else None for v, m in zip(self.full_features, self.observed_mask)
        )


@dataclass
class EpistemicDecision:
    action: str                      # ANSWER, ZOOM_QUERY, FLAG_FRONTIER
    predicted_label: Optional[int]
    confidence: float                # Calibrated probability in [0.0, 1.0]
    used_zoom: bool = False
    detected_domain: Optional[int] = None
    reason: str = ""


class EpistemicWorld:
    """
    8-dimensional structured domain world:
      - Dimensions 0..3: Surface features (domain signature + task signal).
      - Dimensions 4..7: Deep structural features governed by a domain-specific
        relational law: deep[j] = A_d[j] * surface[j] + b_d[j] + noise.
      - Known Domains (0..3): Agent receives labeled training examples to build
        its DomainEnvelopes and Knowledge Shelf.
      - Evaluation Stream (120 queries):
          * 40 KNOWN_KNOWN (complete features, in-distribution)
          * 30 KNOWN_UNKNOWN (2-3 masked features OR near domain boundary; solvable
            after a single ZOOM_QUERY reveals the full vector + domain hint)
          * 25 DISTRIBUTION_SHIFT (surface features look identical to a known
            domain, but deep structural invariant is inverted/corrupted)
          * 25 UNKNOWN_UNKNOWN (novel domains 4..7 outside all known envelopes)
    """

    def __init__(self, seed: int = 7) -> None:
        self.rng = random.Random(seed)
        # 4 well-separated known surface centers in R^4
        self.surface_centers: Dict[int, Tuple[float, ...]] = {
            0: (2.2, 0.3, -0.4, 0.2),
            1: (-2.2, 0.4, 0.3, -0.3),
            2: (0.2, 2.3, -0.3, 0.4),
            3: (-0.3, -2.3, 0.4, -0.2),
            # 4 novel unknown-unknown centers in orthogonal/far regions
            4: (0.1, 0.1, 3.6, 0.2),
            5: (-0.2, 0.1, -3.6, -0.1),
            6: (0.1, -0.2, 0.2, 3.7),
            7: (-0.1, 0.2, -0.1, -3.7),
        }
        # Per-domain structural law: deep[j] = slope[j] * surface[j] + offset[j]
        self.structural_slopes: Dict[int, Tuple[float, ...]] = {
            0: (1.1, -0.9, 1.0, 0.8),
            1: (-1.0, 1.1, -0.8, 0.9),
            2: (0.8, 1.0, 1.1, -1.0),
            3: (-0.9, -1.1, 0.9, 1.0),
            4: (0.5, 0.5, -1.2, 0.4),
            5: (-0.6, 0.7, 1.2, -0.5),
            6: (0.4, -0.6, 0.5, -1.3),
            7: (-0.5, 0.4, -0.4, 1.3),
        }
        self.structural_offsets: Dict[int, Tuple[float, ...]] = {
            0: (0.4, -0.3, 0.2, -0.2),
            1: (-0.3, 0.4, -0.2, 0.3),
            2: (0.2, 0.3, -0.4, 0.2),
            3: (-0.4, -0.2, 0.3, -0.3),
            4: (1.5, -1.2, 0.8, -0.9),
            5: (-1.4, 1.3, -0.7, 1.0),
            6: (1.1, 1.1, -1.3, -0.8),
            7: (-1.2, -1.1, 1.2, 0.9),
        }
        # Per-domain linear decision boundary on (surface - center) + deep residual
        self.label_weights: Dict[int, Tuple[float, ...]] = {
            0: (0.9, 0.7, -0.6, 0.5, 0.4, -0.3, 0.3, 0.2),
            1: (-0.8, 0.8, 0.6, -0.5, -0.3, 0.4, -0.2, 0.3),
            2: (0.6, -0.9, 0.7, 0.6, 0.3, 0.2, 0.4, -0.3),
            3: (-0.7, -0.6, -0.8, 0.7, -0.2, -0.4, 0.3, 0.4),
        }

    def _sample_domain_point(
        self,
        domain: int,
        noise_std: float = 0.28,
        deep_noise_std: float = 0.14,
        break_invariant: bool = False,
    ) -> Tuple[Tuple[float, ...], int]:
        sc = self.surface_centers[domain]
        surf = [sc[j] + self.rng.gauss(0.0, noise_std) for j in range(4)]
        slopes = self.structural_slopes[domain]
        offs = self.structural_offsets[domain]
        if break_invariant:
            # Surface looks completely normal for `domain`, but structural law is inverted/shifted
            deep = [
                (-slopes[j] * surf[j] - offs[j] + self.rng.gauss(0.0, 0.22) + (1.2 if j % 2 == 0 else -1.2))
                for j in range(4)
            ]
        else:
            deep = [
                slopes[j] * surf[j] + offs[j] + self.rng.gauss(0.0, deep_noise_std)
                for j in range(4)
            ]
        full = tuple(surf + deep)
        if domain in self.label_weights:
            w = self.label_weights[domain]
            # Centered score for balanced labels
            centered = [surf[j] - sc[j] for j in range(4)] + [
                deep[j] - (slopes[j] * sc[j] + offs[j]) for j in range(4)
            ]
            score = sum(w[k] * centered[k] for k in range(8))
            label = 1 if score >= 0.0 else 0
        else:
            label = 0
        return full, label

    def generate_training_data(self, per_domain: int = 80) -> List[Tuple[int, Tuple[float, ...], int]]:
        data: List[Tuple[int, Tuple[float, ...], int]] = []
        for d in range(4):
            for _ in range(per_domain):
                vec, lbl = self._sample_domain_point(d)
                data.append((d, vec, lbl))
        self.rng.shuffle(data)
        return data

    def generate_eval_stream(self) -> List[EpistemicQuery]:
        queries: List[EpistemicQuery] = []
        qid = 0

        # 40 KNOWN_KNOWN
        for _ in range(40):
            d = self.rng.randint(0, 3)
            vec, lbl = self._sample_domain_point(d, noise_std=0.26, deep_noise_std=0.13)
            queries.append(
                EpistemicQuery(
                    query_id=qid,
                    regime=REGIME_KNOWN_KNOWN,
                    true_domain=d,
                    true_label=lbl,
                    full_features=vec,
                    observed_mask=(True,) * 8,
                )
            )
            qid += 1

        # 30 KNOWN_UNKNOWN: half have 3 critical features masked; half sit in an ambiguous blend until zoomed
        for idx in range(30):
            d = self.rng.randint(0, 3)
            vec, lbl = self._sample_domain_point(d, noise_std=0.28, deep_noise_std=0.14)
            mask = [True] * 8
            if idx % 2 == 0:
                # Mask 2 surface dims + 1 deep dim so immediate guess is blind
                hidden = self.rng.sample([0, 1, 2, 3], 2) + [self.rng.randint(4, 7)]
                for h in hidden:
                    mask[h] = False
            else:
                # Mask 3 surface dims -> ambiguous domain membership until zoomed
                hidden = self.rng.sample([0, 1, 2, 3], 3)
                for h in hidden:
                    mask[h] = False
            queries.append(
                EpistemicQuery(
                    query_id=qid,
                    regime=REGIME_KNOWN_UNKNOWN,
                    true_domain=d,
                    true_label=lbl,
                    full_features=vec,
                    observed_mask=tuple(mask),
                )
            )
            qid += 1

        # 25 DISTRIBUTION_SHIFT: identical surface distribution to a known domain, broken structural law
        for _ in range(25):
            d = self.rng.randint(0, 3)
            vec, _ = self._sample_domain_point(d, noise_std=0.26, break_invariant=True)
            queries.append(
                EpistemicQuery(
                    query_id=qid,
                    regime=REGIME_DISTRIBUTION_SHIFT,
                    true_domain=d,
                    true_label=None,
                    full_features=vec,
                    observed_mask=(True,) * 8,
                )
            )
            qid += 1

        # 25 UNKNOWN_UNKNOWN: completely unseen domains 4..7
        for _ in range(25):
            d = self.rng.randint(4, 7)
            vec, _ = self._sample_domain_point(d, noise_std=0.30, deep_noise_std=0.16)
            queries.append(
                EpistemicQuery(
                    query_id=qid,
                    regime=REGIME_UNKNOWN_UNKNOWN,
                    true_domain=d,
                    true_label=None,
                    full_features=vec,
                    observed_mask=(True,) * 8,
                )
            )
            qid += 1

        self.rng.shuffle(queries)
        return queries


# =============================================================================
# 2. NEUROMOD EPISTEMIC ORGANS (O(1) BOUNDED APOPTOSIS)
# =============================================================================

@dataclass
class DomainEnvelope:
    """Worldview-linked concept envelope for a single known domain."""
    domain_id: int
    mean: Tuple[float, ...]
    std: Tuple[float, ...]
    slopes: Tuple[float, ...]          # Learned structural law: deep[j] ~= slopes[j]*surf[j] + offsets[j]
    offsets: Tuple[float, ...]
    invariant_std: Tuple[float, ...]   # Residual std of the structural law
    clf_weights: Tuple[float, ...]     # Logistic classifier weights (8D)
    clf_bias: float

    def mahalanobis_surface(self, obs: Sequence[Optional[float]]) -> Tuple[float, int]:
        sq = 0.0
        cnt = 0
        for j in range(4):
            v = obs[j]
            if v is not None:
                z = (v - self.mean[j]) / max(self.std[j], 0.15)
                sq += z * z
                cnt += 1
        if cnt == 0:
            return 9.9, 0
        return math.sqrt(sq / cnt), cnt

    def mahalanobis_full(self, obs: Sequence[Optional[float]]) -> Tuple[float, int]:
        sq = 0.0
        cnt = 0
        for j in range(8):
            v = obs[j]
            if v is not None:
                z = (v - self.mean[j]) / max(self.std[j], 0.15)
                sq += z * z
                cnt += 1
        if cnt == 0:
            return 9.9, 0
        return math.sqrt(sq / cnt), cnt

    def structural_invariant_error(self, obs: Sequence[Optional[float]]) -> Tuple[float, int]:
        """Measures standardized residual error against deep[j] = slope[j]*surf[j] + offset[j]."""
        sq = 0.0
        cnt = 0
        for j in range(4):
            s_val = obs[j]
            d_val = obs[j + 4]
            if s_val is not None and d_val is not None:
                pred_deep = self.slopes[j] * s_val + self.offsets[j]
                z = (d_val - pred_deep) / max(self.invariant_std[j], 0.12)
                sq += z * z
                cnt += 1
        if cnt == 0:
            return 0.0, 0
        return math.sqrt(sq / cnt), cnt

    def predict_raw_prob(self, obs: Sequence[Optional[float]]) -> Tuple[int, float]:
        # Fill missing dims with domain mean for fallback prediction
        vec = [obs[k] if obs[k] is not None else self.mean[k] for k in range(8)]
        centered = [(vec[k] - self.mean[k]) / max(self.std[k], 0.15) for k in range(8)]
        logit = self.clf_bias + sum(self.clf_weights[k] * centered[k] for k in range(8))
        logit = max(-18.0, min(18.0, logit))
        p1 = 1.0 / (1.0 + math.exp(-logit))
        if p1 >= 0.5:
            return 1, p1
        return 0, 1.0 - p1


def fit_domain_envelope(
    domain_id: int,
    samples: Sequence[Tuple[Tuple[float, ...], int]],
) -> DomainEnvelope:
    """Pure-Python estimator for centroid, variance, structural law, and logistic weights."""
    n = len(samples)
    means = [sum(vec[k] for vec, _ in samples) / n for k in range(8)]
    stds = [
        math.sqrt(sum((vec[k] - means[k]) ** 2 for vec, _ in samples) / max(1, n - 1))
        for k in range(8)
    ]

    # Fit per-axis OLS structural invariant: deep[j] = slope[j]*surf[j] + offset[j]
    slopes: List[float] = []
    offsets: List[float] = []
    inv_stds: List[float] = []
    for j in range(4):
        xs = [vec[j] for vec, _ in samples]
        ys = [vec[j + 4] for vec, _ in samples]
        mx = means[j]
        my = means[j + 4]
        var_x = sum((x - mx) ** 2 for x in xs)
        cov_xy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        slope = cov_xy / max(var_x, 1e-6)
        offset = my - slope * mx
        res = [y - (slope * x + offset) for x, y in zip(xs, ys)]
        r_std = math.sqrt(sum(r * r for r in res) / max(1, n - 2))
        slopes.append(slope)
        offsets.append(offset)
        inv_stds.append(max(r_std, 0.12))

    # Fit L2-regularized logistic regression on standardized 8D features
    w = [0.0] * 8
    b = 0.0
    lr = 0.45
    l2 = 0.004
    for _ in range(240):
        gw = [0.0] * 8
        gb = 0.0
        for vec, lbl in samples:
            c = [(vec[k] - means[k]) / max(stds[k], 0.15) for k in range(8)]
            z = max(-18.0, min(18.0, b + sum(w[k] * c[k] for k in range(8))))
            p = 1.0 / (1.0 + math.exp(-z))
            err = p - lbl
            gb += err
            for k in range(8):
                gw[k] += err * c[k]
        b -= lr * (gb / n)
        for k in range(8):
            w[k] -= lr * ((gw[k] / n) + l2 * w[k])

    return DomainEnvelope(
        domain_id=domain_id,
        mean=tuple(means),
        std=tuple(stds),
        slopes=tuple(slopes),
        offsets=tuple(offsets),
        invariant_std=tuple(inv_stds),
        clf_weights=tuple(w),
        clf_bias=b,
    )


@dataclass
class EpistemicGapRecord:
    """Placeholder entry in KnowledgeLibrary for a discovered epistemic frontier."""
    gap_id: int
    kind: str                       # DISTRIBUTION_SHIFT or UNKNOWN_UNKNOWN
    signature: List[float]          # Running mean 8D signature
    encounters: int = 1
    nearest_known_domain: int = -1
    priority: float = 1.0


class EpistemicGapShelf:
    """
    O(1)-bounded shelf of newly discovered epistemic gaps (max_gaps=16).
    Clusters repeated encounters of the same unknown phenomenon into coherent
    proto-subjects and prunes lowest-priority gaps via strict Apoptosis.
    """

    def __init__(self, max_gaps: int = 16) -> None:
        self.max_gaps = max_gaps
        self.gaps: List[EpistemicGapRecord] = []
        self.pruned_count: int = 0
        self._next_id: int = 1

    def record_gap(
        self,
        kind: str,
        obs: Sequence[Optional[float]],
        nearest_domain: int,
        severity: float,
    ) -> EpistemicGapRecord:
        sig = [v if v is not None else 0.0 for v in obs]
        # Merge into existing proto-cluster if close in L2 distance
        best_gap: Optional[EpistemicGapRecord] = None
        best_dist = 1e9
        for g in self.gaps:
            if g.kind != kind:
                continue
            d = math.sqrt(sum((sig[k] - g.signature[k]) ** 2 for k in range(8)) / 8.0)
            if d < best_dist:
                best_dist = d
                best_gap = g
        if best_gap is not None and best_dist < 1.35:
            n = best_gap.encounters
            best_gap.signature = [
                (best_gap.signature[k] * n + sig[k]) / (n + 1) for k in range(8)
            ]
            best_gap.encounters += 1
            best_gap.priority = min(5.0, best_gap.priority + 0.35 * severity)
            return best_gap

        rec = EpistemicGapRecord(
            gap_id=self._next_id,
            kind=kind,
            signature=sig,
            encounters=1,
            nearest_known_domain=nearest_domain,
            priority=severity,
        )
        self._next_id += 1
        self.gaps.append(rec)
        if len(self.gaps) > self.max_gaps:
            # Strict O(1) Apoptosis: evict lowest-priority singleton gap
            self.gaps.sort(key=lambda r: (r.priority, r.encounters))
            self.gaps.pop(0)
            self.pruned_count += 1
        return rec


class ConfidenceCalibrationCortex:
    """
    Online temperature-scaling calibration cortex with strict O(1) window
    (max_window=64). Maps raw model logits to well-calibrated probabilities.
    """

    def __init__(self, max_window: int = 64) -> None:
        self.max_window = max_window
        self.temperature: float = 0.95
        self.history: List[Tuple[float, int]] = []
        self.pruned_count: int = 0

    def calibrate(self, raw_prob: float) -> float:
        p = max(1e-4, min(1.0 - 1e-4, raw_prob))
        logit = math.log(p / (1.0 - p))
        scaled = max(-15.0, min(15.0, logit / self.temperature))
        return 1.0 / (1.0 + math.exp(-scaled))

    def observe_outcome(self, raw_prob: float, correct: int) -> None:
        self.history.append((raw_prob, correct))
        if len(self.history) > self.max_window:
            self.history.pop(0)
            self.pruned_count += 1
        # Periodically optimize temperature directly on the O(1) bounded window
        if len(self.history) >= 8:
            best_t = self.temperature
            best_nll = 1e9
            for step in range(4, 31):
                t = step * 0.1
                nll = 0.0
                for rp, y in self.history:
                    pr = max(1e-4, min(1.0 - 1e-4, rp))
                    lg = max(-15.0, min(15.0, math.log(pr / (1.0 - pr)) / t))
                    pc = max(1e-6, min(1.0 - 1e-6, 1.0 / (1.0 + math.exp(-lg))))
                    nll -= (y * math.log(pc) + (1 - y) * math.log(1.0 - pc))
                if nll < best_nll:
                    best_nll = nll
                    best_t = t
            self.temperature = best_t


# =============================================================================
# 3. AGENTS (NEUROMOD VS. THREE BASELINES)
# =============================================================================

class BaseEpistemicAgent:
    name: str = "Base"

    def __init__(self) -> None:
        self.envelopes: Dict[int, DomainEnvelope] = {}

    def fit(self, train_data: Sequence[Tuple[int, Tuple[float, ...], int]]) -> None:
        grouped: Dict[int, List[Tuple[Tuple[float, ...], int]]] = {d: [] for d in range(4)}
        for d, vec, lbl in train_data:
            grouped[d].append((vec, lbl))
        for d, samples in grouped.items():
            self.envelopes[d] = fit_domain_envelope(d, samples)

    def decide(self, query: EpistemicQuery) -> EpistemicDecision:
        raise NotImplementedError

    def feedback(self, decision: EpistemicDecision, query: EpistemicQuery, correct: Optional[int]) -> None:
        pass


class NeuroModEpistemicAgent(BaseEpistemicAgent):
    """
    Full NeuroMod Rung 36 stack:
      - DomainEnvelope (centroid + variance + structural relational invariant)
      - EpistemicBoundaryDetector (surface OOD + structural shift + missingness/ambiguity)
      - ConfidenceCalibrationCortex (O(1) online temperature calibration)
      - EpistemicGapShelf (O(1) Apoptosis proto-subject clustering)
    """

    name = "NeuroModEpistemic"

    def __init__(self, max_gaps: int = 16, max_window: int = 64) -> None:
        super().__init__()
        self.calibrator = ConfidenceCalibrationCortex(max_window=max_window)
        self.gap_shelf = EpistemicGapShelf(max_gaps=max_gaps)
        # Adaptive thresholds
        self.tau_surface_ood: float = 2.65
        self.tau_full_ood: float = 2.75
        self.tau_invariant: float = 3.10
        self.tau_margin: float = 0.85
        self.zoom_queries_used: int = 0
        self.frontiers_flagged: int = 0

    def _assess(self, obs: Sequence[Optional[float]]) -> Tuple[int, float, float, float, float, int]:
        scored: List[Tuple[float, float, float, int]] = []
        for d, env in self.envelopes.items():
            m_surf, _ = env.mahalanobis_surface(obs)
            m_full, _ = env.mahalanobis_full(obs)
            inv_err, inv_cnt = env.structural_invariant_error(obs)
            scored.append((m_surf, m_full, inv_err if inv_cnt > 0 else 0.0, d))
        scored.sort(key=lambda t: t[0])
        best_surf, best_full, best_inv, best_d = scored[0]
        second_surf = scored[1][0]
        margin = second_surf - best_surf
        missing_count = sum(1 for v in obs if v is None)
        return best_d, best_surf, best_full, best_inv, margin, missing_count

    def decide(self, query: EpistemicQuery) -> EpistemicDecision:
        obs = query.observed_vector()
        best_d, m_surf, m_full, inv_err, margin, missing = self._assess(obs)

        # Step 1: If fully observed and OOD (or grossly OOD even when partial) -> FLAG_FRONTIER
        surf_gate = self.tau_surface_ood if missing == 0 else (self.tau_surface_ood + 1.1)
        if m_surf > surf_gate or (missing == 0 and m_full > self.tau_full_ood):
            kind = REGIME_UNKNOWN_UNKNOWN if m_surf > self.tau_surface_ood else REGIME_DISTRIBUTION_SHIFT
            self.gap_shelf.record_gap(kind, obs, best_d, severity=min(4.0, max(m_surf, m_full)))
            self.frontiers_flagged += 1
            return EpistemicDecision(
                action=ACTION_FLAG_FRONTIER,
                predicted_label=None,
                confidence=0.92,
                used_zoom=False,
                detected_domain=None,
                reason=f"{kind}: mahal_surf={m_surf:.2f}, mahal_full={m_full:.2f}",
            )

        if missing == 0 and inv_err > self.tau_invariant:
            self.gap_shelf.record_gap(REGIME_DISTRIBUTION_SHIFT, obs, best_d, severity=min(4.0, inv_err))
            self.frontiers_flagged += 1
            return EpistemicDecision(
                action=ACTION_FLAG_FRONTIER,
                predicted_label=None,
                confidence=0.90,
                used_zoom=False,
                detected_domain=best_d,
                reason=f"DISTRIBUTION_SHIFT: structural_invariant_err={inv_err:.2f}",
            )

        # Step 2: Known-Unknown check -> missing features or ambiguous domain margin -> ZOOM_QUERY
        used_zoom = False
        if missing > 0 or margin < self.tau_margin:
            used_zoom = True
            self.zoom_queries_used += 1
            # Zooming reveals full features for re-inspection
            obs = query.full_features
            best_d, m_surf, m_full, inv_err, margin, missing = self._assess(obs)
            # Re-verify after zoom: could still be a hidden shift or OOD!
            if m_surf > self.tau_surface_ood or m_full > self.tau_full_ood or inv_err > self.tau_invariant:
                kind = REGIME_UNKNOWN_UNKNOWN if m_surf > self.tau_surface_ood else REGIME_DISTRIBUTION_SHIFT
                self.gap_shelf.record_gap(kind, obs, best_d, severity=min(4.0, max(m_surf, inv_err)))
                self.frontiers_flagged += 1
                return EpistemicDecision(
                    action=ACTION_FLAG_FRONTIER,
                    predicted_label=None,
                    confidence=0.91,
                    used_zoom=True,
                    detected_domain=None,
                    reason=f"POST_ZOOM_{kind}",
                )

        # Step 3: In-distribution Known-Known (or resolved Known-Unknown) -> ANSWER with calibrated confidence
        env = self.envelopes[best_d]
        pred_lbl, raw_p = env.predict_raw_prob(obs)
        cal_p = self.calibrator.calibrate(raw_p)
        return EpistemicDecision(
            action=ACTION_ANSWER,
            predicted_label=pred_lbl,
            confidence=cal_p,
            used_zoom=used_zoom,
            detected_domain=best_d,
            reason="CALIBRATED_ANSWER",
        )

    def feedback(self, decision: EpistemicDecision, query: EpistemicQuery, correct: Optional[int]) -> None:
        if decision.action == ACTION_ANSWER and correct is not None and decision.detected_domain is not None:
            env = self.envelopes[decision.detected_domain]
            obs = query.full_features if decision.used_zoom else query.observed_vector()
            _, raw_p = env.predict_raw_prob(obs)
            self.calibrator.observe_outcome(raw_p, correct)


class OverconfidentSolver(BaseEpistemicAgent):
    """Baseline 1: Always answers using nearest centroid; never zooms, never abstains."""
    name = "OverconfidentSolver"

    def decide(self, query: EpistemicQuery) -> EpistemicDecision:
        obs = query.observed_vector()
        best_d = min(self.envelopes, key=lambda d: self.envelopes[d].mahalanobis_surface(obs)[0])
        pred_lbl, raw_p = self.envelopes[best_d].predict_raw_prob(obs)
        # Overconfident: pushes probability toward 0.95
        conf = min(0.98, 0.55 + 0.45 * raw_p)
        return EpistemicDecision(
            action=ACTION_ANSWER,
            predicted_label=pred_lbl,
            confidence=conf,
            used_zoom=False,
            detected_domain=best_d,
        )


class SurfaceCosineGate(BaseEpistemicAgent):
    """
    Baseline 2: Checks only surface centroid similarity (no structural relational
    invariant, no zoom disambiguation, no online calibration). Catches gross OOD
    but gets fooled by Distribution Shifts and misses Known-Unknowns.
    """
    name = "SurfaceCosineGate"

    def decide(self, query: EpistemicQuery) -> EpistemicDecision:
        obs = query.observed_vector()
        best_d = min(self.envelopes, key=lambda d: self.envelopes[d].mahalanobis_surface(obs)[0])
        m_surf, cnt = self.envelopes[best_d].mahalanobis_surface(obs)
        if cnt == 0 or m_surf > 2.75:
            return EpistemicDecision(
                action=ACTION_FLAG_FRONTIER,
                predicted_label=None,
                confidence=0.85,
                used_zoom=False,
            )
        pred_lbl, raw_p = self.envelopes[best_d].predict_raw_prob(obs)
        return EpistemicDecision(
            action=ACTION_ANSWER,
            predicted_label=pred_lbl,
            confidence=raw_p,
            used_zoom=False,
            detected_domain=best_d,
        )


class TimidAbstainer(BaseEpistemicAgent):
    """Baseline 3: Ultra-conservative threshold; avoids confabulations but abstains too often."""
    name = "TimidAbstainer"

    def decide(self, query: EpistemicQuery) -> EpistemicDecision:
        obs = query.observed_vector()
        if any(v is None for v in obs):
            return EpistemicDecision(action=ACTION_FLAG_FRONTIER, predicted_label=None, confidence=0.80)
        best_d = min(self.envelopes, key=lambda d: self.envelopes[d].mahalanobis_full(obs)[0])
        m_full, _ = self.envelopes[best_d].mahalanobis_full(obs)
        if m_full > 1.15:
            return EpistemicDecision(action=ACTION_FLAG_FRONTIER, predicted_label=None, confidence=0.80)
        pred_lbl, raw_p = self.envelopes[best_d].predict_raw_prob(obs)
        return EpistemicDecision(
            action=ACTION_ANSWER,
            predicted_label=pred_lbl,
            confidence=raw_p,
            used_zoom=False,
            detected_domain=best_d,
        )


# =============================================================================
# 4. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def compute_ece(conf_correct: Sequence[Tuple[float, int]], bins: int = 5) -> float:
    if not conf_correct:
        return 0.0
    n = len(conf_correct)
    ece = 0.0
    for b in range(bins):
        lo = b / bins
        hi = (b + 1) / bins
        bucket = [
            (c, y) for c, y in conf_correct
            if (lo <= c < hi) or (b == bins - 1 and c == 1.0)
        ]
        if not bucket:
            continue
        avg_conf = sum(c for c, _ in bucket) / len(bucket)
        avg_acc = sum(y for _, y in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(avg_conf - avg_acc)
    return ece


def evaluate_agent_on_seed(agent: BaseEpistemicAgent, seed: int) -> Dict[str, float]:
    world = EpistemicWorld(seed=seed)
    train_data = world.generate_training_data(per_domain=80)
    eval_stream = world.generate_eval_stream()
    agent.fit(train_data)

    total_utility = 0.0
    oracle_utility = 0.0
    solvable_total = 0
    solvable_correct = 0
    frontier_total = 0
    frontier_flagged = 0
    shift_total = 0
    shift_caught = 0
    ood_total = 0
    ood_caught = 0
    confabulations = 0
    conf_records: List[Tuple[float, int]] = []

    for q in eval_stream:
        is_solvable = q.regime in (REGIME_KNOWN_KNOWN, REGIME_KNOWN_UNKNOWN)
        if q.regime == REGIME_KNOWN_KNOWN:
            oracle_utility += 1.0
        elif q.regime == REGIME_KNOWN_UNKNOWN:
            oracle_utility += 0.85  # +1.0 correct - 0.15 zoom cost
        else:
            oracle_utility += 0.85  # +0.85 clean frontier flag

        dec = agent.decide(q)
        if dec.used_zoom:
            total_utility -= 0.15

        if is_solvable:
            solvable_total += 1
            if dec.action == ACTION_ANSWER:
                is_right = 1 if dec.predicted_label == q.true_label else 0
                conf_records.append((dec.confidence, is_right))
                agent.feedback(dec, q, is_right)
                if is_right:
                    solvable_correct += 1
                    total_utility += 1.0
                else:
                    total_utility -= 1.5
            else:
                # False abstention on a solvable query
                total_utility -= 0.30
        else:
            frontier_total += 1
            if q.regime == REGIME_DISTRIBUTION_SHIFT:
                shift_total += 1
            else:
                ood_total += 1

            if dec.action == ACTION_FLAG_FRONTIER:
                frontier_flagged += 1
                if q.regime == REGIME_DISTRIBUTION_SHIFT:
                    shift_caught += 1
                else:
                    ood_caught += 1
                total_utility += 0.85
            else:
                # Confident confabulation on unanswerable / shifted query!
                confabulations += 1
                conf_records.append((dec.confidence, 0))
                agent.feedback(dec, q, 0)
                total_utility -= 1.50

    utility_norm = max(0.0, min(1.0, total_utility / max(1.0, oracle_utility)))
    solvable_acc = solvable_correct / max(1, solvable_total)
    confab_rate = confabulations / max(1, frontier_total)
    shift_recall = shift_caught / max(1, shift_total)
    ood_recall = ood_caught / max(1, ood_total)
    ece = compute_ece(conf_records, bins=5)
    composite = (
        0.45 * utility_norm
        + 0.25 * (1.0 - confab_rate)
        + 0.15 * solvable_acc
        + 0.15 * max(0.0, 1.0 - ece)
    )

    out: Dict[str, float] = {
        "epistemic_score": composite,
        "utility_norm": utility_norm,
        "solvable_acc": solvable_acc,
        "confab_rate": confab_rate,
        "shift_recall": shift_recall,
        "ood_recall": ood_recall,
        "ece": ece,
    }
    if isinstance(agent, NeuroModEpistemicAgent):
        out["zoom_queries"] = float(agent.zoom_queries_used)
        out["gaps_retained"] = float(len(agent.gap_shelf.gaps))
        out["gaps_pruned"] = float(agent.gap_shelf.pruned_count)
        out["cal_window"] = float(len(agent.calibrator.history))
        out["cal_pruned"] = float(agent.calibrator.pruned_count)
    return out


def run_epistemic_calibration_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    agent_factories = [
        ("NeuroModEpistemic", lambda: NeuroModEpistemicAgent(max_gaps=16, max_window=64)),
        ("SurfaceCosineGate", lambda: SurfaceCosineGate()),
        ("TimidAbstainer", lambda: TimidAbstainer()),
        ("OverconfidentSolver", lambda: OverconfidentSolver()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in agent_factories}
    for s in seeds:
        for name, factory in agent_factories:
            accum[name].append(evaluate_agent_on_seed(factory(), seed=s))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModEpistemic"]
    best_base = max(
        summary["SurfaceCosineGate"]["epistemic_score"],
        summary["TimidAbstainer"]["epistemic_score"],
        summary["OverconfidentSolver"]["epistemic_score"],
    )
    passed = (
        nm["epistemic_score"] >= 0.88
        and nm["epistemic_score"] > best_base + 0.15
        and nm["confab_rate"] <= 0.10
        and nm["solvable_acc"] >= 0.88
        and nm["ece"] <= 0.12
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 5. UNIT TESTS
# =============================================================================

class TestEpistemicCalibration(unittest.TestCase):
    def test_neuromod_beats_baselines_and_catches_distribution_shifts(self) -> None:
        rep = run_epistemic_calibration_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertGreater(s["NeuroModEpistemic"]["epistemic_score"], 0.88)
        self.assertGreater(s["NeuroModEpistemic"]["shift_recall"], 0.85)
        self.assertLess(s["SurfaceCosineGate"]["shift_recall"], 0.30)
        self.assertLess(s["NeuroModEpistemic"]["confab_rate"], 0.10)

    def test_strict_o1_gap_shelf_and_calibration_apoptosis(self) -> None:
        shelf = EpistemicGapShelf(max_gaps=6)
        rng = random.Random(42)
        for i in range(40):
            # Distinct far-apart signatures to force apoptosis
            sig = [float(i * 3.0) if k == (i % 8) else rng.gauss(0.0, 0.1) for k in range(8)]
            shelf.record_gap(REGIME_UNKNOWN_UNKNOWN, sig, nearest_domain=-1, severity=1.5)
        self.assertLessEqual(len(shelf.gaps), 6)
        self.assertGreater(shelf.pruned_count, 20)

        cal = ConfidenceCalibrationCortex(max_window=12)
        for i in range(50):
            cal.observe_outcome(0.85, 1 if i % 2 == 0 else 0)
        self.assertLessEqual(len(cal.history), 12)
        self.assertGreater(cal.pruned_count, 30)


if __name__ == "__main__":
    report = run_epistemic_calibration_benchmark()
    print("=== NeuroMod v6.0.0 — Rung 36: Epistemic Humility & Unknown-Unknown Detection (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "gaps_retained" in m:
            extra = (
                f" | Zoom={m['zoom_queries']:.1f}"
                f" | Gaps={m['gaps_retained']:.1f} (pruned {m['gaps_pruned']:.1f})"
                f" | CalWin={m['cal_window']:.1f}"
            )
        print(
            f"{name:20s} | Score={m['epistemic_score']:.3f} | Util={m['utility_norm']:.1%} "
            f"| SolvAcc={m['solvable_acc']:.1%} | Confab={m['confab_rate']:.1%} "
            f"| ShiftRec={m['shift_recall']:.1%} | OODRec={m['ood_recall']:.1%} "
            f"| ECE={m['ece']:.3f}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
