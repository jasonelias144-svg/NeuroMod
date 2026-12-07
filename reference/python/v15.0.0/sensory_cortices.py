from __future__ import annotations

import hashlib
import math
import random
import re
import unittest
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

MODALITIES: Tuple[str, ...] = ("VISUAL", "AUDITORY", "TEXTUAL", "NUMERICAL", "GENERAL")
EVENTS: Tuple[str, ...] = ("ALARM_HAZARD", "HARMONIC_SAFE", "RESOURCE_SIGNAL", "UNKNOWN_ANOMALY")


def _l2_normalize(vec: List[float]) -> List[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm < 1e-9:
        return [0.0 for _ in vec]
    return [x / norm for x in vec]


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    n = min(len(a), len(b))
    dot = sum(a[i] * b[i] for i in range(n))
    na = math.sqrt(sum(a[i] * a[i] for i in range(n)))
    nb = math.sqrt(sum(b[i] * b[i] for i in range(n)))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return dot / (na * nb)


@dataclass(frozen=True)
class SensoryPercept:
    """Unified latent percept emitted by any of NeuroMod's 5 sensory cortices."""

    modality: str
    embedding: Tuple[float, ...]
    signal_clarity: float  # Estimated SNR / coherence [0..1] for cross-modal reliability gating
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 1. Visual Cortex (2D Spatial Gradients, Symmetry, Quadrant Mass, Center-Surround)
# ---------------------------------------------------------------------------

class VisualCortex:
    """Processes 2D spatial grids (images/frames) into shift/noise-resilient spatial features."""

    modality = "VISUAL"

    def encode(self, grid: Sequence[Sequence[float]]) -> SensoryPercept:
        h = len(grid)
        w = len(grid[0]) if h > 0 else 0
        if h == 0 or w == 0:
            return SensoryPercept(self.modality, tuple([0.0] * 12), 0.0)

        flat = [float(v) for row in grid for v in row]
        mean_v = sum(flat) / len(flat)
        var_v = sum((x - mean_v) ** 2 for x in flat) / max(1, len(flat))
        std_v = math.sqrt(var_v) + 1e-6

        # Z-normalize grid so additive brightness shifts don't break spatial structure
        zn = [[(float(grid[r][c]) - mean_v) / std_v for c in range(w)] for r in range(h)]

        # Directional edge energies (horizontal, vertical, diag-down, diag-up)
        h_edge = sum(abs(zn[r][c] - zn[r][c - 1]) for r in range(h) for c in range(1, w)) / max(1, h * (w - 1))
        v_edge = sum(abs(zn[r][c] - zn[r - 1][c]) for r in range(1, h) for c in range(w)) / max(1, (h - 1) * w)
        d1_edge = sum(abs(zn[r][c] - zn[r - 1][c - 1]) for r in range(1, h) for c in range(1, w)) / max(1, (h - 1) * (w - 1))
        d2_edge = sum(abs(zn[r][c] - zn[r - 1][c + 1]) for r in range(1, h) for c in range(w - 1)) / max(1, (h - 1) * (w - 1))

        # Center vs border energy (ring/blob detector)
        center_vals = [
            zn[r][c]
            for r in range(1, max(2, h - 1))
            for c in range(1, max(2, w - 1))
        ]
        border_vals = [
            zn[r][c]
            for r in range(h)
            for c in range(w)
            if r == 0 or r == h - 1 or c == 0 or c == w - 1
        ]
        c_mean = sum(center_vals) / max(1, len(center_vals))
        b_mean = sum(border_vals) / max(1, len(border_vals))

        # Quadrant energies (TL, TR, BL, BR)
        mr, mc = h // 2, w // 2
        q_tl = sum(zn[r][c] for r in range(mr) for c in range(mc)) / max(1, mr * mc)
        q_tr = sum(zn[r][c] for r in range(mr) for c in range(mc, w)) / max(1, mr * (w - mc))
        q_bl = sum(zn[r][c] for r in range(mr, h) for c in range(mc)) / max(1, (h - mr) * mc)
        q_br = sum(zn[r][c] for r in range(mr, h) for c in range(mc, w)) / max(1, (h - mr) * (w - mc))

        # Horizontal & vertical mirror symmetry
        h_sym = 1.0 - sum(abs(zn[r][c] - zn[r][w - 1 - c]) for r in range(h) for c in range(w)) / (2.0 * h * w)
        v_sym = 1.0 - sum(abs(zn[r][c] - zn[h - 1 - r][c]) for r in range(h) for c in range(w)) / (2.0 * h * w)

        # Spatial coherence clarity: structured patterns have strong directional asymmetry or symmetry
        dir_contrast = abs(h_edge - v_edge) + abs(d1_edge - d2_edge) + abs(c_mean - b_mean)
        clarity = min(1.0, max(0.05, dir_contrast / 2.2))

        raw_feats = [
            h_edge, v_edge, d1_edge, d2_edge,
            c_mean, b_mean, c_mean - b_mean,
            q_tl, q_tr, q_bl, q_br,
            max(0.0, h_sym) + max(0.0, v_sym),
        ]
        return SensoryPercept(self.modality, tuple(_l2_normalize(raw_feats)), clarity)


# ---------------------------------------------------------------------------
# 2. Auditory Cortex (Phase-Invariant DFT Spectrum, Band Power, Rhythm Envelope)
# ---------------------------------------------------------------------------

class AuditoryCortex:
    """Processes 1D temporal waveforms via stdlib DFT spectral bands & envelope features."""

    modality = "AUDITORY"

    def encode(self, waveform: Sequence[float]) -> SensoryPercept:
        n = len(waveform)
        if n < 4:
            return SensoryPercept(self.modality, tuple([0.0] * 12), 0.0)

        sig = [float(x) for x in waveform]
        mean_s = sum(sig) / n
        sig = [x - mean_s for x in sig]
        rms = math.sqrt(sum(x * x for x in sig) / n) + 1e-6
        sig = [x / rms for x in sig]

        # Real-to-magnitude DFT (phase-invariant!) for k = 1 .. n//2
        half = n // 2
        mags: List[float] = []
        for k in range(1, half + 1):
            re_p = 0.0
            im_p = 0.0
            angle_step = -2.0 * math.pi * k / n
            for t in range(n):
                ang = angle_step * t
                re_p += sig[t] * math.cos(ang)
                im_p += sig[t] * math.sin(ang)
            mags.append(math.sqrt(re_p * re_p + im_p * im_p) / n)

        total_spec = sum(mags) + 1e-9
        # Split spectrum into 4 frequency bands (low, low-mid, high-mid, high)
        b_size = max(1, len(mags) // 4)
        bands = [
            sum(mags[i * b_size : (i + 1) * b_size]) / total_spec
            for i in range(4)
        ]

        # Spectral centroid & peakiness (clarity: tonal/rhythmic signals beat white noise!)
        centroid = sum((i + 1) * mags[i] for i in range(len(mags))) / (total_spec * len(mags))
        peak_ratio = max(mags) / total_spec

        # Temporal envelope (4 quarters of waveform energy -> catches chirps & pulses!)
        q_size = max(1, n // 4)
        env = [
            math.sqrt(sum(sig[t] * sig[t] for t in range(q * q_size, min(n, (q + 1) * q_size))) / q_size)
            for q in range(4)
        ]
        env_slope = env[3] - env[0]
        # Zero-crossing rate
        zcr = sum(1 for t in range(1, n) if (sig[t] >= 0) != (sig[t - 1] >= 0)) / (n - 1)

        clarity = min(1.0, max(0.05, (peak_ratio * 2.8) + abs(env_slope) * 0.4))
        raw_feats = bands + [centroid, peak_ratio, zcr, env_slope] + env
        return SensoryPercept(self.modality, tuple(_l2_normalize(raw_feats)), clarity)


# ---------------------------------------------------------------------------
# 3. Textual Cortex (Normalized Tokens + Character Trigram Hashing)
# ---------------------------------------------------------------------------

class TextualCortex:
    """Processes raw text strings via token + character trigram hashed projections."""

    modality = "TEXTUAL"

    def __init__(self, dim: int = 12) -> None:
        self.dim = dim

    def encode(self, text: str) -> SensoryPercept:
        clean = re.sub(r"[^a-z0-9\s]+", " ", text.lower()).strip()
        tokens = [t for t in clean.split() if len(t) >= 2]
        if not tokens:
            return SensoryPercept(self.modality, tuple([0.0] * self.dim), 0.05)

        vec = [0.0] * self.dim
        # Hash whole tokens (strong weight) + character trigrams (morphological generalization!)
        for tok in tokens:
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
            vec[h % self.dim] += 1.5
            padded = f"^{tok}$"
            for i in range(max(0, len(padded) - 2)):
                tri = padded[i : i + 3]
                th = int(hashlib.md5(tri.encode("utf-8")).hexdigest()[:8], 16)
                sign = 1.0 if (th & 1) == 0 else -1.0
                vec[(th >> 1) % self.dim] += 0.35 * sign

        # Clarity drops if text is mostly garbled/very short single-char noise
        avg_tok_len = sum(len(t) for t in tokens) / len(tokens)
        clarity = min(1.0, max(0.08, (len(tokens) / 4.0) * (1.0 if avg_tok_len >= 3.0 else 0.3)))
        return SensoryPercept(self.modality, tuple(_l2_normalize(vec)), clarity)


# ---------------------------------------------------------------------------
# 4. Numerical Cortex (Scale-Normalized Telemetry, Trends, Ratios & Outliers)
# ---------------------------------------------------------------------------

class NumericalCortex:
    """Processes structured numeric telemetry dicts or feature vectors."""

    modality = "NUMERICAL"

    def encode(self, data: Dict[str, float]) -> SensoryPercept:
        if not data:
            return SensoryPercept(self.modality, tuple([0.0] * 12), 0.0)

        # Canonical signed log-compression so wildly different units (e.g. 0.01 vs 5000) stay balanced
        def _slog(v: float) -> float:
            return math.copysign(math.log1p(abs(v)), v)

        keys = sorted(data.keys())
        vals = [float(data[k]) for k in keys]
        svals = [_slog(v) for v in vals]

        vec = [0.0] * 12
        # Hash key-value pairs into first 8 slots so key identity is preserved
        for k, sv in zip(keys, svals):
            kh = int(hashlib.md5(k.encode("utf-8")).hexdigest()[:8], 16)
            vec[kh % 8] += sv

        # Global statistical summary in last 4 slots (mean, spread, max_abs, positive fraction)
        mean_v = sum(svals) / len(svals)
        std_v = math.sqrt(sum((x - mean_v) ** 2 for x in svals) / len(svals))
        max_abs = max(abs(x) for x in svals)
        pos_frac = sum(1 for v in vals if v > 0) / len(vals)
        vec[8], vec[9], vec[10], vec[11] = mean_v, std_v, max_abs, pos_frac

        clarity = min(1.0, max(0.08, (std_v + max_abs * 0.25) / 3.0))
        return SensoryPercept(self.modality, tuple(_l2_normalize(vec)), clarity)


# ---------------------------------------------------------------------------
# 5. General Sensory Cortex (Catch-All for Bytes, Nested Blobs & Unseen Formats)
# ---------------------------------------------------------------------------

class GeneralSensoryCortex:
    """
    5th Catch-All Cortex: processes ANY unclassified format (raw bytes, nested mixed dicts,
    tuples, sets, custom sensor packets) into structural & byte-entropy features so nothing
    is ever dropped.
    """

    modality = "GENERAL"

    def encode(self, payload: Any) -> SensoryPercept:
        vec = [0.0] * 12
        if isinstance(payload, (bytes, bytearray)):
            raw = bytes(payload)
            if not raw:
                return SensoryPercept(self.modality, tuple(vec), 0.05)
            # Byte histogram binned into 8 buckets + entropy + mean + transitions + length
            for b in raw:
                vec[b // 32] += 1.0 / len(raw)
            mean_b = sum(raw) / (255.0 * len(raw))
            transitions = sum(abs(raw[i] - raw[i - 1]) for i in range(1, len(raw))) / (255.0 * max(1, len(raw) - 1))
            unique_ratio = len(set(raw)) / min(256, len(raw))
            vec[8], vec[9], vec[10], vec[11] = mean_b, transitions, unique_ratio, math.log1p(len(raw)) / 6.0
            clarity = min(1.0, max(0.15, 1.0 - 0.5 * unique_ratio + 0.3 * abs(mean_b - 0.5)))
            return SensoryPercept(self.modality, tuple(_l2_normalize(vec)), clarity)

        # Generic recursive structural signature for arbitrary Python objects / nested JSON
        tokens: List[str] = []

        def _walk(obj: Any, depth: int = 0) -> None:
            if depth > 4:
                return
            if isinstance(obj, dict):
                tokens.append(f"dict:{len(obj)}")
                for k, v in obj.items():
                    tokens.append(f"k:{k}")
                    _walk(v, depth + 1)
            elif isinstance(obj, (list, tuple, set)):
                tokens.append(f"seq:{len(obj)}")
                for item in list(obj)[:8]:
                    _walk(item, depth + 1)
            else:
                tokens.append(f"v:{type(obj).__name__}:{str(obj)[:24]}")

        _walk(payload)
        for tok in tokens:
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
            vec[h % 12] += 1.0
        clarity = min(1.0, max(0.15, len(tokens) / 8.0))
        return SensoryPercept(self.modality, tuple(_l2_normalize(vec)), clarity)


# ---------------------------------------------------------------------------
# Sensory Thalamus Router + Neurogenic Association Cortex (with Apoptosis)
# ---------------------------------------------------------------------------

class SensoryThalamusRouter:
    """Automatically detects input format and routes raw stimuli to the right cortex."""

    def __init__(self) -> None:
        self.visual = VisualCortex()
        self.auditory = AuditoryCortex()
        self.textual = TextualCortex()
        self.numerical = NumericalCortex()
        self.general = GeneralSensoryCortex()
        self.route_counts: Dict[str, int] = {m: 0 for m in MODALITIES}

    def detect_modality(self, raw_input: Any) -> str:
        if isinstance(raw_input, str):
            return "TEXTUAL"
        if isinstance(raw_input, (bytes, bytearray)):
            return "GENERAL"
        if isinstance(raw_input, dict):
            if raw_input and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw_input.values()):
                return "NUMERICAL"
            return "GENERAL"
        if isinstance(raw_input, (list, tuple)) and raw_input:
            if all(isinstance(row, (list, tuple)) and row and all(isinstance(x, (int, float)) for x in row) for row in raw_input):
                return "VISUAL"
            if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in raw_input):
                return "AUDITORY"
        return "GENERAL"

    def sense(self, raw_input: Any) -> SensoryPercept:
        mod = self.detect_modality(raw_input)
        self.route_counts[mod] += 1
        if mod == "VISUAL":
            return self.visual.encode(raw_input)
        if mod == "AUDITORY":
            return self.auditory.encode(raw_input)
        if mod == "TEXTUAL":
            return self.textual.encode(raw_input)
        if mod == "NUMERICAL":
            return self.numerical.encode(raw_input)
        return self.general.encode(raw_input)


@dataclass
class SensoryPrototype:
    label: str
    centroid: List[float]
    hits: int = 1
    errors: int = 0
    last_tick: int = 0


class MultimodalAssociationCortex:
    """
    NeuroMod v3.0 Cross-Modal Association Cortex:
      - Maintains per-cortex neurogenic prototype neurons (strictly bounded by Sensory Apoptosis).
      - Performs reliability-weighted cross-modal fusion when multiple senses observe the
        same event simultaneously (automatically down-weighting a jammed/noisy sense!).
    """

    def __init__(self, max_prototypes_per_cortex: int = 12, spawn_threshold: float = 0.80) -> None:
        self.router = SensoryThalamusRouter()
        self.max_prototypes_per_cortex = max_prototypes_per_cortex
        self.spawn_threshold = spawn_threshold
        self.prototypes: Dict[str, List[SensoryPrototype]] = {m: [] for m in MODALITIES}
        self.tick = 0
        self.prototypes_spawned = 0
        self.prototypes_pruned_apoptosis = 0

    def _score_percept(self, percept: SensoryPercept) -> Dict[str, float]:
        protos = self.prototypes[percept.modality]
        scores: Dict[str, float] = {ev: -1.0 for ev in EVENTS}
        for p in protos:
            sim = _cosine(percept.embedding, p.centroid)
            # Reliability bonus for well-supported prototypes (protects against noisy outliers)
            support = min(1.0, p.hits / 4.0)
            acc_weight = p.hits / max(1, p.hits + p.errors)
            val = sim * (0.55 + 0.25 * acc_weight + 0.20 * support)
            if val > scores[p.label]:
                scores[p.label] = val
        return scores

    def predict_single(self, raw_input: Any) -> Tuple[str, str, float]:
        percept = self.router.sense(raw_input)
        scores = self._score_percept(percept)
        best_ev, best_val = max(scores.items(), key=lambda kv: kv[1])
        return best_ev, percept.modality, best_val

    def predict_fused(self, raw_inputs: Sequence[Any]) -> Tuple[str, List[str]]:
        """Reliability-gated cross-modal fusion across 2+ simultaneous sensory streams."""
        percepts = [self.router.sense(x) for x in raw_inputs]
        fused_scores: Dict[str, float] = {ev: 0.0 for ev in EVENTS}
        mods: List[str] = []
        for p in percepts:
            mods.append(p.modality)
            sc = self._score_percept(p)
            # Weight each modality by its estimated signal clarity AND prediction margin!
            sorted_vals = sorted(sc.values(), reverse=True)
            margin = max(0.05, sorted_vals[0] - sorted_vals[1]) if len(sorted_vals) > 1 else 0.1
            weight = p.signal_clarity * (0.5 + 2.0 * margin)
            for ev, val in sc.items():
                fused_scores[ev] += weight * max(0.0, val)
        best_ev = max(fused_scores.items(), key=lambda kv: kv[1])[0]
        return best_ev, mods

    def learn(self, raw_input: Any, true_label: str) -> str:
        self.tick += 1
        percept = self.router.sense(raw_input)
        protos = self.prototypes[percept.modality]

        # Find closest existing prototype with the same label
        same_label = [p for p in protos if p.label == true_label]
        if same_label:
            best_p = max(same_label, key=lambda p: _cosine(percept.embedding, p.centroid))
            sim = _cosine(percept.embedding, best_p.centroid)
            if sim >= self.spawn_threshold:
                # Online Hebbian centroid update
                lr = 0.22
                best_p.centroid = _l2_normalize(
                    [(1.0 - lr) * best_p.centroid[i] + lr * percept.embedding[i] for i in range(len(best_p.centroid))]
                )
                best_p.hits += 1
                best_p.last_tick = self.tick
                return percept.modality

        # Neurogenesis: spawn a new prototype neuron in this cortex
        protos.append(
            SensoryPrototype(
                label=true_label,
                centroid=list(percept.embedding),
                hits=1,
                errors=0,
                last_tick=self.tick,
            )
        )
        self.prototypes_spawned += 1

        # Sensory Apoptosis: keep prototypes strictly bounded per cortex
        if len(protos) > self.max_prototypes_per_cortex:
            # Never prune the sole surviving prototype for any label
            label_counts: Dict[str, int] = {}
            for p in protos:
                label_counts[p.label] = label_counts.get(p.label, 0) + 1
            prunable = [p for p in protos if label_counts[p.label] > 1]
            victim = min(prunable if prunable else protos, key=lambda p: (p.hits, p.last_tick))
            protos.remove(victim)
            self.prototypes_pruned_apoptosis += 1

        return percept.modality

    def total_active_prototypes(self) -> int:
        return sum(len(v) for v in self.prototypes.values())


# ---------------------------------------------------------------------------
# Baseline: Flat Monolithic Raw-Vector Encoder (No Specialized Cortices)
# ---------------------------------------------------------------------------

class FlatMonolithicEncoder:
    """
    Flattens ANY raw input blindly into a fixed 16-dim raw numeric vector without
    modality-specific spatial, spectral, linguistic, or structural processing.
    """

    def __init__(self) -> None:
        self.centroids: Dict[str, List[float]] = {}
        self.counts: Dict[str, int] = {}

    def _flatten(self, raw_input: Any) -> List[float]:
        vec = [0.0] * 16
        if isinstance(raw_input, str):
            for i, ch in enumerate(raw_input[:16]):
                vec[i] = ord(ch) / 128.0
        elif isinstance(raw_input, (bytes, bytearray)):
            for i, b in enumerate(raw_input[:16]):
                vec[i] = b / 255.0
        elif isinstance(raw_input, dict):
            for i, v in enumerate(list(raw_input.values())[:16]):
                if isinstance(v, (int, float)):
                    vec[i] = float(v)
        elif isinstance(raw_input, (list, tuple)):
            flat: List[float] = []
            for item in raw_input:
                if isinstance(item, (list, tuple)):
                    flat.extend(float(x) for x in item if isinstance(x, (int, float)))
                elif isinstance(item, (int, float)):
                    flat.append(float(item))
            for i, x in enumerate(flat[:16]):
                vec[i] = x
        return _l2_normalize(vec)

    def learn(self, raw_input: Any, label: str) -> None:
        v = self._flatten(raw_input)
        if label not in self.centroids:
            self.centroids[label] = v
            self.counts[label] = 1
        else:
            c = self.counts[label]
            self.centroids[label] = _l2_normalize(
                [(self.centroids[label][i] * c + v[i]) / (c + 1) for i in range(16)]
            )
            self.counts[label] = c + 1

    def predict(self, raw_input: Any) -> str:
        v = self._flatten(raw_input)
        return max(self.centroids.items(), key=lambda kv: _cosine(v, kv[1]))[0]


# ---------------------------------------------------------------------------
# Synthetic 5-Modality World Generator (Rung 18)
# ---------------------------------------------------------------------------

class MultimodalStimulusGenerator:
    """Generates noisy, shifted stimuli across all 5 distinct sensory formats."""

    def __init__(self, seed: int = 7) -> None:
        self.rng = random.Random(seed)

    def sample_visual(self, event: str, jammed: bool = False) -> List[List[float]]:
        g = [[self.rng.gauss(0.0, 0.25) for _ in range(6)] for _ in range(6)]
        if jammed:
            return [[self.rng.gauss(0.0, 1.0) for _ in range(6)] for _ in range(6)]
        # Additive random brightness shift (tests Z-normalization invariance!)
        shift = self.rng.uniform(-2.0, 2.0)
        for r in range(6):
            for c in range(6):
                val = 0.0
                if event == "ALARM_HAZARD":      # Vertical stripes
                    val = 2.0 if c % 2 == 0 else -1.5
                elif event == "HARMONIC_SAFE":   # Horizontal bands
                    val = 2.0 if r % 2 == 0 else -1.5
                elif event == "RESOURCE_SIGNAL": # Center bright blob / ring
                    val = 2.2 if (1 <= r <= 4 and 1 <= c <= 4) else -1.5
                elif event == "UNKNOWN_ANOMALY": # Main diagonal slash
                    val = 2.4 if abs(r - c) <= 1 else -1.2
                g[r][c] += val + shift
        return g

    def sample_auditory(self, event: str, jammed: bool = False) -> List[float]:
        n = 32
        if jammed:
            return [self.rng.gauss(0.0, 1.0) for _ in range(n)]
        # Random phase shift breaks raw-waveform matchers, while DFT AuditoryCortex stays invariant!
        phase = self.rng.uniform(0.0, 2.0 * math.pi)
        sig: List[float] = []
        for t in range(n):
            noise = self.rng.gauss(0.0, 0.22)
            if event == "ALARM_HAZARD":      # High-frequency siren (freq=12)
                v = 1.6 * math.sin(2.0 * math.pi * 12 * t / n + phase)
            elif event == "HARMONIC_SAFE":   # Low pure tone (freq=2)
                v = 1.6 * math.sin(2.0 * math.pi * 2 * t / n + phase)
            elif event == "RESOURCE_SIGNAL": # Rising amplitude mid-tone (freq=6)
                v = (0.3 + 2.0 * (t / n)) * math.sin(2.0 * math.pi * 6 * t / n + phase)
            else:                            # Decaying pulse burst (freq=9)
                v = (2.2 * (1.0 - t / n)) * math.sin(2.0 * math.pi * 9 * t / n + phase)
            sig.append(v + noise)
        return sig

    def sample_textual(self, event: str, jammed: bool = False) -> str:
        if jammed:
            return "x q z"
        templates = {
            "ALARM_HAZARD": [
                "critical thermal danger breach alert",
                "urgent hazard overload warning spike",
                "danger warning thermal breach critical",
            ],
            "HARMONIC_SAFE": [
                "calm steady harmonic equilibrium green",
                "stable nominal clear peaceful steady",
                "harmonic safe calm nominal green",
            ],
            "RESOURCE_SIGNAL": [
                "rich mineral ore cache discovered",
                "abundant energy crystal deposit found",
                "harvestable ore energy cache located",
            ],
            "UNKNOWN_ANOMALY": [
                "unclassified strange quantum anomaly ripple",
                "mystery exotic distortion unknown signature",
                "strange anomaly distortion unclassified event",
            ],
        }
        return self.rng.choice(templates[event])

    def sample_numerical(self, event: str, jammed: bool = False) -> Dict[str, float]:
        if jammed:
            return {"temp": self.rng.gauss(0, 1), "pressure": self.rng.gauss(0, 1), "flux": self.rng.gauss(0, 1)}
        if event == "ALARM_HAZARD":
            return {"temp": 450.0 + self.rng.gauss(0, 15), "pressure": 95.0 + self.rng.gauss(0, 4), "flux": -80.0 + self.rng.gauss(0, 5)}
        if event == "HARMONIC_SAFE":
            return {"temp": 22.0 + self.rng.gauss(0, 2), "pressure": 1.0 + self.rng.gauss(0, 0.2), "flux": 12.0 + self.rng.gauss(0, 1)}
        if event == "RESOURCE_SIGNAL":
            return {"temp": -40.0 + self.rng.gauss(0, 5), "pressure": 35.0 + self.rng.gauss(0, 3), "flux": 240.0 + self.rng.gauss(0, 12)}
        return {"temp": -180.0 + self.rng.gauss(0, 10), "pressure": -65.0 + self.rng.gauss(0, 5), "flux": -15.0 + self.rng.gauss(0, 4)}

    def sample_general(self, event: str, jammed: bool = False) -> bytes:
        if jammed:
            return bytes(self.rng.randrange(256) for _ in range(24))
        # Raw binary telemetry packets with distinct byte-range signatures
        if event == "ALARM_HAZARD":
            return bytes(self.rng.randint(210, 255) for _ in range(24))
        if event == "HARMONIC_SAFE":
            return bytes(self.rng.randint(10, 45) for _ in range(24))
        if event == "RESOURCE_SIGNAL":
            return bytes(self.rng.randint(95, 145) for _ in range(24))
        return bytes((20 if i % 2 == 0 else 235) + self.rng.randint(-8, 8) for i in range(24))

    def sample_by_modality(self, modality: str, event: str, jammed: bool = False) -> Any:
        if modality == "VISUAL":
            return self.sample_visual(event, jammed)
        if modality == "AUDITORY":
            return self.sample_auditory(event, jammed)
        if modality == "TEXTUAL":
            return self.sample_textual(event, jammed)
        if modality == "NUMERICAL":
            return self.sample_numerical(event, jammed)
        return self.sample_general(event, jammed)


# ---------------------------------------------------------------------------
# Benchmark Runner (Rung 18)
# ---------------------------------------------------------------------------

@dataclass
class SensoryCorticesReport:
    seed: int
    monolithic_acc: float
    neuromod_single_modal_acc: float
    neuromod_per_modality_acc: Dict[str, float]
    neuromod_jammed_fusion_acc: float
    post_flood_single_modal_acc: float
    routing_accuracy: float
    active_prototypes: int
    pruned_prototypes: int
    passed: bool


def run_sensory_cortices_benchmark(seed: int = 7) -> SensoryCorticesReport:
    gen = MultimodalStimulusGenerator(seed=seed)
    mono = FlatMonolithicEncoder()
    cortex = MultimodalAssociationCortex(max_prototypes_per_cortex=12, spawn_threshold=0.80)

    # Phase 1: Train across all 5 modalities (12 samples per (modality, event) = 240 total)
    routing_ok = 0
    routing_total = 0
    for _ in range(12):
        for mod in MODALITIES:
            for ev in EVENTS:
                raw = gen.sample_by_modality(mod, ev)
                mono.learn(raw, ev)
                routed_mod = cortex.learn(raw, ev)
                routing_total += 1
                if routed_mod == mod:
                    routing_ok += 1

    # Phase 2: Evaluate single-modality generalization across all 5 cortices (10 trials each)
    mono_hits = 0
    nm_hits = 0
    total_eval = 0
    per_mod_hits = {m: 0 for m in MODALITIES}
    per_mod_tot = {m: 0 for m in MODALITIES}

    for _ in range(10):
        for mod in MODALITIES:
            for ev in EVENTS:
                raw = gen.sample_by_modality(mod, ev)
                total_eval += 1
                per_mod_tot[mod] += 1
                if mono.predict(raw) == ev:
                    mono_hits += 1
                pred_ev, _, _ = cortex.predict_single(raw)
                if pred_ev == ev:
                    nm_hits += 1
                    per_mod_hits[mod] += 1

    # Phase 3: Cross-Modal Jammed Fusion (2 modalities simultaneously, 1 randomly jammed!)
    fusion_hits = 0
    fusion_total = 40
    rng_f = random.Random(seed + 99)
    for _ in range(fusion_total):
        ev = rng_f.choice(EVENTS)
        m1, m2 = rng_f.sample(MODALITIES, 2)
        raw1 = gen.sample_by_modality(m1, ev, jammed=True)   # Heavily corrupted sense!
        raw2 = gen.sample_by_modality(m2, ev, jammed=False)  # Clean sense!
        pred_ev, _ = cortex.predict_fused([raw1, raw2])
        if pred_ev == ev:
            fusion_hits += 1

    # Phase 4: Sensory Noise-Flood Stress (prove Sensory Apoptosis bounds memory without forgetting!)
    for _ in range(3):
        for mod in MODALITIES:
            for ev in EVENTS:
                noisy = gen.sample_by_modality(mod, ev, jammed=True)
                cortex.learn(noisy, ev)

    post_hits = 0
    post_total = 0
    for _ in range(5):
        for mod in MODALITIES:
            for ev in EVENTS:
                raw = gen.sample_by_modality(mod, ev)
                post_total += 1
                pred_ev, _, _ = cortex.predict_single(raw)
                if pred_ev == ev:
                    post_hits += 1

    mono_acc = mono_hits / total_eval
    nm_acc = nm_hits / total_eval
    fusion_acc = fusion_hits / fusion_total
    post_acc = post_hits / post_total
    route_acc = routing_ok / routing_total
    per_mod_acc = {m: round(per_mod_hits[m] / per_mod_tot[m], 3) for m in MODALITIES}

    passed = (
        route_acc == 1.0
        and nm_acc >= 0.92
        and nm_acc > mono_acc + 0.30
        and fusion_acc >= 0.85
        and post_acc >= 0.92
        and cortex.prototypes_pruned_apoptosis > 0
        and all(len(v) <= cortex.max_prototypes_per_cortex for v in cortex.prototypes.values())
    )

    return SensoryCorticesReport(
        seed=seed,
        monolithic_acc=mono_acc,
        neuromod_single_modal_acc=nm_acc,
        neuromod_per_modality_acc=per_mod_acc,
        neuromod_jammed_fusion_acc=fusion_acc,
        post_flood_single_modal_acc=post_acc,
        routing_accuracy=route_acc,
        active_prototypes=cortex.total_active_prototypes(),
        pruned_prototypes=cortex.prototypes_pruned_apoptosis,
        passed=passed,
    )


class TestSensoryCortices(unittest.TestCase):
    def test_rung18_five_sensory_cortices_and_jammed_fusion(self) -> None:
        rep = run_sensory_cortices_benchmark(seed=7)
        self.assertTrue(rep.passed, msg=f"Rung 18 failed: {rep}")
        self.assertEqual(rep.routing_accuracy, 1.0)
        self.assertGreaterEqual(rep.neuromod_single_modal_acc, 0.92)
        self.assertGreater(rep.neuromod_single_modal_acc, rep.monolithic_acc + 0.30)
        self.assertGreaterEqual(rep.neuromod_jammed_fusion_acc, 0.85)
        self.assertGreaterEqual(rep.post_flood_single_modal_acc, 0.92)
        self.assertGreater(rep.pruned_prototypes, 0)
        self.assertLessEqual(rep.active_prototypes, 60)

    def test_general_catchall_handles_unseen_nested_structures(self) -> None:
        router = SensoryThalamusRouter()
        unseen_blob = {"sensor": "olfactory_array", "readings": [0.1, 0.9], "meta": {"ok": True}}
        p = router.sense(unseen_blob)
        self.assertEqual(p.modality, "GENERAL")
        self.assertEqual(len(p.embedding), 12)
        self.assertGreater(p.signal_clarity, 0.0)


def main() -> None:
    print("=== NeuroMod v3.0.0-dev — Rung 18: 5-Cortex Multimodal Sensory System & Fusion ===")
    for seed in (7, 19, 36, 42, 99):
        rep = run_sensory_cortices_benchmark(seed=seed)
        pm = " ".join(f"{k[:3]}={v*100:.0f}%" for k, v in rep.neuromod_per_modality_acc.items())
        print(
            f"seed={seed:2d} | Route={rep.routing_accuracy*100:5.1f}% | "
            f"Mono={rep.monolithic_acc*100:5.1f}% | NM-Single={rep.neuromod_single_modal_acc*100:5.1f}% | "
            f"NM-JammedFusion={rep.neuromod_jammed_fusion_acc*100:5.1f}% | PostFlood={rep.post_flood_single_modal_acc*100:5.1f}% | "
            f"[{pm}] | protos={rep.active_prototypes}/{rep.pruned_prototypes}p | "
            f"{'PASS' if rep.passed else 'FAIL'}"
        )


if __name__ == "__main__":
    main()
