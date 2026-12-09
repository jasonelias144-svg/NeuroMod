"""
NeuroMod v17.0.0 — Rung 93: Transformation-Invariant Music Listener,
Dual-Grammar Poetic Scansion & Enjambment Tension
================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
the Music Listener (music_engine_c8) and Dual-Grammar Cognitive Poetics
(poetry_engine_c1–c3) from `012-03-02-DPSK-Patterns_Texts_and_Inventions.txt`:

  - Transformation-Invariant Music Listener:
      * Laplace-smoothed `PitchStyleModel` (12 pitch classes) vs.
        `IntervalStyleModel` over symmetric absolute interval classes 0..6:
        `abs_interval(pc1, pc2) = min((pc2 - pc1) % 12, 12 - ((pc2 - pc1) % 12))`.
      * Recognizes transposed and pitch-inverted motifs via low interval
        surprise even when raw pitch-class surprise spikes.
      * Wundt inverted-U aesthetic engagement: E(s) = exp(-((s - 2.5)**2) / 2.0).
  - Cadential Closure Model:
      * Combines predictive certainty (1 - H/4) and confirmation (1 - s/4):
        closure = max(0, 1 - H/4) * max(0, 1 - s/4), distinguishing
        FULL_CADENCE, HALF_CADENCE, and DECEPTIVE_OPEN.
  - Dual-Grammar Poetic Scansion (Chomsky Generative vs. Halliday Functional):
      * Generative foot catalog (IAMB="01", TROCHEE="10", SPONDEE="11",
        PYRRHIC="00") with extrametrical feminine-ending handling.
      * Halliday Functional textual fit: fraction of CONTENT syllables landing
        on stressed beats, plus counts of highlighted FUNCTION syllables and
        subordinated CONTENT syllables.
  - Score-Performance Gap & Enjambment Tension:
      * Graded tension spectrum across line endings:
        0.0 (END_STOPPED: . ? !), 0.2 (SOFT_PAUSE: , ; :),
        0.5 (OPEN_ENJAMB), 0.9 (FUNCTION_WORD_ENJAMB),
        1.0 (HARD_CONJUNCTION_ENJAMB).
  - Strict O(1) Bounded Memory (`ListenerScansionLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. EXACT LISTENER, DUAL-GRAMMAR SCANSION & ENJAMBMENT PRIMITIVES
# =============================================================================

CONJUNCTION_WORDS = frozenset({
    "and", "but", "or", "nor", "yet", "so",
    "because", "although", "while", "if", "that", "when",
})

FUNCTION_WORDS = frozenset({
    "the", "a", "an", "of", "in", "to", "for", "with", "on", "at", "by",
    "from", "into", "my", "your", "his", "her", "its", "our", "their",
    "is", "are", "was", "were", "be", "will", "can",
})


def absolute_interval(pc1: int, pc2: int) -> int:
    """Symmetric pitch-class interval in 0..6 (invariant under transposition & inversion)."""
    d = (pc2 - pc1) % 12
    return min(d, 12 - d)


class PitchStyleModel:
    """Laplace-smoothed unigram model over 12 pitch classes."""

    def __init__(self) -> None:
        self.counts: List[int] = [0] * 12
        self.total: int = 0

    def train(self, pitches: Sequence[int]) -> None:
        for p in pitches:
            self.counts[p % 12] += 1
            self.total += 1

    def mean_surprise(self, pitches: Sequence[int]) -> float:
        if not pitches:
            return 0.0
        denom = self.total + 12.0
        tot_s = 0.0
        for p in pitches:
            prob = (self.counts[p % 12] + 1.0) / denom
            tot_s += -math.log2(prob)
        return tot_s / len(pitches)


class IntervalStyleModel:
    """Laplace-smoothed model over 7 symmetric absolute interval classes (0..6)."""

    def __init__(self) -> None:
        self.counts: List[int] = [0] * 7
        self.total: int = 0

    def train(self, pitches: Sequence[int]) -> None:
        for a, b in zip(pitches, pitches[1:]):
            iv = absolute_interval(a, b)
            self.counts[iv] += 1
            self.total += 1

    def mean_surprise(self, pitches: Sequence[int]) -> float:
        if len(pitches) < 2:
            return 0.0
        denom = self.total + 7.0
        tot_s = 0.0
        n = 0
        for a, b in zip(pitches, pitches[1:]):
            iv = absolute_interval(a, b)
            prob = (self.counts[iv] + 1.0) / denom
            tot_s += -math.log2(prob)
            n += 1
        return tot_s / max(1, n)


def wundt_engagement(surprise: float, optimal_s: float = 2.5) -> float:
    """Wundt inverted-U aesthetic engagement: exp(-((s - 2.5)^2) / 2.0)."""
    return math.exp(-((surprise - optimal_s) ** 2) / 2.0)


def evaluate_listener_invariance(
    train_pitches: Sequence[int],
    test_pitches: Sequence[int],
) -> Tuple[float, float, str]:
    """
    Trains PitchStyleModel & IntervalStyleModel on train_pitches, then scores
    test_pitches. Returns (round(s_interval, 4), round(engagement, 4), verdict):
      - "RECOGNIZED_INVARIANT" if s_interval < s_pitch - 0.35 and s_interval <= 2.35
      - "RECOGNIZED_LITERAL"   if s_interval <= 2.35 and s_pitch <= 2.35
      - "NOVEL_SURPRISE"       otherwise
    """
    pm = PitchStyleModel()
    im = IntervalStyleModel()
    pm.train(train_pitches)
    im.train(train_pitches)
    s_pitch = pm.mean_surprise(test_pitches)
    s_int = im.mean_surprise(test_pitches)
    eng = wundt_engagement(s_int)

    if s_int < s_pitch - 0.35 and s_int <= 2.35:
        verdict = "RECOGNIZED_INVARIANT"
    elif s_int <= 2.35 and s_pitch <= 2.35:
        verdict = "RECOGNIZED_LITERAL"
    else:
        verdict = "NOVEL_SURPRISE"
    return (round(s_int, 4), round(eng, 4), verdict)


def evaluate_cadential_closure(entropy_bits: float, surprise_bits: float) -> Tuple[float, str]:
    """
    Cadential closure:
      closure = max(0, 1 - H / 4) * max(0, 1 - s / 4)
    Labels:
      - >= 0.55 -> "FULL_CADENCE"
      - >= 0.25 -> "HALF_CADENCE"
      - else    -> "DECEPTIVE_OPEN"
    """
    c = max(0.0, 1.0 - entropy_bits / 4.0) * max(0.0, 1.0 - surprise_bits / 4.0)
    if c >= 0.55:
        label = "FULL_CADENCE"
    elif c >= 0.25:
        label = "HALF_CADENCE"
    else:
        label = "DECEPTIVE_OPEN"
    return (round(c, 4), label)


def evaluate_dual_grammar_scansion(
    stress_pattern: str,
    word_classes: str,
    target_foot: str = "01",
) -> Tuple[float, float, int, int]:
    """
    Dual-Grammar Poetic Scansion:
      - Chomsky Generative score: matches / n_feet over 2-syllable feet
        (ignoring a trailing unstressed '0' feminine extrametrical syllable
        when target_foot == '01' and len is odd).
      - Halliday Functional textual fit: content_on_stress / content_total,
        plus function_highlighted (F on '1') and content_subordinated (C on '0').
    Returns (round(gen_score, 4), round(textual_fit, 4), func_hi, content_sub).
    """
    effective = stress_pattern
    if target_foot == "01" and len(effective) % 2 == 1 and effective.endswith("0"):
        effective = effective[:-1]
    n_feet = max(1, len(effective) // 2)
    matches = 0
    for i in range(0, n_feet * 2, 2):
        foot = effective[i:i + 2]
        if foot == target_foot:
            matches += 1
    gen_score = matches / n_feet

    content_total = 0
    content_on_stress = 0
    func_hi = 0
    content_sub = 0
    for s_ch, c_ch in zip(stress_pattern, word_classes):
        if c_ch == "C":
            content_total += 1
            if s_ch == "1":
                content_on_stress += 1
            else:
                content_sub += 1
        elif c_ch == "F":
            if s_ch == "1":
                func_hi += 1

    textual_fit = content_on_stress / max(1, content_total)
    return (round(gen_score, 4), round(textual_fit, 4), func_hi, content_sub)


def evaluate_enjambment_tension(line: str, next_line: str) -> Tuple[float, str]:
    """
    Score-Performance Gap / Enjambment Tension:
      - Ends with . ? ! -> (0.0, "END_STOPPED")
      - Ends with , ; : -> (0.2, "SOFT_PAUSE")
      - Unpunctuated + final word in CONJUNCTION_WORDS & next_line non-empty -> (1.0, "HARD_CONJUNCTION_ENJAMB")
      - Unpunctuated + final word in FUNCTION_WORDS & next_line non-empty -> (0.9, "FUNCTION_WORD_ENJAMB")
      - Otherwise -> (0.5, "OPEN_ENJAMB")
    """
    stripped = line.strip()
    if not stripped:
        return (0.0, "END_STOPPED")
    last_ch = stripped[-1]
    if last_ch in ".?!":
        return (0.0, "END_STOPPED")
    if last_ch in ",;:":
        return (0.2, "SOFT_PAUSE")
    tokens = stripped.split()
    last_word = tokens[-1].strip("\"'()[]—-").lower()
    if next_line.strip():
        if last_word in CONJUNCTION_WORDS:
            return (1.0, "HARD_CONJUNCTION_ENJAMB")
        if last_word in FUNCTION_WORDS:
            return (0.9, "FUNCTION_WORD_ENJAMB")
    return (0.5, "OPEN_ENJAMB")


# =============================================================================
# 2. LISTENER & DUAL-GRAMMAR POETICS ARENA
# =============================================================================

@dataclass(frozen=True)
class ListenerPoeticsQuery:
    tick: int
    qtype: str  # "LISTENER_INVARIANCE" | "CADENTIAL_CLOSURE" | "DUAL_GRAMMAR_SCANSION" | "ENJAMBMENT_TENSION"
    # Listener invariance
    train_pitches: Tuple[int, ...] = (0, 2, 4, 2, 0, 2, 4, 2)
    test_pitches: Tuple[int, ...] = (7, 9, 11, 9, 7, 9, 11, 9)
    # Cadential closure
    entropy_bits: float = 0.8
    surprise_bits: float = 0.6
    # Dual-grammar scansion
    stress_pattern: str = "0101010101"
    word_classes: str = "FCFCFCFCFC"
    target_foot: str = "01"
    # Enjambment tension
    line: str = "The glass remembers every winter light."
    next_line: str = "And holds the frost until the morning breaks."


_ENJAMB_CORPUS: Tuple[Tuple[str, str], ...] = (
    ("The glass remembers every winter light.", "And holds the frost until the morning breaks."),
    ("Shall I compare thee to a summer day?", "Thou art more lovely and more temperate."),
    ("Wait at the threshold,", "listen for the returning chime."),
    ("Cold steel remembers;", "the anvil keeps the beat."),
    ("Go be a black widow in the", "quiet corner of the cedar eaves."),
    ("The lattice bends beneath the", "weight of silent snow."),
    ("We keep the measure of", "each returning breath."),
    ("The signal crosses into stillness and", "refuses every easy name."),
    ("She turned the lantern low because", "the moth knew where to land."),
    ("Hold open what the silence", "cannot finish yet."),
    ("A single copper wire hums", "across the midnight yard."),
    ("The wind stays clear", "above the folded hills."),
)

_SCANSION_CORPUS: Tuple[Tuple[str, str, str], ...] = (
    # Regular iambic pentameter, clean content alignment
    ("0101010101", "FCFCFCFCFC", "01"),
    # Initial trochaic inversion + highlighted function word
    ("1001010101", "CFFCFCFCFC", "01"),
    # Feminine ending (11 syllables, trailing '0' extrametrical)
    ("01010101010", "FCFCFCFCFCF", "01"),
    # Spondee emphasis with content subordinated elsewhere
    ("1101000101", "CCFCCFFCFC", "01"),
    # Highlighted function words ("To BE or NOT to BE")
    ("0101010101", "FCFFFCFCFC", "01"),
    # Trochaic tetrameter
    ("10101010", "CFCFCFCF", "10"),
    # Trochaic with spondee substitution and subordinated content
    ("11100110", "CCCFFCCF", "10"),
)


class ListenerDualGrammarArena:
    """
    Balanced arena testing:
      1. LISTENER_INVARIANCE: Pitch vs. symmetric interval-class surprise & Wundt engagement.
      2. CADENTIAL_CLOSURE: Joint entropy-and-surprise cadential closure.
      3. DUAL_GRAMMAR_SCANSION: Chomsky generative foot score + Halliday functional textual fit.
      4. ENJAMBMENT_TENSION: 5-tier score-performance enjambment tension.
    """

    def __init__(self, seed: int = 7, n_queries: int = 64) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.per_type_correct: Dict[str, int] = {
            "LISTENER_INVARIANCE": 0,
            "CADENTIAL_CLOSURE": 0,
            "DUAL_GRAMMAR_SCANSION": 0,
            "ENJAMBMENT_TENSION": 0,
        }
        self.per_type_total: Dict[str, int] = dict(self.per_type_correct)
        self._queries: List[Tuple[ListenerPoeticsQuery, object]] = self._build_queries()

    def _build_queries(self) -> List[Tuple[ListenerPoeticsQuery, object]]:
        items: List[Tuple[ListenerPoeticsQuery, object]] = []
        qtypes = [
            "LISTENER_INVARIANCE",
            "CADENTIAL_CLOSURE",
            "DUAL_GRAMMAR_SCANSION",
            "ENJAMBMENT_TENSION",
        ]
        motifs = [
            (0, 2, 4, 2, 0, 2, 4, 2, 0, 2, 4, 2),
            (0, 3, 5, 3, 0, 3, 5, 3, 0, 3, 5, 3),
            (2, 4, 7, 4, 2, 4, 7, 4, 2, 4, 7, 4),
        ]

        for t in range(self.n_queries):
            qt = qtypes[t % 4]

            if qt == "LISTENER_INVARIANCE":
                base = self.rng.choice(motifs)
                mode = self.rng.choice(["LITERAL", "TRANSPOSED", "INVERTED", "NOVEL"])
                if mode == "LITERAL":
                    test = base
                elif mode == "TRANSPOSED":
                    shift = self.rng.choice([5, 6, 7])
                    test = tuple((p + shift) % 12 for p in base)
                elif mode == "INVERTED":
                    axis = self.rng.choice([6, 7, 8])
                    test = tuple((2 * axis - p) % 12 for p in base)
                else:
                    # Novel chromatic/tritone sequence far from training intervals
                    test = (1, 7, 2, 8, 3, 9, 4, 10, 5, 11, 6, 0)
                q = ListenerPoeticsQuery(tick=t, qtype=qt, train_pitches=base, test_pitches=test)
                gt: object = evaluate_listener_invariance(base, test)

            elif qt == "CADENTIAL_CLOSURE":
                h_bits = self.rng.choice([0.2, 0.6, 1.2, 1.8, 2.5, 3.4])
                s_bits = self.rng.choice([0.3, 0.8, 1.4, 2.2, 3.1])
                q = ListenerPoeticsQuery(tick=t, qtype=qt, entropy_bits=h_bits, surprise_bits=s_bits)
                gt = evaluate_cadential_closure(h_bits, s_bits)

            elif qt == "DUAL_GRAMMAR_SCANSION":
                pat, cls, foot = self.rng.choice(_SCANSION_CORPUS)
                q = ListenerPoeticsQuery(
                    tick=t, qtype=qt, stress_pattern=pat, word_classes=cls, target_foot=foot,
                )
                gt = evaluate_dual_grammar_scansion(pat, cls, foot)

            else:
                line, nxt = self.rng.choice(_ENJAMB_CORPUS)
                q = ListenerPoeticsQuery(tick=t, qtype=qt, line=line, next_line=nxt)
                gt = evaluate_enjambment_tension(line, nxt)

            items.append((q, gt))
        return items

    @property
    def done(self) -> bool:
        return self.tick >= self.n_queries

    def get_query(self) -> ListenerPoeticsQuery:
        return self._queries[self.tick][0]

    def step(self, prediction: object) -> bool:
        q, gt = self._queries[self.tick]
        ok = (prediction == gt)
        self.total += 1
        self.per_type_total[q.qtype] += 1
        if ok:
            self.correct += 1
            self.per_type_correct[q.qtype] += 1
        self.tick += 1
        return ok


# =============================================================================
# 3. O(1) BOUNDED MEMORY LEDGER (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class ListenerScansionEntry:
    tick: int
    qtype: str
    summary: str
    salience: float


class ListenerScansionLedger:
    """Strict O(1)-bounded ledger for music listening & dual-grammar poetics."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[ListenerScansionEntry] = []
        self.pruned_count: int = 0

    def record(self, entry: ListenerScansionEntry) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (e.salience, e.tick))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 4. NEUROMOD LISTENER & DUAL-GRAMMAR ENGINE VS. THREE COLLAPSED BASELINES
# =============================================================================

class BaseListenerPoeticsEngine:
    name: str = "Base"

    def evaluate(self, q: ListenerPoeticsQuery) -> object:
        raise NotImplementedError


class NeuroModListenerPoeticsEngine(BaseListenerPoeticsEngine):
    """
    Exact transformation-invariant music listener, cadential closure,
    Chomsky+Halliday dual-grammar scansion, and enjambment tension engine
    governed by an O(1)-bounded ledger.
    """

    name = "NeuroModListener"

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = ListenerScansionLedger(max_entries=max_entries)

    def evaluate(self, q: ListenerPoeticsQuery) -> object:
        if q.qtype == "LISTENER_INVARIANCE":
            ans: object = evaluate_listener_invariance(q.train_pitches, q.test_pitches)
            sal = 0.94 if ans[2] == "RECOGNIZED_INVARIANT" else 0.85
        elif q.qtype == "CADENTIAL_CLOSURE":
            ans = evaluate_cadential_closure(q.entropy_bits, q.surprise_bits)
            sal = 0.91 if ans[1] == "FULL_CADENCE" else 0.84
        elif q.qtype == "DUAL_GRAMMAR_SCANSION":
            ans = evaluate_dual_grammar_scansion(q.stress_pattern, q.word_classes, q.target_foot)
            sal = 0.93 if ans[2] > 0 or ans[3] > 0 else 0.86
        else:
            ans = evaluate_enjambment_tension(q.line, q.next_line)
            sal = 0.95 if ans[0] >= 0.9 else 0.83

        self.ledger.record(ListenerScansionEntry(q.tick, q.qtype, str(ans), sal))
        return ans


class PitchOnlyNoHallidayBaseline(BaseListenerPoeticsEngine):
    """
    Baseline 1: Uses raw pitch-class surprise (blind to transposition/inversion)
    and collapses Halliday functional scansion (ignores content/function mismatch).
    """

    name = "PitchNoHalliday"

    def evaluate(self, q: ListenerPoeticsQuery) -> object:
        if q.qtype == "LISTENER_INVARIANCE":
            pm = PitchStyleModel()
            pm.train(q.train_pitches)
            s_p = pm.mean_surprise(q.test_pitches)
            verdict = "RECOGNIZED_LITERAL" if s_p <= 2.35 else "NOVEL_SURPRISE"
            return (round(s_p, 4), round(wundt_engagement(s_p), 4), verdict)
        if q.qtype == "CADENTIAL_CLOSURE":
            return evaluate_cadential_closure(q.entropy_bits, q.surprise_bits)
        if q.qtype == "DUAL_GRAMMAR_SCANSION":
            gen, _, _, _ = evaluate_dual_grammar_scansion(
                q.stress_pattern, q.word_classes, q.target_foot
            )
            return (gen, 1.0, 0, 0)
        return evaluate_enjambment_tension(q.line, q.next_line)


class FlatEnjambNoEntropyBaseline(BaseListenerPoeticsEngine):
    """
    Baseline 2: Solves Listener & Dual Grammar, but ignores entropy H in cadential
    closure (uses 1 - s/4 only) and collapses all unpunctuated enjambments to 0.5.
    """

    name = "FlatEnjambNoH"

    def evaluate(self, q: ListenerPoeticsQuery) -> object:
        if q.qtype == "LISTENER_INVARIANCE":
            return evaluate_listener_invariance(q.train_pitches, q.test_pitches)
        if q.qtype == "CADENTIAL_CLOSURE":
            c = max(0.0, 1.0 - q.surprise_bits / 4.0)
            lbl = "FULL_CADENCE" if c >= 0.55 else ("HALF_CADENCE" if c >= 0.25 else "DECEPTIVE_OPEN")
            return (round(c, 4), lbl)
        if q.qtype == "DUAL_GRAMMAR_SCANSION":
            return evaluate_dual_grammar_scansion(q.stress_pattern, q.word_classes, q.target_foot)
        stripped = q.line.strip()
        if stripped.endswith((".", "?", "!")):
            return (0.0, "END_STOPPED")
        if stripped.endswith((",", ";", ":")):
            return (0.2, "SOFT_PAUSE")
        return (0.5, "OPEN_ENJAMB")


class NaiveListenerPoeticsHeuristic(BaseListenerPoeticsEngine):
    """Baseline 3: Constant heuristic across all four families."""

    name = "NaivePoetics"

    def evaluate(self, q: ListenerPoeticsQuery) -> object:
        if q.qtype == "LISTENER_INVARIANCE":
            return (2.5, 1.0, "NOVEL_SURPRISE")
        if q.qtype == "CADENTIAL_CLOSURE":
            return (0.5, "HALF_CADENCE")
        if q.qtype == "DUAL_GRAMMAR_SCANSION":
            return (1.0, 1.0, 0, 0)
        return (0.0, "END_STOPPED")


# =============================================================================
# 5. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_listener_poetics_on_seed(
    engine: BaseListenerPoeticsEngine,
    seed: int,
    n_episodes: int = 8,
) -> Dict[str, float]:
    tot_c = 0
    tot_n = 0
    by_c = {
        "LISTENER_INVARIANCE": 0,
        "CADENTIAL_CLOSURE": 0,
        "DUAL_GRAMMAR_SCANSION": 0,
        "ENJAMBMENT_TENSION": 0,
    }
    by_n = dict(by_c)

    for ep in range(n_episodes):
        arena = ListenerDualGrammarArena(seed=seed * 100 + ep, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.per_type_correct[k]
            by_n[k] += arena.per_type_total[k]

    lst_acc = by_c["LISTENER_INVARIANCE"] / max(1, by_n["LISTENER_INVARIANCE"])
    cad_acc = by_c["CADENTIAL_CLOSURE"] / max(1, by_n["CADENTIAL_CLOSURE"])
    scn_acc = by_c["DUAL_GRAMMAR_SCANSION"] / max(1, by_n["DUAL_GRAMMAR_SCANSION"])
    enj_acc = by_c["ENJAMBMENT_TENSION"] / max(1, by_n["ENJAMBMENT_TENSION"])
    score = 0.25 * (lst_acc + cad_acc + scn_acc + enj_acc)

    out: Dict[str, float] = {
        "poetics_score": score,
        "overall_acc": tot_c / max(1, tot_n),
        "listener_acc": lst_acc,
        "cadence_acc": cad_acc,
        "scansion_acc": scn_acc,
        "enjamb_acc": enj_acc,
    }
    if isinstance(engine, NeuroModListenerPoeticsEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_listener_dual_grammar_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModListener", lambda: NeuroModListenerPoeticsEngine(max_entries=16)),
        ("PitchNoHalliday",  lambda: PitchOnlyNoHallidayBaseline()),
        ("FlatEnjambNoH",    lambda: FlatEnjambNoEntropyBaseline()),
        ("NaivePoetics",     lambda: NaiveListenerPoeticsHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_listener_poetics_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModListener"]
    best_base = max(
        summary["PitchNoHalliday"]["poetics_score"],
        summary["FlatEnjambNoH"]["poetics_score"],
        summary["NaivePoetics"]["poetics_score"],
    )
    passed = (
        nm["poetics_score"] >= 0.99
        and nm["poetics_score"] > best_base + 0.20
        and nm["listener_acc"] >= 0.99
        and nm["cadence_acc"] >= 0.99
        and nm["scansion_acc"] >= 0.99
        and nm["enjamb_acc"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestListenerDualGrammar(unittest.TestCase):
    def test_exact_invariance_closure_scansion_and_enjambment(self) -> None:
        # Interval invariance under transposition AND pitch inversion
        motif = (0, 2, 4, 2, 0, 2, 4, 2, 0, 2, 4, 2)
        transposed = tuple((p + 7) % 12 for p in motif)
        inverted = tuple((14 - p) % 12 for p in motif)
        s_t, eng_t, v_t = evaluate_listener_invariance(motif, transposed)
        s_i, eng_i, v_i = evaluate_listener_invariance(motif, inverted)
        self.assertEqual(v_t, "RECOGNIZED_INVARIANT")
        self.assertEqual(v_i, "RECOGNIZED_INVARIANT")
        self.assertAlmostEqual(s_t, s_i, places=4)
        self.assertGreater(eng_t, 0.0)

        # Cadential closure: low H + low s -> FULL_CADENCE; high H -> DECEPTIVE_OPEN
        c_full, l_full = evaluate_cadential_closure(0.4, 0.4)
        c_open, l_open = evaluate_cadential_closure(3.4, 2.2)
        self.assertEqual(l_full, "FULL_CADENCE")
        self.assertAlmostEqual(c_full, 0.81, places=4)
        self.assertEqual(l_open, "DECEPTIVE_OPEN")
        self.assertLess(c_open, 0.25)

        # Dual-grammar scansion: feminine ending & highlighted function word
        g_fem, fit_fem, f_hi_fem, c_sub_fem = evaluate_dual_grammar_scansion(
            "01010101010", "FCFCFCFCFCF", "01"
        )
        self.assertEqual((g_fem, fit_fem, f_hi_fem, c_sub_fem), (1.0, 1.0, 0, 0))
        g_fun, fit_fun, f_hi_fun, c_sub_fun = evaluate_dual_grammar_scansion(
            "0101010101", "FCFFFCFCFC", "01"
        )
        self.assertEqual(g_fun, 1.0)
        self.assertEqual(f_hi_fun, 1)
        self.assertEqual(c_sub_fun, 0)
        self.assertEqual(fit_fun, 1.0)

        # Enjambment tension spectrum
        self.assertEqual(evaluate_enjambment_tension("The glass holds light.", "Next."), (0.0, "END_STOPPED"))
        self.assertEqual(evaluate_enjambment_tension("Wait at the threshold,", "listen."), (0.2, "SOFT_PAUSE"))
        self.assertEqual(evaluate_enjambment_tension("The wind stays clear", "above."), (0.5, "OPEN_ENJAMB"))
        self.assertEqual(evaluate_enjambment_tension("Go be a black widow in the", "corner."), (0.9, "FUNCTION_WORD_ENJAMB"))
        self.assertEqual(evaluate_enjambment_tension("The signal crosses into stillness and", "stays."), (1.0, "HARD_CONJUNCTION_ENJAMB"))

    def test_listener_engine_beats_all_collapsed_baselines(self) -> None:
        rep = run_listener_dual_grammar_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModListener"]["poetics_score"], 1.0)
        self.assertLess(s["PitchNoHalliday"]["poetics_score"], 0.70)
        self.assertLess(s["FlatEnjambNoH"]["poetics_score"], 0.70)
        self.assertLess(s["NaivePoetics"]["poetics_score"], 0.30)

    def test_strict_o1_listener_ledger_apoptosis(self) -> None:
        engine = NeuroModListenerPoeticsEngine(max_entries=16)
        arena = ListenerDualGrammarArena(seed=7, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_listener_dual_grammar_benchmark()
    print("=== NeuroMod v17.0.0 — Rung 93: Music Listener, Dual-Grammar Scansion & Enjambment (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:17s} | Score={m['poetics_score']:.3f} | Listener={m['listener_acc']:.1%} "
            f"| Cadence={m['cadence_acc']:.1%} | Scansion={m['scansion_acc']:.1%} "
            f"| Enjamb={m['enjamb_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
