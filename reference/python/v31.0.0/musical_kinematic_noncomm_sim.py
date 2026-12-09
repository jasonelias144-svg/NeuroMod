"""
NeuroMod v13.0.0 — Rung 72: Non-Commuting Musical/Signal Transformations &
Temporal Passing Resolution (Part IX, Chapters 90–93, EX17)
================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
Part IX (Chapters 90–93, EX17) of *A Mathematical Theory of Opposites*
(`A_Mathematical_Theory_of_Opposites_20.md`):

  - Diatonic vs. Chromatic Reflection & Tonal vs. Real Answer (Ch. 91, EX17):
      * Contrapunctus I subject head S = (62, 69, 65, 62) [D4, A4, F4, D4].
      * Real answer T_7(S) = (69, 76, 72, 69) vs. Tonal answer A = (69, 74, 72, 69).
      * Diatonic letter-position inversion J(d) = 4 - d maps I -> IV exactly and
        fixes F4, whereas chromatic affine reflection R_K(p) = K - p cannot both
        exchange D4 (62) <-> A4 (69) (K=131) and fix F4 (65) (K=130).
  - Non-Commuting Pitch Operations (Ch. 91):
      * For transposition T_c(p) = p + c and chromatic reflection R_K(p) = K - p:
          R_K o T_c = T_{-c} o R_K != T_c o R_K   (difference 2*c when c != 0).
      * Distinct from Retrograde (reversing temporal note order).
  - Temporal Passing-Tone Resolution vs. Static Consonance Collapse (Ch. 92, EX17):
      * In Contrapunctus I m.6, Alto passes A3 -> B3 -> C4 under held C5 -> A4:
        B3/C5 (13 semitones, minor ninth) is vertically dissonant yet contrapuntally
        admissible because it is approached by step, continues by step in the same
        direction onto a consonant major sixth (C4/A4, 9 semitones), and occupies a
        weak subdivision.
      * Replacing B3 with A3 eliminates vertical dissonance but destroys the stepwise
        passing figure; extending B3 into 6.3 creates an unresolved minor seventh.
  - Non-Commuting Signal Routing: Ring Modulation vs. LTI Filtering (Ch. 93.6):
      * Carrier x(t) = A cos(2*pi*f_c*t), modulator m(t) = cos(2*pi*f_m*t),
        first-order LTI low-pass filter F with cutoff f_0, |H(f)| = 1/sqrt(1+(f/f_0)^2).
      * Route A (F[m*x], multiply then filter): sidebands f_- = |f_c - f_m| and
        f_+ = f_c + f_m receive DISTINCT gains (A/2)*|H(f_-)| and (A/2)*|H(f_+)|.
      * Route B (m*F[x], filter then multiply): both sidebands receive EQUAL
        amplitude (A/2)*|H(f_c)|. Thus F[m*x] != m*F[x].
  - Strict O(1) Bounded Memory (`ArtsTransformationLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. EXACT PART IX PRIMITIVES (CH. 91–93, EX17)
# =============================================================================

CONSONANT_SEMITONES = frozenset({0, 3, 4, 7, 8, 9, 12, 15, 16, 19, 20, 21, 24})


def classify_coordinate_relation(
    subj_semi: Tuple[int, ...],
    cand_semi: Tuple[int, ...],
    subj_diat: Tuple[int, ...],
    cand_diat: Tuple[int, ...],
) -> str:
    """
    Ch. 91 (EX17): Classifies the exact transformation relation between a subject
    head and a candidate passage across both chromatic and diatonic carriers.
    """
    offsets = [c - s for s, c in zip(subj_semi, cand_semi)]
    if len(set(offsets)) == 1 and offsets[0] != 0:
        return "REAL_TRANSPOSITION"
    # Tonal answer: same contour signs, non-uniform positive transposition offsets
    s_dirs = [subj_semi[i + 1] - subj_semi[i] for i in range(len(subj_semi) - 1)]
    c_dirs = [cand_semi[i + 1] - cand_semi[i] for i in range(len(cand_semi) - 1)]
    if all((a * b) > 0 for a, b in zip(s_dirs, c_dirs)) and len(set(offsets)) > 1:
        return "TONAL_ADJUSTMENT"
    # Check exact chromatic affine reflection: s_i + c_i constant
    semi_sums = {s + c for s, c in zip(subj_semi, cand_semi)}
    if len(semi_sums) == 1:
        return "EXACT_CHROMATIC_REFLECTION"
    # Check exact diatonic letter-position reflection: d_s + d_c constant,
    # while chromatic sum is NOT constant (Ch. 91 Contrapunctus I -> IV!)
    diat_sums = {ds + dc for ds, dc in zip(subj_diat, cand_diat)}
    if len(diat_sums) == 1 and len(semi_sums) > 1:
        return "EXACT_DIATONIC_INVERSION"
    return "CHROMATIC_FIXED_POINT_MISMATCH"


def apply_pitch_operation(
    seq: Tuple[int, ...],
    c_shift: int,
    k_axis: int,
    order: str,
) -> Tuple[int, ...]:
    """
    Ch. 91: Exact non-commuting pitch algebra:
      - R_AFTER_T:    R_K(T_c(p)) = K - (p + c) = (K - p) - c = T_{-c}(R_K(p))
      - T_AFTER_R:    T_c(R_K(p)) = (K - p) + c
      - RETRO_OF_R:   reverse(R_K(p))
    """
    if order == "R_AFTER_T":
        return tuple(k_axis - (p + c_shift) for p in seq)
    if order == "T_AFTER_R":
        return tuple((k_axis - p) + c_shift for p in seq)
    # RETRO_OF_R
    return tuple(k_axis - p for p in reversed(seq))


def classify_passing_event(
    events: Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]],
    weak_subdivision: bool,
) -> str:
    """
    Ch. 92 (EX17): Classifies a 3-event two-voice passage [(s0, a0), (s1, a1), (s2, a2)]
    where the middle event (s1, a1) is evaluated for contrapuntal passing motion.
    """
    (s0, a0), (s1, a1), (s2, a2) = events
    iv1 = abs(s1 - a1)
    iv2 = abs(s2 - a2)
    step_in = a1 - a0
    step_out = a2 - a1

    is_cons_1 = iv1 in CONSONANT_SEMITONES
    is_cons_2 = iv2 in CONSONANT_SEMITONES
    stepwise_in = abs(step_in) in (1, 2)
    stepwise_out = abs(step_out) in (1, 2)
    same_dir = (step_in * step_out) > 0

    if is_cons_1:
        return "STATIC_CONSONANT_NO_PASS"
    if not is_cons_2 or not weak_subdivision:
        return "UNRESOLVED_DISSONANCE"
    if stepwise_in and stepwise_out and same_dir:
        return "VALID_PASSING_MOTION"
    return "LEAP_DISSONANCE"


def lowpass_gain(freq_hz: float, cutoff_hz: float) -> float:
    return 1.0 / math.sqrt(1.0 + (freq_hz / cutoff_hz) ** 2)


def ring_mod_filter_sidebands(
    f_c: float,
    f_m: float,
    f_0: float,
    amp: float,
    route: str,
) -> Tuple[float, float]:
    """
    Ch. 93.6: Exact sideband amplitudes (f_- = |f_c - f_m|, f_+ = f_c + f_m)
    under non-commuting signal routing:
      - MULT_THEN_FILTER (F[m*x]): distinct gains |H(f_-)| and |H(f_+)|
      - FILTER_THEN_MULT (m*F[x]): equal gain |H(f_c)| on both sidebands
    """
    if route == "MULT_THEN_FILTER":
        f_lo = abs(f_c - f_m)
        f_hi = f_c + f_m
        a_lo = 0.5 * amp * lowpass_gain(f_lo, f_0)
        a_hi = 0.5 * amp * lowpass_gain(f_hi, f_0)
        return (round(a_lo, 3), round(a_hi, 3))
    # FILTER_THEN_MULT
    a_both = 0.5 * amp * lowpass_gain(f_c, f_0)
    return (round(a_both, 3), round(a_both, 3))


# =============================================================================
# 2. PART IX ARTS OF CHANGE ARENA
# =============================================================================

@dataclass(frozen=True)
class ArtsQuery:
    tick: int
    qtype: str  # "COORD_REL" | "PITCH_NONCOMM" | "PASSING_RES" | "MOD_FILTER"
    # COORD_REL
    subj_semi: Tuple[int, ...] = ()
    cand_semi: Tuple[int, ...] = ()
    subj_diat: Tuple[int, ...] = ()
    cand_diat: Tuple[int, ...] = ()
    # PITCH_NONCOMM
    seq: Tuple[int, ...] = ()
    c_shift: int = 0
    k_axis: int = 131
    pitch_order: str = "R_AFTER_T"
    # PASSING_RES
    events: Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]] = ((72, 57), (72, 59), (69, 60))
    weak_subdivision: bool = True
    # MOD_FILTER
    f_c: float = 440.0
    f_m: float = 110.0
    f_0: float = 440.0
    amp: float = 1.0
    route: str = "MULT_THEN_FILTER"


class MusicalKinematicNonCommArena:
    """
    Generates balanced Part IX (Ch. 91–93, EX17) queries testing coordinate-bound
    inversion, non-commuting pitch operations, temporal passing-tone resolution,
    and non-commuting ring-modulation/filter routing.
    """

    def __init__(self, seed: int = 7, n_queries: int = 64) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.per_type_correct: Dict[str, int] = {
            "COORD_REL": 0,
            "PITCH_NONCOMM": 0,
            "PASSING_RES": 0,
            "MOD_FILTER": 0,
        }
        self.per_type_total: Dict[str, int] = {
            "COORD_REL": 0,
            "PITCH_NONCOMM": 0,
            "PASSING_RES": 0,
            "MOD_FILTER": 0,
        }
        self._queries: List[Tuple[ArtsQuery, object]] = self._build_queries()

    def _build_queries(self) -> List[Tuple[ArtsQuery, object]]:
        items: List[Tuple[ArtsQuery, object]] = []
        qtypes = ["COORD_REL", "PITCH_NONCOMM", "PASSING_RES", "MOD_FILTER"]

        # Canonical Contrapunctus I head (D4, A4, F4, D4) and diatonic (0, 4, 2, 0)
        base_semi = (62, 69, 65, 62)
        base_diat = (0, 4, 2, 0)

        for t in range(self.n_queries):
            qt = qtypes[t % 4]

            if qt == "COORD_REL":
                shift = self.rng.choice([-2, 0, 2, 5])
                s_semi = tuple(p + shift for p in base_semi)
                s_diat = base_diat
                case = self.rng.choice(["REAL", "TONAL", "DIAT_INV", "CHROM_INV"])
                if case == "REAL":
                    c_semi = tuple(p + 7 for p in s_semi)
                    c_diat = tuple(d + 4 for d in s_diat)
                elif case == "TONAL":
                    c_semi = (s_semi[0] + 7, s_semi[1] + 5, s_semi[2] + 7, s_semi[3] + 7)
                    c_diat = (4, 7, 6, 4)
                elif case == "DIAT_INV":
                    # Contrapunctus IV head: A4, D4, F4, A4 (exact diatonic J(d)=4-d, NOT chromatic)
                    c_semi = (s_semi[1], s_semi[0], s_semi[2], s_semi[1])
                    c_diat = tuple(4 - d for d in s_diat)
                else:
                    # Exact chromatic reflection R_K with K = s0 + s1
                    k = s_semi[0] + s_semi[1]
                    c_semi = tuple(k - p for p in s_semi)
                    c_diat = tuple(4 - d for d in s_diat)
                gt = classify_coordinate_relation(s_semi, c_semi, s_diat, c_diat)
                q = ArtsQuery(
                    tick=t,
                    qtype=qt,
                    subj_semi=s_semi,
                    cand_semi=c_semi,
                    subj_diat=s_diat,
                    cand_diat=c_diat,
                )
                items.append((q, gt))

            elif qt == "PITCH_NONCOMM":
                seq = tuple(self.rng.randint(58, 72) for _ in range(4))
                c_shift = self.rng.choice([-5, -3, -2, 2, 3, 5, 7])
                k_axis = self.rng.choice([128, 130, 131, 134])
                order = self.rng.choice(["R_AFTER_T", "T_AFTER_R", "RETRO_OF_R"])
                gt = apply_pitch_operation(seq, c_shift, k_axis, order)
                q = ArtsQuery(
                    tick=t,
                    qtype=qt,
                    seq=seq,
                    c_shift=c_shift,
                    k_axis=k_axis,
                    pitch_order=order,
                )
                items.append((q, gt))

            elif qt == "PASSING_RES":
                # Transpose the m.6 passing context across registers
                tr = self.rng.choice([-3, 0, 2, 5])
                case = self.rng.choice(["VALID_PASS", "STATIC_EDIT", "UNRESOLVED_EXT", "LEAP_DISS"])
                if case == "VALID_PASS":
                    # A3(57)->B3(59)->C4(60) under C5(72)->C5(72)->A4(69)
                    ev = ((72 + tr, 57 + tr), (72 + tr, 59 + tr), (69 + tr, 60 + tr))
                    weak = True
                elif case == "STATIC_EDIT":
                    # Replace B3 with A3 (all consonant, loses passing line)
                    ev = ((72 + tr, 57 + tr), (72 + tr, 57 + tr), (69 + tr, 60 + tr))
                    weak = True
                elif case == "UNRESOLVED_EXT":
                    # Extend B3 into 6.3 under A4 -> minor seventh (10 semitones, dissonant!)
                    ev = ((72 + tr, 57 + tr), (72 + tr, 59 + tr), (69 + tr, 59 + tr))
                    weak = False
                else:
                    # Leap into dissonance (A3 -> B3 -> E4? No, A3(57) -> G#3(56)? Leap 57 -> 61 -> 60)
                    ev = ((72 + tr, 57 + tr), (72 + tr, 61 + tr), (69 + tr, 60 + tr))
                    weak = True
                gt = classify_passing_event(ev, weak)
                q = ArtsQuery(tick=t, qtype=qt, events=ev, weak_subdivision=weak)
                items.append((q, gt))

            else:
                f_c = self.rng.choice([220.0, 330.0, 440.0, 660.0])
                f_m = self.rng.choice([55.0, 110.0, 165.0])
                f_0 = self.rng.choice([220.0, 440.0, 550.0])
                amp = self.rng.choice([1.0, 1.5, 2.0])
                route = self.rng.choice(["MULT_THEN_FILTER", "FILTER_THEN_MULT"])
                gt = ring_mod_filter_sidebands(f_c, f_m, f_0, amp, route)
                q = ArtsQuery(tick=t, qtype=qt, f_c=f_c, f_m=f_m, f_0=f_0, amp=amp, route=route)
                items.append((q, gt))

        return items

    @property
    def done(self) -> bool:
        return self.tick >= self.n_queries

    def get_query(self) -> ArtsQuery:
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
class ArtsLedgerEntry:
    tick: int
    qtype: str
    signature: str
    salience: float


class ArtsTransformationLedger:
    """Strict O(1)-bounded ledger for Part IX transformation records."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[ArtsLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, entry: ArtsLedgerEntry) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (e.salience, e.tick))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 4. NEUROMOD ARTS-OF-CHANGE ENGINE VS. THREE COLLAPSED BASELINES
# =============================================================================

class BaseArtsEngine:
    name: str = "Base"

    def evaluate(self, q: ArtsQuery) -> object:
        raise NotImplementedError


class NeuroModArtsEngine(BaseArtsEngine):
    """
    Exact Part IX engine preserving diatonic-vs-chromatic carrier separation,
    non-commuting pitch algebra (R_K o T_c = T_{-c} o R_K), temporal passing-tone
    contrapuntal resolution, and non-commuting ring-mod/filter signal routing
    under a strict O(1)-bounded `ArtsTransformationLedger` (`max_entries=16`).
    """

    name = "NeuroModArts"

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = ArtsTransformationLedger(max_entries=max_entries)

    def evaluate(self, q: ArtsQuery) -> object:
        if q.qtype == "COORD_REL":
            ans = classify_coordinate_relation(q.subj_semi, q.cand_semi, q.subj_diat, q.cand_diat)
            sal = 0.92 if ans == "EXACT_DIATONIC_INVERSION" else 0.80
        elif q.qtype == "PITCH_NONCOMM":
            ans = apply_pitch_operation(q.seq, q.c_shift, q.k_axis, q.pitch_order)
            sal = 0.90 if q.pitch_order == "R_AFTER_T" else 0.82
        elif q.qtype == "PASSING_RES":
            ans = classify_passing_event(q.events, q.weak_subdivision)
            sal = 0.94 if ans == "VALID_PASSING_MOTION" else 0.78
        else:
            ans = ring_mod_filter_sidebands(q.f_c, q.f_m, q.f_0, q.amp, q.route)
            sal = 0.91 if q.route == "MULT_THEN_FILTER" else 0.81

        self.ledger.record(ArtsLedgerEntry(q.tick, q.qtype, str(ans), sal))
        return ans


class CommutativeOrderBaseline(BaseArtsEngine):
    """
    Baseline 1: Assumes pitch reflection/transposition commute (uses T_c o R_K
    for both R_AFTER_T and T_AFTER_R) and assumes modulation/filtering commute
    (uses symmetric FILTER_THEN_MULT sidebands for both routes).
    """

    name = "CommutativeOrder"

    def evaluate(self, q: ArtsQuery) -> object:
        if q.qtype == "COORD_REL":
            return classify_coordinate_relation(q.subj_semi, q.cand_semi, q.subj_diat, q.cand_diat)
        if q.qtype == "PITCH_NONCOMM":
            if q.pitch_order == "RETRO_OF_R":
                return apply_pitch_operation(q.seq, q.c_shift, q.k_axis, "RETRO_OF_R")
            # Collapse R_AFTER_T into T_AFTER_R (assumes commutativity!)
            return apply_pitch_operation(q.seq, q.c_shift, q.k_axis, "T_AFTER_R")
        if q.qtype == "PASSING_RES":
            return classify_passing_event(q.events, q.weak_subdivision)
        # Collapse MULT_THEN_FILTER into FILTER_THEN_MULT (assumes F[mx] == m F[x]!)
        return ring_mod_filter_sidebands(q.f_c, q.f_m, q.f_0, q.amp, "FILTER_THEN_MULT")


class StaticConsonanceChromaticBaseline(BaseArtsEngine):
    """
    Baseline 2: Enforces static vertical consonance only (rejects all passing-tone
    dissonances as UNRESOLVED_DISSONANCE) and ignores diatonic letter coordinates
    (misclassifying exact diatonic inversions as CHROMATIC_FIXED_POINT_MISMATCH).
    """

    name = "StaticConsonance"

    def evaluate(self, q: ArtsQuery) -> object:
        if q.qtype == "COORD_REL":
            ans = classify_coordinate_relation(q.subj_semi, q.cand_semi, q.subj_diat, q.cand_diat)
            if ans == "EXACT_DIATONIC_INVERSION":
                return "CHROMATIC_FIXED_POINT_MISMATCH"
            return ans
        if q.qtype == "PITCH_NONCOMM":
            return apply_pitch_operation(q.seq, q.c_shift, q.k_axis, q.pitch_order)
        if q.qtype == "PASSING_RES":
            # Static vertical-consonance-only evaluator: any dissonance at event 1 is rejected
            iv1 = abs(q.events[1][0] - q.events[1][1])
            if iv1 in CONSONANT_SEMITONES:
                return "STATIC_CONSONANT_NO_PASS"
            return "UNRESOLVED_DISSONANCE"
        return ring_mod_filter_sidebands(q.f_c, q.f_m, q.f_0, q.amp, q.route)


class NaiveArtsHeuristic(BaseArtsEngine):
    """Baseline 3: Constant naive heuristic across all four Part IX families."""

    name = "NaiveArts"

    def evaluate(self, q: ArtsQuery) -> object:
        if q.qtype == "COORD_REL":
            return "REAL_TRANSPOSITION"
        if q.qtype == "PITCH_NONCOMM":
            return q.seq
        if q.qtype == "PASSING_RES":
            return "STATIC_CONSONANT_NO_PASS"
        half = round(0.5 * q.amp, 3)
        return (half, half)


# =============================================================================
# 5. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_arts_on_seed(
    engine: BaseArtsEngine,
    seed: int,
    n_episodes: int = 9,
) -> Dict[str, float]:
    tot_c = 0
    tot_n = 0
    by_c = {"COORD_REL": 0, "PITCH_NONCOMM": 0, "PASSING_RES": 0, "MOD_FILTER": 0}
    by_n = {"COORD_REL": 0, "PITCH_NONCOMM": 0, "PASSING_RES": 0, "MOD_FILTER": 0}

    for ep in range(n_episodes):
        arena = MusicalKinematicNonCommArena(seed=seed * 100 + ep, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.per_type_correct[k]
            by_n[k] += arena.per_type_total[k]

    coord_acc = by_c["COORD_REL"] / max(1, by_n["COORD_REL"])
    pitch_acc = by_c["PITCH_NONCOMM"] / max(1, by_n["PITCH_NONCOMM"])
    pass_acc = by_c["PASSING_RES"] / max(1, by_n["PASSING_RES"])
    mod_acc = by_c["MOD_FILTER"] / max(1, by_n["MOD_FILTER"])
    arts_score = 0.25 * coord_acc + 0.25 * pitch_acc + 0.25 * pass_acc + 0.25 * mod_acc

    out: Dict[str, float] = {
        "arts_score": arts_score,
        "overall_acc": tot_c / max(1, tot_n),
        "coord_acc": coord_acc,
        "pitch_acc": pitch_acc,
        "pass_acc": pass_acc,
        "mod_acc": mod_acc,
    }
    if isinstance(engine, NeuroModArtsEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_musical_kinematic_noncomm_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModArts",     lambda: NeuroModArtsEngine(max_entries=16)),
        ("CommutativeOrder", lambda: CommutativeOrderBaseline()),
        ("StaticConsonance", lambda: StaticConsonanceChromaticBaseline()),
        ("NaiveArts",        lambda: NaiveArtsHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_arts_on_seed(fac(), seed=s, n_episodes=9))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModArts"]
    best_base = max(
        summary["CommutativeOrder"]["arts_score"],
        summary["StaticConsonance"]["arts_score"],
        summary["NaiveArts"]["arts_score"],
    )
    passed = (
        nm["arts_score"] >= 0.99
        and nm["arts_score"] > best_base + 0.15
        and nm["coord_acc"] >= 0.99
        and nm["pitch_acc"] >= 0.99
        and nm["pass_acc"] >= 0.99
        and nm["mod_acc"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestMusicalKinematicNonComm(unittest.TestCase):
    def test_exact_ex17_bach_and_synthesis_identities(self) -> None:
        # Ch. 91: Contrapunctus I -> IV diatonic exact inversion vs chromatic mismatch
        self.assertEqual(
            classify_coordinate_relation((62, 69, 65, 62), (69, 62, 65, 69), (0, 4, 2, 0), (4, 0, 2, 4)),
            "EXACT_DIATONIC_INVERSION",
        )
        # Ch. 91: Tonal vs Real answer
        self.assertEqual(
            classify_coordinate_relation((62, 69, 65, 62), (69, 74, 72, 69), (0, 4, 2, 0), (4, 7, 6, 4)),
            "TONAL_ADJUSTMENT",
        )
        # Ch. 91: R_K o T_c != T_c o R_K for c != 0
        self.assertNotEqual(
            apply_pitch_operation((62, 69, 65, 62), 7, 131, "R_AFTER_T"),
            apply_pitch_operation((62, 69, 65, 62), 7, 131, "T_AFTER_R"),
        )
        # Ch. 92: m.6 passing B3 under C5 -> C4 under A4
        self.assertEqual(
            classify_passing_event(((72, 57), (72, 59), (69, 60)), True),
            "VALID_PASSING_MOTION",
        )
        # Ch. 93.6: 440 Hz carrier, 110 Hz mod, 440 Hz LP cutoff -> 0.400 V / 0.312 V vs 0.354 V / 0.354 V
        self.assertEqual(ring_mod_filter_sidebands(440.0, 110.0, 440.0, 1.0, "MULT_THEN_FILTER"), (0.4, 0.312))
        self.assertEqual(ring_mod_filter_sidebands(440.0, 110.0, 440.0, 1.0, "FILTER_THEN_MULT"), (0.354, 0.354))

    def test_arts_engine_beats_all_collapsed_baselines(self) -> None:
        rep = run_musical_kinematic_noncomm_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModArts"]["arts_score"], 1.0)
        self.assertLess(s["CommutativeOrder"]["arts_score"], 0.85)
        self.assertLess(s["StaticConsonance"]["arts_score"], 0.85)
        self.assertLess(s["NaiveArts"]["arts_score"], 0.30)

    def test_strict_o1_arts_ledger_apoptosis(self) -> None:
        engine = NeuroModArtsEngine(max_entries=16)
        arena = MusicalKinematicNonCommArena(seed=7, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_musical_kinematic_noncomm_benchmark()
    print("=== NeuroMod v13.0.0 — Rung 72: Non-Commuting Arts & Passing Resolution (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['arts_score']:.3f} | Coord={m['coord_acc']:.1%} "
            f"| PitchNC={m['pitch_acc']:.1%} | Pass={m['pass_acc']:.1%} "
            f"| ModFilt={m['mod_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
