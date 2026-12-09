"""
NeuroMod v11.0.0 — Rung 63: Transformation Groups, Non-Commuting Involutions,
Six-Line G24 Orbits & Reciprocal Logarithmic Geometry
================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
Part III (Chapters 22–28; EX03–EX04; Results G12–G13) of
*A Mathematical Theory of Opposites* (`A_Mathematical_Theory_of_Opposites_20.md`):

  - Six-Line Hexagram Carrier H = {0, 1}^6 (EX03, Ch. 22–26, G13):
      * C(x) = (1-x1, ..., 1-x6): bit complementation (0 fixed, 32 pairs).
      * R(x) = (x6, x5, x4, x3, x2, x1): line reversal (8 fixed, 28 pairs).
      * S(x) = (x4, x5, x6, x1, x2, x3): trigram block swap (8 fixed, 28 pairs).
      * T(x) = (x6, x1, x2, x3, x4, x5): cyclic rotation (order 6, 14 orbits).
      * Acting-Family Partition Sensitivity (G13):
          - C6 = <T> (order 6): 14 orbits (sizes 1x2, 2x1, 3x2, 6x9).
          - C2^3 = <C, R, S> (order 8, commuting): 14 orbits (DIFFERENT partition!).
          - G24 = <C, R, T> ~= D6 x C2 (order 24, non-commuting since R T = T^-1 R):
            8 orbits (192 fixed incidences / 24 = 8 via Burnside's Lemma).
  - Double Inversion vs. Double Application (G12, Ch. 23.8):
      * On Bij(H), I(f) = f^-1 ALWAYS satisfies I^2(f) = f, even when f^2 != id.
      * Fixed points of I are precisely the involutions (f^2 = id).
  - Reciprocal Logarithmic Geometry (EX04, Ch. 24.5):
      * R_K(x) = K / x with K = a * b on (0, inf) has unique fixed point q = sqrt(a*b).
      * Symmetric in log-space: log R_K(x) - c = -(log x - c), c = (log a + log b)/2.
      * Values x in (sqrt(ab), (a+b)/2) are log-closer to b despite being
        linearly closer to a.
  - Strict O(1) Bounded Memory (`OrbitSignatureLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass
from typing import Callable, Dict, FrozenSet, List, Sequence, Set, Tuple


# =============================================================================
# 1. EXACT SIX-LINE GROUP ALGEBRA (H = {0,1}^6, C6, C2^3, G24)
# =============================================================================

Word6 = Tuple[int, int, int, int, int, int]
ALL_HEXAGRAMS: Tuple[Word6, ...] = tuple(
    (
        (i >> 0) & 1,
        (i >> 1) & 1,
        (i >> 2) & 1,
        (i >> 3) & 1,
        (i >> 4) & 1,
        (i >> 5) & 1,
    )
    for i in range(64)
)


def op_id(x: Word6) -> Word6:
    return x


def op_C(x: Word6) -> Word6:
    return (1 - x[0], 1 - x[1], 1 - x[2], 1 - x[3], 1 - x[4], 1 - x[5])


def op_R(x: Word6) -> Word6:
    return (x[5], x[4], x[3], x[2], x[1], x[0])


def op_S(x: Word6) -> Word6:
    return (x[3], x[4], x[5], x[0], x[1], x[2])


def op_T(x: Word6) -> Word6:
    return (x[5], x[0], x[1], x[2], x[3], x[4])


def op_Tinv(x: Word6) -> Word6:
    return (x[1], x[2], x[3], x[4], x[5], x[0])


GENERATORS: Dict[str, Callable[[Word6], Word6]] = {
    "I": op_id,
    "C": op_C,
    "R": op_R,
    "S": op_S,
    "T": op_T,
    "Tinv": op_Tinv,
}


def apply_word_seq(seq: Sequence[str], x: Word6) -> Word6:
    """Applies a sequence of generator names right-to-left: (g_k o ... o g_1)(x)."""
    cur = x
    for name in reversed(seq):
        cur = GENERATORS[name](cur)
    return cur


def compose_table(seq: Sequence[str]) -> Tuple[Word6, ...]:
    """Represents a bijection on H as a canonical 64-tuple of outputs."""
    return tuple(apply_word_seq(seq, w) for w in ALL_HEXAGRAMS)


def invert_table(tbl: Tuple[Word6, ...]) -> Tuple[Word6, ...]:
    idx_map = {w: i for i, w in enumerate(ALL_HEXAGRAMS)}
    inv: List[Word6] = [ALL_HEXAGRAMS[0]] * 64
    for i, out_w in enumerate(tbl):
        inv[idx_map[out_w]] = ALL_HEXAGRAMS[i]
    return tuple(inv)


def compose_tables(t_outer: Tuple[Word6, ...], t_inner: Tuple[Word6, ...]) -> Tuple[Word6, ...]:
    idx_map = {w: i for i, w in enumerate(ALL_HEXAGRAMS)}
    return tuple(t_outer[idx_map[w]] for w in t_inner)


def generate_group(gen_names: Sequence[str]) -> List[Tuple[Word6, ...]]:
    """Generates the exact finite subgroup of Bij(H) from named generators."""
    id_tbl = ALL_HEXAGRAMS
    gens = [compose_table((g,)) for g in gen_names]
    seen: Set[Tuple[Word6, ...]] = {id_tbl}
    queue: List[Tuple[Word6, ...]] = [id_tbl]
    while queue:
        cur = queue.pop()
        for g in gens:
            nxt = compose_tables(g, cur)
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return sorted(seen)


def compute_orbits(group_tables: Sequence[Tuple[Word6, ...]]) -> List[FrozenSet[Word6]]:
    """Computes the exact orbit partition of H under the given group action."""
    remaining: Set[Word6] = set(ALL_HEXAGRAMS)
    orbits: List[FrozenSet[Word6]] = []
    idx_map = {w: i for i, w in enumerate(ALL_HEXAGRAMS)}
    while remaining:
        seed_w = min(remaining)
        seed_i = idx_map[seed_w]
        orb = frozenset(tbl[seed_i] for tbl in group_tables)
        orbits.append(orb)
        remaining -= orb
    return orbits


def burnside_fixed_incidences(group_tables: Sequence[Tuple[Word6, ...]]) -> int:
    """Counts total fixed incidences sum_{g in G} |Fix(g)|."""
    return sum(
        1
        for tbl in group_tables
        for i, w in enumerate(ALL_HEXAGRAMS)
        if tbl[i] == w
    )


GROUP_C6: List[Tuple[Word6, ...]] = generate_group(("T",))
GROUP_C2_3: List[Tuple[Word6, ...]] = generate_group(("C", "R", "S"))
GROUP_G24: List[Tuple[Word6, ...]] = generate_group(("C", "R", "T"))

ORBITS_BY_FAMILY: Dict[str, List[FrozenSet[Word6]]] = {
    "C6_ROTATION": compute_orbits(GROUP_C6),
    "C2_3_COMMUTING_8": compute_orbits(GROUP_C2_3),
    "G24_FULL_24": compute_orbits(GROUP_G24),
}


def same_orbit(family: str, x: Word6, y: Word6) -> bool:
    for orb in ORBITS_BY_FAMILY[family]:
        if x in orb:
            return y in orb
    return False


# =============================================================================
# 2. TRANSFORMATION GROUP & LOG-GEOMETRY ARENA
# =============================================================================

@dataclass
class GroupQuery:
    query_idx: int
    kind: str                           # ORBIT_EQUIV, NON_COMMUTE, DOUBLE_INV, RECIP_LOG
    family: str                         # Acting group family (for ORBIT_EQUIV)
    word_x: Word6
    word_y: Word6
    seq: Tuple[str, ...]                # Generator sequence (right-to-left)
    mode: str                           # APPLY_TWICE, INVERT_TWICE, IS_INVOLUTION
    a: float                            # EX04 lower pole (> 0)
    b: float                            # EX04 upper pole (> a)
    x_val: float                        # EX04 query point (> 0)


class HexagramGroupArena:
    """
    48-query benchmark covering all four pillars of Part III:
      - ORBIT_EQUIV (G13): Distinguishing C6 (14 orbits) vs C2^3 (14 orbits,
        different partition) vs G24 (8 orbits) on hard boundary pairs.
      - NON_COMMUTE (Ch. 24–26): Exact right-to-left non-commuting composition
        in G24 (where R o T != T o R).
      - DOUBLE_INV (G12): Separating map inversion I^2(f)=f from self-application
        f^2(x) and involution testing (f^2 = id).
      - RECIP_LOG (EX04, Ch. 24.5): Reciprocal reflection R_K(x) = ab/x and
        log-midpoint pole classification where x lies in (sqrt(ab), (a+b)/2).
    """

    def __init__(self, seed: int = 7, n_queries: int = 48) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.query_idx: int = 0
        self.done: bool = False

        # Precompute hard separating pairs (equiv in C6 != equiv in C2^3)
        self._c6_only_pairs: List[Tuple[Word6, Word6]] = []
        self._c23_only_pairs: List[Tuple[Word6, Word6]] = []
        self._g24_only_pairs: List[Tuple[Word6, Word6]] = []
        self._none_pairs: List[Tuple[Word6, Word6]] = []
        for i, x in enumerate(ALL_HEXAGRAMS):
            for y in ALL_HEXAGRAMS[i + 1:]:
                in_c6 = same_orbit("C6_ROTATION", x, y)
                in_c23 = same_orbit("C2_3_COMMUTING_8", x, y)
                in_g24 = same_orbit("G24_FULL_24", x, y)
                if in_c6 and not in_c23:
                    self._c6_only_pairs.append((x, y))
                elif in_c23 and not in_c6:
                    self._c23_only_pairs.append((x, y))
                elif in_g24 and not in_c6 and not in_c23:
                    self._g24_only_pairs.append((x, y))
                elif not in_g24:
                    self._none_pairs.append((x, y))

        self.total = 0
        self.correct = 0
        self.orbit_total = 0
        self.orbit_correct = 0
        self.noncomm_total = 0
        self.noncomm_correct = 0
        self.inv_total = 0
        self.inv_correct = 0
        self.log_total = 0
        self.log_correct = 0

        self._current: GroupQuery = self._spawn_query()
        self._truth: object = self._compute_truth(self._current)

    @staticmethod
    def _compute_truth(q: GroupQuery) -> object:
        if q.kind == "ORBIT_EQUIV":
            return same_orbit(q.family, q.word_x, q.word_y)
        if q.kind == "NON_COMMUTE":
            return apply_word_seq(q.seq, q.word_x)
        if q.kind == "DOUBLE_INV":
            tbl = compose_table(q.seq)
            idx = ALL_HEXAGRAMS.index(q.word_x)
            if q.mode == "APPLY_TWICE":
                f2 = compose_tables(tbl, tbl)
                return f2[idx]
            if q.mode == "INVERT_TWICE":
                # G12: I(I(f)) = f for every bijection f
                inv2 = invert_table(invert_table(tbl))
                return inv2[idx]
            # IS_INVOLUTION: fixed point of I iff f^2 = id
            f2 = compose_tables(tbl, tbl)
            return f2 == ALL_HEXAGRAMS
        # RECIP_LOG (EX04): log-closer pole ("A" vs "B")
        d_a = abs(math.log(q.x_val) - math.log(q.a))
        d_b = abs(math.log(q.x_val) - math.log(q.b))
        return "A" if d_a < d_b else "B"

    def _spawn_query(self) -> GroupQuery:
        r = self.rng.random()
        w0 = self.rng.choice(ALL_HEXAGRAMS)
        w1 = self.rng.choice(ALL_HEXAGRAMS)

        if r < 0.30:
            kind = "ORBIT_EQUIV"
            fam = self.rng.choice(("C6_ROTATION", "C2_3_COMMUTING_8", "G24_FULL_24"))
            bucket = self.rng.randrange(4)
            if bucket == 0:
                w0, w1 = self.rng.choice(self._c6_only_pairs)
            elif bucket == 1:
                w0, w1 = self.rng.choice(self._c23_only_pairs)
            elif bucket == 2:
                w0, w1 = self.rng.choice(self._g24_only_pairs)
            else:
                w0, w1 = self.rng.choice(self._none_pairs)
            return GroupQuery(self.query_idx, kind, fam, w0, w1, (), "", 1.0, 4.0, 2.0)

        if r < 0.55:
            kind = "NON_COMMUTE"
            # Non-commuting words mixing R and T/Tinv where generator order strictly alters output
            templates = (
                ("T", "R"),
                ("T", "T", "R"),
                ("T", "C", "R"),
                ("Tinv", "R"),
                ("Tinv", "R", "C"),
                ("T", "R", "T"),
            )
            seq = self.rng.choice(templates)
            # Pick a word where reordering seq changes the image
            non_trivial = [
                w for w in ALL_HEXAGRAMS
                if apply_word_seq(seq, w) != apply_word_seq(tuple(sorted(seq)), w)
            ]
            w0 = self.rng.choice(non_trivial)
            return GroupQuery(self.query_idx, kind, "G24_FULL_24", w0, w1, seq, "", 1.0, 4.0, 2.0)

        if r < 0.80:
            kind = "DOUBLE_INV"
            # Mix non-involutions (order 3 or 6) with true involutions (order 2)
            non_inv_seqs = (("T",), ("T", "T"), ("C", "T"), ("C", "T", "T"), ("Tinv",))
            inv_seqs = (("C",), ("R",), ("S",), ("R", "T"), ("C", "R", "T"))
            if self.rng.random() < 0.70:
                seq = self.rng.choice(non_inv_seqs)
            else:
                seq = self.rng.choice(inv_seqs)
            # Choose a word not fixed by T^2 so f^2(x) != f(x) and f^2(x) != x
            moving = [w for w in ALL_HEXAGRAMS if op_T(op_T(w)) != w]
            w0 = self.rng.choice(moving)
            mode = self.rng.choice(("APPLY_TWICE", "INVERT_TWICE", "IS_INVOLUTION"))
            return GroupQuery(self.query_idx, kind, "G24_FULL_24", w0, w1, seq, mode, 1.0, 4.0, 2.0)

        # RECIP_LOG (EX04): sample x strictly between geometric mean and arithmetic mean
        kind = "RECIP_LOG"
        a = self.rng.uniform(0.5, 4.0)
        ratio = self.rng.uniform(4.0, 16.0)
        b = a * ratio
        g_mean = math.sqrt(a * b)
        a_mean = 0.5 * (a + b)
        # 75% in the critical gap (g_mean, a_mean) where linear distance disagrees with log distance
        if self.rng.random() < 0.75:
            x_val = self.rng.uniform(g_mean * 1.05, a_mean * 0.95)
        else:
            x_val = self.rng.uniform(a * 1.05, g_mean * 0.95)
        return GroupQuery(self.query_idx, kind, "", w0, w1, (), "", a, b, x_val)

    def get_query(self) -> GroupQuery:
        return self._current

    def step(self, prediction: object) -> bool:
        if self.done:
            return False
        ok = (prediction == self._truth)
        self.total += 1
        if ok:
            self.correct += 1
        if self._current.kind == "ORBIT_EQUIV":
            self.orbit_total += 1
            if ok:
                self.orbit_correct += 1
        elif self._current.kind == "NON_COMMUTE":
            self.noncomm_total += 1
            if ok:
                self.noncomm_correct += 1
        elif self._current.kind == "DOUBLE_INV":
            self.inv_total += 1
            if ok:
                self.inv_correct += 1
        else:
            self.log_total += 1
            if ok:
                self.log_correct += 1

        self.query_idx += 1
        if self.query_idx >= self.n_queries:
            self.done = True
        else:
            self._current = self._spawn_query()
            self._truth = self._compute_truth(self._current)
        return ok


# =============================================================================
# 3. O(1) BOUNDED ORBIT SIGNATURE LEDGER (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class OrbitLedgerEntry:
    query_idx: int
    kind: str
    signature: str
    salience: float


class OrbitSignatureLedger:
    """Strict O(1)-bounded ledger of group-action and geometric invariants."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[OrbitLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, entry: OrbitLedgerEntry) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (e.salience, e.query_idx))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 4. NEUROMOD ORBIT ENGINE VS. THREE BASELINES
# =============================================================================

class BaseOrbitEngine:
    name: str = "Base"

    def answer(self, q: GroupQuery) -> object:
        raise NotImplementedError


class NeuroModOrbitEngine(BaseOrbitEngine):
    """
    Operationalizes Part III of *A Mathematical Theory of Opposites*:
      1. Preserves exact acting-family orbit partitions (C6 vs C2^3 vs G24, G13).
      2. Preserves non-commuting generator order right-to-left (R o T != T o R).
      3. Separates double inversion I^2(f)=f from self-application f^2 (G12).
      4. Evaluates EX04 reciprocal symmetry in logarithmic coordinates around q=sqrt(ab).
      5. Enforces strict O(1) `OrbitSignatureLedger` (`max_entries=16`).
    """

    name = "NeuroModOrbit"

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = OrbitSignatureLedger(max_entries=max_entries)

    def answer(self, q: GroupQuery) -> object:
        if q.kind == "ORBIT_EQUIV":
            ans: object = same_orbit(q.family, q.word_x, q.word_y)
            sig = f"{q.family}:{int(bool(ans))}"
            sal = 0.85
        elif q.kind == "NON_COMMUTE":
            ans = apply_word_seq(q.seq, q.word_x)
            sig = f"COMP:{''.join(q.seq)}"
            sal = 0.80
        elif q.kind == "DOUBLE_INV":
            tbl = compose_table(q.seq)
            idx = ALL_HEXAGRAMS.index(q.word_x)
            if q.mode == "APPLY_TWICE":
                ans = compose_tables(tbl, tbl)[idx]
            elif q.mode == "INVERT_TWICE":
                ans = tbl[idx]  # G12: I^2(f) = f
            else:
                ans = (compose_tables(tbl, tbl) == ALL_HEXAGRAMS)
            sig = f"INV:{q.mode}"
            sal = 0.90
        else:
            # EX04 logarithmic symmetry around geometric mean q = sqrt(ab)
            c = 0.5 * (math.log(q.a) + math.log(q.b))
            ans = "A" if math.log(q.x_val) < c else "B"
            sig = f"LOG:{ans}"
            sal = 0.75

        self.ledger.record(OrbitLedgerEntry(q.query_idx, q.kind, sig, sal))
        return ans


class CommutativeApproxEngine(BaseOrbitEngine):
    """
    Baseline 1 (Violates Part III non-commutativity & G13 partition distinction):
      - Conflates C6_ROTATION and C2_3_COMMUTING_8 (both have 14 orbits) and
        approximates non-commuting G24 with the 8-map commuting subgroup C2^3.
      - Sorts generator tokens alphabetically before applying, erasing R o T != T o R.
    """

    name = "CommutativeApprox"

    def answer(self, q: GroupQuery) -> object:
        if q.kind == "ORBIT_EQUIV":
            if q.family == "C2_3_COMMUTING_8":
                fam = "C6_ROTATION"
            elif q.family == "G24_FULL_24":
                fam = "C2_3_COMMUTING_8"
            else:
                fam = q.family
            return same_orbit(fam, q.word_x, q.word_y)
        if q.kind == "NON_COMMUTE":
            sorted_seq = tuple(sorted(q.seq))
            return apply_word_seq(sorted_seq, q.word_x)
        if q.kind == "DOUBLE_INV":
            tbl = compose_table(tuple(sorted(q.seq)))
            idx = ALL_HEXAGRAMS.index(q.word_x)
            if q.mode == "APPLY_TWICE":
                return compose_tables(tbl, tbl)[idx]
            if q.mode == "INVERT_TWICE":
                return tbl[idx]
            return compose_tables(tbl, tbl) == ALL_HEXAGRAMS
        c = 0.5 * (math.log(q.a) + math.log(q.b))
        return "A" if math.log(q.x_val) < c else "B"


class InvolutionCollapseEngine(BaseOrbitEngine):
    """
    Baseline 2 (Violates G12 & EX04):
      - Assumes every bijection in the family is an involution (f^2 = id, so
        APPLY_TWICE returns x, INVERT_TWICE returns x, IS_INVOLUTION returns True).
      - Uses linear arithmetic midpoint (a+b)/2 instead of geometric mean sqrt(ab).
    """

    name = "InvolutionCollapse"

    def answer(self, q: GroupQuery) -> object:
        if q.kind == "ORBIT_EQUIV":
            return same_orbit(q.family, q.word_x, q.word_y)
        if q.kind == "NON_COMMUTE":
            return apply_word_seq(q.seq, q.word_x)
        if q.kind == "DOUBLE_INV":
            if q.mode == "APPLY_TWICE":
                return q.word_x
            if q.mode == "INVERT_TWICE":
                return q.word_x
            return True
        # Linear midpoint error on EX04
        mid = 0.5 * (q.a + q.b)
        return "A" if q.x_val < mid else "B"


class HammingWeightHeuristic(BaseOrbitEngine):
    """
    Baseline 3 (Violates G13, non-commutativity, and EX04):
      - Approximates orbit equivalence by Hamming weight equality.
      - Uses linear midpoint for EX04.
    """

    name = "HammingHeuristic"

    def answer(self, q: GroupQuery) -> object:
        if q.kind == "ORBIT_EQUIV":
            wx = sum(q.word_x)
            wy = sum(q.word_y)
            if q.family == "C6_ROTATION":
                return wx == wy
            return (wx == wy) or (wx + wy == 6)
        if q.kind == "NON_COMMUTE":
            # Applies left-to-right instead of right-to-left
            cur = q.word_x
            for name in q.seq:
                cur = GENERATORS[name](cur)
            return cur
        if q.kind == "DOUBLE_INV":
            tbl = compose_table(q.seq)
            idx = ALL_HEXAGRAMS.index(q.word_x)
            if q.mode == "APPLY_TWICE":
                return tbl[idx]  # confuses f^2 with f
            if q.mode == "INVERT_TWICE":
                return compose_tables(tbl, tbl)[idx]  # confuses I^2(f) with f^2
            return False
        mid = 0.5 * (q.a + q.b)
        return "A" if q.x_val < mid else "B"


# =============================================================================
# 5. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_orbit_engine_on_seed(
    engine: BaseOrbitEngine,
    seed: int,
    n_episodes: int = 12,
) -> Dict[str, float]:
    acc_sum = 0.0
    orb_sum = 0.0
    nc_sum = 0.0
    inv_sum = 0.0
    log_sum = 0.0

    for ep in range(n_episodes):
        arena = HexagramGroupArena(seed=seed * 100 + ep, n_queries=48)
        while not arena.done:
            q = arena.get_query()
            pred = engine.answer(q)
            arena.step(pred)
        acc_sum += arena.correct / max(1, arena.total)
        orb_sum += arena.orbit_correct / max(1, arena.orbit_total)
        nc_sum += arena.noncomm_correct / max(1, arena.noncomm_total)
        inv_sum += arena.inv_correct / max(1, arena.inv_total)
        log_sum += arena.log_correct / max(1, arena.log_total)

    n = max(1, n_episodes)
    overall = acc_sum / n
    orbit_acc = orb_sum / n
    noncomm_acc = nc_sum / n
    inv_acc = inv_sum / n
    log_acc = log_sum / n

    group_score = (
        0.25 * orbit_acc
        + 0.25 * noncomm_acc
        + 0.25 * inv_acc
        + 0.25 * log_acc
    )

    out: Dict[str, float] = {
        "group_score": group_score,
        "overall_acc": overall,
        "orbit_acc": orbit_acc,
        "noncomm_acc": noncomm_acc,
        "inv_acc": inv_acc,
        "log_acc": log_acc,
    }
    if isinstance(engine, NeuroModOrbitEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_hexagram_orbit_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModOrbit",      lambda: NeuroModOrbitEngine(max_entries=16)),
        ("CommutativeApprox",  lambda: CommutativeApproxEngine()),
        ("InvolutionCollapse", lambda: InvolutionCollapseEngine()),
        ("HammingHeuristic",   lambda: HammingWeightHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_orbit_engine_on_seed(fac(), seed=s, n_episodes=12))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModOrbit"]
    best_base = max(
        summary["CommutativeApprox"]["group_score"],
        summary["InvolutionCollapse"]["group_score"],
        summary["HammingHeuristic"]["group_score"],
    )
    passed = (
        nm["group_score"] >= 0.99
        and nm["group_score"] > best_base + 0.20
        and nm["orbit_acc"] >= 0.99
        and nm["noncomm_acc"] >= 0.99
        and nm["inv_acc"] >= 0.99
        and nm["log_acc"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestHexagramOrbitInvolution(unittest.TestCase):
    def test_exact_part_iii_group_orders_orbits_and_burnside(self) -> None:
        # G13 exact finite classification on H = {0, 1}^6
        self.assertEqual(len(GROUP_C6), 6)
        self.assertEqual(len(GROUP_C2_3), 8)
        self.assertEqual(len(GROUP_G24), 24)

        self.assertEqual(len(ORBITS_BY_FAMILY["C6_ROTATION"]), 14)
        self.assertEqual(len(ORBITS_BY_FAMILY["C2_3_COMMUTING_8"]), 14)
        self.assertEqual(len(ORBITS_BY_FAMILY["G24_FULL_24"]), 8)
        # Equal orbit counts (14 == 14) do NOT imply equal partitions!
        self.assertNotEqual(
            set(ORBITS_BY_FAMILY["C6_ROTATION"]),
            set(ORBITS_BY_FAMILY["C2_3_COMMUTING_8"]),
        )
        # Burnside's Lemma on G24: 192 fixed incidences / 24 = 8 orbits
        self.assertEqual(burnside_fixed_incidences(GROUP_G24), 192)

    def test_orbit_engine_beats_part_iii_baselines(self) -> None:
        rep = run_hexagram_orbit_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModOrbit"]["group_score"], 1.0)
        self.assertLess(s["CommutativeApprox"]["noncomm_acc"], 0.15)
        self.assertLess(s["InvolutionCollapse"]["inv_acc"], 0.45)
        self.assertLess(s["InvolutionCollapse"]["log_acc"], 0.45)
        self.assertLess(s["HammingHeuristic"]["group_score"], 0.50)

    def test_strict_o1_orbit_signature_ledger_apoptosis(self) -> None:
        led = OrbitSignatureLedger(max_entries=12)
        for i in range(48):
            led.record(OrbitLedgerEntry(i, "ORBIT_EQUIV", "G24:1", 0.8))
        self.assertLessEqual(len(led.entries), 12)
        self.assertEqual(led.pruned_count, 36)


if __name__ == "__main__":
    report = run_hexagram_orbit_benchmark()
    print("=== NeuroMod v11.0.0 — Rung 63: Hexagram Orbits, Non-Commuting Involutions & Log Geometry (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['group_score']:.3f} | Orbit={m['orbit_acc']:.1%} "
            f"| NonComm={m['noncomm_acc']:.1%} | Inv={m['inv_acc']:.1%} "
            f"| LogGeo={m['log_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
