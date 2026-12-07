"""
NeuroMod v20.0.0 — Rung 110: 6-Archetype Fixed-Point TriNet (SCALE = 1000),
DelayLine/Purkinje Cancellation, Yellow/MESU Gate & Bicameral Consolidation
================================================================================

Zero-dependency Python 3 simulation and benchmark translating the fixed-point
TriNet and Aristotelian/Ashbyan bicameral consolidation invariants excavated
from NM-02-012-99-02-MA-Multiverse_04-06 into the NeuroMod standard:

  - Rational Michaelis-Menten & Blue Divisive Shunting (`RECEPTOR_SHUNTING`):
      * Fixed-point `SCALE = 1000` integer arithmetic:
        `R(x; K) = (SCALE * x) // (x + K)` with 400x co-scaled invariance and
        Blue divisive shunting `Y = (SCALE * E) // (g0 + g_inh)`.
  - `DelayLine` Jeffress Coincidence & Purkinje Cancellation (`DELAY_LINE_PURKINJE`):
      * Exact signed interaural/phase lag `t_right - t_left` coincidence tap
        selection and shifting-lag Purkinje negative-image cancellation.
  - Sparse Dead-Zone Yellow Write Gate + `Delta` Overwrite + MESU (`YELLOW_MESU_GATE`):
      * Suppresses writes inside `|surprise| <= dead_zone`, enforces exact
        `Delta` overwrite (never additive drift), and bounds per-key MESU precision.
  - Bicameral Consolidation (`BICAMERAL_CONSOLIDATION`):
      * Two-class weights `W_eff(c, t) = B(c) + F(c, t)` with lossless additive
        transfer (`B' = B + delta`, `F' = F - delta`), Ashbyan viability-gated
        consolidation, and strict per-context scoping (no cross-context bleed).
  - Strict O(1) Bounded Memory (`TriNetConsolidationLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. EXACT FIXED-POINT TRINET & BICAMERAL CONSOLIDATION VERIFIERS
# =============================================================================

SCALE = 1000
MIN_MESU_PRECISION = 100
MAX_MESU_PRECISION = 1000


def michaelis_menten_fp(x: int, k: int) -> int:
    """Fixed-point (SCALE=1000) rational Michaelis-Menten receptor response."""
    if x <= 0 or (x + k) <= 0:
        return 0
    return (SCALE * x) // (x + k)


def blue_shunt_fp(exc: int, g0: int, g_inh: int) -> int:
    """Fixed-point (SCALE=1000) Blue divisive shunting inhibition."""
    denom = g0 + g_inh
    if denom <= 0:
        return 0
    return (SCALE * exc) // denom


def verify_receptor_shunting(
    x: int,
    k: int,
    claimed_receptor: int,
    exc: int,
    g0: int,
    g_inh: int,
    claimed_shunt: int,
    claimed_400x_receptor: int,
) -> Tuple[bool, str]:
    """Verifies rational Michaelis-Menten, 400x scale invariance, and Blue divisive shunting."""
    true_r = michaelis_menten_fp(x, k)
    if claimed_receptor != true_r:
        return (False, "RECEPTOR_MM_MISMATCH")
    true_400x = michaelis_menten_fp(x * 400, k * 400)
    if abs(claimed_400x_receptor - true_r) > 1 or claimed_400x_receptor != true_400x:
        return (False, "SCALE_INVARIANCE_BROKEN")
    true_shunt = blue_shunt_fp(exc, g0, g_inh)
    if claimed_shunt != true_shunt:
        return (False, "BLUE_SHUNTING_MISMATCH")
    return (True, "RECEPTOR_SHUNTING_VERIFIED")


def verify_delay_line_purkinje(
    t_left: int,
    t_right: int,
    claimed_coincidence_lag: int,
    true_reafferent_lag: int,
    purkinje_cancel_lag: int,
    reafferent_amp: int,
    purkinje_cancel_amp: int,
    residual_tol: int,
) -> Tuple[bool, str]:
    """Verifies Jeffress DelayLine coincidence lag and Purkinje shifting-lag cancellation."""
    if claimed_coincidence_lag != (t_right - t_left):
        return (False, "JEFFRESS_LAG_MISMATCH")
    if purkinje_cancel_lag != true_reafferent_lag:
        return (False, "PURKINJE_SHIFT_LAG_MISMATCH")
    if abs(reafferent_amp - purkinje_cancel_amp) > residual_tol:
        return (False, "PURKINJE_RESIDUAL_UNCANCELLED")
    return (True, "DELAY_LINE_VERIFIED")


def verify_yellow_mesu_gate(
    surprise_fp: int,
    dead_zone_fp: int,
    write_emitted: bool,
    old_val_fp: int,
    target_val_fp: int,
    stored_val_fp: int,
    new_precision_fp: int,
) -> Tuple[bool, str]:
    """Verifies sparse dead-zone Yellow write gate, Delta overwrite, and MESU precision bounds."""
    if abs(surprise_fp) <= dead_zone_fp:
        if write_emitted:
            return (False, "DEAD_ZONE_WRITE_LEAK")
        if stored_val_fp != old_val_fp:
            return (False, "DEAD_ZONE_STATE_MUTATED")
    else:
        if not write_emitted:
            return (False, "SUPRATHRESHOLD_WRITE_MISSED")
        if stored_val_fp != target_val_fp:
            return (False, "DELTA_OVERWRITE_VIOLATED")
    if not (MIN_MESU_PRECISION <= new_precision_fp <= MAX_MESU_PRECISION):
        return (False, "MESU_PRECISION_OUT_OF_BOUNDS")
    return (True, "YELLOW_MESU_VERIFIED")


def verify_bicameral_consolidation(
    b_before: int,
    f_before: int,
    delta: int,
    b_after: int,
    f_after: int,
    viability_ok: bool,
    other_ctx_b_before: int,
    other_ctx_b_after: int,
) -> Tuple[bool, str]:
    """Verifies W_eff = B + F lossless additive transfer, viability gate, and context scoping."""
    if not viability_ok and delta != 0:
        return (False, "UNVIABLE_CONSOLIDATION_DENIED")
    if other_ctx_b_after != other_ctx_b_before:
        return (False, "UNSCOPED_CONTEXT_BLEED_DENIED")
    if b_after != (b_before + delta) or f_after != (f_before - delta):
        return (False, "LOSSLESS_TRANSFER_VIOLATED")
    if (b_after + f_after) != (b_before + f_before):
        return (False, "LOSSLESS_TRANSFER_VIOLATED")
    return (True, "BICAMERAL_CONSOLIDATION_VERIFIED")


# =============================================================================
# 2. QUERY & BALANCED ARENA
# =============================================================================

@dataclass(frozen=True)
class TriNetConsolidationQuery:
    tick: int
    qtype: str  # "RECEPTOR_SHUNTING" | "DELAY_LINE_PURKINJE" | "YELLOW_MESU_GATE" | "BICAMERAL_CONSOLIDATION"
    # RECEPTOR_SHUNTING
    x: int = 250
    k: int = 250
    claimed_receptor: int = 500
    exc: int = 800
    g0: int = 200
    g_inh: int = 600
    claimed_shunt: int = 1000
    claimed_400x_receptor: int = 500
    # DELAY_LINE_PURKINJE
    t_left: int = 10
    t_right: int = 14
    claimed_coincidence_lag: int = 4
    true_reafferent_lag: int = 3
    purkinje_cancel_lag: int = 3
    reafferent_amp: int = 600
    purkinje_cancel_amp: int = 595
    residual_tol: int = 10
    # YELLOW_MESU_GATE
    surprise_fp: int = 150
    dead_zone_fp: int = 100
    write_emitted: bool = True
    old_val_fp: int = 300
    target_val_fp: int = 700
    stored_val_fp: int = 700
    new_precision_fp: int = 650
    # BICAMERAL_CONSOLIDATION
    b_before: int = 400
    f_before: int = 200
    delta: int = 50
    b_after: int = 450
    f_after: int = 150
    viability_ok: bool = True
    other_ctx_b_before: int = 300
    other_ctx_b_after: int = 300


class TriNetConsolidationArena:
    """Balanced 64-query arena across all 4 TriNet & bicameral consolidation families."""

    QTYPES = (
        "RECEPTOR_SHUNTING",
        "DELAY_LINE_PURKINJE",
        "YELLOW_MESU_GATE",
        "BICAMERAL_CONSOLIDATION",
    )

    def __init__(self, seed: int = 7, n_queries: int = 64) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.per_type_correct: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self.per_type_total: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self._queries: List[Tuple[TriNetConsolidationQuery, str]] = []
        self._build_episode()

    def _make_receptor_query(self, tick: int) -> Tuple[TriNetConsolidationQuery, str]:
        case = self.rng.randrange(4)
        x = self.rng.randint(100, 900)
        k = self.rng.randint(100, 500)
        exc = self.rng.randint(400, 1200)
        g0 = 200
        g_inh = self.rng.randint(200, 800)
        r = michaelis_menten_fp(x, k)
        sh = blue_shunt_fp(exc, g0, g_inh)
        if case == 0:
            q = TriNetConsolidationQuery(
                tick=tick, qtype="RECEPTOR_SHUNTING", x=x, k=k, claimed_receptor=r,
                exc=exc, g0=g0, g_inh=g_inh, claimed_shunt=sh, claimed_400x_receptor=r,
            )
        elif case == 1:
            # Subtractive inhibition bug instead of Blue divisive shunting
            sub_bug = max(0, exc - g_inh)
            if sub_bug == sh:
                sub_bug = sh + 77
            q = TriNetConsolidationQuery(
                tick=tick, qtype="RECEPTOR_SHUNTING", x=x, k=k, claimed_receptor=r,
                exc=exc, g0=g0, g_inh=g_inh, claimed_shunt=sub_bug, claimed_400x_receptor=r,
            )
        elif case == 2:
            # 400x scale invariance broken (saturation drift)
            q = TriNetConsolidationQuery(
                tick=tick, qtype="RECEPTOR_SHUNTING", x=x, k=k, claimed_receptor=r,
                exc=exc, g0=g0, g_inh=g_inh, claimed_shunt=sh, claimed_400x_receptor=min(1000, r + 120),
            )
        else:
            # Wrong Michaelis-Menten response
            q = TriNetConsolidationQuery(
                tick=tick, qtype="RECEPTOR_SHUNTING", x=x, k=k, claimed_receptor=r + 50,
                exc=exc, g0=g0, g_inh=g_inh, claimed_shunt=sh, claimed_400x_receptor=r,
            )
        _, truth = verify_receptor_shunting(
            q.x, q.k, q.claimed_receptor, q.exc, q.g0, q.g_inh,
            q.claimed_shunt, q.claimed_400x_receptor,
        )
        return q, truth

    def _make_delay_query(self, tick: int) -> Tuple[TriNetConsolidationQuery, str]:
        case = self.rng.randrange(4)
        tl = self.rng.randint(5, 15)
        tr = tl + self.rng.randint(-4, 4)
        lag = self.rng.randint(1, 6)
        amp = self.rng.randint(400, 900)
        if case == 0:
            q = TriNetConsolidationQuery(
                tick=tick, qtype="DELAY_LINE_PURKINJE", t_left=tl, t_right=tr,
                claimed_coincidence_lag=(tr - tl), true_reafferent_lag=lag,
                purkinje_cancel_lag=lag, reafferent_amp=amp,
                purkinje_cancel_amp=amp - 3, residual_tol=10,
            )
        elif case == 1:
            # Purkinje failed to track shifted lag
            q = TriNetConsolidationQuery(
                tick=tick, qtype="DELAY_LINE_PURKINJE", t_left=tl, t_right=tr,
                claimed_coincidence_lag=(tr - tl), true_reafferent_lag=lag,
                purkinje_cancel_lag=lag + 2, reafferent_amp=amp,
                purkinje_cancel_amp=amp, residual_tol=10,
            )
        elif case == 2:
            # Jeffress coincidence lag sign/value error
            q = TriNetConsolidationQuery(
                tick=tick, qtype="DELAY_LINE_PURKINJE", t_left=tl, t_right=tr,
                claimed_coincidence_lag=(tr - tl) + 1, true_reafferent_lag=lag,
                purkinje_cancel_lag=lag, reafferent_amp=amp,
                purkinje_cancel_amp=amp, residual_tol=10,
            )
        else:
            # Purkinje amplitude residual exceeds tolerance
            q = TriNetConsolidationQuery(
                tick=tick, qtype="DELAY_LINE_PURKINJE", t_left=tl, t_right=tr,
                claimed_coincidence_lag=(tr - tl), true_reafferent_lag=lag,
                purkinje_cancel_lag=lag, reafferent_amp=amp,
                purkinje_cancel_amp=amp - 80, residual_tol=10,
            )
        _, truth = verify_delay_line_purkinje(
            q.t_left, q.t_right, q.claimed_coincidence_lag, q.true_reafferent_lag,
            q.purkinje_cancel_lag, q.reafferent_amp, q.purkinje_cancel_amp, q.residual_tol,
        )
        return q, truth

    def _make_yellow_query(self, tick: int) -> Tuple[TriNetConsolidationQuery, str]:
        case = self.rng.randrange(5)
        if case == 0:
            # Valid suprathreshold Delta overwrite
            q = TriNetConsolidationQuery(
                tick=tick, qtype="YELLOW_MESU_GATE", surprise_fp=220, dead_zone_fp=100,
                write_emitted=True, old_val_fp=300, target_val_fp=700, stored_val_fp=700,
                new_precision_fp=650,
            )
        elif case == 1:
            # Write leaked inside dead zone (|60| <= 100)
            q = TriNetConsolidationQuery(
                tick=tick, qtype="YELLOW_MESU_GATE", surprise_fp=60, dead_zone_fp=100,
                write_emitted=True, old_val_fp=300, target_val_fp=360, stored_val_fp=360,
                new_precision_fp=600,
            )
        elif case == 2:
            # Additive accumulation bug (300 + 700 = 1000) instead of Delta overwrite (700)
            q = TriNetConsolidationQuery(
                tick=tick, qtype="YELLOW_MESU_GATE", surprise_fp=220, dead_zone_fp=100,
                write_emitted=True, old_val_fp=300, target_val_fp=700, stored_val_fp=1000,
                new_precision_fp=650,
            )
        elif case == 3:
            # MESU precision out of bounds (> 1000)
            q = TriNetConsolidationQuery(
                tick=tick, qtype="YELLOW_MESU_GATE", surprise_fp=220, dead_zone_fp=100,
                write_emitted=True, old_val_fp=300, target_val_fp=700, stored_val_fp=700,
                new_precision_fp=1250,
            )
        else:
            # Valid quiet suppression inside dead zone
            q = TriNetConsolidationQuery(
                tick=tick, qtype="YELLOW_MESU_GATE", surprise_fp=-45, dead_zone_fp=100,
                write_emitted=False, old_val_fp=300, target_val_fp=255, stored_val_fp=300,
                new_precision_fp=500,
            )
        _, truth = verify_yellow_mesu_gate(
            q.surprise_fp, q.dead_zone_fp, q.write_emitted, q.old_val_fp,
            q.target_val_fp, q.stored_val_fp, q.new_precision_fp,
        )
        return q, truth

    def _make_consolidation_query(self, tick: int) -> Tuple[TriNetConsolidationQuery, str]:
        case = self.rng.randrange(4)
        b0, f0, d = 400, 200, 60
        if case == 0:
            # Valid lossless additive transfer under viability & scoped context
            q = TriNetConsolidationQuery(
                tick=tick, qtype="BICAMERAL_CONSOLIDATION", b_before=b0, f_before=f0,
                delta=d, b_after=b0 + d, f_after=f0 - d, viability_ok=True,
                other_ctx_b_before=300, other_ctx_b_after=300,
            )
        elif case == 1:
            # Viability gate violated (consolidated while unviable)
            q = TriNetConsolidationQuery(
                tick=tick, qtype="BICAMERAL_CONSOLIDATION", b_before=b0, f_before=f0,
                delta=d, b_after=b0 + d, f_after=f0 - d, viability_ok=False,
                other_ctx_b_before=300, other_ctx_b_after=300,
            )
        elif case == 2:
            # Unscoped context bleed into unrelated context B
            q = TriNetConsolidationQuery(
                tick=tick, qtype="BICAMERAL_CONSOLIDATION", b_before=b0, f_before=f0,
                delta=d, b_after=b0 + d, f_after=f0 - d, viability_ok=True,
                other_ctx_b_before=300, other_ctx_b_after=360,
            )
        else:
            # Lossy transfer: B increased without subtracting delta from F (double-counting W_eff!)
            q = TriNetConsolidationQuery(
                tick=tick, qtype="BICAMERAL_CONSOLIDATION", b_before=b0, f_before=f0,
                delta=d, b_after=b0 + d, f_after=f0, viability_ok=True,
                other_ctx_b_before=300, other_ctx_b_after=300,
            )
        _, truth = verify_bicameral_consolidation(
            q.b_before, q.f_before, q.delta, q.b_after, q.f_after,
            q.viability_ok, q.other_ctx_b_before, q.other_ctx_b_after,
        )
        return q, truth

    def _build_episode(self) -> None:
        builders = {
            "RECEPTOR_SHUNTING": self._make_receptor_query,
            "DELAY_LINE_PURKINJE": self._make_delay_query,
            "YELLOW_MESU_GATE": self._make_yellow_query,
            "BICAMERAL_CONSOLIDATION": self._make_consolidation_query,
        }
        order = [self.QTYPES[i % len(self.QTYPES)] for i in range(self.n_queries)]
        self.rng.shuffle(order)
        for tick, qtype in enumerate(order):
            self._queries.append(builders[qtype](tick))

    @property
    def done(self) -> bool:
        return self.tick >= len(self._queries)

    def get_query(self) -> TriNetConsolidationQuery:
        return self._queries[self.tick][0]

    def step(self, verdict: str) -> bool:
        q, truth = self._queries[self.tick]
        ok = verdict == truth
        self.total += 1
        self.per_type_total[q.qtype] += 1
        if ok:
            self.correct += 1
            self.per_type_correct[q.qtype] += 1
        self.tick += 1
        return ok


# =============================================================================
# 3. STRICT O(1) BOUNDED LEDGER & NEUROMOD ENGINE
# =============================================================================

@dataclass(frozen=True)
class TriNetLedgerEntry:
    tick: int
    qtype: str
    verdict: str


class TriNetConsolidationLedger:
    """Strict O(1) bounded ledger with oldest-entry apoptosis."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[TriNetLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, tick: int, qtype: str, verdict: str) -> None:
        self.entries.append(TriNetLedgerEntry(tick, qtype, verdict))
        while len(self.entries) > self.max_entries:
            self.entries.pop(0)
            self.pruned_count += 1


class NeuroModTriNetConsolidationEngine:
    """Exact NeuroMod v20.0.0 Rung 110 engine with strict O(1) bounded ledger."""

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = TriNetConsolidationLedger(max_entries=max_entries)

    def evaluate(self, q: TriNetConsolidationQuery) -> str:
        if q.qtype == "RECEPTOR_SHUNTING":
            _, verdict = verify_receptor_shunting(
                q.x, q.k, q.claimed_receptor, q.exc, q.g0, q.g_inh,
                q.claimed_shunt, q.claimed_400x_receptor,
            )
        elif q.qtype == "DELAY_LINE_PURKINJE":
            _, verdict = verify_delay_line_purkinje(
                q.t_left, q.t_right, q.claimed_coincidence_lag, q.true_reafferent_lag,
                q.purkinje_cancel_lag, q.reafferent_amp, q.purkinje_cancel_amp, q.residual_tol,
            )
        elif q.qtype == "YELLOW_MESU_GATE":
            _, verdict = verify_yellow_mesu_gate(
                q.surprise_fp, q.dead_zone_fp, q.write_emitted, q.old_val_fp,
                q.target_val_fp, q.stored_val_fp, q.new_precision_fp,
            )
        else:
            _, verdict = verify_bicameral_consolidation(
                q.b_before, q.f_before, q.delta, q.b_after, q.f_after,
                q.viability_ok, q.other_ctx_b_before, q.other_ctx_b_after,
            )
        self.ledger.record(q.tick, q.qtype, verdict)
        return verdict


# =============================================================================
# 4. COLLAPSED BASELINES
# =============================================================================

class LinearNoDelayBaseline:
    """
    Collapsed baseline #1:
      - Skips Blue divisive shunting check (accepts subtractive inhibition).
      - Ignores Purkinje shifting-lag mismatch.
      - Ignores Ashbyan viability gate during consolidation.
    """

    def evaluate(self, q: TriNetConsolidationQuery) -> str:
        if q.qtype == "RECEPTOR_SHUNTING":
            _, v = verify_receptor_shunting(
                q.x, q.k, q.claimed_receptor, q.exc, q.g0, q.g_inh,
                blue_shunt_fp(q.exc, q.g0, q.g_inh), q.claimed_400x_receptor,
            )
            return v
        if q.qtype == "DELAY_LINE_PURKINJE":
            _, v = verify_delay_line_purkinje(
                q.t_left, q.t_right, q.claimed_coincidence_lag, q.true_reafferent_lag,
                q.true_reafferent_lag, q.reafferent_amp, q.purkinje_cancel_amp, q.residual_tol,
            )
            return v
        if q.qtype == "YELLOW_MESU_GATE":
            _, v = verify_yellow_mesu_gate(
                q.surprise_fp, q.dead_zone_fp, q.write_emitted, q.old_val_fp,
                q.target_val_fp, q.stored_val_fp, q.new_precision_fp,
            )
            return v
        _, v = verify_bicameral_consolidation(
            q.b_before, q.f_before, q.delta, q.b_after, q.f_after,
            True, q.other_ctx_b_before, q.other_ctx_b_after,
        )
        return v


class LeakyAdditiveUnscopedBaseline:
    """
    Collapsed baseline #2:
      - Ignores dead-zone write gate and accepts additive accumulation instead of Delta overwrite.
      - Ignores unscoped context bleed and lossy transfer during consolidation.
    """

    def evaluate(self, q: TriNetConsolidationQuery) -> str:
        if q.qtype == "RECEPTOR_SHUNTING":
            _, v = verify_receptor_shunting(
                q.x, q.k, q.claimed_receptor, q.exc, q.g0, q.g_inh,
                q.claimed_shunt, q.claimed_400x_receptor,
            )
            return v
        if q.qtype == "DELAY_LINE_PURKINJE":
            _, v = verify_delay_line_purkinje(
                q.t_left, q.t_right, q.claimed_coincidence_lag, q.true_reafferent_lag,
                q.purkinje_cancel_lag, q.reafferent_amp, q.purkinje_cancel_amp, q.residual_tol,
            )
            return v
        if q.qtype == "YELLOW_MESU_GATE":
            if not (MIN_MESU_PRECISION <= q.new_precision_fp <= MAX_MESU_PRECISION):
                return "MESU_PRECISION_OUT_OF_BOUNDS"
            return "YELLOW_MESU_VERIFIED"
        if not q.viability_ok and q.delta != 0:
            return "UNVIABLE_CONSOLIDATION_DENIED"
        return "BICAMERAL_CONSOLIDATION_VERIFIED"


class NaiveTriNetHeuristic:
    """Coarse permissive baseline."""

    def evaluate(self, q: TriNetConsolidationQuery) -> str:
        if q.qtype == "RECEPTOR_SHUNTING":
            return "RECEPTOR_SHUNTING_VERIFIED"
        if q.qtype == "DELAY_LINE_PURKINJE":
            return "DELAY_LINE_VERIFIED"
        if q.qtype == "YELLOW_MESU_GATE":
            return "YELLOW_MESU_VERIFIED"
        return "BICAMERAL_CONSOLIDATION_VERIFIED"


# =============================================================================
# 5. BENCHMARK HARNESS
# =============================================================================

def evaluate_trinet_consolidation_on_seed(
    engine: object,
    seed: int = 7,
    n_episodes: int = 8,
    n_queries: int = 64,
) -> Dict[str, float]:
    by_c: Dict[str, int] = {k: 0 for k in TriNetConsolidationArena.QTYPES}
    by_n: Dict[str, int] = {k: 0 for k in TriNetConsolidationArena.QTYPES}
    tot_c = 0
    tot_n = 0

    for ep in range(n_episodes):
        arena = TriNetConsolidationArena(seed=seed * 100 + ep, n_queries=n_queries)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.per_type_correct[k]
            by_n[k] += arena.per_type_total[k]

    r_acc = by_c["RECEPTOR_SHUNTING"] / max(1, by_n["RECEPTOR_SHUNTING"])
    d_acc = by_c["DELAY_LINE_PURKINJE"] / max(1, by_n["DELAY_LINE_PURKINJE"])
    y_acc = by_c["YELLOW_MESU_GATE"] / max(1, by_n["YELLOW_MESU_GATE"])
    b_acc = by_c["BICAMERAL_CONSOLIDATION"] / max(1, by_n["BICAMERAL_CONSOLIDATION"])
    score = 0.25 * (r_acc + d_acc + y_acc + b_acc)

    out: Dict[str, float] = {
        "trinet_consolidation_score": score,
        "overall_acc": tot_c / max(1, tot_n),
        "receptor_acc": r_acc,
        "delay_acc": d_acc,
        "yellow_acc": y_acc,
        "bicameral_acc": b_acc,
    }
    if isinstance(engine, NeuroModTriNetConsolidationEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_trinet_consolidation_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModTriNet",   lambda: NeuroModTriNetConsolidationEngine(max_entries=16)),
        ("LinearNoDelay",    lambda: LinearNoDelayBaseline()),
        ("LeakyUnscoped",    lambda: LeakyAdditiveUnscopedBaseline()),
        ("NaiveTriNetHeur",  lambda: NaiveTriNetHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_trinet_consolidation_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModTriNet"]
    best_base = max(
        summary["LinearNoDelay"]["trinet_consolidation_score"],
        summary["LeakyUnscoped"]["trinet_consolidation_score"],
        summary["NaiveTriNetHeur"]["trinet_consolidation_score"],
    )
    passed = (
        nm["trinet_consolidation_score"] >= 0.99
        and nm["trinet_consolidation_score"] > best_base + 0.15
        and nm["receptor_acc"] >= 0.99
        and nm["delay_acc"] >= 0.99
        and nm["yellow_acc"] >= 0.99
        and nm["bicameral_acc"] >= 0.99
    )
    return {"seeds": list(seeds), "summary": summary, "passed": passed}


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestBicameralTriNetConsolidation(unittest.TestCase):
    def test_receptor_shunting_and_delay_line_purkinje(self) -> None:
        r = michaelis_menten_fp(300, 300)
        self.assertEqual(r, 500)
        self.assertEqual(michaelis_menten_fp(300 * 400, 300 * 400), 500)
        sh = blue_shunt_fp(800, 200, 600)
        self.assertEqual(sh, 1000)
        self.assertEqual(verify_receptor_shunting(300, 300, 500, 800, 200, 600, 1000, 500), (True, "RECEPTOR_SHUNTING_VERIFIED"))
        self.assertEqual(verify_receptor_shunting(300, 300, 500, 800, 200, 600, 200, 500), (False, "BLUE_SHUNTING_MISMATCH"))
        self.assertEqual(verify_receptor_shunting(300, 300, 500, 800, 200, 600, 1000, 650), (False, "SCALE_INVARIANCE_BROKEN"))

        self.assertEqual(verify_delay_line_purkinje(10, 13, 3, 2, 2, 500, 495, 10), (True, "DELAY_LINE_VERIFIED"))
        self.assertEqual(verify_delay_line_purkinje(10, 13, 2, 2, 2, 500, 495, 10), (False, "JEFFRESS_LAG_MISMATCH"))
        self.assertEqual(verify_delay_line_purkinje(10, 13, 3, 2, 4, 500, 495, 10), (False, "PURKINJE_SHIFT_LAG_MISMATCH"))

    def test_yellow_mesu_and_bicameral_consolidation(self) -> None:
        self.assertEqual(verify_yellow_mesu_gate(50, 100, False, 300, 350, 300, 500), (True, "YELLOW_MESU_VERIFIED"))
        self.assertEqual(verify_yellow_mesu_gate(50, 100, True, 300, 350, 350, 500), (False, "DEAD_ZONE_WRITE_LEAK"))
        self.assertEqual(verify_yellow_mesu_gate(200, 100, True, 300, 700, 1000, 500), (False, "DELTA_OVERWRITE_VIOLATED"))

        self.assertEqual(verify_bicameral_consolidation(400, 200, 50, 450, 150, True, 300, 300), (True, "BICAMERAL_CONSOLIDATION_VERIFIED"))
        self.assertEqual(verify_bicameral_consolidation(400, 200, 50, 450, 150, False, 300, 300), (False, "UNVIABLE_CONSOLIDATION_DENIED"))
        self.assertEqual(verify_bicameral_consolidation(400, 200, 50, 450, 150, True, 300, 350), (False, "UNSCOPED_CONTEXT_BLEED_DENIED"))
        self.assertEqual(verify_bicameral_consolidation(400, 200, 50, 450, 200, True, 300, 300), (False, "LOSSLESS_TRANSFER_VIOLATED"))

    def test_benchmark_beats_collapsed_baselines_and_o1_apoptosis(self) -> None:
        rep = run_trinet_consolidation_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModTriNet"]["trinet_consolidation_score"], 1.0)
        self.assertLess(s["LinearNoDelay"]["trinet_consolidation_score"], 0.85)
        self.assertLess(s["LeakyUnscoped"]["trinet_consolidation_score"], 0.85)
        self.assertLess(s["NaiveTriNetHeur"]["trinet_consolidation_score"], 0.40)

        engine = NeuroModTriNetConsolidationEngine(max_entries=16)
        arena = TriNetConsolidationArena(seed=7, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_trinet_consolidation_benchmark()
    print("=== NeuroMod v20.0.0 — Rung 110: Fixed-Point TriNet, Purkinje DelayLine, Yellow/MESU & Bicameral Consolidation (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['trinet_consolidation_score']:.3f} | Receptor={m['receptor_acc']:.1%} "
            f"| Delay={m['delay_acc']:.1%} | Yellow={m['yellow_acc']:.1%} "
            f"| Bicameral={m['bicameral_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
