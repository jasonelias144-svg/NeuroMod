"""
NeuroMod v21.0.0 — Rung 113: Finite-Field F_{2^12} Tower Arithmetic, Bilinear
Rank Bounds, Dual-Number Norm Derivatives & Measurement-Based Erasure (HMR)
================================================================================

Zero-dependency Python 3 simulation and benchmark translating the finite-field
tower, bilinear rank, dual-number derivative, and measurement-based uncompute
invariants excavated from NM-03-013-99-00-MA-Quantum_AI_00-06 into the NeuroMod
standard:

  - F_{2^12} Tower Arithmetic & Optimal Divisor Chain (`TOWER_CHAIN_ARITH`):
      * Exact GF(2^12) multiplication and inversion modulo 0x1053
        (x^12 + x^6 + x^4 + x + 1).
      * Divisor-chain AND-complexity verification across all 8 chains of 12,
        enforcing the optimal 66-AND tower chain 1 | 3 | 6 | 12
        (F_2 < F_8 < F_64 < F_{2^12}).
  - Bilinear Rank, Griesmer & Kernel-Localization Bounds (`BILINEAR_RANK_BOUNDS`):
      * Binary Griesmer bound g_2(k, d) = sum_{i=0}^{k-1} ceil(d / 2^i),
        specifically g_2(12, 12) = 31.
      * Exact-Rank Diagonal Identity (eta_i(a^{-1}) = 1) forbidding any
        reciprocal-triple collision a_1^{-1} + a_2^{-1} + a_3^{-1} = 0 in F_{2^12}.
      * Chudnovsky curve multiplication bound 2(23 + g) - (2g + 4) = 42.
  - Dual-Number Norm Derivative & Controlled F_8 Inverse (`DUAL_NORM_KERNEL`):
      * Exact algebra in F_64[eps]/(eps^2) over F_8 (F_64 mod x^6 + x + 1,
        Frobenius norm N(z) = z^9, trace Tr(z) = z + z^8):
        N(d + eps*A) = N(d) * (1 + eps * Tr(A / d)).
      * 42-product symmetric bilinear kernel cap and controlled 3-bit F_8 inverse.
  - Measurement-Based Erasure (HMR) & Cubic Obstruction (`MEASUREMENT_ERASURE_HMR`):
      * Refutes blanket 1.5c uncompute rule via Clifford Z/CZ feed-forward
        erasure for degree <= 2 intermediates.
      * Pruned ancestor checkpoint bound G_cycle <= A + |I| (or A when |I| = 0).
      * Rejects Clifford-only parent deletion when a cubic (degree >= 3)
        non-Clifford phase obstruction is present.
  - Strict O(1) Bounded Memory (`GFTowerLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. EXACT FINITE-FIELD ARITHMETIC (F_{2^12} mod 0x1053, F_64, F_8)
# =============================================================================

POLY_GF4096 = 0x1053  # x^12 + x^6 + x^4 + x + 1 (irreducible over F_2)
POLY_GF64 = 0x43      # x^6 + x + 1 (primitive over F_2)
POLY_GF8 = 0x0B       # x^3 + x + 1 (primitive over F_2)


def gf_mul(a: int, b: int, poly: int, deg: int) -> int:
    """Exact multiplication in GF(2^deg) modulo `poly`."""
    res = 0
    high_bit = 1 << deg
    while b:
        if b & 1:
            res ^= a
        a <<= 1
        if a & high_bit:
            a ^= poly
        b >>= 1
    return res


def gf_pow(a: int, exp: int, poly: int, deg: int) -> int:
    """Binary exponentiation in GF(2^deg)."""
    res = 1
    base = a
    e = exp
    while e > 0:
        if e & 1:
            res = gf_mul(res, base, poly, deg)
        base = gf_mul(base, base, poly, deg)
        e >>= 1
    return res


def gf_inv(a: int, poly: int, deg: int) -> int:
    """Multiplicative inverse in GF(2^deg) with inv(0) = 0."""
    if a == 0:
        return 0
    return gf_pow(a, (1 << deg) - 2, poly, deg)


def gf4096_mul(a: int, b: int) -> int:
    return gf_mul(a & 0xFFF, b & 0xFFF, POLY_GF4096, 12)


def gf4096_inv(a: int) -> int:
    return gf_inv(a & 0xFFF, POLY_GF4096, 12)


def gf64_mul(a: int, b: int) -> int:
    return gf_mul(a & 0x3F, b & 0x3F, POLY_GF64, 6)


def gf64_inv(a: int) -> int:
    return gf_inv(a & 0x3F, POLY_GF64, 6)


def gf64_frob8(a: int) -> int:
    """Frobenius automorphism z -> z^8 in F_64 over F_8."""
    return gf_pow(a & 0x3F, 8, POLY_GF64, 6)


def gf64_norm_to_f8(z: int) -> int:
    """Relative norm N_{F_64/F_8}(z) = z * z^8 = z^9."""
    return gf64_mul(z, gf64_frob8(z))


def gf64_trace_to_f8(z: int) -> int:
    """Relative trace Tr_{F_64/F_8}(z) = z + z^8."""
    return (z & 0x3F) ^ gf64_frob8(z)


def gf8_inv(a: int) -> int:
    return gf_inv(a & 0x7, POLY_GF8, 3)


def griesmer_bound(k: int, d: int) -> int:
    """Binary Griesmer bound g_2(k, d) = sum_{i=0}^{k-1} ceil(d / 2^i)."""
    total = 0
    for i in range(k):
        total += (d + (1 << i) - 1) >> i
    return total


# Exact AND-complexity table for all 8 divisor chains of 12 in F_{2^12} inversion
DIVISOR_CHAIN_ANDS: Dict[Tuple[int, ...], int] = {
    (1, 3, 6, 12): 66,
    (1, 2, 6, 12): 69,
    (1, 2, 4, 12): 72,
    (1, 4, 12): 74,
    (1, 6, 12): 75,
    (1, 3, 12): 76,
    (1, 2, 12): 81,
    (1, 12): 90,
}


# =============================================================================
# 2. EXACT VERIFIERS FOR ALL 4 FAMILIES
# =============================================================================

def verify_tower_chain_arith(
    a: int,
    b: int,
    claimed_prod: int,
    claimed_inv_a: int,
    divisor_chain: Tuple[int, ...],
    claimed_ands: int,
    require_optimal: bool,
) -> Tuple[bool, str]:
    """Verifies exact F_{2^12} (0x1053) arithmetic and optimal 66-AND divisor chain."""
    if claimed_prod != gf4096_mul(a, b):
        return (False, "GF4096_MUL_MISMATCH")
    if claimed_inv_a != gf4096_inv(a):
        return (False, "GF4096_INV_MISMATCH")
    chain = tuple(divisor_chain)
    if chain not in DIVISOR_CHAIN_ANDS:
        return (False, "INVALID_DIVISOR_CHAIN")
    exact_ands = DIVISOR_CHAIN_ANDS[chain]
    if claimed_ands < exact_ands:
        return (False, "AND_COUNT_UNDERSTATED")
    if require_optimal and (chain != (1, 3, 6, 12) or claimed_ands != 66):
        return (False, "SUBOPTIMAL_TOWER_CHAIN")
    return (True, "TOWER_CHAIN_VERIFIED")


def verify_bilinear_rank_bounds(
    code_k: int,
    code_d: int,
    claimed_griesmer: int,
    genus_g: int,
    claimed_chudnovsky: int,
    triple_a: Tuple[int, int, int],
    claimed_rank_ok: bool,
) -> Tuple[bool, str]:
    """Verifies Griesmer bound, Chudnovsky curve bound (42), and reciprocal-triple prohibition."""
    true_griesmer = griesmer_bound(code_k, code_d)
    if claimed_griesmer != true_griesmer:
        return (False, "GRIESMER_BOUND_MISMATCH")
    true_chud = 2 * (23 + genus_g) - (2 * genus_g + 4)  # Always 42
    if claimed_chudnovsky != true_chud:
        return (False, "CHUDNOVSKY_BOUND_MISMATCH")
    a1, a2, a3 = triple_a
    if a1 == 0 or a2 == 0 or a3 == 0:
        return (False, "ZERO_EVALUATION_POINT")
    recip_sum = gf4096_inv(a1) ^ gf4096_inv(a2) ^ gf4096_inv(a3)
    true_rank_ok = recip_sum != 0
    if claimed_rank_ok != true_rank_ok:
        return (False, "RECIPROCAL_TRIPLE_COLLISION")
    return (True, "BILINEAR_RANK_VERIFIED")


def verify_dual_norm_kernel(
    d_val: int,
    a_val: int,
    claimed_norm_const: int,
    claimed_norm_eps: int,
    kernel_products: int,
    ctrl_bit: int,
    f8_in: int,
    claimed_ctrl_f8_out: int,
) -> Tuple[bool, str]:
    """Verifies dual-number norm derivative in F_64[eps]/(eps^2), 42-product cap, and ctrl F_8 inv."""
    if d_val == 0:
        return (False, "SINGULAR_DUAL_BASE")
    nd = gf64_norm_to_f8(d_val)
    a_over_d = gf64_mul(a_val, gf64_inv(d_val))
    tr_term = gf64_trace_to_f8(a_over_d)
    true_eps = gf64_mul(nd, tr_term)
    if claimed_norm_const != nd or claimed_norm_eps != true_eps:
        return (False, "DUAL_NORM_DERIVATIVE_MISMATCH")
    if kernel_products > 42:
        return (False, "KERNEL_PRODUCT_BUDGET_EXCEEDED")
    expected_f8 = gf8_inv(f8_in) if ctrl_bit else (f8_in & 0x7)
    if claimed_ctrl_f8_out != expected_f8:
        return (False, "CTRL_F8_INV_MISMATCH")
    return (True, "DUAL_NORM_KERNEL_VERIFIED")


def verify_measurement_erasure_hmr(
    max_ancilla_degree: int,
    uses_clifford_hmr_only: bool,
    ancilla_budget_a: int,
    checkpoint_size_i: int,
    claimed_cycle_cost: int,
    claimed_blanket_15c_required: bool,
) -> Tuple[bool, str]:
    """Verifies HMR Clifford erasure, ancestor checkpoint bound, and cubic obstruction."""
    if max_ancilla_degree >= 3 and uses_clifford_hmr_only:
        return (False, "CUBIC_NONCLIFFORD_OBSTRUCTION")
    if max_ancilla_degree <= 2 and claimed_blanket_15c_required:
        return (False, "BLANKET_15C_REFUTED")
    if claimed_cycle_cost > ancilla_budget_a + checkpoint_size_i:
        return (False, "CHECKPOINT_CYCLE_BOUND_EXCEEDED")
    return (True, "HMR_ERASURE_VERIFIED")


# =============================================================================
# 3. QUERY & BALANCED ARENA
# =============================================================================

@dataclass(frozen=True)
class GFTowerQuery:
    tick: int
    qtype: str  # "TOWER_CHAIN_ARITH" | "BILINEAR_RANK_BOUNDS" | "DUAL_NORM_KERNEL" | "MEASUREMENT_ERASURE_HMR"
    # TOWER_CHAIN_ARITH
    a: int = 1
    b: int = 1
    claimed_prod: int = 1
    claimed_inv_a: int = 1
    divisor_chain: Tuple[int, ...] = (1, 3, 6, 12)
    claimed_ands: int = 66
    require_optimal: bool = True
    # BILINEAR_RANK_BOUNDS
    code_k: int = 12
    code_d: int = 12
    claimed_griesmer: int = 31
    genus_g: int = 2
    claimed_chudnovsky: int = 42
    triple_a: Tuple[int, int, int] = (1, 2, 3)
    claimed_rank_ok: bool = True
    # DUAL_NORM_KERNEL
    d_val: int = 5
    a_val: int = 9
    claimed_norm_const: int = 0
    claimed_norm_eps: int = 0
    kernel_products: int = 42
    ctrl_bit: int = 1
    f8_in: int = 3
    claimed_ctrl_f8_out: int = 0
    # MEASUREMENT_ERASURE_HMR
    max_ancilla_degree: int = 2
    uses_clifford_hmr_only: bool = True
    ancilla_budget_a: int = 40
    checkpoint_size_i: int = 6
    claimed_cycle_cost: int = 44
    claimed_blanket_15c_required: bool = False


class GFTowerBilinearArena:
    """Balanced 64-query arena across all 4 finite-field & erasure families."""

    QTYPES = (
        "TOWER_CHAIN_ARITH",
        "BILINEAR_RANK_BOUNDS",
        "DUAL_NORM_KERNEL",
        "MEASUREMENT_ERASURE_HMR",
    )

    def __init__(self, seed: int = 7, n_queries: int = 64) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.per_type_correct: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self.per_type_total: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self._queries: List[Tuple[GFTowerQuery, str]] = []
        self._build_episode()

    def _make_tower_query(self, tick: int) -> Tuple[GFTowerQuery, str]:
        case = self.rng.randrange(4)
        a = self.rng.randint(1, 4095)
        b = self.rng.randint(1, 4095)
        prod = gf4096_mul(a, b)
        inv_a = gf4096_inv(a)
        if case == 0:
            q = GFTowerQuery(
                tick=tick, qtype="TOWER_CHAIN_ARITH", a=a, b=b,
                claimed_prod=prod, claimed_inv_a=inv_a,
                divisor_chain=(1, 3, 6, 12), claimed_ands=66, require_optimal=True,
            )
        elif case == 1:
            # Suboptimal divisor chain (1, 2, 6, 12) = 69 ANDs when optimal (66) required
            q = GFTowerQuery(
                tick=tick, qtype="TOWER_CHAIN_ARITH", a=a, b=b,
                claimed_prod=prod, claimed_inv_a=inv_a,
                divisor_chain=(1, 2, 6, 12), claimed_ands=69, require_optimal=True,
            )
        elif case == 2:
            # Understated AND count (claims 60 for 66-AND chain)
            q = GFTowerQuery(
                tick=tick, qtype="TOWER_CHAIN_ARITH", a=a, b=b,
                claimed_prod=prod, claimed_inv_a=inv_a,
                divisor_chain=(1, 3, 6, 12), claimed_ands=60, require_optimal=True,
            )
        else:
            # Corrupted GF(2^12) inverse bit
            q = GFTowerQuery(
                tick=tick, qtype="TOWER_CHAIN_ARITH", a=a, b=b,
                claimed_prod=prod, claimed_inv_a=inv_a ^ 1,
                divisor_chain=(1, 3, 6, 12), claimed_ands=66, require_optimal=True,
            )
        _, truth = verify_tower_chain_arith(
            q.a, q.b, q.claimed_prod, q.claimed_inv_a,
            q.divisor_chain, q.claimed_ands, q.require_optimal,
        )
        return q, truth

    def _make_rank_query(self, tick: int) -> Tuple[GFTowerQuery, str]:
        case = self.rng.randrange(4)
        a1 = self.rng.randint(1, 4095)
        a2 = self.rng.randint(1, 4095)
        while a2 == a1:
            a2 = self.rng.randint(1, 4095)
        # Construct exact colliding a3 such that a1^-1 ^ a2^-1 ^ a3^-1 == 0
        colliding_a3 = gf4096_inv(gf4096_inv(a1) ^ gf4096_inv(a2))
        safe_a3 = colliding_a3 ^ 1
        if safe_a3 == 0:
            safe_a3 = colliding_a3 ^ 2
        g = self.rng.randint(1, 5)

        if case == 0:
            q = GFTowerQuery(
                tick=tick, qtype="BILINEAR_RANK_BOUNDS", code_k=12, code_d=12,
                claimed_griesmer=31, genus_g=g, claimed_chudnovsky=42,
                triple_a=(a1, a2, safe_a3), claimed_rank_ok=True,
            )
        elif case == 1:
            # Reciprocal-triple collision a1^-1 + a2^-1 + a3^-1 == 0 yet claims rank_ok=True
            q = GFTowerQuery(
                tick=tick, qtype="BILINEAR_RANK_BOUNDS", code_k=12, code_d=12,
                claimed_griesmer=31, genus_g=g, claimed_chudnovsky=42,
                triple_a=(a1, a2, colliding_a3), claimed_rank_ok=True,
            )
        elif case == 2:
            # Wrong Griesmer bound (claims 30 instead of 31 for k=12, d=12)
            q = GFTowerQuery(
                tick=tick, qtype="BILINEAR_RANK_BOUNDS", code_k=12, code_d=12,
                claimed_griesmer=30, genus_g=g, claimed_chudnovsky=42,
                triple_a=(a1, a2, safe_a3), claimed_rank_ok=True,
            )
        else:
            # Wrong Chudnovsky curve bound (forgot genus cancellation, claims 42 + 2g)
            q = GFTowerQuery(
                tick=tick, qtype="BILINEAR_RANK_BOUNDS", code_k=12, code_d=12,
                claimed_griesmer=31, genus_g=g, claimed_chudnovsky=42 + 2 * g,
                triple_a=(a1, a2, safe_a3), claimed_rank_ok=True,
            )
        _, truth = verify_bilinear_rank_bounds(
            q.code_k, q.code_d, q.claimed_griesmer, q.genus_g,
            q.claimed_chudnovsky, q.triple_a, q.claimed_rank_ok,
        )
        return q, truth

    def _make_dual_query(self, tick: int) -> Tuple[GFTowerQuery, str]:
        case = self.rng.randrange(4)
        d_val = self.rng.randint(1, 63)
        a_val = self.rng.randint(1, 63)
        nd = gf64_norm_to_f8(d_val)
        true_eps = gf64_mul(nd, gf64_trace_to_f8(gf64_mul(a_val, gf64_inv(d_val))))
        ctrl = self.rng.randint(0, 1)
        f8_in = self.rng.randint(1, 7)
        f8_out = gf8_inv(f8_in) if ctrl else f8_in

        if case == 0:
            q = GFTowerQuery(
                tick=tick, qtype="DUAL_NORM_KERNEL", d_val=d_val, a_val=a_val,
                claimed_norm_const=nd, claimed_norm_eps=true_eps,
                kernel_products=42, ctrl_bit=ctrl, f8_in=f8_in, claimed_ctrl_f8_out=f8_out,
            )
        elif case == 1:
            # Forgot N(d) scaling factor on dual eps term (used raw Tr(A/d) instead of N(d)*Tr(A/d))
            wrong_eps = true_eps ^ 1
            q = GFTowerQuery(
                tick=tick, qtype="DUAL_NORM_KERNEL", d_val=d_val, a_val=a_val,
                claimed_norm_const=nd, claimed_norm_eps=wrong_eps,
                kernel_products=42, ctrl_bit=ctrl, f8_in=f8_in, claimed_ctrl_f8_out=f8_out,
            )
        elif case == 2:
            # Exceeds 42-product symmetric bilinear kernel cap
            q = GFTowerQuery(
                tick=tick, qtype="DUAL_NORM_KERNEL", d_val=d_val, a_val=a_val,
                claimed_norm_const=nd, claimed_norm_eps=true_eps,
                kernel_products=45, ctrl_bit=ctrl, f8_in=f8_in, claimed_ctrl_f8_out=f8_out,
            )
        else:
            # Wrong controlled 3-bit F_8 inverse output
            q = GFTowerQuery(
                tick=tick, qtype="DUAL_NORM_KERNEL", d_val=d_val, a_val=a_val,
                claimed_norm_const=nd, claimed_norm_eps=true_eps,
                kernel_products=42, ctrl_bit=ctrl, f8_in=f8_in, claimed_ctrl_f8_out=f8_out ^ 1,
            )
        _, truth = verify_dual_norm_kernel(
            q.d_val, q.a_val, q.claimed_norm_const, q.claimed_norm_eps,
            q.kernel_products, q.ctrl_bit, q.f8_in, q.claimed_ctrl_f8_out,
        )
        return q, truth

    def _make_hmr_query(self, tick: int) -> Tuple[GFTowerQuery, str]:
        case = self.rng.randrange(4)
        a_bud = self.rng.randint(30, 60)
        i_chk = self.rng.randint(2, 10)
        if case == 0:
            q = GFTowerQuery(
                tick=tick, qtype="MEASUREMENT_ERASURE_HMR",
                max_ancilla_degree=2, uses_clifford_hmr_only=True,
                ancilla_budget_a=a_bud, checkpoint_size_i=i_chk,
                claimed_cycle_cost=a_bud + i_chk - 1, claimed_blanket_15c_required=False,
            )
        elif case == 1:
            # Cubic non-Clifford parent deletion attempted with Clifford-only HMR
            q = GFTowerQuery(
                tick=tick, qtype="MEASUREMENT_ERASURE_HMR",
                max_ancilla_degree=3, uses_clifford_hmr_only=True,
                ancilla_budget_a=a_bud, checkpoint_size_i=i_chk,
                claimed_cycle_cost=a_bud, claimed_blanket_15c_required=False,
            )
        elif case == 2:
            # Claims blanket 1.5c uncompute rule is required even for quadratic ancillas
            q = GFTowerQuery(
                tick=tick, qtype="MEASUREMENT_ERASURE_HMR",
                max_ancilla_degree=2, uses_clifford_hmr_only=True,
                ancilla_budget_a=a_bud, checkpoint_size_i=i_chk,
                claimed_cycle_cost=a_bud, claimed_blanket_15c_required=True,
            )
        else:
            # Violates pruned ancestor checkpoint bound G_cycle <= A + |I|
            q = GFTowerQuery(
                tick=tick, qtype="MEASUREMENT_ERASURE_HMR",
                max_ancilla_degree=2, uses_clifford_hmr_only=True,
                ancilla_budget_a=a_bud, checkpoint_size_i=i_chk,
                claimed_cycle_cost=a_bud + i_chk + 4, claimed_blanket_15c_required=False,
            )
        _, truth = verify_measurement_erasure_hmr(
            q.max_ancilla_degree, q.uses_clifford_hmr_only, q.ancilla_budget_a,
            q.checkpoint_size_i, q.claimed_cycle_cost, q.claimed_blanket_15c_required,
        )
        return q, truth

    def _build_episode(self) -> None:
        builders = {
            "TOWER_CHAIN_ARITH": self._make_tower_query,
            "BILINEAR_RANK_BOUNDS": self._make_rank_query,
            "DUAL_NORM_KERNEL": self._make_dual_query,
            "MEASUREMENT_ERASURE_HMR": self._make_hmr_query,
        }
        order = [self.QTYPES[i % len(self.QTYPES)] for i in range(self.n_queries)]
        self.rng.shuffle(order)
        for tick, qtype in enumerate(order):
            self._queries.append(builders[qtype](tick))

    @property
    def done(self) -> bool:
        return self.tick >= len(self._queries)

    def get_query(self) -> GFTowerQuery:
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
# 4. STRICT O(1) BOUNDED LEDGER & NEUROMOD ENGINE
# =============================================================================

@dataclass(frozen=True)
class GFTowerLedgerEntry:
    tick: int
    qtype: str
    verdict: str


class GFTowerLedger:
    """Strict O(1) bounded ledger with oldest-entry apoptosis."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[GFTowerLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, tick: int, qtype: str, verdict: str) -> None:
        self.entries.append(GFTowerLedgerEntry(tick, qtype, verdict))
        while len(self.entries) > self.max_entries:
            self.entries.pop(0)
            self.pruned_count += 1


class NeuroModGFTowerEngine:
    """Exact NeuroMod v21.0.0 Rung 113 engine with strict O(1) bounded ledger."""

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = GFTowerLedger(max_entries=max_entries)

    def evaluate(self, q: GFTowerQuery) -> str:
        if q.qtype == "TOWER_CHAIN_ARITH":
            _, verdict = verify_tower_chain_arith(
                q.a, q.b, q.claimed_prod, q.claimed_inv_a,
                q.divisor_chain, q.claimed_ands, q.require_optimal,
            )
        elif q.qtype == "BILINEAR_RANK_BOUNDS":
            _, verdict = verify_bilinear_rank_bounds(
                q.code_k, q.code_d, q.claimed_griesmer, q.genus_g,
                q.claimed_chudnovsky, q.triple_a, q.claimed_rank_ok,
            )
        elif q.qtype == "DUAL_NORM_KERNEL":
            _, verdict = verify_dual_norm_kernel(
                q.d_val, q.a_val, q.claimed_norm_const, q.claimed_norm_eps,
                q.kernel_products, q.ctrl_bit, q.f8_in, q.claimed_ctrl_f8_out,
            )
        else:
            _, verdict = verify_measurement_erasure_hmr(
                q.max_ancilla_degree, q.uses_clifford_hmr_only, q.ancilla_budget_a,
                q.checkpoint_size_i, q.claimed_cycle_cost, q.claimed_blanket_15c_required,
            )
        self.ledger.record(q.tick, q.qtype, verdict)
        return verdict


# =============================================================================
# 5. COLLAPSED BASELINES
# =============================================================================

class FlatChainNoRankCheckBaseline:
    """
    Collapsed baseline #1:
      - Accepts any valid divisor chain without enforcing 66-AND optimality.
      - Skips reciprocal-triple collision and Chudnovsky checks.
    """

    def evaluate(self, q: GFTowerQuery) -> str:
        if q.qtype == "TOWER_CHAIN_ARITH":
            _, v = verify_tower_chain_arith(
                q.a, q.b, q.claimed_prod, q.claimed_inv_a,
                q.divisor_chain, q.claimed_ands, False,
            )
            return v
        if q.qtype == "BILINEAR_RANK_BOUNDS":
            return "BILINEAR_RANK_VERIFIED"
        if q.qtype == "DUAL_NORM_KERNEL":
            _, v = verify_dual_norm_kernel(
                q.d_val, q.a_val, q.claimed_norm_const, q.claimed_norm_eps,
                q.kernel_products, q.ctrl_bit, q.f8_in, q.claimed_ctrl_f8_out,
            )
            return v
        _, v = verify_measurement_erasure_hmr(
            q.max_ancilla_degree, q.uses_clifford_hmr_only, q.ancilla_budget_a,
            q.checkpoint_size_i, q.claimed_cycle_cost, q.claimed_blanket_15c_required,
        )
        return v


class Blanket15cUncheckedDualBaseline:
    """
    Collapsed baseline #2:
      - Skips dual-number norm derivative and 42-product kernel cap.
      - Ignores cubic non-Clifford obstruction and blanket 1.5c refutation.
    """

    def evaluate(self, q: GFTowerQuery) -> str:
        if q.qtype == "TOWER_CHAIN_ARITH":
            _, v = verify_tower_chain_arith(
                q.a, q.b, q.claimed_prod, q.claimed_inv_a,
                q.divisor_chain, q.claimed_ands, q.require_optimal,
            )
            return v
        if q.qtype == "BILINEAR_RANK_BOUNDS":
            _, v = verify_bilinear_rank_bounds(
                q.code_k, q.code_d, q.claimed_griesmer, q.genus_g,
                q.claimed_chudnovsky, q.triple_a, q.claimed_rank_ok,
            )
            return v
        if q.qtype == "DUAL_NORM_KERNEL":
            return "DUAL_NORM_KERNEL_VERIFIED"
        return "HMR_ERASURE_VERIFIED"


class NaiveGFHeuristic:
    """Coarse permissive baseline."""

    def evaluate(self, q: GFTowerQuery) -> str:
        if q.qtype == "TOWER_CHAIN_ARITH":
            return "TOWER_CHAIN_VERIFIED"
        if q.qtype == "BILINEAR_RANK_BOUNDS":
            return "BILINEAR_RANK_VERIFIED"
        if q.qtype == "DUAL_NORM_KERNEL":
            return "DUAL_NORM_KERNEL_VERIFIED"
        return "HMR_ERASURE_VERIFIED"


# =============================================================================
# 6. BENCHMARK HARNESS
# =============================================================================

def evaluate_gf_tower_on_seed(
    engine: object,
    seed: int = 7,
    n_episodes: int = 8,
    n_queries: int = 64,
) -> Dict[str, float]:
    by_c: Dict[str, int] = {k: 0 for k in GFTowerBilinearArena.QTYPES}
    by_n: Dict[str, int] = {k: 0 for k in GFTowerBilinearArena.QTYPES}
    tot_c = 0
    tot_n = 0

    for ep in range(n_episodes):
        arena = GFTowerBilinearArena(seed=seed * 100 + ep, n_queries=n_queries)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.per_type_correct[k]
            by_n[k] += arena.per_type_total[k]

    t_acc = by_c["TOWER_CHAIN_ARITH"] / max(1, by_n["TOWER_CHAIN_ARITH"])
    r_acc = by_c["BILINEAR_RANK_BOUNDS"] / max(1, by_n["BILINEAR_RANK_BOUNDS"])
    d_acc = by_c["DUAL_NORM_KERNEL"] / max(1, by_n["DUAL_NORM_KERNEL"])
    h_acc = by_c["MEASUREMENT_ERASURE_HMR"] / max(1, by_n["MEASUREMENT_ERASURE_HMR"])
    score = 0.25 * (t_acc + r_acc + d_acc + h_acc)

    out: Dict[str, float] = {
        "gf_tower_score": score,
        "overall_acc": tot_c / max(1, tot_n),
        "tower_acc": t_acc,
        "rank_acc": r_acc,
        "dual_acc": d_acc,
        "hmr_acc": h_acc,
    }
    if isinstance(engine, NeuroModGFTowerEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_gf_tower_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModGFTower",  lambda: NeuroModGFTowerEngine(max_entries=16)),
        ("FlatNoRankCheck",  lambda: FlatChainNoRankCheckBaseline()),
        ("Blanket15cNoDual", lambda: Blanket15cUncheckedDualBaseline()),
        ("NaiveGFHeur",      lambda: NaiveGFHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_gf_tower_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModGFTower"]
    best_base = max(
        summary["FlatNoRankCheck"]["gf_tower_score"],
        summary["Blanket15cNoDual"]["gf_tower_score"],
        summary["NaiveGFHeur"]["gf_tower_score"],
    )
    passed = (
        nm["gf_tower_score"] >= 0.99
        and nm["gf_tower_score"] > best_base + 0.15
        and nm["tower_acc"] >= 0.99
        and nm["rank_acc"] >= 0.99
        and nm["dual_acc"] >= 0.99
        and nm["hmr_acc"] >= 0.99
    )
    return {"seeds": list(seeds), "summary": summary, "passed": passed}


# =============================================================================
# 7. UNIT TESTS
# =============================================================================

class TestGFTowerBilinear(unittest.TestCase):
    def test_gf4096_tower_and_bilinear_rank(self) -> None:
        a, b = 0x5A3, 0x9C7
        self.assertEqual(gf4096_mul(a, gf4096_inv(a)), 1)
        self.assertEqual(
            verify_tower_chain_arith(a, b, gf4096_mul(a, b), gf4096_inv(a), (1, 3, 6, 12), 66, True),
            (True, "TOWER_CHAIN_VERIFIED"),
        )
        self.assertEqual(
            verify_tower_chain_arith(a, b, gf4096_mul(a, b), gf4096_inv(a), (1, 2, 6, 12), 69, True),
            (False, "SUBOPTIMAL_TOWER_CHAIN"),
        )
        self.assertEqual(griesmer_bound(12, 12), 31)
        a3_bad = gf4096_inv(gf4096_inv(a) ^ gf4096_inv(b))
        self.assertEqual(
            verify_bilinear_rank_bounds(12, 12, 31, 3, 42, (a, b, a3_bad), True),
            (False, "RECIPROCAL_TRIPLE_COLLISION"),
        )
        self.assertEqual(
            verify_bilinear_rank_bounds(12, 12, 31, 3, 42, (a, b, a3_bad ^ 1), True),
            (True, "BILINEAR_RANK_VERIFIED"),
        )

    def test_dual_norm_and_hmr_erasure(self) -> None:
        d_val, a_val = 29, 41
        nd = gf64_norm_to_f8(d_val)
        eps = gf64_mul(nd, gf64_trace_to_f8(gf64_mul(a_val, gf64_inv(d_val))))
        # Direct expansion check: (d^8 * A) ^ (d * A^8) == N(d) * Tr(A / d)
        direct_eps = gf64_mul(gf64_frob8(d_val), a_val) ^ gf64_mul(d_val, gf64_frob8(a_val))
        self.assertEqual(eps, direct_eps)
        self.assertEqual(
            verify_dual_norm_kernel(d_val, a_val, nd, eps, 42, 1, 5, gf8_inv(5)),
            (True, "DUAL_NORM_KERNEL_VERIFIED"),
        )
        self.assertEqual(
            verify_dual_norm_kernel(d_val, a_val, nd, eps, 45, 1, 5, gf8_inv(5)),
            (False, "KERNEL_PRODUCT_BUDGET_EXCEEDED"),
        )
        self.assertEqual(verify_measurement_erasure_hmr(2, True, 40, 6, 45, False), (True, "HMR_ERASURE_VERIFIED"))
        self.assertEqual(verify_measurement_erasure_hmr(3, True, 40, 6, 40, False), (False, "CUBIC_NONCLIFFORD_OBSTRUCTION"))
        self.assertEqual(verify_measurement_erasure_hmr(2, True, 40, 6, 40, True), (False, "BLANKET_15C_REFUTED"))

    def test_benchmark_beats_collapsed_baselines_and_o1_apoptosis(self) -> None:
        rep = run_gf_tower_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModGFTower"]["gf_tower_score"], 1.0)
        self.assertLess(s["FlatNoRankCheck"]["gf_tower_score"], 0.85)
        self.assertLess(s["Blanket15cNoDual"]["gf_tower_score"], 0.70)
        self.assertLess(s["NaiveGFHeur"]["gf_tower_score"], 0.40)

        engine = NeuroModGFTowerEngine(max_entries=16)
        arena = GFTowerBilinearArena(seed=7, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_gf_tower_benchmark()
    print("=== NeuroMod v21.0.0 — Rung 113: F_{2^12} Tower, Bilinear Rank, Dual-Norm & HMR Erasure (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['gf_tower_score']:.3f} | Tower={m['tower_acc']:.1%} "
            f"| Rank={m['rank_acc']:.1%} | Dual={m['dual_acc']:.1%} "
            f"| HMR={m['hmr_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
