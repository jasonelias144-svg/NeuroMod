#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v102-Inside-Stream
"""
NeuroMod v102.0.0 — INSIDE-Authored Nested-Field & Polarity-Alchemy Operator Kernel (27th INSIDE)
==================================================================================================
Self-proposed by NeuroMod's Inside-Stream Nested-Field Operator Engine (27th INSIDE module)
and verified through Constitutional safety, AST syntax, numerical parity (< 1e-5), speedup
measurement (> 2.0x), and live unittest gates.

Implements Living Codex Ch. 50.30–50.33 & Ch. 54.27–54.30 operator algebra:
  - Nested-Field Containment: 👤 (self) ⊂ 👥 (community) ⊂ 🏛 (institution) ⊂ 🌍 (biosphere)
    An action at inner tier `i` is bounded by the cumulative integrity of enclosing tiers `j >= i`.
  - Care-Constrains-Power (`❤️ ┤ ⚡`) & Emotional Alchemy (`😡 → 👁 → 🧭 → 🛡`):
    Transforms tension/force into stewardship proportional to `awareness * care_constraint`;
    unconstrained force (`care_constraint == 0`) triggers a hard collapse flag (`💥`).
"""

from __future__ import annotations

import time
import unittest
from typing import Any, Dict

import numpy as np

NESTED_FIELD_TIERS = ("self_👤", "community_👥", "institution_🏛", "biosphere_🌍")


def fast_nested_field_alchemy_kernel(
    tier_integrity: np.ndarray,
    raw_force: np.ndarray,
    awareness_gate: np.ndarray,
    care_constraint: np.ndarray,
    stewardship_floor: float = 0.30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized 4-tier Nested-Field Containment (⊂) & Polarity-Alchemy (❤️ ┤ ⚡ → 🛡) kernel."""
    ti = np.clip(np.asarray(tier_integrity, dtype=np.float32), 0.0, 1.0)    # (B, 4): [👤, 👥, 🏛, 🌍]
    rf = np.clip(np.asarray(raw_force, dtype=np.float32), 0.0, 1.0)         # (B,)
    aw = np.clip(np.asarray(awareness_gate, dtype=np.float32), 0.0, 1.0)    # (B,)
    cc = np.clip(np.asarray(care_constraint, dtype=np.float32), 0.0, 1.0)   # (B,)

    # Nested-field containment (👤 ⊂ 👥 ⊂ 🏛 ⊂ 🌍): cumulative min from outer biosphere inward
    enclosing_bound = np.minimum.accumulate(ti[:, ::-1], axis=1)[:, ::-1]   # (B, 4)
    effective_field = (ti * enclosing_bound).astype(np.float32)             # (B, 4)
    outer_integrity = enclosing_bound[:, 0]                                 # (B,)

    # Polarity alchemy (❤️ ┤ ⚡ → 🛡): care constrains raw force; awareness orients it
    stewardship = (rf * aw * cc * outer_integrity).astype(np.float32)       # (B,)
    # Unconstrained force (raw_force > 0.5 with care_constraint < stewardship_floor) -> collapse (💥)
    collapse_flag = (
        ((rf > np.float32(0.5)) & (cc < np.float32(stewardship_floor)))
        | (outer_integrity < np.float32(stewardship_floor))
    ).astype(np.uint8)
    return effective_field, stewardship, collapse_flag


def _naive_nested_field_alchemy_kernel(
    tier_integrity: np.ndarray,
    raw_force: np.ndarray,
    awareness_gate: np.ndarray,
    care_constraint: np.ndarray,
    stewardship_floor: float = 0.30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bsz = tier_integrity.shape[0]
    effective_field = np.zeros((bsz, 4), dtype=np.float32)
    stewardship = np.zeros(bsz, dtype=np.float32)
    collapse_flag = np.zeros(bsz, dtype=np.uint8)

    for b in range(bsz):
        vals = [0.0, 0.0, 0.0, 0.0]
        for j in range(4):
            v = float(tier_integrity[b, j])
            vals[j] = 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)
        bounds = [0.0, 0.0, 0.0, 0.0]
        running_min = 2.0
        for j in range(3, -1, -1):
            if vals[j] < running_min:
                running_min = vals[j]
            bounds[j] = running_min
        for j in range(4):
            effective_field[b, j] = vals[j] * bounds[j]

        rf_v = max(0.0, min(1.0, float(raw_force[b])))
        aw_v = max(0.0, min(1.0, float(awareness_gate[b])))
        cc_v = max(0.0, min(1.0, float(care_constraint[b])))
        outer = bounds[0]
        stewardship[b] = rf_v * aw_v * cc_v * outer
        if (rf_v > 0.5 and cc_v < stewardship_floor) or (outer < stewardship_floor):
            collapse_flag[b] = 1

    return effective_field, stewardship, collapse_flag


def benchmark_inside_v102_nested_field_speedup(seed: int = 102) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    bsz = 512
    ti = rng.uniform(0.25, 1.0, size=(bsz, 4)).astype(np.float32)
    rf = rng.uniform(0.1, 1.0, size=(bsz,)).astype(np.float32)
    aw = rng.uniform(0.2, 1.0, size=(bsz,)).astype(np.float32)
    cc = rng.uniform(0.1, 1.0, size=(bsz,)).astype(np.float32)

    t0 = time.perf_counter()
    en, sn, cn = _naive_nested_field_alchemy_kernel(ti, rf, aw, cc)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    ef, sf, cf = fast_nested_field_alchemy_kernel(ti, rf, aw, cc)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = max(
        float(np.max(np.abs(en - ef))),
        float(np.max(np.abs(sn - sf))),
        float(np.max(np.abs(cn.astype(np.float32) - cf.astype(np.float32)))),
    )
    return {
        "author_stream": "INSIDE",
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
        "mean_stewardship": round(float(np.mean(sf)), 6),
    }


class TestInsideV102NestedFieldOperatorKernel(unittest.TestCase):
    def test_nested_field_parity_and_speedup(self) -> None:
        res = benchmark_inside_v102_nested_field_speedup(seed=102)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)

    def test_containment_and_care_constrains_power_invariant(self) -> None:
        ti = np.array([
            [0.95, 0.92, 0.90, 0.94],  # aligned nested fields
            [0.95, 0.90, 0.90, 0.10],  # biosphere collapse bounds inner tiers
            [0.90, 0.90, 0.90, 0.90],  # unconstrained force (cc=0.05) -> collapse
        ], dtype=np.float32)
        rf = np.array([0.85, 0.85, 0.90], dtype=np.float32)
        aw = np.array([0.95, 0.95, 0.95], dtype=np.float32)
        cc = np.array([0.95, 0.95, 0.05], dtype=np.float32)
        ef, st, cf = fast_nested_field_alchemy_kernel(ti, rf, aw, cc)
        self.assertEqual(int(cf[0]), 0)
        self.assertGreater(float(st[0]), 0.65)
        self.assertEqual(int(cf[1]), 1)
        self.assertLess(float(ef[1, 0]), 0.10)
        self.assertEqual(int(cf[2]), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
