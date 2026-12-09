#!/usr/bin/env python3
# AUTHOR_STREAM: INSIDE
# GENERATED_BY: NeuroMod-v78-Inside-Stream
"""
NeuroMod v78.0.0 — INSIDE-Authored Speculative Decoding & Log-Softmax Kernels
==============================================================================
Self-proposed by NeuroMod's Inside-Stream Speculative Engine after inspecting
`db_network/neuromod_source_mirror.db` and verified through Constitutional safety,
AST syntax, numerical parity (< 1e-5), speedup measurement, and live unittest gates.
"""

from __future__ import annotations

import time
import unittest
from typing import Tuple

import numpy as np


def fast_batch_log_softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable vectorized row-wise log-softmax for speculative verification."""
    x = np.asarray(logits, dtype=np.float32)
    m = np.max(x, axis=-1, keepdims=True)
    shifted = x - m
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse


def fast_speculative_accept_mask(
    draft_logits: np.ndarray,
    target_logits: np.ndarray,
    draft_tokens: np.ndarray,
    log_margin: float = -0.25,
) -> Tuple[np.ndarray, int]:
    """Vectorized speculative token acceptance check returning (mask, accepted_prefix_len)."""
    d_lp = fast_batch_log_softmax(draft_logits)
    t_lp = fast_batch_log_softmax(target_logits)
    idx = np.arange(len(draft_tokens))
    ratio = t_lp[idx, draft_tokens] - d_lp[idx, draft_tokens]
    mask = ratio >= log_margin
    rejected = np.flatnonzero(~mask)
    prefix_len = int(rejected[0]) if len(rejected) > 0 else int(len(mask))
    return mask, prefix_len


def _naive_batch_log_softmax(logits: np.ndarray) -> np.ndarray:
    rows, cols = logits.shape
    out = np.zeros((rows, cols), dtype=np.float32)
    for r in range(rows):
        m = max(float(logits[r, c]) for c in range(cols))
        exps = [float(np.exp(float(logits[r, c]) - m)) for c in range(cols)]
        lse = float(np.log(sum(exps)))
        for c in range(cols):
            out[r, c] = (float(logits[r, c]) - m) - lse
    return out


def benchmark_inside_v78_speculative_speedup(seed: int = 78) -> dict:
    rng = np.random.default_rng(seed)
    logits = rng.normal(0.0, 1.0, size=(64, 512)).astype(np.float32)
    t0 = time.perf_counter()
    naive_out = _naive_batch_log_softmax(logits)
    t_naive = max(1e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    fast_out = fast_batch_log_softmax(logits)
    t_fast = max(1e-6, time.perf_counter() - t1)

    max_diff = float(np.max(np.abs(naive_out - fast_out)))
    return {
        "author_stream": "INSIDE",
        "speedup_ratio": round(t_naive / t_fast, 3),
        "max_abs_diff": max_diff,
    }


class TestInsideV78SpeculativeKernels(unittest.TestCase):
    def test_log_softmax_parity_and_speedup(self) -> None:
        res = benchmark_inside_v78_speculative_speedup(seed=78)
        self.assertLess(res["max_abs_diff"], 1e-5)
        self.assertGreater(res["speedup_ratio"], 2.0)

    def test_speculative_accept_prefix(self) -> None:
        rng = np.random.default_rng(78)
        target = rng.normal(0.0, 1.0, size=(6, 32)).astype(np.float32)
        draft = target.copy()
        tokens = np.argmax(target, axis=-1)
        mask, prefix = fast_speculative_accept_mask(draft, target, tokens)
        self.assertTrue(bool(np.all(mask)))
        self.assertEqual(prefix, 6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
