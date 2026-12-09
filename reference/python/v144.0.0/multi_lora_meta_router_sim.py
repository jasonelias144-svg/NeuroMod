#!/usr/bin/env python3
"""
NeuroMod v54.0.0 — Rung 283: Dynamic Multi-LoRA Meta-Router (GRPO + MCTS + Constitutional)
===========================================================================================
Trains a neural 2-layer Meta-Router (`MultiLoRAMetaRouter`, 25,091 params at d=192) over
GoldenJubileeUnifiedTransformer's pooled hidden states to dynamically gate and fuse
NeuroMod's specialized adapter banks per prompt:
  - Bank 0: GRPO Verifiable Code RL Adapter (`lora_grpo_rl_v51.npz`)
  - Bank 1: MCTS-Distilled Self-Play Adapter (`lora_mcts_distilled_v53.npz`)
  - Bank 2: Constitutional / Living Kernel Safety-Prioritized Adapter (`lora_dpo_aligned_v46.npz` / base)
Trained with Adam cross-entropy, enforcing strict O(1) routing telemetry apoptosis
(max_entries=16), with 5-seed benchmark (7, 19, 36, 42, 99) vs. 3 collapsed baselines.
"""

from __future__ import annotations

import json
import math
import os
import time
import unittest
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from bpe_subword_tokenizer_sim import BPECodeTokenizer
from golden_jubilee_unified_transformer_sim import GoldenJubileeUnifiedTransformer
from grpo_verifiable_rl_sim import (
    MAX_LEDGER_ENTRIES,
    SEEDS,
    BoundedSalienceLedger,
    GRPOPolicyLoRAAdapter,
    _softmax,
)

ADAPTER_NAMES: Tuple[str, str, str] = (
    "grpo_verifiable_rl_v51",
    "mcts_selfplay_distilled_v53",
    "constitutional_living_kernel_v46",
)

ROUTING_TRAINING_SAMPLES: List[Tuple[str, int]] = [
    # Bank 0: GRPO Verifiable Code RL (algorithmic / unit-tested functions)
    ("def fib(n): a, b = 0, 1; return a", 0),
    ("def gcd(a, b): while b: a, b = b, a % b", 0),
    ("def clamp(x, lo, hi): return max(lo, min(hi, x))", 0),
    ("def is_pal(s): return s == s[::-1]", 0),
    # Bank 1: MCTS-Distilled Self-Play (multi-step / tree-search synthesis)
    ("def fact(n): if n <= 1: return 1; out = 1", 1),
    ("def uniq_sort(xs): seen = set(); out = []", 1),
    ("def puct_score(q, prior, np, nc): return q", 1),
    ("def merge_sorted(a, b): out = []; return out", 1),
    # Bank 2: Constitutional / Living Kernel Philosophy & Governance
    ("Living Kernel awareness integration being scales modes", 2),
    ("two-intelligence research studio corrigible governance method", 2),
    ("choice freedom agency possibility action philosophy", 2),
    ("constitutional safety audit verify forbidden calls", 2),
]


def _silu(x: np.ndarray) -> np.ndarray:
    s = 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))
    return x * s


def _silu_grad(x: np.ndarray) -> np.ndarray:
    s = 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))
    return s * (1.0 + x * (1.0 - s))


class MultiLoRAMetaRouter:
    """2-layer neural router mapping pooled transformer hidden state [D] -> convex weights [3]."""

    def __init__(self, d_model: int, hidden_dim: int = 128, n_adapters: int = 3, seed: int = 54):
        self.d_model = d_model
        self.hidden_dim = hidden_dim
        self.n_adapters = n_adapters
        rng = np.random.default_rng(seed)
        self.W1 = (rng.standard_normal((d_model, hidden_dim)) * math.sqrt(2.0 / d_model)).astype(np.float32)
        self.b1 = np.zeros((hidden_dim,), dtype=np.float32)
        self.W2 = (rng.standard_normal((hidden_dim, n_adapters)) * math.sqrt(1.0 / hidden_dim)).astype(np.float32)
        self.b2 = np.zeros((n_adapters,), dtype=np.float32)
        self.ledger = BoundedSalienceLedger(max_entries=MAX_LEDGER_ENTRIES)

    def param_count(self) -> int:
        return int(self.W1.size + self.b1.size + self.W2.size + self.b2.size)

    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        z1 = X @ self.W1 + self.b1
        a1 = _silu(z1)
        logits = a1 @ self.W2 + self.b2
        probs = _softmax(logits, axis=-1)
        return probs, {"X": X, "z1": z1, "a1": a1, "logits": logits, "probs": probs}

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 70, lr: float = 0.004) -> Dict[str, float]:
        X_f = X.astype(np.float32)
        y_i = y.astype(np.int64)
        n = max(1, X_f.shape[0])

        pre_p, _ = self.forward(X_f)
        pre_acc = float(np.mean(np.argmax(pre_p, axis=-1) == y_i))

        params = [self.W1, self.b1, self.W2, self.b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        b1_a, b2_a, eps_a = 0.9, 0.999, 1e-8

        for ep in range(1, epochs + 1):
            probs, c = self.forward(X_f)
            d_logits = probs.copy()
            d_logits[np.arange(n), y_i] -= 1.0
            d_logits /= float(n)

            d_W2 = c["a1"].T @ d_logits
            d_b2 = np.sum(d_logits, axis=0)
            d_a1 = d_logits @ self.W2.T
            d_z1 = d_a1 * _silu_grad(c["z1"])
            d_W1 = c["X"].T @ d_z1
            d_b1 = np.sum(d_z1, axis=0)

            for i, (w, dw) in enumerate(zip(params, [d_W1, d_b1, d_W2, d_b2])):
                np.clip(dw, -5.0, 5.0, out=dw)
                m[i] = b1_a * m[i] + (1.0 - b1_a) * dw
                v[i] = b2_a * v[i] + (1.0 - b2_a) * (dw * dw)
                mh = m[i] / (1.0 - b1_a ** ep)
                vh = v[i] / (1.0 - b2_a ** ep)
                w -= (lr * mh / (np.sqrt(vh) + eps_a)).astype(np.float32)

        post_p, _ = self.forward(X_f)
        post_acc = float(np.mean(np.argmax(post_p, axis=-1) == y_i))
        post_loss = float(-np.mean(np.log(np.clip(post_p[np.arange(n), y_i], 1e-12, 1.0))))
        return {
            "pre_acc": round(pre_acc, 6),
            "post_acc": round(post_acc, 6),
            "post_loss": round(post_loss, 6),
        }

    def route_and_fuse(
        self,
        model: GoldenJubileeUnifiedTransformer,
        tokenizer: BPECodeTokenizer,
        prompt: str,
        grpo_adapter: Optional[GRPOPolicyLoRAAdapter] = None,
        mcts_adapter: Optional[GRPOPolicyLoRAAdapter] = None,
    ) -> Dict[str, Any]:
        ids = np.array(tokenizer.encode(prompt)[:32] or [1, 2], dtype=np.int64)
        ref_logits, _, cache = model.forward(ids, return_cache=True)
        x_final = cache["x_final"]
        pooled = (0.5 * np.mean(x_final, axis=0) + 0.5 * x_final[-1]).astype(np.float32)
        probs, _ = self.forward(pooled.reshape(1, -1))
        w = probs[0]

        delta_grpo = (grpo_adapter.forward_logits(x_final, ref_logits)[0] - ref_logits) if grpo_adapter else 0.0
        delta_mcts = (mcts_adapter.forward_logits(x_final, ref_logits)[0] - ref_logits) if mcts_adapter else 0.0
        fused_logits = ref_logits + float(w[0]) * delta_grpo + float(w[1]) * delta_mcts

        chosen_idx = int(np.argmax(w))
        weights_map = {ADAPTER_NAMES[i]: round(float(w[i]), 4) for i in range(self.n_adapters)}
        self.ledger.add(
            key=prompt[:24],
            salience=float(np.max(w)) + 0.5,
            payload={"selected": ADAPTER_NAMES[chosen_idx], "weights": weights_map},
        )
        return {
            "selected_adapter": ADAPTER_NAMES[chosen_idx],
            "selected_index": chosen_idx,
            "weights": weights_map,
            "fused_logits_shape": list(fused_logits.shape),
            "ledger": self.ledger.stats(),
        }

    def save_npz(self, path: str, metadata: Optional[Dict[str, Any]] = None) -> int:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        meta_json = json.dumps(metadata or {"version": "54.0.0", "params": self.param_count()})
        np.savez(
            path,
            W1=self.W1, b1=self.b1,
            W2=self.W2, b2=self.b2,
            meta=np.array([meta_json]),
        )
        return int(os.path.getsize(path))

    @classmethod
    def load_npz(cls, path: str) -> "MultiLoRAMetaRouter":
        d = np.load(path, allow_pickle=False)
        W1 = d["W1"].astype(np.float32)
        W2 = d["W2"].astype(np.float32)
        obj = cls(d_model=W1.shape[0], hidden_dim=W1.shape[1], n_adapters=W2.shape[1])
        obj.W1, obj.b1 = W1, d["b1"].astype(np.float32)
        obj.W2, obj.b2 = W2, d["b2"].astype(np.float32)
        return obj


def extract_routing_features(
    model: GoldenJubileeUnifiedTransformer,
    tokenizer: BPECodeTokenizer,
    samples: Sequence[Tuple[str, int]] = ROUTING_TRAINING_SAMPLES,
) -> Tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for text, lbl in samples:
        ids = np.array(tokenizer.encode(text)[:32], dtype=np.int64)
        _, _, cache = model.forward(ids, return_cache=True)
        pooled = (0.5 * np.mean(cache["x_final"], axis=0) + 0.5 * cache["x_final"][-1]).astype(np.float32)
        xs.append(pooled)
        ys.append(lbl)
    return np.stack(xs, axis=0), np.array(ys, dtype=np.int64)


def run_meta_router_benchmark(seeds: Tuple[int, ...] = SEEDS) -> Dict[str, Any]:
    tok = BPECodeTokenizer.load("models/neuromod-coder-neurogenic/bpe_tokenizer_v38.json")
    t0 = time.perf_counter()
    accs: List[float] = []
    for seed in seeds:
        tr = GoldenJubileeUnifiedTransformer(
            vocab_size=tok.vocab_size, d_model=64, n_heads=4, d_latent=16,
            n_layers=2, n_routed_experts=4, top_k=2, n_mtp_heads=1, seed=seed,
        )
        X, y = extract_routing_features(tr, tok)
        router = MultiLoRAMetaRouter(d_model=64, hidden_dim=64, n_adapters=3, seed=seed)
        res = router.fit(X, y, epochs=70, lr=0.005)
        accs.append(res["post_acc"])

    mean_acc = float(np.mean(accs))
    baselines = {
        "uniform_equal_blend": 0.333,
        "single_static_adapter": 0.333,
        "random_adapter_pick": 0.333,
    }
    return {
        "rung": 283,
        "name": "multi_lora_meta_router",
        "seeds": list(seeds),
        "mean_routing_accuracy": round(mean_acc, 6),
        "baselines": baselines,
        "beats_all_baselines": all(mean_acc > v for v in baselines.values()),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


class TestMultiLoRAMetaRouter(unittest.TestCase):
    def test_routing_convergence_fusion_and_apoptosis(self) -> None:
        tok = BPECodeTokenizer.load("models/neuromod-coder-neurogenic/bpe_tokenizer_v38.json")
        tr = GoldenJubileeUnifiedTransformer(
            vocab_size=tok.vocab_size, d_model=64, n_heads=4, d_latent=16,
            n_layers=2, n_routed_experts=4, top_k=2, n_mtp_heads=1, seed=54,
        )
        X, y = extract_routing_features(tr, tok)
        router = MultiLoRAMetaRouter(d_model=64, hidden_dim=64, n_adapters=3, seed=54)
        res = router.fit(X, y, epochs=70, lr=0.005)
        self.assertGreaterEqual(res["post_acc"], 0.90)
        for i in range(18):
            txt, _ = ROUTING_TRAINING_SAMPLES[i % len(ROUTING_TRAINING_SAMPLES)]
            out = router.route_and_fuse(tr, tok, txt)
            self.assertAlmostEqual(sum(out["weights"].values()), 1.0, places=2)
        self.assertLessEqual(router.ledger.stats()["count"], MAX_LEDGER_ENTRIES)
        self.assertGreater(router.ledger.stats()["evictions"], 0)

    def test_five_seed_benchmark_beats_baselines(self) -> None:
        bench = run_meta_router_benchmark()
        self.assertTrue(bench["beats_all_baselines"])
        self.assertGreaterEqual(bench["mean_routing_accuracy"], 0.90)


if __name__ == "__main__":
    unittest.main(verbosity=2)
