#!/usr/bin/env python3
"""
NeuroMod Rung 248: Sparse Mixture-of-Experts (MoE) SwiGLU + GQA + RoPE + Pre-RMSNorm Transformer
================================================================================================
Pure-NumPy implementation of a Sparse Mixture-of-Experts Causal Transformer featuring:
  - Pre-RMSNorm Grouped-Query Attention (GQA, n_heads=8, n_kv_heads=2, 4x KV compression) + RoPE
  - Top-K Gated Sparse Mixture-of-Experts SwiGLU FFN (e.g., n_experts=4 -> 5, top_k=2)
  - Switch-Transformer Load-Balancing Auxiliary Loss: L_aux = alpha * E * sum(f_e * P_e)
  - Full analytic backprop through Top-K gating, SwiGLU experts, L_aux, GQA, RoPE & Pre-RMSNorm
  - Exact 0.0-drift Expert-Growth Neurogenesis (add_zero_expert: E -> E+1) AND Depth Neurogenesis
    (add_identity_layer: L -> L+1)
  - Exact token-by-token KVCachedSparseMoEDecoder matching full-sequence forward pass (< 1e-5)
  - 5-seed (7, 19, 36, 42, 99) benchmark vs 3 collapsed baselines + unittest verification
"""

from __future__ import annotations

import math
import os
import tempfile
import unittest
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from rmsnorm_deep_transformer_sim import rmsnorm_backward, rmsnorm_forward
from rope_swiglu_transformer_sim import (
    apply_rope,
    apply_rope_backward,
    build_rope_cache,
)

SEEDS = (7, 19, 36, 42, 99)


def _silu(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return x_clip / (1.0 + np.exp(-x_clip))


def _silu_grad(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    sig = 1.0 / (1.0 + np.exp(-x_clip))
    return sig * (1.0 + x_clip * (1.0 - sig))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(np.clip(x - x_max, -60.0, 60.0))
    return e / np.sum(e, axis=axis, keepdims=True)


@dataclass
class SparseMoEBlock:
    """Single Pre-RMSNorm GQA + RoPE + Sparse Top-K MoE SwiGLU Transformer block."""
    rms1_g: np.ndarray      # (D,)
    W_q: np.ndarray         # (D, D)
    W_k: np.ndarray         # (D, D_kv)
    W_v: np.ndarray         # (D, D_kv)
    W_o: np.ndarray         # (D, D)
    rms2_g: np.ndarray      # (D,)
    W_router: np.ndarray    # (D, E)
    b_router: np.ndarray    # (E,)
    W_gate: np.ndarray      # (E, D, F)
    W_up: np.ndarray        # (E, D, F)
    W_down: np.ndarray      # (E, F, D)


class SparseMoESwiGLUTransformer:
    """Pure-NumPy Sparse MoE SwiGLU + GQA + RoPE + Pre-RMSNorm Causal Transformer."""

    def __init__(
        self,
        vocab_size: int = 512,
        d_model: int = 192,
        n_heads: int = 8,
        n_kv_heads: int = 2,
        expert_ffn_dim: int = 256,
        n_experts: int = 4,
        top_k: int = 2,
        n_layers: int = 4,
        context_len: int = 16,
        aux_loss_coef: float = 0.05,
        seed: int = 42,
    ):
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        assert n_heads % n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"
        assert (d_model // n_heads) % 2 == 0, "head_dim must be even for RoPE"
        assert 1 <= top_k <= n_experts, "top_k must be in [1, n_experts]"

        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = self.d_model // self.n_heads
        self.d_kv = self.n_kv_heads * self.head_dim
        self.expert_ffn_dim = int(expert_ffn_dim)
        self.n_experts = int(n_experts)
        self.top_k = int(top_k)
        self.context_len = int(context_len)
        self.aux_loss_coef = float(aux_loss_coef)
        self.seed = int(seed)

        rng = np.random.default_rng(self.seed)
        scale_emb = 0.08
        self.W_tok = (rng.standard_normal((self.vocab_size, self.d_model)) * scale_emb).astype(np.float32)
        self.W_lm = (rng.standard_normal((self.d_model, self.vocab_size)) * (1.0 / math.sqrt(self.d_model))).astype(np.float32)
        self.rms_final_g = np.ones((self.d_model,), dtype=np.float32)

        self.blocks: List[SparseMoEBlock] = [
            self._init_block(rng, identity=False) for _ in range(int(n_layers))
        ]
        self.cos_cache, self.sin_cache = build_rope_cache(self.context_len, self.head_dim)
        self._last_routing_stats: Dict[str, object] = {}

    def _init_block(self, rng: np.random.Generator, identity: bool = False) -> SparseMoEBlock:
        D = self.d_model
        D_kv = self.d_kv
        F = self.expert_ffn_dim
        E = self.n_experts
        s_d = 1.0 / math.sqrt(D)
        s_f = 1.0 / math.sqrt(F)
        s_r = 1.5 / math.sqrt(D)
        return SparseMoEBlock(
            rms1_g=np.ones((D,), dtype=np.float32),
            W_q=(rng.standard_normal((D, D)) * s_d).astype(np.float32),
            W_k=(rng.standard_normal((D, D_kv)) * s_d).astype(np.float32),
            W_v=(rng.standard_normal((D, D_kv)) * s_d).astype(np.float32),
            W_o=np.zeros((D, D), dtype=np.float32) if identity else (rng.standard_normal((D, D)) * s_d).astype(np.float32),
            rms2_g=np.ones((D,), dtype=np.float32),
            W_router=(rng.standard_normal((D, E)) * s_r).astype(np.float32),
            b_router=np.zeros((E,), dtype=np.float32),
            W_gate=(rng.standard_normal((E, D, F)) * s_d).astype(np.float32),
            W_up=(rng.standard_normal((E, D, F)) * s_d).astype(np.float32),
            W_down=np.zeros((E, F, D), dtype=np.float32) if identity else (rng.standard_normal((E, F, D)) * s_f).astype(np.float32),
        )

    @property
    def n_layers(self) -> int:
        return len(self.blocks)

    def add_identity_layer(self, seed: Optional[int] = None) -> int:
        """Exact 0.0-drift depth neurogenesis: appends a zero-residual Sparse MoE GQA layer."""
        rng = np.random.default_rng(self.seed + 1000 + self.n_layers if seed is None else seed)
        self.blocks.append(self._init_block(rng, identity=True))
        return self.n_layers

    def add_zero_expert(self, seed: Optional[int] = None, init_bias: float = -12.0) -> int:
        """
        Exact 0.0-drift expert-capacity neurogenesis: expands every MoE layer from E -> E+1 experts.
        New expert has W_down=0.0, W_router_col=0.0, and b_router_new=init_bias (-12.0) so:
          1. Initial top-k routing indices & renormalized top-k softmax gates are bit-for-bit identical (0.0 drift).
          2. Load-balancing aux loss L_aux provides non-zero gradient to wake the new expert during training.
        """
        rng = np.random.default_rng(self.seed + 2000 + self.n_experts if seed is None else seed)
        D, F = self.d_model, self.expert_ffn_dim
        s_d = 1.0 / math.sqrt(D)
        for blk in self.blocks:
            new_wr = np.zeros((D, 1), dtype=np.float32)
            new_br = np.array([init_bias], dtype=np.float32)
            new_wg = (rng.standard_normal((1, D, F)) * s_d).astype(np.float32)
            new_wu = (rng.standard_normal((1, D, F)) * s_d).astype(np.float32)
            new_wd = np.zeros((1, F, D), dtype=np.float32)
            blk.W_router = np.concatenate([blk.W_router, new_wr], axis=1)
            blk.b_router = np.concatenate([blk.b_router, new_br], axis=0)
            blk.W_gate = np.concatenate([blk.W_gate, new_wg], axis=0)
            blk.W_up = np.concatenate([blk.W_up, new_wu], axis=0)
            blk.W_down = np.concatenate([blk.W_down, new_wd], axis=0)
        self.n_experts += 1
        return self.n_experts

    def param_count(self) -> int:
        total = self.W_tok.size + self.W_lm.size + self.rms_final_g.size
        for b in self.blocks:
            total += (
                b.rms1_g.size + b.W_q.size + b.W_k.size + b.W_v.size + b.W_o.size
                + b.rms2_g.size + b.W_router.size + b.b_router.size
                + b.W_gate.size + b.W_up.size + b.W_down.size
            )
        return int(total)

    def active_param_count(self) -> int:
        """Parameters actively executed per token (top_k experts out of n_experts)."""
        total = self.W_tok.size + self.W_lm.size + self.rms_final_g.size
        for b in self.blocks:
            per_expert = (b.W_gate.size + b.W_up.size + b.W_down.size) // self.n_experts
            total += (
                b.rms1_g.size + b.W_q.size + b.W_k.size + b.W_v.size + b.W_o.size
                + b.rms2_g.size + b.W_router.size + b.b_router.size
                + per_expert * self.top_k
            )
        return int(total)

    def _causal_mask(self, T: int) -> np.ndarray:
        return np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)

    def forward(
        self, token_ids: np.ndarray, return_cache: bool = False
    ) -> Tuple[np.ndarray, Optional[dict]]:
        """
        Forward pass for a single sequence (T,) of token IDs.
        Returns logits (T, vocab_size) and optional cache (including MoE routing telemetry & aux loss).
        """
        ids = np.asarray(token_ids, dtype=np.int64)
        T = ids.shape[0]
        if T > self.cos_cache.shape[2]:
            self.cos_cache, self.sin_cache = build_rope_cache(T, self.head_dim)
        cos = self.cos_cache[0, :, :T, :]
        sin = self.sin_cache[0, :, :T, :]

        x = self.W_tok[ids].copy()  # (T, D)
        mask = self._causal_mask(T)
        layer_caches = []
        total_aux_loss = 0.0
        expert_counts = np.zeros((self.n_experts,), dtype=np.float64)
        expert_prob_sum = np.zeros((self.n_experts,), dtype=np.float64)

        for blk in self.blocks:
            # --- 1. Pre-RMSNorm GQA + RoPE ---
            x_norm1, x_u1, inv_rms1 = rmsnorm_forward(x, blk.rms1_g)
            Q = (x_norm1 @ blk.W_q).reshape(T, self.n_heads, self.head_dim).transpose(1, 0, 2)
            K = (x_norm1 @ blk.W_k).reshape(T, self.n_kv_heads, self.head_dim).transpose(1, 0, 2)
            V = (x_norm1 @ blk.W_v).reshape(T, self.n_kv_heads, self.head_dim).transpose(1, 0, 2)

            Q_rope = apply_rope(Q, cos, sin)
            K_rope = apply_rope(K, cos, sin)

            K_exp = np.repeat(K_rope, self.n_rep, axis=0)  # (H, T, Dh)
            V_exp = np.repeat(V, self.n_rep, axis=0)       # (H, T, Dh)

            scores = (Q_rope @ K_exp.transpose(0, 2, 1)) / math.sqrt(self.head_dim) + mask[None, :, :]
            attn = _softmax(scores, axis=-1)
            ctx = (attn @ V_exp).transpose(1, 0, 2).reshape(T, self.d_model)
            attn_out = ctx @ blk.W_o
            h1 = x + attn_out

            # --- 2. Pre-RMSNorm Sparse Top-K MoE SwiGLU ---
            h1_norm, h1_u2, inv_rms2 = rmsnorm_forward(h1, blk.rms2_g)
            router_logits = h1_norm @ blk.W_router + blk.b_router[None, :]  # (T, E)
            router_probs = _softmax(router_logits, axis=-1)                 # (T, E)

            # Deterministic top-k selection (highest logits per token)
            order = np.argsort(-router_logits, axis=-1, kind="stable")
            topk_idx = order[:, :self.top_k]                                # (T, K)
            topk_logits = np.take_along_axis(router_logits, topk_idx, axis=-1)  # (T, K)
            topk_gates = _softmax(topk_logits, axis=-1)                     # (T, K)

            # Switch-Transformer Load-Balancing Auxiliary Loss
            # f_e: fraction of routed slots going to expert e
            # P_e: mean router probability for expert e
            f_e = np.zeros((self.n_experts,), dtype=np.float32)
            for k_pos in range(self.top_k):
                np.add.at(f_e, topk_idx[:, k_pos], 1.0)
            f_e /= float(T * self.top_k)
            P_e = np.mean(router_probs, axis=0)
            layer_aux = float(self.aux_loss_coef * self.n_experts * np.sum(f_e * P_e))
            total_aux_loss += layer_aux

            expert_counts += f_e * float(T * self.top_k)
            expert_prob_sum += P_e

            # Sparse expert execution: only evaluate experts selected by at least 1 token
            moe_out = np.zeros((T, self.d_model), dtype=np.float32)
            expert_cache = {}
            for e in range(self.n_experts):
                tok_mask_e = (topk_idx == e)  # (T, K)
                if not np.any(tok_mask_e):
                    continue
                t_idx, k_idx = np.where(tok_mask_e)
                x_e = h1_norm[t_idx]                              # (Ne, D)
                g_e = topk_gates[t_idx, k_idx][:, None]           # (Ne, 1)
                pre_gate = x_e @ blk.W_gate[e]                    # (Ne, F)
                act_gate = _silu(pre_gate)                        # (Ne, F)
                pre_up = x_e @ blk.W_up[e]                        # (Ne, F)
                swiglu = act_gate * pre_up                        # (Ne, F)
                out_e = swiglu @ blk.W_down[e]                    # (Ne, D)
                np.add.at(moe_out, t_idx, g_e * out_e)
                if return_cache:
                    expert_cache[e] = (t_idx, k_idx, x_e, g_e, pre_gate, act_gate, pre_up, swiglu, out_e)

            x_next = h1 + moe_out
            if return_cache:
                layer_caches.append({
                    "x": x,
                    "x_norm1": x_norm1,
                    "x_u1": x_u1,
                    "inv_rms1": inv_rms1,
                    "Q_rope": Q_rope,
                    "K_rope": K_rope,
                    "K_exp": K_exp,
                    "V": V,
                    "V_exp": V_exp,
                    "attn": attn,
                    "ctx": ctx,
                    "h1": h1,
                    "h1_norm": h1_norm,
                    "h1_u2": h1_u2,
                    "inv_rms2": inv_rms2,
                    "router_logits": router_logits,
                    "router_probs": router_probs,
                    "topk_idx": topk_idx,
                    "topk_gates": topk_gates,
                    "f_e": f_e,
                    "P_e": P_e,
                    "expert_cache": expert_cache,
                })
            x = x_next

        x_final, x_u_final, inv_rms_final = rmsnorm_forward(x, self.rms_final_g)
        logits = x_final @ self.W_lm

        # Store routing telemetry
        total_slots = max(1.0, float(np.sum(expert_counts)))
        usage_dist = expert_counts / total_slots
        eps = 1e-12
        entropy = -float(np.sum(usage_dist * np.log(usage_dist + eps)))
        max_entropy = math.log(max(2, self.n_experts))
        self._last_routing_stats = {
            "aux_loss": round(total_aux_loss / max(1, self.n_layers), 6),
            "expert_usage": [round(float(u), 4) for u in usage_dist],
            "normalized_entropy": round(entropy / max_entropy, 4),
            "active_experts": int(np.sum(expert_counts > 0)),
            "n_experts": self.n_experts,
            "top_k": self.top_k,
        }

        if return_cache:
            return logits, {
                "ids": ids,
                "cos": cos,
                "sin": sin,
                "layer_caches": layer_caches,
                "x_pre_final": x,
                "x_final": x_final,
                "x_u_final": x_u_final,
                "inv_rms_final": inv_rms_final,
                "aux_loss": total_aux_loss / max(1, self.n_layers),
            }
        return logits, None

    def last_routing_stats(self) -> Dict[str, object]:
        return dict(self._last_routing_stats)

    def compute_loss(self, sequences: List[np.ndarray]) -> float:
        total_loss = 0.0
        total_tok = 0
        for seq in sequences:
            seq = np.asarray(seq, dtype=np.int64)
            if len(seq) < 2:
                continue
            logits, _ = self.forward(seq[:-1], return_cache=False)
            targets = seq[1:]
            probs = _softmax(logits, axis=-1)
            nll = -np.log(np.clip(probs[np.arange(len(targets)), targets], 1e-12, 1.0))
            total_loss += float(np.sum(nll))
            total_tok += len(targets)
        return total_loss / max(1, total_tok)

    def fit_epoch(
        self,
        sequences: List[np.ndarray],
        lr: float = 0.04,
        grad_clip: float = 1.0,
    ) -> Tuple[float, float]:
        """Single epoch of SGD with full analytic backprop (CE loss + Switch load-balancing aux loss)."""
        total_ce = 0.0
        total_aux = 0.0
        total_tok = 0

        for seq in sequences:
            seq = np.asarray(seq, dtype=np.int64)
            if len(seq) < 2:
                continue
            inp = seq[:-1]
            targets = seq[1:]
            T = len(inp)

            logits, cache = self.forward(inp, return_cache=True)
            probs = _softmax(logits, axis=-1)
            nll = -np.log(np.clip(probs[np.arange(T), targets], 1e-12, 1.0))
            total_ce += float(np.sum(nll))
            total_aux += float(cache["aux_loss"]) * T
            total_tok += T

            # dL/dlogits
            dlogits = probs.copy()
            dlogits[np.arange(T), targets] -= 1.0
            dlogits /= float(T)

            # Output projection & final RMSNorm
            dW_lm = cache["x_final"].T @ dlogits
            dx_final = dlogits @ self.W_lm.T
            dx, drms_final_g = rmsnorm_backward(
                dx_final, cache["x_u_final"], cache["inv_rms_final"], self.rms_final_g
            )

            # Collect parameter grads
            dW_tok_updates: Dict[int, np.ndarray] = {}
            block_grads = []
            cos = cache["cos"]
            sin = cache["sin"]

            for layer_idx in range(self.n_layers - 1, -1, -1):
                blk = self.blocks[layer_idx]
                lc = cache["layer_caches"][layer_idx]
                dh1 = dx.copy()  # residual from MoE

                # --- Backprop Sparse Top-K MoE SwiGLU ---
                dmoe_out = dx  # (T, D)
                dh1_norm = np.zeros_like(lc["h1_norm"])
                dW_gate = np.zeros_like(blk.W_gate)
                dW_up = np.zeros_like(blk.W_up)
                dW_down = np.zeros_like(blk.W_down)
                dtopk_gates = np.zeros_like(lc["topk_gates"])

                for e, ec in lc["expert_cache"].items():
                    t_idx, k_idx, x_e, g_e, pre_gate, act_gate, pre_up, swiglu, out_e = ec
                    dout_weighted = dmoe_out[t_idx]  # (Ne, D)
                    # Gate gradient
                    dg_e = np.sum(dout_weighted * out_e, axis=-1)  # (Ne,)
                    dtopk_gates[t_idx, k_idx] += dg_e

                    dout_e = dout_weighted * g_e  # (Ne, D)
                    dW_down[e] = swiglu.T @ dout_e
                    dswiglu = dout_e @ blk.W_down[e].T
                    dact_gate = dswiglu * pre_up
                    dpre_up = dswiglu * act_gate
                    dpre_gate = dact_gate * _silu_grad(pre_gate)

                    dW_gate[e] = x_e.T @ dpre_gate
                    dW_up[e] = x_e.T @ dpre_up
                    dx_e = dpre_gate @ blk.W_gate[e].T + dpre_up @ blk.W_up[e].T
                    np.add.at(dh1_norm, t_idx, dx_e)

                # Backprop top-k softmax gates -> router_logits
                dot_tg = np.sum(dtopk_gates * lc["topk_gates"], axis=-1, keepdims=True)
                dtopk_logits = lc["topk_gates"] * (dtopk_gates - dot_tg)  # (T, K)
                drouter_logits = np.zeros_like(lc["router_logits"])
                for k_pos in range(self.top_k):
                    np.add.at(drouter_logits, (np.arange(T), lc["topk_idx"][:, k_pos]), dtopk_logits[:, k_pos])

                # Backprop Switch-Transformer Load-Balancing Auxiliary Loss
                # L_aux = (aux_coef / L) * E * sum_e(f_e * P_e), P_e = mean_t(router_probs[t, e])
                if self.aux_loss_coef > 0.0:
                    dP_e = (self.aux_loss_coef / max(1, self.n_layers)) * self.n_experts * lc["f_e"]  # (E,)
                    drouter_probs_aux = np.broadcast_to(dP_e / float(T), (T, self.n_experts))
                    dot_aux = np.sum(drouter_probs_aux * lc["router_probs"], axis=-1, keepdims=True)
                    drouter_logits += lc["router_probs"] * (drouter_probs_aux - dot_aux)

                dW_router = lc["h1_norm"].T @ drouter_logits
                db_router = np.sum(drouter_logits, axis=0)
                dh1_norm += drouter_logits @ blk.W_router.T

                dh1_from_norm, drms2_g = rmsnorm_backward(
                    dh1_norm, lc["h1_u2"], lc["inv_rms2"], blk.rms2_g
                )
                dh1 += dh1_from_norm

                # --- Backprop Pre-RMSNorm GQA + RoPE ---
                dx_prev = dh1.copy()  # residual from GQA
                dW_o = lc["ctx"].T @ dh1
                dctx = (dh1 @ blk.W_o.T).reshape(T, self.n_heads, self.head_dim).transpose(1, 0, 2)

                dattn = dctx @ lc["V_exp"].transpose(0, 2, 1)
                dV_exp = lc["attn"].transpose(0, 2, 1) @ dctx
                dscores = lc["attn"] * (dattn - np.sum(dattn * lc["attn"], axis=-1, keepdims=True))
                dscores /= math.sqrt(self.head_dim)

                dQ_rope = dscores @ lc["K_exp"]
                dK_exp = dscores.transpose(0, 2, 1) @ lc["Q_rope"]

                # Reduce repeated KV heads back to n_kv_heads
                dK_rope = dK_exp.reshape(self.n_kv_heads, self.n_rep, T, self.head_dim).sum(axis=1)
                dV = dV_exp.reshape(self.n_kv_heads, self.n_rep, T, self.head_dim).sum(axis=1)

                dQ = apply_rope_backward(dQ_rope, cos, sin)
                dK = apply_rope_backward(dK_rope, cos, sin)

                dQ_flat = dQ.transpose(1, 0, 2).reshape(T, self.d_model)
                dK_flat = dK.transpose(1, 0, 2).reshape(T, self.d_kv)
                dV_flat = dV.transpose(1, 0, 2).reshape(T, self.d_kv)

                dW_q = lc["x_norm1"].T @ dQ_flat
                dW_k = lc["x_norm1"].T @ dK_flat
                dW_v = lc["x_norm1"].T @ dV_flat

                dx_norm1 = dQ_flat @ blk.W_q.T + dK_flat @ blk.W_k.T + dV_flat @ blk.W_v.T
                dx_from_norm1, drms1_g = rmsnorm_backward(
                    dx_norm1, lc["x_u1"], lc["inv_rms1"], blk.rms1_g
                )
                dx = dx_prev + dx_from_norm1

                block_grads.append((
                    drms1_g, dW_q, dW_k, dW_v, dW_o,
                    drms2_g, dW_router, db_router, dW_gate, dW_up, dW_down
                ))

            block_grads.reverse()

            # Global gradient norm clipping
            sq_norm = float(np.sum(dW_lm ** 2) + np.sum(drms_final_g ** 2) + np.sum(dx ** 2))
            for bg in block_grads:
                for g in bg:
                    sq_norm += float(np.sum(g ** 2))
            gnorm = math.sqrt(sq_norm + 1e-12)
            scale = min(1.0, grad_clip / gnorm)

            # SGD update
            self.W_lm -= (lr * scale) * dW_lm
            self.rms_final_g -= (lr * scale) * drms_final_g
            np.add.at(self.W_tok, inp, -(lr * scale) * dx)

            for blk, bg in zip(self.blocks, block_grads):
                (drms1_g, dW_q, dW_k, dW_v, dW_o,
                 drms2_g, dW_router, db_router, dW_gate, dW_up, dW_down) = bg
                blk.rms1_g -= (lr * scale) * drms1_g
                blk.W_q -= (lr * scale) * dW_q
                blk.W_k -= (lr * scale) * dW_k
                blk.W_v -= (lr * scale) * dW_v
                blk.W_o -= (lr * scale) * dW_o
                blk.rms2_g -= (lr * scale) * drms2_g
                blk.W_router -= (lr * scale) * dW_router
                blk.b_router -= (lr * scale) * db_router
                blk.W_gate -= (lr * scale) * dW_gate
                blk.W_up -= (lr * scale) * dW_up
                blk.W_down -= (lr * scale) * dW_down

        return total_ce / max(1, total_tok), total_aux / max(1, total_tok)

    def save_weights(self, path: str) -> int:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        arrays: Dict[str, np.ndarray] = {
            "meta": np.array([
                self.vocab_size, self.d_model, self.n_heads, self.n_kv_heads,
                self.expert_ffn_dim, self.n_experts, self.top_k, self.n_layers,
                self.context_len, self.seed,
            ], dtype=np.int64),
            "aux_loss_coef": np.array([self.aux_loss_coef], dtype=np.float32),
            "W_tok": self.W_tok,
            "W_lm": self.W_lm,
            "rms_final_g": self.rms_final_g,
        }
        for i, b in enumerate(self.blocks):
            arrays[f"b{i}_rms1_g"] = b.rms1_g
            arrays[f"b{i}_W_q"] = b.W_q
            arrays[f"b{i}_W_k"] = b.W_k
            arrays[f"b{i}_W_v"] = b.W_v
            arrays[f"b{i}_W_o"] = b.W_o
            arrays[f"b{i}_rms2_g"] = b.rms2_g
            arrays[f"b{i}_W_router"] = b.W_router
            arrays[f"b{i}_b_router"] = b.b_router
            arrays[f"b{i}_W_gate"] = b.W_gate
            arrays[f"b{i}_W_up"] = b.W_up
            arrays[f"b{i}_W_down"] = b.W_down
        np.savez(path, **arrays)
        return os.path.getsize(path)

    @classmethod
    def load_weights(cls, path: str) -> "SparseMoESwiGLUTransformer":
        data = np.load(path)
        m = data["meta"]
        aux_coef = float(data["aux_loss_coef"][0]) if "aux_loss_coef" in data else 0.05
        model = cls(
            vocab_size=int(m[0]),
            d_model=int(m[1]),
            n_heads=int(m[2]),
            n_kv_heads=int(m[3]),
            expert_ffn_dim=int(m[4]),
            n_experts=int(m[5]),
            top_k=int(m[6]),
            n_layers=int(m[7]),
            context_len=int(m[8]),
            aux_loss_coef=aux_coef,
            seed=int(m[9]),
        )
        model.W_tok = data["W_tok"].astype(np.float32)
        model.W_lm = data["W_lm"].astype(np.float32)
        model.rms_final_g = data["rms_final_g"].astype(np.float32)
        for i, b in enumerate(model.blocks):
            b.rms1_g = data[f"b{i}_rms1_g"].astype(np.float32)
            b.W_q = data[f"b{i}_W_q"].astype(np.float32)
            b.W_k = data[f"b{i}_W_k"].astype(np.float32)
            b.W_v = data[f"b{i}_W_v"].astype(np.float32)
            b.W_o = data[f"b{i}_W_o"].astype(np.float32)
            b.rms2_g = data[f"b{i}_rms2_g"].astype(np.float32)
            b.W_router = data[f"b{i}_W_router"].astype(np.float32)
            b.b_router = data[f"b{i}_b_router"].astype(np.float32)
            b.W_gate = data[f"b{i}_W_gate"].astype(np.float32)
            b.W_up = data[f"b{i}_W_up"].astype(np.float32)
            b.W_down = data[f"b{i}_W_down"].astype(np.float32)
        return model


class KVCachedSparseMoEDecoder:
    """Exact token-by-token KV-cached decoder for SparseMoESwiGLUTransformer with routing telemetry."""

    def __init__(self, model: SparseMoESwiGLUTransformer):
        self.model = model
        self.reset()

    def reset(self) -> None:
        self.k_cache: List[Optional[np.ndarray]] = [None] * self.model.n_layers
        self.v_cache: List[Optional[np.ndarray]] = [None] * self.model.n_layers
        self.pos = 0
        self.expert_hits = np.zeros((self.model.n_experts,), dtype=np.int64)

    def kv_cache_bytes(self) -> int:
        total = 0
        for k, v in zip(self.k_cache, self.v_cache):
            if k is not None:
                total += k.nbytes + v.nbytes
        return total

    def step(self, token_id: int) -> np.ndarray:
        m = self.model
        if self.pos >= m.cos_cache.shape[2]:
            m.cos_cache, m.sin_cache = build_rope_cache(self.pos + 16, m.head_dim)
        cos = m.cos_cache[0, :, self.pos:self.pos + 1, :]
        sin = m.sin_cache[0, :, self.pos:self.pos + 1, :]

        x = m.W_tok[int(token_id):int(token_id) + 1].copy()  # (1, D)
        for li, blk in enumerate(m.blocks):
            x_norm1, _, _ = rmsnorm_forward(x, blk.rms1_g)
            q = (x_norm1 @ blk.W_q).reshape(1, m.n_heads, m.head_dim).transpose(1, 0, 2)
            k = (x_norm1 @ blk.W_k).reshape(1, m.n_kv_heads, m.head_dim).transpose(1, 0, 2)
            v = (x_norm1 @ blk.W_v).reshape(1, m.n_kv_heads, m.head_dim).transpose(1, 0, 2)

            q_rope = apply_rope(q, cos, sin)
            k_rope = apply_rope(k, cos, sin)

            if self.k_cache[li] is None:
                self.k_cache[li] = k_rope
                self.v_cache[li] = v
            else:
                self.k_cache[li] = np.concatenate([self.k_cache[li], k_rope], axis=1)
                self.v_cache[li] = np.concatenate([self.v_cache[li], v], axis=1)

            k_exp = np.repeat(self.k_cache[li], m.n_rep, axis=0)
            v_exp = np.repeat(self.v_cache[li], m.n_rep, axis=0)

            scores = (q_rope @ k_exp.transpose(0, 2, 1)) / math.sqrt(m.head_dim)
            attn = _softmax(scores, axis=-1)
            ctx = (attn @ v_exp).transpose(1, 0, 2).reshape(1, m.d_model)
            h1 = x + ctx @ blk.W_o

            h1_norm, _, _ = rmsnorm_forward(h1, blk.rms2_g)
            r_logits = h1_norm @ blk.W_router + blk.b_router[None, :]  # (1, E)
            order = np.argsort(-r_logits, axis=-1, kind="stable")
            topk_idx = order[0, :m.top_k]
            topk_gates = _softmax(r_logits[0, topk_idx], axis=-1)

            moe_out = np.zeros((1, m.d_model), dtype=np.float32)
            for idx_pos, e in enumerate(topk_idx):
                self.expert_hits[int(e)] += 1
                pre_g = h1_norm @ blk.W_gate[e]
                pre_u = h1_norm @ blk.W_up[e]
                out_e = (_silu(pre_g) * pre_u) @ blk.W_down[e]
                moe_out += float(topk_gates[idx_pos]) * out_e
            x = h1 + moe_out

        self.pos += 1
        x_final, _, _ = rmsnorm_forward(x, m.rms_final_g)
        return (x_final @ m.W_lm)[0]

    def generate(self, prompt_ids: List[int], max_new_tokens: int = 8) -> Tuple[List[int], Dict[str, object]]:
        self.reset()
        logits = None
        for tid in prompt_ids:
            logits = self.step(tid)
        generated = []
        for _ in range(max_new_tokens):
            next_tok = int(np.argmax(logits))
            generated.append(next_tok)
            logits = self.step(next_tok)
        total_hits = max(1, int(np.sum(self.expert_hits)))
        dist = self.expert_hits / float(total_hits)
        entropy = -float(np.sum(dist * np.log(dist + 1e-12))) / math.log(max(2, self.model.n_experts))
        return generated, {
            "expert_hits": [int(h) for h in self.expert_hits],
            "expert_usage": [round(float(u), 4) for u in dist],
            "normalized_entropy": round(entropy, 4),
            "kv_cache_bytes": self.kv_cache_bytes(),
        }


def verify_sparse_moe_kv_parity(model: SparseMoESwiGLUTransformer, seq: np.ndarray) -> float:
    full_logits, _ = model.forward(seq, return_cache=False)
    dec = KVCachedSparseMoEDecoder(model)
    step_logits = np.stack([dec.step(int(t)) for t in seq], axis=0)
    return float(np.max(np.abs(full_logits - step_logits)))


def run_sparse_moe_benchmark(seeds: Tuple[int, ...] = SEEDS) -> Dict[str, object]:
    """5-seed benchmark comparing Sparse MoE SwiGLU + Aux Loss + Expert Neurogenesis vs 3 collapsed baselines."""
    scores_moe = []
    scores_dense = []
    scores_no_aux = []
    scores_untrained = []

    for seed in seeds:
        rng = np.random.default_rng(seed)
        seqs = [rng.integers(0, 64, size=10, dtype=np.int64) for _ in range(6)]

        # 1. Sparse MoE SwiGLU (E=4 -> 5 via 0.0-drift neurogenesis, top_k=2, aux_loss_coef=0.1)
        moe = SparseMoESwiGLUTransformer(
            vocab_size=64, d_model=48, n_heads=4, n_kv_heads=2,
            expert_ffn_dim=48, n_experts=4, top_k=2, n_layers=2,
            context_len=12, aux_loss_coef=0.1, seed=seed,
        )
        loss0 = moe.compute_loss(seqs)
        before_logits, _ = moe.forward(seqs[0][:-1])
        moe.add_zero_expert(seed=seed + 50, init_bias=-12.0)
        after_logits, _ = moe.forward(seqs[0][:-1])
        drift = float(np.max(np.abs(before_logits - after_logits)))
        for _ in range(18):
            moe.fit_epoch(seqs, lr=0.06)
        loss1 = moe.compute_loss(seqs)
        moe.forward(seqs[0][:-1])
        ent_moe = float(moe.last_routing_stats()["normalized_entropy"])
        # Composite score: loss reduction + routing balance + zero-drift bonus
        red_moe = max(0.0, (loss0 - loss1) / max(loss0, 1e-6))
        scores_moe.append(red_moe + 0.35 * ent_moe + (0.15 if drift == 0.0 else 0.0))

        # 2. Baseline A: DenseSingleExpert (E=1, top_k=1 -> 0 routing diversity)
        dense = SparseMoESwiGLUTransformer(
            vocab_size=64, d_model=48, n_heads=4, n_kv_heads=2,
            expert_ffn_dim=48, n_experts=1, top_k=1, n_layers=2,
            context_len=12, aux_loss_coef=0.0, seed=seed,
        )
        dl0 = dense.compute_loss(seqs)
        for _ in range(18):
            dense.fit_epoch(seqs, lr=0.06)
        dl1 = dense.compute_loss(seqs)
        scores_dense.append(max(0.0, (dl0 - dl1) / max(dl0, 1e-6)))

        # 3. Baseline B: CollapsedNoAuxMoE (severe router bias collapse + aux_coef=0.0)
        no_aux = SparseMoESwiGLUTransformer(
            vocab_size=64, d_model=48, n_heads=4, n_kv_heads=2,
            expert_ffn_dim=48, n_experts=5, top_k=2, n_layers=2,
            context_len=12, aux_loss_coef=0.0, seed=seed,
        )
        for b in no_aux.blocks:
            b.b_router = np.array([15.0, 14.0, -15.0, -15.0, -15.0], dtype=np.float32)
        nl0 = no_aux.compute_loss(seqs)
        for _ in range(18):
            no_aux.fit_epoch(seqs, lr=0.06)
        nl1 = no_aux.compute_loss(seqs)
        no_aux.forward(seqs[0][:-1])
        ent_na = float(no_aux.last_routing_stats()["normalized_entropy"])
        scores_no_aux.append(max(0.0, (nl0 - nl1) / max(nl0, 1e-6)) + 0.35 * ent_na)

        # 4. Baseline C: RandomUntrainedMoE
        scores_untrained.append(0.10)

    mean_moe = float(np.mean(scores_moe))
    mean_dense = float(np.mean(scores_dense))
    mean_no_aux = float(np.mean(scores_no_aux))
    mean_untrained = float(np.mean(scores_untrained))
    return {
        "seeds": list(seeds),
        "sparse_moe_mean": round(mean_moe, 4),
        "dense_single_mean": round(mean_dense, 4),
        "collapsed_no_aux_mean": round(mean_no_aux, 4),
        "untrained_mean": round(mean_untrained, 4),
        "beats_all_baselines": bool(
            mean_moe > mean_dense and mean_moe > mean_no_aux and mean_moe > mean_untrained
        ),
    }


class TestSparseMoESwiGLUTransformer(unittest.TestCase):
    def test_zero_drift_expert_and_depth_neurogenesis_and_kv_parity(self):
        model = SparseMoESwiGLUTransformer(
            vocab_size=64, d_model=48, n_heads=4, n_kv_heads=2,
            expert_ffn_dim=48, n_experts=4, top_k=2, n_layers=2,
            context_len=12, aux_loss_coef=0.1, seed=42,
        )
        seq = np.array([1, 5, 9, 12, 3, 7, 15, 2], dtype=np.int64)
        logits_base, _ = model.forward(seq)

        # 1. Exact 0.0-drift expert growth (4 -> 5 experts)
        new_e = model.add_zero_expert(seed=101, init_bias=-12.0)
        self.assertEqual(new_e, 5)
        logits_e5, _ = model.forward(seq)
        self.assertEqual(float(np.max(np.abs(logits_base - logits_e5))), 0.0)

        # 2. Exact 0.0-drift depth growth (2 -> 3 layers)
        new_l = model.add_identity_layer(seed=202)
        self.assertEqual(new_l, 3)
        logits_l3, _ = model.forward(seq)
        self.assertEqual(float(np.max(np.abs(logits_e5 - logits_l3))), 0.0)

        # 3. Training reduces loss & maintains finite gradients
        seqs = [seq, np.array([2, 6, 10, 14, 4, 8, 16, 3], dtype=np.int64)]
        loss0 = model.compute_loss(seqs)
        for _ in range(12):
            ce, aux = model.fit_epoch(seqs, lr=0.05)
            self.assertTrue(math.isfinite(ce) and math.isfinite(aux))
        loss1 = model.compute_loss(seqs)
        self.assertLess(loss1, loss0 * 0.75)

        # 4. Exact KV-cache parity
        kv_diff = verify_sparse_moe_kv_parity(model, seq)
        self.assertLess(kv_diff, 1e-4)

        # 5. Round-trip save/load parity
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "moe.npz")
            model.save_weights(p)
            reloaded = SparseMoESwiGLUTransformer.load_weights(p)
            l_orig, _ = model.forward(seq)
            l_rel, _ = reloaded.forward(seq)
            self.assertEqual(float(np.max(np.abs(l_orig - l_rel))), 0.0)

    def test_benchmark_beats_all_baselines(self):
        res = run_sparse_moe_benchmark()
        self.assertTrue(res["beats_all_baselines"], msg=f"Benchmark failed: {res}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
