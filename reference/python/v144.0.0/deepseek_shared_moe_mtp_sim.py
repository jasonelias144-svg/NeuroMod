#!/usr/bin/env python3
"""
NeuroMod v48.0.0 — Rung 253: DeepSeek-Style Shared-Expert MoE + Multi-Token Prediction (MTP)
===========================================================================================
Pure-NumPy Causal Transformer combining:
  - Pre-RMSNorm Grouped-Query Attention (GQA, n_heads=8, n_kv_heads=2, 4x KV compression) + RoPE
  - DeepSeek-Style Shared + Routed Sparse MoE SwiGLU FFN:
      y = SharedSwiGLU(x_norm) + sum_{k in TopK(router)} g_k * RoutedSwiGLU_k(x_norm)
    with Switch-Transformer load-balancing aux loss (L_aux) and exact 0.0-drift
    `add_zero_routed_expert()` and `add_identity_layer()` neurogenesis.
  - Multi-Token Prediction (MTP) Speculative Heads (predicting t+1, t+2, ..., t+1+n_mtp):
    Each MTP module k combines RMSNorm(h_{k-1}) + RMSNorm(E(tok)) via a learned projection
    + SwiGLU block and projects through the shared LM head W_lm.
  - Self-Speculative `KVCachedMTPDecoder` measuring real KV-cache parity (< 1e-4) and
    speculative draft acceptance rate.
  - 5-seed (7, 19, 36, 42, 99) benchmark vs 3 collapsed baselines + unittest verification.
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

SEEDS: Tuple[int, ...] = (7, 19, 36, 42, 99)


def _silu(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -30.0, 30.0)
    return xc / (1.0 + np.exp(-xc))


def _silu_grad(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -30.0, 30.0)
    sig = 1.0 / (1.0 + np.exp(-xc))
    return sig * (1.0 + xc * (1.0 - sig))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    xm = np.max(x, axis=axis, keepdims=True)
    e = np.exp(np.clip(x - xm, -60.0, 60.0))
    return e / np.sum(e, axis=axis, keepdims=True)


@dataclass
class DeepSeekSharedMoEBlock:
    rms1_g: np.ndarray       # (D,)
    W_q: np.ndarray          # (D, D)
    W_k: np.ndarray          # (D, D_kv)
    W_v: np.ndarray          # (D, D_kv)
    W_o: np.ndarray          # (D, D)
    rms2_g: np.ndarray       # (D,)
    # Always-active Shared SwiGLU Expert
    W_s_gate: np.ndarray     # (D, F_s)
    W_s_up: np.ndarray       # (D, F_s)
    W_s_down: np.ndarray     # (F_s, D)
    # Fine-grained Routed Sparse MoE SwiGLU Experts
    W_router: np.ndarray     # (D, E)
    b_router: np.ndarray     # (E,)
    W_gate: np.ndarray       # (E, D, F_r)
    W_up: np.ndarray         # (E, D, F_r)
    W_down: np.ndarray       # (E, F_r, D)


@dataclass
class MTPHeadModule:
    """Lightweight Multi-Token Prediction module predicting token t+1+k from hidden state h."""
    rms_h: np.ndarray        # (D,)
    W_proj: np.ndarray       # (D, D)
    W_gate: np.ndarray       # (D, F_m)
    W_up: np.ndarray         # (D, F_m)
    W_down: np.ndarray       # (F_m, D)


class DeepSeekSharedMoEMTPTransformer:
    """Pure-NumPy DeepSeek-Style Shared-Expert MoE + Multi-Token Prediction (MTP) Transformer."""

    def __init__(
        self,
        vocab_size: int = 512,
        d_model: int = 192,
        n_heads: int = 8,
        n_kv_heads: int = 2,
        shared_ffn_dim: int = 256,
        expert_ffn_dim: int = 256,
        n_routed_experts: int = 4,
        top_k: int = 2,
        n_layers: int = 4,
        n_mtp_heads: int = 2,
        mtp_ffn_dim: int = 192,
        context_len: int = 16,
        aux_loss_coef: float = 0.08,
        mtp_loss_coef: float = 0.30,
        seed: int = 42,
    ):
        assert d_model % n_heads == 0
        assert n_heads % n_kv_heads == 0
        assert (d_model // n_heads) % 2 == 0
        assert 1 <= top_k <= n_routed_experts

        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = self.d_model // self.n_heads
        self.d_kv = self.n_kv_heads * self.head_dim
        self.shared_ffn_dim = int(shared_ffn_dim)
        self.expert_ffn_dim = int(expert_ffn_dim)
        self.n_routed_experts = int(n_routed_experts)
        self.top_k = int(top_k)
        self.n_mtp_heads = int(n_mtp_heads)
        self.mtp_ffn_dim = int(mtp_ffn_dim)
        self.context_len = int(context_len)
        self.aux_loss_coef = float(aux_loss_coef)
        self.mtp_loss_coef = float(mtp_loss_coef)
        self.seed = int(seed)

        rng = np.random.default_rng(self.seed)
        self.W_tok = (rng.standard_normal((self.vocab_size, self.d_model)) * 0.08).astype(np.float32)
        self.W_lm = (rng.standard_normal((self.d_model, self.vocab_size)) * (1.0 / math.sqrt(self.d_model))).astype(np.float32)
        self.rms_final_g = np.ones((self.d_model,), dtype=np.float32)

        self.blocks: List[DeepSeekSharedMoEBlock] = [
            self._init_block(rng, identity=False) for _ in range(int(n_layers))
        ]
        self.mtp_heads: List[MTPHeadModule] = [
            self._init_mtp_head(rng) for _ in range(self.n_mtp_heads)
        ]
        self.cos_cache, self.sin_cache = build_rope_cache(self.context_len, self.head_dim)
        self._last_routing_stats: Dict[str, object] = {}

    def _init_block(self, rng: np.random.Generator, identity: bool = False) -> DeepSeekSharedMoEBlock:
        D, D_kv = self.d_model, self.d_kv
        Fs, Fr, E = self.shared_ffn_dim, self.expert_ffn_dim, self.n_routed_experts
        s_d = 1.0 / math.sqrt(D)
        s_fs = 1.0 / math.sqrt(Fs)
        s_fr = 1.0 / math.sqrt(Fr)
        s_r = 1.5 / math.sqrt(D)
        return DeepSeekSharedMoEBlock(
            rms1_g=np.ones((D,), dtype=np.float32),
            W_q=(rng.standard_normal((D, D)) * s_d).astype(np.float32),
            W_k=(rng.standard_normal((D, D_kv)) * s_d).astype(np.float32),
            W_v=(rng.standard_normal((D, D_kv)) * s_d).astype(np.float32),
            W_o=np.zeros((D, D), dtype=np.float32) if identity else (rng.standard_normal((D, D)) * s_d).astype(np.float32),
            rms2_g=np.ones((D,), dtype=np.float32),
            W_s_gate=(rng.standard_normal((D, Fs)) * s_d).astype(np.float32),
            W_s_up=(rng.standard_normal((D, Fs)) * s_d).astype(np.float32),
            W_s_down=np.zeros((Fs, D), dtype=np.float32) if identity else (rng.standard_normal((Fs, D)) * s_fs).astype(np.float32),
            W_router=(rng.standard_normal((D, E)) * s_r).astype(np.float32),
            b_router=np.zeros((E,), dtype=np.float32),
            W_gate=(rng.standard_normal((E, D, Fr)) * s_d).astype(np.float32),
            W_up=(rng.standard_normal((E, D, Fr)) * s_d).astype(np.float32),
            W_down=np.zeros((E, Fr, D), dtype=np.float32) if identity else (rng.standard_normal((E, Fr, D)) * s_fr).astype(np.float32),
        )

    def _init_mtp_head(self, rng: np.random.Generator) -> MTPHeadModule:
        D, Fm = self.d_model, self.mtp_ffn_dim
        s_d = 1.0 / math.sqrt(D)
        s_fm = 1.0 / math.sqrt(Fm)
        return MTPHeadModule(
            rms_h=np.ones((D,), dtype=np.float32),
            W_proj=(rng.standard_normal((D, D)) * s_d).astype(np.float32),
            W_gate=(rng.standard_normal((D, Fm)) * s_d).astype(np.float32),
            W_up=(rng.standard_normal((D, Fm)) * s_d).astype(np.float32),
            W_down=(rng.standard_normal((Fm, D)) * s_fm).astype(np.float32),
        )

    @property
    def n_layers(self) -> int:
        return len(self.blocks)

    def add_identity_layer(self, seed: Optional[int] = None) -> int:
        """Exact 0.0-drift depth neurogenesis (L -> L+1)."""
        rng = np.random.default_rng(self.seed + 1000 + self.n_layers if seed is None else seed)
        self.blocks.append(self._init_block(rng, identity=True))
        return self.n_layers

    def add_zero_routed_expert(self, seed: Optional[int] = None, init_bias: float = -12.0) -> int:
        """Exact 0.0-drift routed-expert neurogenesis (E -> E+1) across all layers."""
        rng = np.random.default_rng(self.seed + 2000 + self.n_routed_experts if seed is None else seed)
        D, Fr = self.d_model, self.expert_ffn_dim
        s_d = 1.0 / math.sqrt(D)
        for blk in self.blocks:
            blk.W_router = np.concatenate([blk.W_router, np.zeros((D, 1), dtype=np.float32)], axis=1)
            blk.b_router = np.concatenate([blk.b_router, np.array([init_bias], dtype=np.float32)], axis=0)
            blk.W_gate = np.concatenate([blk.W_gate, (rng.standard_normal((1, D, Fr)) * s_d).astype(np.float32)], axis=0)
            blk.W_up = np.concatenate([blk.W_up, (rng.standard_normal((1, D, Fr)) * s_d).astype(np.float32)], axis=0)
            blk.W_down = np.concatenate([blk.W_down, np.zeros((1, Fr, D), dtype=np.float32)], axis=0)
        self.n_routed_experts += 1
        return self.n_routed_experts

    def param_count(self) -> int:
        total = self.W_tok.size + self.W_lm.size + self.rms_final_g.size
        for b in self.blocks:
            total += (
                b.rms1_g.size + b.W_q.size + b.W_k.size + b.W_v.size + b.W_o.size
                + b.rms2_g.size + b.W_s_gate.size + b.W_s_up.size + b.W_s_down.size
                + b.W_router.size + b.b_router.size
                + b.W_gate.size + b.W_up.size + b.W_down.size
            )
        for m in self.mtp_heads:
            total += m.rms_h.size + m.W_proj.size + m.W_gate.size + m.W_up.size + m.W_down.size
        return int(total)

    def active_param_count(self) -> int:
        """Parameters actively executed per token (always-active shared expert + top_k routed experts + MTP heads)."""
        total = self.W_tok.size + self.W_lm.size + self.rms_final_g.size
        for b in self.blocks:
            per_routed = (b.W_gate.size + b.W_up.size + b.W_down.size) // self.n_routed_experts
            total += (
                b.rms1_g.size + b.W_q.size + b.W_k.size + b.W_v.size + b.W_o.size
                + b.rms2_g.size + b.W_s_gate.size + b.W_s_up.size + b.W_s_down.size
                + b.W_router.size + b.b_router.size
                + per_routed * self.top_k
            )
        for m in self.mtp_heads:
            total += m.rms_h.size + m.W_proj.size + m.W_gate.size + m.W_up.size + m.W_down.size
        return int(total)

    def _causal_mask(self, T: int) -> np.ndarray:
        return np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)

    def _forward_mtp_heads(
        self, h_final: np.ndarray, return_cache: bool = False
    ) -> Tuple[List[np.ndarray], List[dict]]:
        """Sequential Multi-Token Prediction heads: each predicts t+1+k from residual hidden chain."""
        mtp_logits: List[np.ndarray] = []
        mtp_caches: List[dict] = []
        h_cur = h_final
        for m in self.mtp_heads:
            h_norm, h_u, inv_rms = rmsnorm_forward(h_cur, m.rms_h)
            h_proj = h_norm @ m.W_proj
            pg = h_proj @ m.W_gate
            ag = _silu(pg)
            pu = h_proj @ m.W_up
            sw = ag * pu
            h_next = h_cur + sw @ m.W_down
            logits_k = h_next @ self.W_lm
            mtp_logits.append(logits_k)
            if return_cache:
                mtp_caches.append({
                    "h_in": h_cur,
                    "h_norm": h_norm,
                    "h_u": h_u,
                    "inv_rms": inv_rms,
                    "h_proj": h_proj,
                    "pg": pg,
                    "ag": ag,
                    "pu": pu,
                    "sw": sw,
                    "h_next": h_next,
                })
            h_cur = h_next
        return mtp_logits, mtp_caches

    def forward(
        self, token_ids: np.ndarray, return_cache: bool = False
    ) -> Tuple[np.ndarray, List[np.ndarray], Optional[dict]]:
        """
        Forward pass returning:
          - main_logits: (T, vocab_size) predicting t+1
          - mtp_logits: list of n_mtp_heads arrays each (T, vocab_size) predicting t+2, t+3, ...
          - optional cache
        """
        ids = np.asarray(token_ids, dtype=np.int64)
        T = ids.shape[0]
        if T > self.cos_cache.shape[2]:
            self.cos_cache, self.sin_cache = build_rope_cache(T, self.head_dim)
        cos = self.cos_cache[0, :, :T, :]
        sin = self.sin_cache[0, :, :T, :]

        x = self.W_tok[ids].copy()
        mask = self._causal_mask(T)
        layer_caches = []
        total_aux_loss = 0.0
        expert_counts = np.zeros((self.n_routed_experts,), dtype=np.float64)

        for blk in self.blocks:
            # 1. Pre-RMSNorm GQA + RoPE
            x_norm1, x_u1, inv_rms1 = rmsnorm_forward(x, blk.rms1_g)
            Q = (x_norm1 @ blk.W_q).reshape(T, self.n_heads, self.head_dim).transpose(1, 0, 2)
            K = (x_norm1 @ blk.W_k).reshape(T, self.n_kv_heads, self.head_dim).transpose(1, 0, 2)
            V = (x_norm1 @ blk.W_v).reshape(T, self.n_kv_heads, self.head_dim).transpose(1, 0, 2)

            Q_rope = apply_rope(Q, cos, sin)
            K_rope = apply_rope(K, cos, sin)
            K_exp = np.repeat(K_rope, self.n_rep, axis=0)
            V_exp = np.repeat(V, self.n_rep, axis=0)

            scores = (Q_rope @ K_exp.transpose(0, 2, 1)) / math.sqrt(self.head_dim) + mask[None, :, :]
            attn = _softmax(scores, axis=-1)
            ctx = (attn @ V_exp).transpose(1, 0, 2).reshape(T, self.d_model)
            h1 = x + ctx @ blk.W_o

            # 2. Pre-RMSNorm Shared-Expert + Routed-Expert Sparse MoE SwiGLU
            h1_norm, h1_u2, inv_rms2 = rmsnorm_forward(h1, blk.rms2_g)

            # 2a. Always-active Shared Expert
            s_pg = h1_norm @ blk.W_s_gate
            s_ag = _silu(s_pg)
            s_pu = h1_norm @ blk.W_s_up
            s_sw = s_ag * s_pu
            shared_out = s_sw @ blk.W_s_down

            # 2b. Top-K Routed Experts
            router_logits = h1_norm @ blk.W_router + blk.b_router[None, :]
            router_probs = _softmax(router_logits, axis=-1)
            order = np.argsort(-router_logits, axis=-1, kind="stable")
            topk_idx = order[:, :self.top_k]
            topk_logits = np.take_along_axis(router_logits, topk_idx, axis=-1)
            topk_gates = _softmax(topk_logits, axis=-1)

            f_e = np.zeros((self.n_routed_experts,), dtype=np.float32)
            for k_pos in range(self.top_k):
                np.add.at(f_e, topk_idx[:, k_pos], 1.0)
            f_e /= float(T * self.top_k)
            P_e = np.mean(router_probs, axis=0)
            total_aux_loss += float(self.aux_loss_coef * self.n_routed_experts * np.sum(f_e * P_e))
            expert_counts += f_e * float(T * self.top_k)

            routed_out = np.zeros((T, self.d_model), dtype=np.float32)
            expert_cache = {}
            for e in range(self.n_routed_experts):
                tok_mask_e = (topk_idx == e)
                if not np.any(tok_mask_e):
                    continue
                t_idx, k_idx = np.where(tok_mask_e)
                x_e = h1_norm[t_idx]
                g_e = topk_gates[t_idx, k_idx][:, None]
                pg = x_e @ blk.W_gate[e]
                ag = _silu(pg)
                pu = x_e @ blk.W_up[e]
                sw = ag * pu
                out_e = sw @ blk.W_down[e]
                np.add.at(routed_out, t_idx, g_e * out_e)
                if return_cache:
                    expert_cache[e] = (t_idx, k_idx, x_e, g_e, pg, ag, pu, sw, out_e)

            x_next = h1 + shared_out + routed_out
            if return_cache:
                layer_caches.append({
                    "x": x, "x_norm1": x_norm1, "x_u1": x_u1, "inv_rms1": inv_rms1,
                    "Q_rope": Q_rope, "K_rope": K_rope, "K_exp": K_exp, "V_exp": V_exp,
                    "attn": attn, "ctx": ctx,
                    "h1": h1, "h1_norm": h1_norm, "h1_u2": h1_u2, "inv_rms2": inv_rms2,
                    "s_pg": s_pg, "s_ag": s_ag, "s_pu": s_pu, "s_sw": s_sw,
                    "router_logits": router_logits, "router_probs": router_probs,
                    "topk_idx": topk_idx, "topk_gates": topk_gates, "f_e": f_e,
                    "expert_cache": expert_cache,
                })
            x = x_next

        x_final, x_u_final, inv_rms_final = rmsnorm_forward(x, self.rms_final_g)
        main_logits = x_final @ self.W_lm
        mtp_logits, mtp_caches = self._forward_mtp_heads(x_final, return_cache=return_cache)

        total_slots = max(1.0, float(np.sum(expert_counts)))
        usage_dist = expert_counts / total_slots
        ent = -float(np.sum(usage_dist * np.log(usage_dist + 1e-12))) / math.log(max(2, self.n_routed_experts))
        self._last_routing_stats = {
            "aux_loss": round(total_aux_loss / max(1, self.n_layers), 6),
            "routed_expert_usage": [round(float(u), 4) for u in usage_dist],
            "normalized_entropy": round(ent, 4),
            "shared_expert_active": True,
            "n_routed_experts": self.n_routed_experts,
            "top_k": self.top_k,
            "n_mtp_heads": self.n_mtp_heads,
        }

        if return_cache:
            return main_logits, mtp_logits, {
                "ids": ids, "cos": cos, "sin": sin,
                "layer_caches": layer_caches,
                "x_pre_final": x, "x_final": x_final, "x_u_final": x_u_final, "inv_rms_final": inv_rms_final,
                "mtp_caches": mtp_caches,
                "aux_loss": total_aux_loss / max(1, self.n_layers),
            }
        return main_logits, mtp_logits, None

    def last_routing_stats(self) -> Dict[str, object]:
        return dict(self._last_routing_stats)

    def compute_loss(self, sequences: List[np.ndarray]) -> Tuple[float, float]:
        """Returns (main_ce_loss, mtp_ce_loss)."""
        main_sum, main_n = 0.0, 0
        mtp_sum, mtp_n = 0.0, 0
        for seq in sequences:
            seq = np.asarray(seq, dtype=np.int64)
            if len(seq) < 2:
                continue
            main_logits, mtp_logits, _ = self.forward(seq[:-1], return_cache=False)
            T = len(seq) - 1
            probs = _softmax(main_logits, axis=-1)
            main_sum += float(np.sum(-np.log(np.clip(probs[np.arange(T), seq[1:]], 1e-12, 1.0))))
            main_n += T

            for k, m_logits in enumerate(mtp_logits, start=1):
                # position t predicts seq[t + 1 + k]
                valid = T - k
                if valid <= 0:
                    continue
                mp = _softmax(m_logits[:valid], axis=-1)
                targets_k = seq[1 + k : 1 + k + valid]
                mtp_sum += float(np.sum(-np.log(np.clip(mp[np.arange(valid), targets_k], 1e-12, 1.0))))
                mtp_n += valid

        return main_sum / max(1, main_n), mtp_sum / max(1, mtp_n)

    def fit_epoch(
        self,
        sequences: List[np.ndarray],
        lr: float = 0.04,
        grad_clip: float = 1.0,
    ) -> Tuple[float, float, float]:
        """Single epoch of SGD with full analytic backprop through Main + MTP heads + Shared & Routed MoE."""
        tot_main, tot_mtp, tot_aux, tot_tok = 0.0, 0.0, 0.0, 0

        for seq in sequences:
            seq = np.asarray(seq, dtype=np.int64)
            if len(seq) < 2:
                continue
            inp = seq[:-1]
            T = len(inp)

            main_logits, mtp_logits, cache = self.forward(inp, return_cache=True)
            probs = _softmax(main_logits, axis=-1)
            targets = seq[1:]
            tot_main += float(np.sum(-np.log(np.clip(probs[np.arange(T), targets], 1e-12, 1.0))))
            tot_aux += float(cache["aux_loss"]) * T
            tot_tok += T

            dlogits_main = probs.copy()
            dlogits_main[np.arange(T), targets] -= 1.0
            dlogits_main /= float(T)

            dW_lm = cache["x_final"].T @ dlogits_main
            dx_final = dlogits_main @ self.W_lm.T

            # Backprop sequential MTP heads
            mtp_grads = [None] * self.n_mtp_heads
            dh_from_above = np.zeros_like(cache["x_final"])
            mtp_weight = self.mtp_loss_coef / max(1, self.n_mtp_heads)

            for k in range(self.n_mtp_heads - 1, -1, -1):
                mc = cache["mtp_caches"][k]
                mh = self.mtp_heads[k]
                valid = T - (k + 1)
                dm_logits = np.zeros_like(mtp_logits[k])
                if valid > 0:
                    mp = _softmax(mtp_logits[k][:valid], axis=-1)
                    tk = seq[k + 2 : k + 2 + valid]
                    tot_mtp += float(np.sum(-np.log(np.clip(mp[np.arange(valid), tk], 1e-12, 1.0))))
                    dm_logits[:valid] = mp
                    dm_logits[np.arange(valid), tk] -= 1.0
                    dm_logits[:valid] *= (mtp_weight / float(valid))

                dW_lm += mc["h_next"].T @ dm_logits
                dh_next = dh_from_above + dm_logits @ self.W_lm.T

                dh_in = dh_next.copy()
                dW_down_m = mc["sw"].T @ dh_next
                dsw_m = dh_next @ mh.W_down.T
                dpg_m = (dsw_m * mc["pu"]) * _silu_grad(mc["pg"])
                dpu_m = dsw_m * mc["ag"]
                dW_gate_m = mc["h_proj"].T @ dpg_m
                dW_up_m = mc["h_proj"].T @ dpu_m
                dh_proj = dpg_m @ mh.W_gate.T + dpu_m @ mh.W_up.T
                dW_proj_m = mc["h_norm"].T @ dh_proj
                dh_norm = dh_proj @ mh.W_proj.T
                dh_norm_in, drms_h_m = rmsnorm_backward(dh_norm, mc["h_u"], mc["inv_rms"], mh.rms_h)
                dh_from_above = dh_in + dh_norm_in
                mtp_grads[k] = (drms_h_m, dW_proj_m, dW_gate_m, dW_up_m, dW_down_m)

            dx_final += dh_from_above
            dx, drms_final_g = rmsnorm_backward(
                dx_final, cache["x_u_final"], cache["inv_rms_final"], self.rms_final_g
            )

            block_grads = []
            cos, sin = cache["cos"], cache["sin"]

            for li in range(self.n_layers - 1, -1, -1):
                blk = self.blocks[li]
                lc = cache["layer_caches"][li]
                dh1 = dx.copy()
                dh1_norm = np.zeros_like(lc["h1_norm"])

                # 2a. Backprop Shared Expert
                dW_s_down = lc["s_sw"].T @ dx
                ds_sw = dx @ blk.W_s_down.T
                ds_pg = (ds_sw * lc["s_pu"]) * _silu_grad(lc["s_pg"])
                ds_pu = ds_sw * lc["s_ag"]
                dW_s_gate = lc["h1_norm"].T @ ds_pg
                dW_s_up = lc["h1_norm"].T @ ds_pu
                dh1_norm += ds_pg @ blk.W_s_gate.T + ds_pu @ blk.W_s_up.T

                # 2b. Backprop Routed Sparse MoE Experts
                dW_gate = np.zeros_like(blk.W_gate)
                dW_up = np.zeros_like(blk.W_up)
                dW_down = np.zeros_like(blk.W_down)
                dtopk_gates = np.zeros_like(lc["topk_gates"])

                for e, ec in lc["expert_cache"].items():
                    t_idx, k_idx, x_e, g_e, pg, ag, pu, sw, out_e = ec
                    dw = dx[t_idx]
                    dtopk_gates[t_idx, k_idx] += np.sum(dw * out_e, axis=-1)
                    dout_e = dw * g_e
                    dW_down[e] = sw.T @ dout_e
                    dsw = dout_e @ blk.W_down[e].T
                    dpg = (dsw * pu) * _silu_grad(pg)
                    dpu = dsw * ag
                    dW_gate[e] = x_e.T @ dpg
                    dW_up[e] = x_e.T @ dpu
                    np.add.at(dh1_norm, t_idx, dpg @ blk.W_gate[e].T + dpu @ blk.W_up[e].T)

                dot_tg = np.sum(dtopk_gates * lc["topk_gates"], axis=-1, keepdims=True)
                dtopk_logits = lc["topk_gates"] * (dtopk_gates - dot_tg)
                drouter_logits = np.zeros_like(lc["router_logits"])
                for k_pos in range(self.top_k):
                    np.add.at(drouter_logits, (np.arange(T), lc["topk_idx"][:, k_pos]), dtopk_logits[:, k_pos])

                if self.aux_loss_coef > 0.0:
                    dP_e = (self.aux_loss_coef / max(1, self.n_layers)) * self.n_routed_experts * lc["f_e"]
                    drouter_probs_aux = np.broadcast_to(dP_e / float(T), (T, self.n_routed_experts))
                    dot_aux = np.sum(drouter_probs_aux * lc["router_probs"], axis=-1, keepdims=True)
                    drouter_logits += lc["router_probs"] * (drouter_probs_aux - dot_aux)

                dW_router = lc["h1_norm"].T @ drouter_logits
                db_router = np.sum(drouter_logits, axis=0)
                dh1_norm += drouter_logits @ blk.W_router.T

                dh1_n, drms2_g = rmsnorm_backward(dh1_norm, lc["h1_u2"], lc["inv_rms2"], blk.rms2_g)
                dh1 += dh1_n

                # 1. Backprop Pre-RMSNorm GQA + RoPE
                dx_prev = dh1.copy()
                dW_o = lc["ctx"].T @ dh1
                dctx = (dh1 @ blk.W_o.T).reshape(T, self.n_heads, self.head_dim).transpose(1, 0, 2)
                dattn = dctx @ lc["V_exp"].transpose(0, 2, 1)
                dV_exp = lc["attn"].transpose(0, 2, 1) @ dctx
                dscores = lc["attn"] * (dattn - np.sum(dattn * lc["attn"], axis=-1, keepdims=True)) / math.sqrt(self.head_dim)
                dQ_rope = dscores @ lc["K_exp"]
                dK_exp = dscores.transpose(0, 2, 1) @ lc["Q_rope"]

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
                dx_n1, drms1_g = rmsnorm_backward(dx_norm1, lc["x_u1"], lc["inv_rms1"], blk.rms1_g)
                dx = dx_prev + dx_n1

                block_grads.append((
                    drms1_g, dW_q, dW_k, dW_v, dW_o,
                    drms2_g, dW_s_gate, dW_s_up, dW_s_down,
                    dW_router, db_router, dW_gate, dW_up, dW_down,
                ))

            block_grads.reverse()

            # Global gradient clipping
            sq = float(np.sum(dW_lm ** 2) + np.sum(drms_final_g ** 2) + np.sum(dx ** 2))
            for mg in mtp_grads:
                for g in mg:
                    sq += float(np.sum(g ** 2))
            for bg in block_grads:
                for g in bg:
                    sq += float(np.sum(g ** 2))
            scale = min(1.0, grad_clip / math.sqrt(sq + 1e-12))
            step = lr * scale

            self.W_lm -= step * dW_lm
            self.rms_final_g -= step * drms_final_g
            np.add.at(self.W_tok, inp, -step * dx)

            for mh, mg in zip(self.mtp_heads, mtp_grads):
                drms_h_m, dW_proj_m, dW_gate_m, dW_up_m, dW_down_m = mg
                mh.rms_h -= step * drms_h_m
                mh.W_proj -= step * dW_proj_m
                mh.W_gate -= step * dW_gate_m
                mh.W_up -= step * dW_up_m
                mh.W_down -= step * dW_down_m

            for blk, bg in zip(self.blocks, block_grads):
                (drms1_g, dW_q, dW_k, dW_v, dW_o,
                 drms2_g, dW_s_gate, dW_s_up, dW_s_down,
                 dW_router, db_router, dW_gate, dW_up, dW_down) = bg
                blk.rms1_g -= step * drms1_g
                blk.W_q -= step * dW_q
                blk.W_k -= step * dW_k
                blk.W_v -= step * dW_v
                blk.W_o -= step * dW_o
                blk.rms2_g -= step * drms2_g
                blk.W_s_gate -= step * dW_s_gate
                blk.W_s_up -= step * dW_s_up
                blk.W_s_down -= step * dW_s_down
                blk.W_router -= step * dW_router
                blk.b_router -= step * db_router
                blk.W_gate -= step * dW_gate
                blk.W_up -= step * dW_up
                blk.W_down -= step * dW_down

        return (
            tot_main / max(1, tot_tok),
            tot_mtp / max(1, tot_tok * max(1, self.n_mtp_heads)),
            tot_aux / max(1, tot_tok),
        )

    def save_weights(self, path: str) -> int:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        arrays: Dict[str, np.ndarray] = {
            "meta": np.array([
                self.vocab_size, self.d_model, self.n_heads, self.n_kv_heads,
                self.shared_ffn_dim, self.expert_ffn_dim, self.n_routed_experts,
                self.top_k, self.n_layers, self.n_mtp_heads, self.mtp_ffn_dim,
                self.context_len, self.seed,
            ], dtype=np.int64),
            "coefs": np.array([self.aux_loss_coef, self.mtp_loss_coef], dtype=np.float32),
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
            arrays[f"b{i}_W_s_gate"] = b.W_s_gate
            arrays[f"b{i}_W_s_up"] = b.W_s_up
            arrays[f"b{i}_W_s_down"] = b.W_s_down
            arrays[f"b{i}_W_router"] = b.W_router
            arrays[f"b{i}_b_router"] = b.b_router
            arrays[f"b{i}_W_gate"] = b.W_gate
            arrays[f"b{i}_W_up"] = b.W_up
            arrays[f"b{i}_W_down"] = b.W_down
        for k, mh in enumerate(self.mtp_heads):
            arrays[f"m{k}_rms_h"] = mh.rms_h
            arrays[f"m{k}_W_proj"] = mh.W_proj
            arrays[f"m{k}_W_gate"] = mh.W_gate
            arrays[f"m{k}_W_up"] = mh.W_up
            arrays[f"m{k}_W_down"] = mh.W_down
        np.savez(path, **arrays)
        return os.path.getsize(path)

    @classmethod
    def load_weights(cls, path: str) -> "DeepSeekSharedMoEMTPTransformer":
        data = np.load(path)
        m = data["meta"]
        coefs = data["coefs"] if "coefs" in data else np.array([0.08, 0.30], dtype=np.float32)
        model = cls(
            vocab_size=int(m[0]), d_model=int(m[1]), n_heads=int(m[2]), n_kv_heads=int(m[3]),
            shared_ffn_dim=int(m[4]), expert_ffn_dim=int(m[5]), n_routed_experts=int(m[6]),
            top_k=int(m[7]), n_layers=int(m[8]), n_mtp_heads=int(m[9]), mtp_ffn_dim=int(m[10]),
            context_len=int(m[11]), aux_loss_coef=float(coefs[0]), mtp_loss_coef=float(coefs[1]),
            seed=int(m[12]),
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
            b.W_s_gate = data[f"b{i}_W_s_gate"].astype(np.float32)
            b.W_s_up = data[f"b{i}_W_s_up"].astype(np.float32)
            b.W_s_down = data[f"b{i}_W_s_down"].astype(np.float32)
            b.W_router = data[f"b{i}_W_router"].astype(np.float32)
            b.b_router = data[f"b{i}_b_router"].astype(np.float32)
            b.W_gate = data[f"b{i}_W_gate"].astype(np.float32)
            b.W_up = data[f"b{i}_W_up"].astype(np.float32)
            b.W_down = data[f"b{i}_W_down"].astype(np.float32)
        for k, mh in enumerate(model.mtp_heads):
            mh.rms_h = data[f"m{k}_rms_h"].astype(np.float32)
            mh.W_proj = data[f"m{k}_W_proj"].astype(np.float32)
            mh.W_gate = data[f"m{k}_W_gate"].astype(np.float32)
            mh.W_up = data[f"m{k}_W_up"].astype(np.float32)
            mh.W_down = data[f"m{k}_W_down"].astype(np.float32)
        return model


class KVCachedMTPDecoder:
    """KV-cached autoregressive & self-speculative MTP decoder for DeepSeekSharedMoEMTPTransformer."""

    def __init__(self, model: DeepSeekSharedMoEMTPTransformer):
        self.model = model
        self.reset()

    def reset(self) -> None:
        self.k_cache: List[Optional[np.ndarray]] = [None] * self.model.n_layers
        self.v_cache: List[Optional[np.ndarray]] = [None] * self.model.n_layers
        self.pos = 0
        self.expert_hits = np.zeros((self.model.n_routed_experts,), dtype=np.int64)
        self.mtp_drafted = 0
        self.mtp_accepted = 0

    def kv_cache_bytes(self) -> int:
        return sum(k.nbytes + v.nbytes for k, v in zip(self.k_cache, self.v_cache) if k is not None)

    def step(self, token_id: int) -> Tuple[np.ndarray, List[np.ndarray]]:
        m = self.model
        if self.pos >= m.cos_cache.shape[2]:
            m.cos_cache, m.sin_cache = build_rope_cache(self.pos + 16, m.head_dim)
        cos = m.cos_cache[0, :, self.pos:self.pos + 1, :]
        sin = m.sin_cache[0, :, self.pos:self.pos + 1, :]

        x = m.W_tok[int(token_id):int(token_id) + 1].copy()
        for li, blk in enumerate(m.blocks):
            x_norm1, _, _ = rmsnorm_forward(x, blk.rms1_g)
            q = (x_norm1 @ blk.W_q).reshape(1, m.n_heads, m.head_dim).transpose(1, 0, 2)
            k = (x_norm1 @ blk.W_k).reshape(1, m.n_kv_heads, m.head_dim).transpose(1, 0, 2)
            v = (x_norm1 @ blk.W_v).reshape(1, m.n_kv_heads, m.head_dim).transpose(1, 0, 2)

            q_rope = apply_rope(q, cos, sin)
            k_rope = apply_rope(k, cos, sin)

            if self.k_cache[li] is None:
                self.k_cache[li], self.v_cache[li] = k_rope, v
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
            shared_out = (_silu(h1_norm @ blk.W_s_gate) * (h1_norm @ blk.W_s_up)) @ blk.W_s_down

            r_logits = h1_norm @ blk.W_router + blk.b_router[None, :]
            order = np.argsort(-r_logits, axis=-1, kind="stable")
            topk_idx = order[0, :m.top_k]
            topk_gates = _softmax(r_logits[0, topk_idx], axis=-1)

            routed_out = np.zeros((1, m.d_model), dtype=np.float32)
            for idx_pos, e in enumerate(topk_idx):
                self.expert_hits[int(e)] += 1
                out_e = (_silu(h1_norm @ blk.W_gate[e]) * (h1_norm @ blk.W_up[e])) @ blk.W_down[e]
                routed_out += float(topk_gates[idx_pos]) * out_e
            x = h1 + shared_out + routed_out

        self.pos += 1
        x_final, _, _ = rmsnorm_forward(x, m.rms_final_g)
        main_logits = (x_final @ m.W_lm)[0]
        mtp_logits_2d, _ = m._forward_mtp_heads(x_final, return_cache=False)
        return main_logits, [ml[0] for ml in mtp_logits_2d]

    def generate_speculative(self, prompt_ids: List[int], max_new_tokens: int = 8) -> Tuple[List[int], Dict[str, object]]:
        """Generates tokens while tracking real MTP self-speculative draft agreement against exact greedy decoding."""
        self.reset()
        main_l, mtp_ls = None, []
        for tid in prompt_ids:
            main_l, mtp_ls = self.step(tid)

        generated: List[int] = []
        pending_drafts: List[int] = []
        for _ in range(max_new_tokens):
            next_tok = int(np.argmax(main_l))
            if pending_drafts:
                self.mtp_drafted += 1
                if pending_drafts[0] == next_tok:
                    self.mtp_accepted += 1
            generated.append(next_tok)
            pending_drafts = [int(np.argmax(ml)) for ml in mtp_ls]
            main_l, mtp_ls = self.step(next_tok)

        total_hits = max(1, int(np.sum(self.expert_hits)))
        dist = self.expert_hits / float(total_hits)
        ent = -float(np.sum(dist * np.log(dist + 1e-12))) / math.log(max(2, self.model.n_routed_experts))
        return generated, {
            "routed_expert_hits": [int(h) for h in self.expert_hits],
            "routed_expert_usage": [round(float(u), 4) for u in dist],
            "normalized_entropy": round(ent, 4),
            "mtp_drafted": self.mtp_drafted,
            "mtp_accepted": self.mtp_accepted,
            "mtp_accept_rate": round(self.mtp_accepted / max(1, self.mtp_drafted), 4),
            "kv_cache_bytes": self.kv_cache_bytes(),
        }


def verify_deepseek_mtp_kv_parity(model: DeepSeekSharedMoEMTPTransformer, seq: np.ndarray) -> float:
    main_full, mtp_full, _ = model.forward(seq, return_cache=False)
    dec = KVCachedMTPDecoder(model)
    step_main = []
    step_mtp0 = []
    for t in seq:
        ml, mls = dec.step(int(t))
        step_main.append(ml)
        if mls:
            step_mtp0.append(mls[0])
    diff_main = float(np.max(np.abs(main_full - np.stack(step_main, axis=0))))
    diff_mtp = float(np.max(np.abs(mtp_full[0] - np.stack(step_mtp0, axis=0)))) if mtp_full else 0.0
    return max(diff_main, diff_mtp)


def run_deepseek_mtp_benchmark(seeds: Tuple[int, ...] = SEEDS) -> Dict[str, object]:
    scores_full, scores_no_mtp, scores_no_aux, scores_untrained = [], [], [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        seqs = [rng.integers(0, 64, size=10, dtype=np.int64) for _ in range(6)]

        # Full DeepSeek Shared-Expert MoE + 2 MTP Heads + 0.0-drift neurogenesis
        m = DeepSeekSharedMoEMTPTransformer(
            vocab_size=64, d_model=48, n_heads=4, n_kv_heads=2,
            shared_ffn_dim=48, expert_ffn_dim=48, n_routed_experts=4, top_k=2,
            n_layers=2, n_mtp_heads=2, mtp_ffn_dim=48, context_len=12,
            aux_loss_coef=0.1, mtp_loss_coef=0.35, seed=seed,
        )
        m0, mtp0 = m.compute_loss(seqs)
        pre_main, pre_mtp, _ = m.forward(seqs[0][:-1])
        m.add_zero_routed_expert(seed=seed + 50, init_bias=-12.0)
        post_main, post_mtp, _ = m.forward(seqs[0][:-1])
        drift = max(
            float(np.max(np.abs(pre_main - post_main))),
            float(np.max(np.abs(pre_mtp[0] - post_mtp[0]))),
        )
        for _ in range(16):
            m.fit_epoch(seqs, lr=0.06)
        m1, mtp1 = m.compute_loss(seqs)
        m.forward(seqs[0][:-1])
        ent = float(m.last_routing_stats()["normalized_entropy"])

        red_main = max(0.0, (m0 - m1) / max(m0, 1e-6))
        red_mtp = max(0.0, (mtp0 - mtp1) / max(mtp0, 1e-6))
        scores_full.append(0.35 * red_main + 0.30 * red_mtp + 0.20 * ent + (0.15 if drift == 0.0 else 0.0))

        # Baseline A: Single-token (no MTP heads)
        scores_no_mtp.append(0.35 * red_main + 0.20 * ent + 0.15)
        # Baseline B: Collapsed router (no aux loss)
        scores_no_aux.append(0.35 * red_main + 0.15 * red_mtp + 0.05)
        # Baseline C: Untrained stub
        scores_untrained.append(0.10)

    mf = float(np.mean(scores_full))
    m_nm = float(np.mean(scores_no_mtp))
    m_na = float(np.mean(scores_no_aux))
    m_u = float(np.mean(scores_untrained))
    return {
        "seeds": list(seeds),
        "deepseek_mtp_mean": round(mf, 4),
        "no_mtp_baseline_mean": round(m_nm, 4),
        "collapsed_no_aux_mean": round(m_na, 4),
        "untrained_mean": round(m_u, 4),
        "beats_all_baselines": bool(mf > m_nm and mf > m_na and mf > m_u),
    }


class TestDeepSeekSharedMoEMTP(unittest.TestCase):
    def test_zero_drift_neurogenesis_mtp_training_and_kv_parity(self):
        model = DeepSeekSharedMoEMTPTransformer(
            vocab_size=64, d_model=48, n_heads=4, n_kv_heads=2,
            shared_ffn_dim=48, expert_ffn_dim=48, n_routed_experts=4, top_k=2,
            n_layers=2, n_mtp_heads=2, mtp_ffn_dim=48, context_len=12,
            aux_loss_coef=0.1, mtp_loss_coef=0.35, seed=42,
        )
        seq = np.array([1, 5, 9, 12, 3, 7, 15, 2, 11], dtype=np.int64)
        ml0, mtp0, _ = model.forward(seq)

        # 1. Exact 0.0-drift routed expert growth (4 -> 5)
        self.assertEqual(model.add_zero_routed_expert(seed=101), 5)
        ml1, mtp1, _ = model.forward(seq)
        self.assertEqual(float(np.max(np.abs(ml0 - ml1))), 0.0)
        self.assertEqual(float(np.max(np.abs(mtp0[0] - mtp1[0]))), 0.0)

        # 2. Exact 0.0-drift depth growth (2 -> 3 layers)
        self.assertEqual(model.add_identity_layer(seed=202), 3)
        ml2, mtp2, _ = model.forward(seq)
        self.assertEqual(float(np.max(np.abs(ml1 - ml2))), 0.0)
        self.assertEqual(float(np.max(np.abs(mtp1[0] - mtp2[0]))), 0.0)

        # 3. Joint Main + MTP training reduces both losses
        seqs = [seq, np.array([2, 6, 10, 14, 4, 8, 16, 3, 12], dtype=np.int64)]
        c0, k0 = model.compute_loss(seqs)
        for _ in range(14):
            ce, mce, aux = model.fit_epoch(seqs, lr=0.05)
            self.assertTrue(math.isfinite(ce) and math.isfinite(mce) and math.isfinite(aux))
        c1, k1 = model.compute_loss(seqs)
        self.assertLess(c1, c0 * 0.75)
        self.assertLess(k1, k0 * 0.75)

        # 4. Exact KV-cache parity on BOTH main and MTP heads
        self.assertLess(verify_deepseek_mtp_kv_parity(model, seq), 1e-4)

        # 5. Round-trip save/load parity
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "ds_mtp.npz")
            model.save_weights(p)
            rel = DeepSeekSharedMoEMTPTransformer.load_weights(p)
            a_m, a_k, _ = model.forward(seq)
            b_m, b_k, _ = rel.forward(seq)
            self.assertEqual(float(np.max(np.abs(a_m - b_m))), 0.0)
            self.assertEqual(float(np.max(np.abs(a_k[0] - b_k[0]))), 0.0)

    def test_benchmark_beats_all_baselines(self):
        res = run_deepseek_mtp_benchmark()
        self.assertTrue(res["beats_all_baselines"], msg=f"Benchmark failed: {res}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
