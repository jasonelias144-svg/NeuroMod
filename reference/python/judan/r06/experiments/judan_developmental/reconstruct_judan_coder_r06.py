#!/usr/bin/env python3
"""Bit-exact loader for NeurogenicCoderNet v2 (H=14848 + SwiGLU Constitutional Highway R=96, 245,914,816 params)."""
import numpy as np
import inside_r06_coder_swiglu_constitutional_highway_kernel_sim as m93

def load_and_forward(base_npz, delta_npz, x_idx):
    b = np.load(base_npz)
    d = np.load(delta_npz)
    old_h = int(d["old_h"][0])
    x_cat = b["E"][x_idx].reshape(len(x_idx), 576)
    h1_old = np.tanh(x_cat @ b["W1"] + b["b1"])
    h2_old = h1_old + np.tanh(h1_old @ b["W2"] + b["b2"])
    h1_new = np.tanh(x_cat @ d["W1_new"] + d["b1_new"])
    h2_new = h1_new + np.tanh(h1_old @ d["W2_right"] + h1_new @ d["W2_bottom"][:, old_h:] + d["b2_new"])
    h_hw, _ = m93.swiglu_highway_forward(
        x_cat, d["W_gate_in"], d["b_gate_in"], d["W_val_in"],
        d["b_val_in"], d["W_gate_out"], d["b_gate_out"], d["gamma_hw"]
    )
    logits = (h2_old + h_hw[:, :old_h]) @ b["W_out"] + (h2_new + h_hw[:, old_h:]) @ d["W_out_new"] + b["b_out"]
    return logits
