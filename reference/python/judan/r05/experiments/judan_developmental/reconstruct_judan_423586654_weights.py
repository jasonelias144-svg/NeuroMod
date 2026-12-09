#!/usr/bin/env python3
"""Bit-exact reconstruction of Judan-423586654-776 (12L x 100E) from Round 4 checkpoint + sparse patch."""
import sys, numpy as np
from golden_jubilee_unified_transformer_sim import GoldenJubileeUnifiedTransformer

def reconstruct(prev_path, patch_path, out_path):
    m = GoldenJubileeUnifiedTransformer.load_weights(prev_path)
    m.add_zero_routed_expert(seed=149, init_bias=-12.0)
    patch = np.load(patch_path)
    out = {k: patch[k] for k in patch.files if not (k.endswith("__idx") or k.endswith("__val"))}
    for li, blk in enumerate(m.blocks):
        for name, base_arr in [("W_gate", blk.W_gate), ("W_up", blk.W_up), ("W_down", blk.W_down)]:
            key = f"b{li}_{name}"
            if f"{key}__idx" in patch.files:
                arr = base_arr.copy()
                arr[patch[f"{key}__idx"]] = patch[f"{key}__val"]
                out[key] = arr
    np.savez(out_path, **out)

if __name__ == "__main__":
    reconstruct(
        sys.argv[1] if len(sys.argv) > 1 else "models/judan_developmental/judan_421813583_r04_weights.npz",
        sys.argv[2] if len(sys.argv) > 2 else "models/judan_developmental/judan_423586654_r05_sparse_patch.npz",
        sys.argv[3] if len(sys.argv) > 3 else "models/judan_developmental/judan_423586654_r05_weights.npz",
    )
