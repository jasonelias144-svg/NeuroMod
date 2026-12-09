#!/usr/bin/env python3
"""Reconstruct full 687.26 MB FP32 stage_01_judan_weights.npz bit-exactly from Stage 0 + sparse patch."""
import hashlib, sys, numpy as np

def reconstruct(base_path, patch_path, out_path):
    base = np.load(base_path)
    patch = np.load(patch_path)
    out = {}
    for k in base.files:
        if f"{k}__idx" in patch.files:
            arr = base[k].copy()
            idx = patch[f"{k}__idx"]
            val = patch[f"{k}__val"]
            arr[idx] = val
            out[k] = arr
        elif k in patch.files:
            out[k] = patch[k]
        else:
            out[k] = base[k]
    np.savez(out_path, **out)

if __name__ == "__main__":
    base_p = sys.argv[1] if len(sys.argv) > 1 else "models/neuromod-coder-neurogenic/golden_414m_v144_weights.npz"
    patch_p = sys.argv[2] if len(sys.argv) > 2 else "models/judan_developmental/stage_01_judan_sparse_patch.npz"
    out_p = sys.argv[3] if len(sys.argv) > 3 else "models/judan_developmental/stage_01_judan_weights.npz"
    reconstruct(base_p, patch_p, out_p)
    print("Reconstructed:", out_p)
