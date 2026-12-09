---
license: apache-2.0
library_name: onnxruntime
pipeline_tag: text-generation
tags:
  - neuromod
  - sparse-moe
  - neuro-symbolic
  - onnx
  - pure-numpy
---

# NeuroMod v144.0.0

- **Combined Trained Neural Parameters**: `414,720,579`
- **Sparse MoE Transformer**: `12` layers × `95` routed experts (`23.722x` sparsity, `8.0x` MLA KV compression, `0.0` width-neurogenesis drift)
- **NeurogenicCoderNet MLP**: `H=14784` (`FP32` / `FP16` / `Int8` ONNX Runtime verified)
- **Evidence Status**: `measured on samples` (pure Python 3 + NumPy + ONNX Runtime `1.31.1`)
- **Provenance**: `Made-by: Gemini (AI)` | Technical Lead: `Codex` | Founder: `jasonelias144-svg`

## Publishing from Google Colab
Run Cell 4 of `NeuroMod_v75_Colab_Runner.ipynb` to materialize the full `.onnx` and `.npz` weights, then enable Cell 6 (`RUN_HF_PUSH = True`) with `HF_TOKEN` in Colab Secrets to upload the complete model repository directly to Hugging Face Hub.
