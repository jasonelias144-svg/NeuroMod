# Qwen2.5-Coder-0.5B-Instruct Local Weights Directory

This directory is the default local weight slot for **NeuroMod v26.0.0** (`qwen25_coder_command_module.py`).

## Hydrate Weights (1 Command)

### On Kaggle (Google Quantum AI Competition Notebook)
Attach `qwen-lm/qwen2.5-coder` (transformers / `0.5b-instruct` / `1`) to your notebook, then run:
```bash
python3 hydrate_qwen25_coder_weights.py
```
`qwen25_coder_command_module.py` also auto-detects `/kaggle/input/qwen2.5-coder/transformers/0.5b-instruct/1` directly without copying.

### On a Local Machine (with internet access)
```bash
pip install kagglehub transformers torch
python3 hydrate_qwen25_coder_weights.py
```
This downloads `qwen-lm/qwen2.5-coder/transformers/0.5b-instruct/1` into `models/qwen2.5-coder-0.5b-instruct/` and writes `weights_manifest.json` with SHA-256 checksums.
