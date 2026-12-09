# NeuroMod (`v1.0.0`)

**NeuroMod** (*Neuro-Modular / Neuromodulatory*) is a zero-dependency Python 3 reference implementation of a multi-order **Fractal Modular AI Architecture** built on the **UMMI v2** protocol.

Every component runs exclusively on the Python 3 standard library (`dependencies = []`), combining:
- **Fractal Multi-Order Composition (`Order-1 → Order-2 → Order-3 → Order-N`):** Swappable lower-order substrates, working-memory gating, subsumption, and executive neuromodulation.
- **Neurogenesis & Bounded Apoptosis:** On-demand neuron/colony growth paired with automated pruning so capacity stays strictly bounded across indefinite learning.
- **Continual Learning & Intrinsic Drive:** Synaptic consolidation, motor-colony reuse-before-spawn (zero catastrophic forgetting), Learning Progress curiosity (Noisy TV immunity), internal causal world-model dreaming, and an Order-3 Challenge Architect that designs indefinitely escalating curricula.
- **Portable Hugging Face Releases:** SHA-256–verified model packages (`blueprint.json`, `executive_weights.json`, `benchmarks.json`, YAML Model Card `README.md`, `fractal_model.json`).

## Verified 10-Rung Benchmark Ladder (`NeuroModLadder-v1.0.0`)

| Rung | Benchmark | Lower-Order Baseline | NeuroMod Fractal Stack | Gain | Status |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 1 | Sparse Key-Door Maze + World Shift | `0.0%` (Naive Random Order-1) | **`100.0%`** (Order-2 Adaptive Meta + CLS Replay) | `+100.0%` | PASS |
| 2 | Blind POMDP T-Maze (L=8) | `15.0%` (Stateless Order-1) | **`97.5%`** (Order-2 Working Memory) | `+82.5%` | PASS |
| 3 | Distractor-Poisoned POMDP T-Maze | `21.7%` (Naive Always-Latch Order-2) | **`96.7%`** (RL-Gated Order-2 (Causal Credit)) | `+75.0%` | PASS |
| 4 | Canonical 1-2-AX Hierarchical WM | `70.5%` (Flat Single-Slot Order-2) | **`95.6%`** (Order-3 Executive + Order-2 WM + Order-1) | `+25.1%` | PASS |
| 5 | Non-Stationary 1-2-AX Rule Reversal | `33.3%` (Pre-Shift Shock Accuracy) | **`99.2%`** (Synaptic Consolidation + O1 Set-Shift) | `+65.9%` | PASS |
| 6 | Continuous POMDP Cart-Pole (Velocities Hidden) | `16.5%` (Stateless RBF Order-1) | **`100.0%`** (Order-2 Temporal WM + RBF O1) | `+83.5%` | PASS |
| 7 | Continuous Regime Shift (Actuator Inversion A->B->A) | `4.5%` (Single Colony O2+O1 Retention) | **`100.0%`** (Order-3 Motor Colony Pool (Reuse)) | `+95.5%` | PASS |
| 8 | Reward-Free Open-Ended Sandbox (Noisy TV Trap) | `0.0%` (Naive Novelty Curiosity) | **`100.0%`** (Order-3 Intrinsic Executive + HER) | `+100.0%` | PASS |
| 9 | Causal World-Model Dreaming + Mid-Life Shift | `0.0%` (Habit-Only (No World Model)) | **`100.0%`** (Order-3 World-Model Dreamer) | `+100.0%` | PASS |
| 10 | Open-Ended Self-Designing Challenge Architect | `0.0%` (Direct-to-Hard (18 eps)) | **`80.0%`** (Order-3 Architect (0 eps Zero-Shot)) | `+80.0%` | PASS |

## Quickstart

```bash
# Check version & release metadata
python3 neuromod_cli.py version

# Run the full 10-Rung Benchmark Ladder and export a SHA-256 verified HF release
python3 neuromod_cli.py benchmark --rungs 10 --export-dir ./dist/NeuroMod-O3-v1.0.0

# Verify checksums and zero-shot reload of an exported release
python3 neuromod_cli.py verify ./dist/NeuroMod-O3-v1.0.0

# Run the full test suite (33 test modules, 96 tests)
python3 neuromod_cli.py test
```

## License

Apache License 2.0 — see `LICENSE`.
