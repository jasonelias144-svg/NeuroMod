---
license: apache-2.0
library_name: neuromod
tags:
  - neuromod
  - fractal-ai
  - neurogenic
  - working-memory
  - continual-learning
  - intrinsic-motivation
  - open-ended-learning
  - zero-dependency
model-index:
  - name: NeuroMod-O3 (v1.0.0)
    results:
      - task:
          type: reinforcement-learning
          name: NeuroMod 10-Rung Cognitive, Control & Open-Ended Benchmark Ladder
        dataset:
          type: synthetic-benchmark-suite
          name: NeuroModLadder-v1.0.0
        metrics:
          - type: accuracy
            name: "Rung 1 - Sparse Key-Door Maze + World Shift"
            value: 1.0
          - type: accuracy
            name: "Rung 2 - Blind POMDP T-Maze (L=8)"
            value: 0.975
          - type: accuracy
            name: "Rung 3 - Distractor-Poisoned POMDP T-Maze"
            value: 0.967
          - type: accuracy
            name: "Rung 4 - Canonical 1-2-AX Hierarchical WM"
            value: 0.956
          - type: accuracy
            name: "Rung 5 - Non-Stationary 1-2-AX Rule Reversal"
            value: 0.992
          - type: accuracy
            name: "Rung 6 - Continuous POMDP Cart-Pole (Velocities Hidden)"
            value: 1.0
          - type: accuracy
            name: "Rung 7 - Continuous Regime Shift (Actuator Inversion A->B->A)"
            value: 1.0
          - type: accuracy
            name: "Rung 8 - Reward-Free Open-Ended Sandbox (Noisy TV Trap)"
            value: 1.0
          - type: accuracy
            name: "Rung 9 - Causal World-Model Dreaming + Mid-Life Shift"
            value: 1.0
          - type: accuracy
            name: "Rung 10 - Open-Ended Self-Designing Challenge Architect"
            value: 0.8
---

# NeuroMod-O3 (`v1.0.0`)

**NeuroMod-O3** is the official frozen `v1.0.0` release of **NeuroMod** (Neuro-Modular / Neuromodulatory), a zero-dependency, multi-order Fractal AI architecture built on the UMMI v2 protocol. It combines neurogenic growth and apoptosis pruning, RL-gated working memory, Order-3 executive control with synaptic consolidation, continual motor-colony reuse, intrinsic motivation with Noisy TV immunity, causal world-model dreaming, and open-ended self-designing curricula.

## 10-Rung Benchmark Scorecard (`NeuroModLadder-v1.0.0`)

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

## Quickstart (Zero External Dependencies)

```python
from executive_reversal_package import load_executive_package, evaluate_12ax_adversarial

exec_o3, policy, scratchpad, manifest = load_executive_package("./NeuroMod-O3")
assert evaluate_12ax_adversarial(exec_o3, scratchpad, reversed_rules=True)
```
