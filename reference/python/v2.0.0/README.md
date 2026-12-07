# NeuroMod (`v2.0.0`)

**Neuro-Modular / Neuromodulatory Fractal AI Architecture** — a zero-dependency Python 3 reference stack (`dependencies = []`) for neurogenic growth, bounded apoptosis, hierarchical working memory, continual control, intrinsic motivation, heterogeneous multi-agent societies, and interior cognitive simulation.

- **Version:** `2.0.0` (`NeuroModLadder-v2.0.0`, `UMMI-v2`)
- **License:** Apache-2.0
- **External Dependencies:** `0` (Python 3.10+ standard library only)

## Quick Start

```bash
# Inspect version & zero-dependency metadata
python3 neuromod_cli.py version

# Run the complete 17-rung benchmark ladder & export a SHA-256 verified HF release
python3 neuromod_cli.py benchmark --rungs 17 --export-dir ./dist/NeuroMod-O3-v2.0.0

# Verify SHA-256 checksums and zero-shot reload of an exported release
python3 neuromod_cli.py verify ./dist/NeuroMod-O3-v2.0.0

# Run the full 40-module unit test suite
python3 neuromod_cli.py test
```

## Drop-In Multi-Agent Simulation Adapter (`NeuroModSimAdapter`)

For external multi-agent harnesses (such as 44-agent, 11-architecture continuous runs):

```python
from emergent_communication import NeuroModSimAdapter

agent = NeuroModSimAdapter(agent_id="neuromod_01", max_quarantine=32, max_peers_tracked=48)
out = agent.step(
    observation={"domain": "alchemy", "stage": 0, "encode_state": {"category": 2, "mode": 1}},
    incoming_skill_genes=[...],  # Architecture-agnostic UMMI-v2 SkillGene JSON dicts
)
```

## Verified 17-Rung Benchmark Scorecard (`NeuroModLadder-v2.0.0`, `seed=7`)

| Rung | Benchmark | Lower-Order Baseline | NeuroMod Fractal Stack | Gain | Status |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 1 | Sparse Key-Door Maze + World Shift | `0.0%` | **`100.0%`** | `+100.0%` | PASS |
| 2 | Blind POMDP T-Maze (`L=8`) | `15.0%` | **`97.5%`** | `+82.5%` | PASS |
| 3 | Distractor-Poisoned POMDP T-Maze | `21.7%` | **`96.7%`** | `+75.0%` | PASS |
| 4 | Canonical 1-2-AX Hierarchical WM | `70.5%` | **`95.6%`** | `+25.1%` | PASS |
| 5 | Non-Stationary 1-2-AX Rule Reversal | `33.3%` | **`99.2%`** | `+65.9%` | PASS |
| 6 | Continuous POMDP Cart-Pole (Velocities Hidden) | `16.5%` | **`100.0%`** | `+83.5%` | PASS |
| 7 | Continuous Regime Shift ($A \to B \to A$) | `4.5%` | **`100.0%`** | `+95.5%` | PASS |
| 8 | Reward-Free Open-Ended Sandbox (Noisy TV Trap) | `0.0%` | **`100.0%`** | `+100.0%` | PASS |
| 9 | Causal World-Model Dreaming + Mid-Life Shift | `0.0%` | **`100.0%`** | `+100.0%` | PASS |
| 10 | Open-Ended Self-Designing Challenge Architect | `0.0%` | **`80.0%`** | `+80.0%` | PASS |
| 11 | Multi-Agent Heterogeneous Society (44 Agents, 11 Archs) | `0.0%` | **`100.0%`** | `+100.0%` | PASS |
| 12 | Emergent Compositional Language & Dialect Shift | `50.0%` | **`100.0%`** | `+50.0%` | PASS |
| 13 | Homeostatic Division of Labor & Sleep-Wake | `0.0%` | **`100.0%`** | `+100.0%` | PASS |
| 14 | Interior Cognitive Theater & DMN Tapestry | `25.0%` | **`100.0%`** | `+75.0%` | PASS |
| 15 | Subconscious Memory Lake & Chimera Synthesis | `37.5%` | **`100.0%`** | `+62.5%` | PASS |
| 16 | Spontaneous Intuition & Non-Compelling Veto | `20.0%` | **`100.0%`** | `+80.0%` | PASS |
| 17 | Purpose-Aligned Intuition & Goal Re-Tuning | `23.3%` | **`100.0%`** | `+76.7%` | PASS |

## Roadmap for `v3.0.0`
- **Dedicated Multimodal Sensory Input Cortices:** Specialized sensory processing modules for **Visual**, **Auditory**, **Textual**, **Numerical**, and **General / Unclassified** input streams projecting into shared internal representations.
- **Corresponding Motor / Output Modules:** Modality-specific output encoders for action, speech/text, symbolic packets, and structured numeric control.
