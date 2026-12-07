# Changelog

All notable changes to **NeuroMod** are documented in this file.

## [1.0.0] - 2026-12-05

Initial frozen open-source release of the **NeuroMod** (Neuro-Modular / Neuromodulatory) Fractal AI reference stack. Runs exclusively on the Python 3 standard library (`dependencies = []`).

### Core Fractal Architecture (UMMI v2)
- Multi-order fractal module protocol (`fractal_ummi_v2.py`, `order1_substrate.py`, `order_promotion.py`, `subsumption_kernel.py`).
- Thread-safe scratchpads, SQLite persistent memory, Complementary Learning Systems (CLS), bounded memory eviction, domain classification, parallel consensus/race ensembles, and HTTP gateway (`ummi_gateway.py`, `fractal_serve.py`).
- Self-evolving architecture compiler, mutator, isolated canary promotion/rollback, and SHA-256 verified portable Hugging Face packaging (`fractal_blueprint.py`, `architecture_mutator.py`, `architecture_canary.py`, `self_evolving_runtime.py`, `fractal_package.py`).
- Neurogenic stem-cell differentiation, colony growth, and apoptosis pruning across orders (`neurogenic_kernel.py`, `neurogenic_colony.py`).

### 10-Rung Cognitive, Continuous-Control & Open-Ended Benchmark Ladder
- **Rung 1 (`hard_challenges.py`):** Sparse Key-Door Maze + Non-Stationary World Shift.
- **Rung 2 (`pomdp_memory_challenge.py`):** Blind POMDP T-Maze (`L=8`, `L=15`) Working Memory.
- **Rung 3 (`gated_memory_challenge.py`):** Distractor-Poisoned POMDP T-Maze with RL-Gated Working Memory (Causal Writer Credit).
- **Rung 4 (`hierarchical_12ax_challenge.py`):** Canonical 1-2-AX Hierarchical Working Memory (`O3 + O2 + O1`, staggered 3-timescale maturation).
- **Rung 5 (`executive_reversal_package.py`):** Non-Stationary 1-2-AX Rule Reversal, Synaptic Consolidation & SHA-256 Hugging Face Packaging.
- **Rung 6 (`continuous_pomdp_cartpole.py`):** Velocity-Masked Continuous Cart-Pole with Temporal WM & Continuous RBF Neurogenesis + Apoptosis.
- **Rung 7 (`continuous_regime_shift.py`):** Continuous Actuator Polarity Inversion ($A \to B \to A$) with Order-3 Motor-Colony Reuse-Before-Spawn (0% catastrophic forgetting).
- **Rung 8 (`intrinsic_motivation_sandbox.py`):** Zero-External-Reward Open-Ended Sandbox with Learning Progress, Noisy TV Immunity, Compositional Imagination, and HER.
- **Rung 9 (`world_model_imagination.py`):** Internal Causal World Model, Counterfactual Mental Simulation ("Dreaming"), Self-Escalating Purpose (Tier 1 → Tier 2), and Mid-Life Belief Revision.
- **Rung 10 (`open_ended_curriculum.py`):** Order-3 Open-Ended Challenge Architect designing indefinitely escalating, BFS-verified challenges with inter-generation apoptosis and zero-shot holdout transfer.

### Packaging & CLI
- Added `neuromod_version.py`, `pyproject.toml`, `LICENSE`, `neuromod_cli.py`, and frozen Hugging Face release export (`./dist/NeuroMod-O3-v1.0.0`).
