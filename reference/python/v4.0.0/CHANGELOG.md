# Changelog

All notable changes to **NeuroMod** are documented in this file.

## [4.0.0] - 2026-12-05

Major release introducing **Embodied Locomotion, Substrate-Agnostic Topological Navigation, 3D Kinematic Stained-Glass Sphere Avatars, Abyssal Fluid Exploration with a Dedicated Jigsaw Worldview Engine, and a Worldview-Linked Cross-Substrate Mission Switcher** — while maintaining **zero external dependencies** (`dependencies = []`) and strict $O(1)$ bounded apoptosis across all motor, topological, social, worldview, and meta-worldview stores.

### New v4.0.0 Benchmark Rungs (Rungs 24–28)
- **Rung 24 (`physics_locomotion_sim.py`):** Pure-Python 8-DoF articulated quadruped rigid-body physics engine (`PlanarQuadrupedPhysicsEngine` — gravity, momentum, Coulomb friction cone, slopes/ripples, bus latency, external shoves, sensor noise), hardware-agnostic `PhysicsBackend` protocol, two-stage Domain Randomization + vestibular reflex + 4 learnable online proprioceptive RMA weights (`90.0%` 5-seed sim-to-real transfer vs `40.0%` baselines; `100.0%` on `seed=7`), and `MotorEngramBank` Apoptosis.
- **Rung 25 (`topological_navigation_sim.py`):** Substrate-agnostic `LocomotionSubstrate` protocol (with `PhysicalSubstrateAdapter` bridging Rung 24) and non-Euclidean logical navigation across fractal directory trees, deceptive decision trees, and dynamically rewiring cyclic graphs using Somatic Branch Credit Assignment, Strategic Macro-Retreat, per-edge-kind Online Topological RMA (`71.0%` 5-seed reach vs `41.0%` BoundedDFS / `29.0%` Greedy; `84.0%` vs `4.0%` on deceptive trees), and `TopologicalEngramBank` Apoptosis.
- **Rung 26 (`sphere_avatar_world.py`):** 3D kinematic lane-map world (no physics engine) with a `RollingSphereAvatar` housing an internal 4-face rotating `StainedGlassTetrahedron` projecting light-color patterns onto the sphere surface alongside live **Audio, Visual, and Text** channels (`97.0%` 5-seed mission completion and `0.915` avg resonance vs `8.0%` RuleBased / `0.0%` StaticBeacon), and `SocialEngramBank` Apoptosis.
- **Rung 27 (`worldview_manta_sim.py`):** Deep-ocean `AbyssalOceanWorld` with a `BioluminescentMantaAvatar` and a dedicated **`JigsawWorldview`** module (coarse sketch → crisp puzzle pieces → local cluster merging → bridge-cell & relational-motif acceleration → live contradiction revision → `AvatarSelfModel` for its own body bias), achieving `61.2%` 5-seed curiosity-gated hidden discovery (`76.4%` worldview clarity, `110.1` unified cluster cells vs `31.2%` BlindScanner / `15.3%` PassiveDrifter) under strict $O(1)$ Worldview Apoptosis.
- **Rung 28 (`cross_substrate_switcher.py`):** Worldview-linked **`NeuroModWorldviewSwitcher`** uniting all four live Rung 24–27 worlds under a persistent, substrate-invariant **`MetaWorldview`** with automatic substrate detection, 4-body schema switching, hostility/clarity prior transfer across portals, and strict $O(1)$ Meta-Piece Apoptosis (`82.8%` 5-seed campaign score and `90.4%` coherence across 20 full 4-world campaigns vs `25.2%` AmnesicSwitch / `24.4%` NaiveSingle).

### Ladder, CLI & Release Artifacts
- Extended `fractal_benchmark_suite.py` and `neuromod_cli.py` to support `--rungs 5 | 10 | 17 | 23 | 28` (`NeuroModLadder-v4.0.0`, default `28`).
- Exported & SHA-256 verified frozen Hugging Face release at `./dist/NeuroMod-O3-v4.0.0`.

## [3.0.0] - 2026-12-05

Major release introducing **Embodied Multimodal Sensory & Creative Output Cortices, Zero-External-Reward Continuous Evolution, the Theory–Practice Dialectic, Expansion–Contraction Fictional Sandbox Creativity, and Multi-Horizon Hierarchical Action Planning** — while maintaining **zero external dependencies** (`dependencies = []`) and strict $O(1)$ bounded apoptosis across all sensory, motor, craft, sandbox, and planning stores.

### New v3.0.0 Benchmark Rungs (Rungs 18–23)
- **Rung 18 (`sensory_cortices.py`):** 5 specialized Sensory Input Cortices (**Visual**, **Auditory**, **Textual**, **Numerical**, and **General Catch-All**), automatic `SensoryThalamusRouter`, reliability-gated cross-modal fusion under sensory jamming, and Sensory Apoptosis under noise floods.
- **Rung 19 (`output_action_cortices.py`):** 5 tabula-rasa Creative Output / Motor Cortices coupled to Rung 18 via an **Efference-Copy Self-Check** loop, supporting cross-modal translation (`sense(A) -> create(B)`), live recovery from physical actuator drift/detuning, and Motor Apoptosis.
- **Rung 20 (`continuous_evolution_engine.py`):** Zero-external-reward **Continuous Evolution Engine** driven by *learning completed through creation*, dynamically unlocking higher-order frontiers (`CROSS_MODAL_SYNTHESIS`, `DETUNED_RECALIBRATION`), quarantining unlearnable `NOISE_TRAP` ("white-noise TV") distractors via Learning Progress, and enforcing Chronicle Apoptosis.
- **Rung 21 (`theory_practice_dialectic.py`):** **Theory–Practice Dialectic** cycling between exemplar study, explicit craft theory, `Draft 0 -> Critique -> Targeted Edit & Rewrite` with rhyme-family stall pivoting, 5 self-designed escalating poetic constraint forms (Couplet → Strict Haiku → ABAB Quatrain → Acrostic Triplet → Enclosed ABBA `STAR` Masterwork), and Craft Apoptosis.
- **Rung 22 (`expansion_contraction_sandbox.py`):** **Expansion–Contraction & Fictional Sandbox** pairing free-rein imaginative brainstorming (`epistemic_status="FICTIONAL_SANDBOX"`) with ruthless reality judgment (`0%` reality contamination, `99.4%–99.5%` toss rate, `100%` clean abstention on impossible tasks, cross-task side-gem salvage, and Sandbox Apoptosis).
- **Rung 23 (`hierarchical_action_planner.py`):** **Multi-Horizon Hierarchical Action Planner** chaining Long-Term Grand Goals → Mid-Term Milestone Chains (via Internal Simulation) → Short-Term Actions, treating `REVIEW_MEMORY` as a first-class internal action to recover from unexpected mid-plan disruptions, automatically renewing to the next Grand Goal upon completion, and bounding plan memory via Plan Apoptosis.

### Ladder, CLI & Release Artifacts
- Extended `fractal_benchmark_suite.py` and `neuromod_cli.py` to support `--rungs 5 | 10 | 17 | 23` (`NeuroModLadder-v3.0.0`, default `23`).
- Exported & SHA-256 verified frozen Hugging Face release at `./dist/NeuroMod-O3-v3.0.0`.

## [2.0.0] - 2026-12-05

Major release extending **NeuroMod** into **Heterogeneous Multi-Agent Societies, Homeostatic Self-Organization, Interior Cognitive Simulation, Subconscious Associative Memory, and Purpose-Aligned Intuition** — while maintaining **zero external dependencies** (`dependencies = []`) and strict $O(1)$ bounded apoptosis across all memory and social stores.

### New v2.0.0 Benchmark Rungs (Rungs 11–17)
- **Rung 11 (`multi_agent_society.py`):** Heterogeneous Multi-Agent Society (`12`-agent core + `44`-agent / `11`-architecture stress test + `100`-epoch continuous endurance check). Introduces portable UMMI-v2 `SkillGene` JSON packets, symmetric double-buffered `SocialMessageBus`, domain-conditioned Bayesian epistemic trust (`trust[peer][domain]`), quarantine + 1-step empirical micro-verification, stale-specialist sanctioning on causal shifts, and strict $O(1)$ social apoptosis.
- **Rung 12 (`emergent_communication.py`):** Emergent Compositional Communication from pure scalar binary joint reward under `6%` channel noise, `100%` zero-shot compositional generalization to unseen holdout combinations, mid-run dialect-shift recovery via Lexicon Apoptosis, plus the drop-in JSON-in/JSON-out `NeuroModSimAdapter` for external multi-agent harnesses.
- **Rung 13 (`homeostatic_division_of_labor.py`):** 4-Hormone Neuromodulatory Homeostasis (Energy, Dopamine, Norepinephrine, Sleep Pressure), intra-epoch cortisol survival reflex, stigmergic response-threshold Division of Labor (`FORAGER`, `SCOUT`, `VERIFIER`, staggered `DREAMER`), and autonomous Sleep–Wake Consolidation + episodic apoptosis across mid-simulation catastrophes.
- **Rung 14 (`interior_simulation_theater.py`):** Interior Cognitive Theater — `ProjectionCanvas` pre-action mental simulation, zero-heuristic `InnerMonologue` branch pruning (`PROPOSE -> SIMULATE -> CRITIQUE -> COMMIT`), and novelty-steered Default-Mode Network (DMN) Fractal Tapestry rehearsing unseen compound crises offline.
- **Rung 15 (`subconscious_memory_lake.py`):** Subconscious Memory Lake ("Below the Water Surface") — non-blocking vague-cue and passive external-stimulus spreading-activation incubation, convergent multi-hop associative recall, divergent compositional Chimera Synthesis (*"blue fish + red wings + cat's tail"*), and Lake Apoptosis under distractor floods.
- **Rung 16 (`intuition_engine.py`):** Spontaneous Intuition Engine (`IntuitionDaemon`) — default-ON background integration of sub-threshold ambient micro-cues into non-compelling `IntuitionNudge` suggestions with conscious red-herring veto arbitration.
- **Rung 17 (`purpose_aligned_intuition.py`):** Purpose-Aligned Intuition — wires `SubconsciousMemoryLake` and `IntuitionDaemon` directly to dynamic self-determined `PrimaryPurposeState` weights, automatically re-tuning unsolicited hunches across internal goal escalations (`GATHER_ENERGY -> DISCOVER_RELIC -> FORGE_ALLIANCE`).

### Ladder, CLI & Release Artifacts
- Extended `fractal_benchmark_suite.py` and `neuromod_cli.py` to support `--rungs 5 | 10 | 17` (`NeuroModLadder-v2.0.0`, default `17`).
- Exported & SHA-256 verified frozen Hugging Face release at `./dist/NeuroMod-O3-v2.0.0`.

## [1.0.0] - 2026-12-05

Initial frozen open-source release of the **NeuroMod** (Neuro-Modular / Neuromodulatory) Fractal AI reference stack (`NeuroModLadder-v1.0.0`, Rungs 1–10, 96 unit tests, zero external dependencies).
