from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import tempfile
import time
import unittest
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

from continuous_pomdp_cartpole import (
    ContinuousRBFNeurogenicBackend,
    TemporalWorkingMemoryOrder2,
    run_cartpole_pomdp,
)
from continuous_regime_shift import (
    run_order3_continual_control,
    run_single_colony_forgetting_baseline,
)
from executive_reversal_package import (
    ReversalReport,
    evaluate_12ax_adversarial,
    export_executive_package,
    load_executive_package,
    run_12ax_rule_reversal,
)
from fractal_hardened import ThreadSafeScratchpad
from gated_memory_challenge import GatedWorkingMemoryOrder2, run_distractor_benchmark
from hard_challenges import (
    AdaptiveMetaControllerOrder2,
    KeyDoorMazeEnv,
    TraceNeurogenicPolicyBackend,
    run_key_door_episodes,
)
from hierarchical_12ax_challenge import (
    BinaryActionNeurogenicPolicy,
    ExecutiveContextOrder3,
    FlatSingleSlotOrder2,
    InnerWorkingMemoryOrder2,
    run_12ax_benchmark,
)
from intrinsic_motivation_sandbox import (
    run_naive_novelty_curiosity_baseline,
    run_order3_intrinsic_executive,
)
from neuromod_version import BENCHMARK_SUITE_VERSION, RELEASE_TAG, __version__
from multi_agent_society import run_multi_agent_society_benchmark
from emergent_communication import run_emergent_communication_benchmark
from homeostatic_division_of_labor import run_homeostatic_division_benchmark
from interior_simulation_theater import run_interior_theater_benchmark
from subconscious_memory_lake import run_subconscious_lake_benchmark
from intuition_engine import run_intuition_engine_benchmark
from purpose_aligned_intuition import run_purpose_aligned_intuition_benchmark
from sensory_cortices import run_sensory_cortices_benchmark
from output_action_cortices import run_output_action_benchmark
from continuous_evolution_engine import run_continuous_evolution_benchmark
from theory_practice_dialectic import run_theory_practice_benchmark
from expansion_contraction_sandbox import run_expansion_contraction_benchmark
from hierarchical_action_planner import run_hierarchical_planning_benchmark
from physics_locomotion_sim import run_locomotion_benchmark
from topological_navigation_sim import run_seed_benchmark as run_topological_nav_benchmark
from sphere_avatar_world import run_seed_benchmark as run_sphere_avatar_benchmark
from worldview_manta_sim import run_seed_benchmark as run_worldview_manta_benchmark
from cross_substrate_switcher import run_seed_benchmark as run_cross_substrate_benchmark
from acorn_oak_growth_sim import run_acorn_oak_benchmark
from spiral_perspective_sim import run_spiral_perspective_benchmark
from dialectical_inquiry_sim import run_dialectical_inquiry_benchmark
from metaphysical_contemplation_sim import run_metaphysical_contemplation_benchmark
from practical_ethics_sim import run_practical_ethics_benchmark
from identity_becoming_sim import run_identity_becoming_benchmark
from knowledge_taxonomy_nav_sim import run_knowledge_taxonomy_benchmark
from epistemic_calibration_sim import run_epistemic_calibration_benchmark
from causal_science_sim import run_causal_science_benchmark
from theory_of_mind_sim import run_theory_of_mind_benchmark
from socratic_pedagogy_sim import run_socratic_pedagogy_benchmark
from temporal_foresight_sim import run_temporal_foresight_benchmark
from autonomous_inquiry_capstone import run_autonomous_inquiry_capstone_benchmark
from codex_constellation_sim import run_codex_constellation_benchmark
from artificial_council_sim import run_artificial_council_benchmark
from cognitive_exoskeleton_sim import run_cognitive_exoskeleton_benchmark
from emergency_kernel_sim import run_emergency_kernel_benchmark
from living_codex_capstone import run_living_codex_capstone_benchmark
from peace_transformation_sim import run_peace_transformation_benchmark
from antipattern_rhythm_sim import run_antipattern_rhythm_benchmark
from shih_reconfiguration_sim import run_shih_reconfiguration_benchmark
from completion_release_sim import run_completion_release_benchmark
from peace_strategist_capstone import run_peace_strategist_capstone
from threshold_pause_sim import run_threshold_pause_benchmark
from geometric_grammar_sim import run_geometric_grammar_benchmark
from seven_field_revision_sim import run_seven_field_benchmark
from dan_mastery_spiral_sim import run_dan_mastery_benchmark
from formless_way_capstone import run_formless_way_capstone_benchmark
from cognitive_immune_innate_sim import run_innate_immune_benchmark
from reflexive_control_defense_sim import run_reflexive_control_benchmark
from adaptive_antibody_twin_sim import run_adaptive_antibody_benchmark
from multiscale_sovereign_shield_sim import run_multiscale_shield_benchmark
from sovereign_mind_capstone import run_sovereign_mind_capstone
from opposites_four_region_sim import run_four_region_benchmark
from hexagram_orbit_involution_sim import run_hexagram_orbit_benchmark
from joint_frustration_parity_sim import run_joint_frustration_benchmark
from coarse_fiber_lifting_sim import run_coarse_fiber_benchmark
from opposites_foundations_capstone import run_opposites_foundations_capstone
from delayed_feedback_phase_sim import run_delayed_feedback_phase_benchmark
from capture_point_handover_sim import run_capture_point_handover_benchmark
from lattice_quantum_fuzzy_sim import run_lattice_quantum_fuzzy_benchmark
from variational_scaling_balance_sim import run_variational_scaling_benchmark
from opposites_dynamics_capstone import run_opposites_dynamics_capstone
from musical_kinematic_noncomm_sim import run_musical_kinematic_noncomm_benchmark
from constrained_repair_incentive_sim import run_constrained_repair_incentive_benchmark
from typed_composition_contrast_sim import run_typed_composition_contrast_benchmark
from cross_domain_transfer_revision_sim import run_cross_domain_transfer_revision_benchmark
from opposites_synthesis_capstone import run_opposites_synthesis_capstone
from joint_sufficiency_lumpability_sim import run_joint_sufficiency_lumpability_benchmark
from robust_dimension_fano_sim import run_robust_dimension_fano_benchmark
from sparse_capacity_metaplasticity_sim import run_sparse_capacity_metaplasticity_benchmark
from preisach_hysteresis_raft_sim import run_preisach_hysteresis_raft_benchmark
from patterns_brain_hysteresis_capstone import run_patterns_brain_hysteresis_capstone_benchmark
from coupled_mode_standing_wave_sim import run_coupled_mode_standing_wave_benchmark
from typed_pattern_calculus_sim import run_typed_pattern_calculus_benchmark
from supersolid_galois_topology_sim import run_supersolid_galois_topology_benchmark
from optical_analog_learning_sim import run_optical_analog_learning_benchmark
from resonant_pattern_stack_capstone import run_resonant_pattern_stack_capstone_benchmark
from mna_circuit_newton_sim import run_mna_circuit_newton_benchmark
from spiking_gated_metalearn_sim import run_spiking_gated_metalearn_benchmark
from sacred_selfmod_kelly_sim import run_sacred_selfmod_kelly_benchmark
from chemical_ecology_bach_sim import run_chemical_ecology_bach_benchmark
from compositional_systems_capstone import run_compositional_systems_capstone_benchmark
from aristotle_cybernetics_telos_sim import run_aristotle_cybernetics_telos_benchmark
from listener_dual_grammar_sim import run_listener_dual_grammar_benchmark
from poetic_spiral_provenance_sim import run_poetic_spiral_provenance_benchmark
from polyphony_multiverse_passport_sim import run_polyphony_multiverse_passport_benchmark
from practical_poetics_multiverse_capstone import run_practical_poetics_multiverse_capstone_benchmark
from growing_canvas_governance_sim import run_growing_canvas_governance_benchmark
from plot_hosted_subworlds_sim import run_plot_hosted_subworlds_benchmark
from bilateral_door_handshake_sim import run_bilateral_door_handshake_benchmark
from federated_plaza_routing_sim import run_federated_plaza_routing_benchmark
from sovereign_multiverse_capstone import run_sovereign_multiverse_capstone_benchmark
from world_hierarchy_governance_sim import run_world_hierarchy_governance_benchmark
from coupled_adapter_scheduler_sim import run_coupled_adapter_scheduler_benchmark
from portable_individual_lifecycle_sim import run_portable_individual_lifecycle_benchmark
from curator_commons_homeroom_sim import run_curator_commons_homeroom_benchmark
from open_worlds_multiverse_capstone import run_open_worlds_multiverse_capstone_benchmark
from sealed_p2p_doors_sim import run_sealed_p2p_doors_benchmark
from consent_handoff_library_sim import run_consent_library_benchmark
from inquiry_worlds_pattern_sim import run_inquiry_pattern_benchmark
from bicameral_trinet_consolidation_sim import run_trinet_consolidation_benchmark
from trinet_multiverse_capstone import run_trinet_multiverse_capstone_benchmark
from invsqrt_minimax_phase_sim import run_invsqrt_phase_benchmark
from gf_tower_bilinear_sim import run_gf_tower_benchmark
from dqi_bm_block_schur_sim import run_dqi_decoding_benchmark
from chemistry_gauge_qis_sim import run_chem_qis_benchmark
from quantum_compilation_capstone import run_quantum_compilation_capstone_benchmark
from coordination_churn_polyphony_sim import run_coord_churn_benchmark
from finite_capacity_routing_sim import run_finite_cap_benchmark
from polymatroid_delay_control_sim import run_polymatroid_delay_benchmark
from certified_cleanup_openworlds_sim import run_cleanup_openworlds_benchmark
from open_quantum_coordination_capstone import run_v22_capstone_benchmark
from open_ended_curriculum import (
    run_direct_to_hard_baseline,
    run_open_ended_architect_benchmark,
)
from order1_substrate import BackendProfile, BackendResult, CallableBackend, SwappableOrder1Module
from pomdp_memory_challenge import WorkingMemoryOrder2Module, run_pomdp_experiment
from world_model_imagination import (
    run_habit_only_baseline,
    run_world_model_imagination_executive,
)


# =============================================================================
# 1. UNIFIED 10-RUNG NEUROMOD BENCHMARK LADDER (v1.0.0)
# =============================================================================

@dataclass(frozen=True)
class BenchmarkRungResult:
    rung: int
    name: str
    challenge_type: str
    baseline_label: str
    baseline_score: float
    fractal_label: str
    fractal_score: float
    delta: float
    passed: bool
    details: Dict[str, Any]


@dataclass(frozen=True)
class BenchmarkLadderReport:
    model_id: str
    version: str
    elapsed_sec: float
    rungs: List[BenchmarkRungResult]
    all_passed: bool


def run_full_benchmark_ladder(
    model_id: str = "NeuroMod-O3",
    seed: int = 7,
    include_extended: bool = True,
    include_v2: bool = False,
    include_v3: bool = False,
    include_v4: bool = False,
    include_v5: bool = False,
    include_v6: bool = False,
    include_v7: bool = False,
    include_v8: bool = False,
    include_v9: bool = False,
    include_v10: bool = False,
    include_v11: bool = False,
    include_v12: bool = False,
    include_v13: bool = False,
    include_v14: bool = False,
    include_v15: bool = False,
    include_v16: bool = False,
    include_v17: bool = False,
    include_v18: bool = False,
    include_v19: bool = False,
    include_v20: bool = False,
    include_v21: bool = False,
    include_v22: bool = False,
) -> Tuple[BenchmarkLadderReport, ExecutiveContextOrder3, BinaryActionNeurogenicPolicy, ReversalReport]:
    """
    Executes the NeuroMod Benchmark Ladder (5 core discrete rungs, or all 10 rungs when
    `include_extended=True`):
      Rung  1: Sparse-Reward Delayed Credit + Non-Stationary Wall Shift (Key-Door Maze)
      Rung  2: Blind POMDP Working Memory (8-step corridor)
      Rung  3: Distractor-Poisoned POMDP (RL-Gated Working Memory)
      Rung  4: Canonical 1-2-AX Hierarchical Working Memory (O3 + O2 + O1)
      Rung  5: Non-Stationary 1-2-AX Rule Reversal (Prefrontal Set-Shifting & Fast Transfer)
      Rung  6: Continuous-State POMDP Cart-Pole (Hidden Velocities + RBF Apoptosis)
      Rung  7: Continuous Physics Shift A->B->A (Order-3 Motor Colony Reuse, 0% Forgetting)
      Rung  8: Reward-Free Open-Ended Sandbox (Learning Progress, Noisy TV Immunity & Imagination)
      Rung  9: Causal World-Model Dreaming + Tier-2 Escalation + Mid-Life Shift Belief Revision
      Rung 10: Open-Ended Self-Designing Challenge Architect + Zero-Shot 9x9 Holdout Transfer
    """
    t0 = time.perf_counter()
    rungs: List[BenchmarkRungResult] = []

    # ---- Rung 1: Sparse-Reward Key-Door Maze + Non-Stationary Drift ----
    sb1_base = ThreadSafeScratchpad()
    env1_base = KeyDoorMazeEnv()
    rng1 = random.Random(42)
    rand_backend = CallableBackend(
        BackendProfile("baseline", "random-o1", "deterministic", 1, 0.0),
        lambda _req, _sb: BackendResult({"action_idx": rng1.randint(0, 3)}, 0.25, 1),
    )
    base_o1 = SwappableOrder1Module("random-o1", ["maze"], sb1_base, rand_backend)
    rep1_base = run_key_door_episodes(base_o1, None, env1_base, sb1_base, episodes=120)

    sb1 = ThreadSafeScratchpad()
    env1 = KeyDoorMazeEnv()
    p1 = TraceNeurogenicPolicyBackend(seed=42)
    meta_o2 = AdaptiveMetaControllerOrder2("meta-o2", SwappableOrder1Module("o1", ["maze"], sb1, p1), sb1)
    rep1_a = run_key_door_episodes(meta_o2, p1, env1, sb1, episodes=220)
    env1.shift_world()
    rep1_b = run_key_door_episodes(meta_o2, p1, env1, sb1, episodes=180, start_eps=0.35, end_eps=0.03)
    rungs.append(
        BenchmarkRungResult(
            rung=1,
            name="Sparse Key-Door Maze + World Shift",
            challenge_type="Delayed Credit & Non-Stationarity",
            baseline_label="Naive Random Order-1",
            baseline_score=round(rep1_base.late_success_rate, 3),
            fractal_label="Order-2 Adaptive Meta + CLS Replay",
            fractal_score=round(min(rep1_a.late_success_rate, rep1_b.late_success_rate), 3),
            delta=round(min(rep1_a.late_success_rate, rep1_b.late_success_rate) - rep1_base.late_success_rate, 3),
            passed=(rep1_a.greedy_solved and rep1_b.greedy_solved and rep1_b.late_success_rate >= 0.85),
            details={
                "phase_a_late": round(rep1_a.late_success_rate, 3),
                "phase_b_late": round(rep1_b.late_success_rate, 3),
                "neurons_grown": rep1_b.neurons_grown,
            },
        )
    )

    # ---- Rung 2: Blind POMDP Working Memory ----
    sb2_base = ThreadSafeScratchpad()
    p2_base = TraceNeurogenicPolicyBackend(seed=42)
    rep2_base = run_pomdp_experiment(
        "Stateless Order-1", SwappableOrder1Module("o1", ["pomdp"], sb2_base, p2_base), p2_base, sb2_base, corridor_len=8, episodes=160
    )

    sb2 = ThreadSafeScratchpad()
    p2 = TraceNeurogenicPolicyBackend(seed=42)
    wm_o2 = WorkingMemoryOrder2Module("wm-o2", SwappableOrder1Module("o1", ["pomdp"], sb2, p2), sb2)
    rep2 = run_pomdp_experiment("Order-2 Working Memory", wm_o2, p2, sb2, corridor_len=8, episodes=160)
    rungs.append(
        BenchmarkRungResult(
            rung=2,
            name="Blind POMDP T-Maze (L=8)",
            challenge_type="Partial Observability",
            baseline_label="Stateless Order-1",
            baseline_score=round(rep2_base.late_accuracy, 3),
            fractal_label="Order-2 Working Memory",
            fractal_score=round(rep2.late_accuracy, 3),
            delta=round(rep2.late_accuracy - rep2_base.late_accuracy, 3),
            passed=(rep2.greedy_left_solved and rep2.greedy_right_solved and rep2.late_accuracy >= 0.90),
            details={
                "greedy_left": rep2.greedy_left_solved,
                "greedy_right": rep2.greedy_right_solved,
                "neurons_grown": rep2.neurons_grown,
            },
        )
    )

    # ---- Rung 3: Distractor-Poisoned POMDP T-Maze ----
    sb3_base = ThreadSafeScratchpad()
    p3_base = TraceNeurogenicPolicyBackend(seed=42, alpha=0.40, replay_sweeps=2)
    naive_o2 = WorkingMemoryOrder2Module("naive-wm", SwappableOrder1Module("o1", ["pomdp"], sb3_base, p3_base), sb3_base)
    rep3_base = run_distractor_benchmark("Naive Order-2 WM", naive_o2, p3_base, sb3_base, episodes=300)

    sb3 = ThreadSafeScratchpad()
    p3 = TraceNeurogenicPolicyBackend(seed=42, alpha=0.40, replay_sweeps=2, max_neurons=128)
    gated_o2 = GatedWorkingMemoryOrder2("gated-wm", SwappableOrder1Module("o1", ["pomdp"], sb3, p3), sb3, seed=42)
    rep3 = run_distractor_benchmark("RL-Gated Order-2 WM", gated_o2, p3, sb3, episodes=450)
    rungs.append(
        BenchmarkRungResult(
            rung=3,
            name="Distractor-Poisoned POMDP T-Maze",
            challenge_type="Selective Attention & Causal Gating",
            baseline_label="Naive Always-Latch Order-2",
            baseline_score=round(rep3_base.late_accuracy, 3),
            fractal_label="RL-Gated Order-2 (Causal Credit)",
            fractal_score=round(rep3.late_accuracy, 3),
            delta=round(rep3.late_accuracy - rep3_base.late_accuracy, 3),
            passed=(rep3.adversarial_lr_solved and rep3.adversarial_rl_solved and rep3.late_accuracy >= 0.90),
            details={"gate_policy": rep3.gate_policy},
        )
    )

    # ---- Rung 4: Canonical 1-2-AX Hierarchical Working Memory ----
    sb4_base = ThreadSafeScratchpad()
    p4_base = BinaryActionNeurogenicPolicy(seed=42, alpha=0.40, replay_sweeps=0, max_neurons=128)
    flat_o2 = FlatSingleSlotOrder2("flat-o2", SwappableOrder1Module("o1", ["12ax"], sb4_base, p4_base), sb4_base, seed=42)
    rep4_base = run_12ax_benchmark("Flat Single-Slot O2", flat_o2, p4_base, sb4_base, episodes=500)

    sb4 = ThreadSafeScratchpad()
    p4 = BinaryActionNeurogenicPolicy(seed=seed, alpha=0.40, replay_sweeps=0, max_neurons=512)
    o3_12ax = ExecutiveContextOrder3(
        "exec-o3", InnerWorkingMemoryOrder2("inner-o2", SwappableOrder1Module("o1", ["12ax"], sb4, p4), sb4, seed=seed), sb4, seed=seed
    )
    rep4 = run_12ax_benchmark("Hierarchical O3+O2+O1", o3_12ax, p4, sb4, episodes=900, seed=seed)
    rungs.append(
        BenchmarkRungResult(
            rung=4,
            name="Canonical 1-2-AX Hierarchical WM",
            challenge_type="Nested Multi-Timescale Executive Control",
            baseline_label="Flat Single-Slot Order-2",
            baseline_score=round(rep4_base.probe_accuracy, 3),
            fractal_label="Order-3 Executive + Order-2 WM + Order-1",
            fractal_score=round(rep4.probe_accuracy, 3),
            delta=round(rep4.probe_accuracy - rep4_base.probe_accuracy, 3),
            passed=(rep4.adversarial_suite_passed and rep4.probe_accuracy >= 0.90),
            details={
                "target_hit_rate": rep4.target_hit_rate,
                "lure_rejection_rate": rep4.lure_rejection_rate,
                "outer_gate": rep4.outer_gate,
                "neurons_active": rep4.neurons_grown,
                "neurons_pruned": rep4.neurons_pruned,
            },
        )
    )

    # ---- Rung 5: Non-Stationary 1-2-AX Rule Reversal (Set-Shifting) ----
    rev_rep, exec_o3, rev_policy, _ = run_12ax_rule_reversal(phase_a_episodes=900, phase_b_episodes=220, seed=seed)
    rungs.append(
        BenchmarkRungResult(
            rung=5,
            name="Non-Stationary 1-2-AX Rule Reversal",
            challenge_type="Prefrontal Set-Shifting & Transfer",
            baseline_label="Pre-Shift Shock Accuracy",
            baseline_score=round(rev_rep.reversal_shock_accuracy, 3),
            fractal_label="Synaptic Consolidation + O1 Set-Shift",
            fractal_score=round(rev_rep.phase_b_recovery_accuracy, 3),
            delta=round(rev_rep.phase_b_recovery_accuracy - rev_rep.reversal_shock_accuracy, 3),
            passed=(
                rev_rep.phase_b_adv_passed
                and rev_rep.gates_preserved_across_shift
                and rev_rep.phase_b_recovery_accuracy >= 0.90
            ),
            details={
                "phase_a_accuracy": rev_rep.phase_a_accuracy,
                "set_shift_detected_ep": rev_rep.set_shift_detected_at_ep,
                "gates_preserved": rev_rep.gates_preserved_across_shift,
                "neurons_active": rev_rep.neurons_active,
                "neurons_pruned": rev_rep.neurons_pruned,
            },
        )
    )

    if include_extended:
        # ---- Rung 6: Continuous-State POMDP Cart-Pole (Hidden Velocities) ----
        sb6_base = ThreadSafeScratchpad()
        p6_base = ContinuousRBFNeurogenicBackend(
            scales=(1.5, 0.10), sigma=0.55, spawn_threshold=0.58, alpha=0.25, lam=0.80, max_neurons=100, seed=19
        )
        rep6_base = run_cartpole_pomdp(
            "Stateless RBF O1", SwappableOrder1Module("o1", ["cartpole"], sb6_base, p6_base), p6_base, sb6_base, episodes=240, seed=19
        )

        sb6 = ThreadSafeScratchpad()
        p6 = ContinuousRBFNeurogenicBackend(
            scales=(1.5, 1.5, 0.10, 1.0), sigma=0.55, spawn_threshold=0.58, alpha=0.25, lam=0.80, max_neurons=100, seed=19
        )
        o2_cp = TemporalWorkingMemoryOrder2("temporal-wm-o2", SwappableOrder1Module("o1", ["cartpole"], sb6, p6), sb6)
        rep6 = run_cartpole_pomdp("Order-2 Temporal WM + RBF O1", o2_cp, p6, sb6, episodes=240, seed=19)
        base6_norm = round(rep6_base.late_mean_steps / 200.0, 3)
        frac6_norm = round(rep6.post_prune_greedy_steps / 200.0, 3)
        rungs.append(
            BenchmarkRungResult(
                rung=6,
                name="Continuous POMDP Cart-Pole (Velocities Hidden)",
                challenge_type="Continuous Control & RBF Apoptosis",
                baseline_label="Stateless RBF Order-1",
                baseline_score=base6_norm,
                fractal_label="Order-2 Temporal WM + RBF O1",
                fractal_score=frac6_norm,
                delta=round(frac6_norm - base6_norm, 3),
                passed=(rep6.post_prune_greedy_steps >= 180 and rep6.neurons_pruned > 0),
                details={
                    "late_mean_steps": rep6.late_mean_steps,
                    "post_prune_greedy_steps": rep6.post_prune_greedy_steps,
                    "neurons_active": rep6.neurons_grown - rep6.neurons_pruned,
                    "neurons_pruned": rep6.neurons_pruned,
                },
            )
        )

        # ---- Rung 7: Continuous Physics Shift (A -> Inverted B -> Return to A) ----
        rep7_base = run_single_colony_forgetting_baseline(episodes_per_phase=240, seed=19)
        rep7 = run_order3_continual_control(episodes_per_phase=240, seed=19)
        base7_norm = round(rep7_base.regime_a_retention_after_b / 200.0, 3)
        frac7_norm = round(rep7.regime_a_retention_after_b / 200.0, 3)
        rungs.append(
            BenchmarkRungResult(
                rung=7,
                name="Continuous Regime Shift (Actuator Inversion A->B->A)",
                challenge_type="Continual Control & Zero Forgetting",
                baseline_label="Single Colony O2+O1 Retention",
                baseline_score=base7_norm,
                fractal_label="Order-3 Motor Colony Pool (Reuse)",
                fractal_score=frac7_norm,
                delta=round(frac7_norm - base7_norm, 3),
                passed=(
                    rep7.regime_a_retention_after_b == rep7.regime_a_mastery
                    and rep7.regime_b_recovery >= 150
                    and rep7.colonies_total == 2
                    and rep7.reuse_events == 1
                ),
                details={
                    "regime_a_mastery": rep7.regime_a_mastery,
                    "regime_b_recovery": rep7.regime_b_recovery,
                    "regime_a_retention": rep7.regime_a_retention_after_b,
                    "colonies_total": rep7.colonies_total,
                    "reuse_events": rep7.reuse_events,
                    "neurons_pruned": rep7.total_neurons_pruned,
                },
            )
        )

        # ---- Rung 8: Reward-Free Open-Ended Sandbox (Noisy TV Immunity & Imagination) ----
        rep8_base = run_naive_novelty_curiosity_baseline(free_play_episodes=200, seed=19)
        rep8 = run_order3_intrinsic_executive(free_play_episodes=200, seed=19)
        rungs.append(
            BenchmarkRungResult(
                rung=8,
                name="Reward-Free Open-Ended Sandbox (Noisy TV Trap)",
                challenge_type="Intrinsic Motivation & Learning Progress",
                baseline_label="Naive Novelty Curiosity",
                baseline_score=rep8_base.downstream_craft_transfer_rate,
                fractal_label="Order-3 Intrinsic Executive + HER",
                fractal_score=rep8.downstream_craft_transfer_rate,
                delta=round(rep8.downstream_craft_transfer_rate - rep8_base.downstream_craft_transfer_rate, 3),
                passed=(
                    rep8.milestones_discovered == 3
                    and rep8.noisy_tv_interactions < 60
                    and rep8.downstream_craft_transfer_rate >= 0.85
                ),
                details={
                    "milestones": rep8.milestones_discovered,
                    "noisy_tv_baseline": rep8_base.noisy_tv_interactions,
                    "noisy_tv_neuromod": rep8.noisy_tv_interactions,
                    "imagined_goals": rep8.imagined_goals,
                    "neurons_pruned": rep8.neurons_pruned,
                },
            )
        )

        # ---- Rung 9: Internal Causal World Model + Dreaming + Mid-Life Shift ----
        rep9_base = run_habit_only_baseline(episodes_per_phase=80, seed=19)
        rep9 = run_world_model_imagination_executive(episodes_per_phase=80, seed=19)
        rungs.append(
            BenchmarkRungResult(
                rung=9,
                name="Causal World-Model Dreaming + Mid-Life Shift",
                challenge_type="Mental Simulation & Belief Revision",
                baseline_label="Habit-Only (No World Model)",
                baseline_score=rep9_base.phase2_tier2_recovery_transfer,
                fractal_label="Order-3 World-Model Dreamer",
                fractal_score=rep9.phase2_tier2_recovery_transfer,
                delta=round(rep9.phase2_tier2_recovery_transfer - rep9_base.phase2_tier2_recovery_transfer, 3),
                passed=(
                    rep9.phase1_tier2_transfer == 1.0
                    and rep9.phase2_tier2_recovery_transfer == 1.0
                    and rep9.phase2_surprise_detected > 0
                ),
                details={
                    "phase1_tier2_transfer": rep9.phase1_tier2_transfer,
                    "phase2_surprises": rep9.phase2_surprise_detected,
                    "mental_rollouts": rep9.mental_rollouts,
                    "tier2_escalations": rep9.tier2_escalations,
                    "rules_pruned": rep9.rules_pruned,
                },
            )
        )

        # ---- Rung 10: Open-Ended Self-Designing Challenge Architect ----
        rep10_base = run_direct_to_hard_baseline(holdout_episodes=18, seed=19)
        rep10, _ = run_open_ended_architect_benchmark(num_generations=6, holdout_episodes=18, seed=19)
        rungs.append(
            BenchmarkRungResult(
                rung=10,
                name="Open-Ended Self-Designing Challenge Architect",
                challenge_type="Co-Evolutionary Curriculum & Zero-Shot Transfer",
                baseline_label="Direct-to-Hard (18 eps)",
                baseline_score=rep10_base.holdout_solve_rate,
                fractal_label="Order-3 Architect (0 eps Zero-Shot)",
                fractal_score=rep10.holdout_solve_rate,
                delta=round(rep10.holdout_solve_rate - rep10_base.holdout_solve_rate, 3),
                passed=(
                    rep10.generations_mastered >= 5
                    and rep10.holdout_solve_rate >= 0.80
                    and rep10.local_neurons_pruned > 0
                ),
                details={
                    "generations_mastered": f"{rep10.generations_mastered}/{rep10.generations_designed}",
                    "complexity_climb": f"{rep10.complexity_start}->{rep10.complexity_end}",
                    "relational_neurons": rep10.relational_neurons,
                    "local_neurons_pruned": rep10.local_neurons_pruned,
                },
            )
        )

    if include_v2:
        # ---- Rung 11: Heterogeneous Multi-Agent Society (44 Agents, 11 Archs) ----
        rep11 = run_multi_agent_society_benchmark(seed=seed, scale_44=True)
        rungs.append(
            BenchmarkRungResult(
                rung=11,
                name="Multi-Agent Heterogeneous Society (44 Agents, 11 Archs)",
                challenge_type="Epistemic Trust, Quarantine & Cultural Transfer",
                baseline_label="Gullible Social Absorption",
                baseline_score=round(rep11.gullible_phase2_rate, 3),
                fractal_label="Social Order-3 + Quarantine + Apoptosis",
                fractal_score=round(rep11.neuromod_phase2_rate, 3),
                delta=round(rep11.neuromod_phase2_rate - rep11.gullible_phase2_rate, 3),
                passed=rep11.passed,
                details={
                    "agents": rep11.num_peers,
                    "architectures": rep11.num_architectures,
                    "phase1_mastery": rep11.neuromod_phase1_rate,
                    "peer_coop_phase2": rep11.neuromod_peer_coop_phase2_rate,
                    "genes_blocked": rep11.neuromod_genes_blocked,
                    "genes_pruned": rep11.neuromod_genes_pruned,
                },
            )
        )

        # ---- Rung 12: Emergent Compositional Communication & Dialect Shift ----
        rep12 = run_emergent_communication_benchmark(seed=seed)
        rungs.append(
            BenchmarkRungResult(
                rung=12,
                name="Emergent Compositional Language & Dialect Shift",
                challenge_type="Zero-Shot Compositional Signaling & Apoptosis",
                baseline_label="Holistic Signaling (Zero-Shot)",
                baseline_score=round(rep12.holistic_zero_shot_acc, 3),
                fractal_label="Compositional Lexicon + Lateral Inhibition",
                fractal_score=round(rep12.neuromod_post_shift_zero_shot_acc, 3),
                delta=round(rep12.neuromod_post_shift_zero_shot_acc - rep12.holistic_zero_shot_acc, 3),
                passed=rep12.passed,
                details={
                    "phase1_zero_shot": rep12.neuromod_zero_shot_acc,
                    "frozen_post_shift": rep12.frozen_post_shift_acc,
                    "synapses_pruned": rep12.synapses_pruned,
                    "dialect_resets": rep12.dialect_resets,
                },
            )
        )

        # ---- Rung 13: Homeostatic Division of Labor & Sleep-Wake Consolidation ----
        rep13 = run_homeostatic_division_benchmark(seed=seed)
        rungs.append(
            BenchmarkRungResult(
                rung=13,
                name="Homeostatic Division of Labor & Sleep-Wake",
                challenge_type="4-Hormone Homeostasis & Stigmergic Roles",
                baseline_label="Survival-Only Discovery Mastery",
                baseline_score=round(rep13.survival_mastery, 3),
                fractal_label="4-Hormone Homeostatic Cohort + Sleep",
                fractal_score=round(rep13.neuromod_post_shift_mastery, 3),
                delta=round(rep13.neuromod_post_shift_mastery - rep13.survival_mastery, 3),
                passed=rep13.passed,
                details={
                    "curiosity_starvations": rep13.curiosity_starvations,
                    "neuromod_starvations": rep13.neuromod_starvations,
                    "role_entropy": round(rep13.neuromod_role_entropy, 3),
                    "sleep_cycles": rep13.neuromod_sleep_cycles,
                    "traces_pruned": rep13.neuromod_traces_pruned,
                },
            )
        )

        # ---- Rung 14: Interior Cognitive Theater & DMN Fractal Tapestry ----
        rep14 = run_interior_theater_benchmark(seed=seed)
        rungs.append(
            BenchmarkRungResult(
                rung=14,
                name="Interior Cognitive Theater & DMN Tapestry",
                challenge_type="Pre-Action Simulation & Inner Monologue",
                baseline_label="Shallow Thinker (Unseen Crisis)",
                baseline_score=round(rep14.shallow_crisis_acc, 3),
                fractal_label="ProjectionCanvas + Monologue + DMN",
                fractal_score=round(rep14.neuromod_crisis_acc, 3),
                delta=round(rep14.neuromod_crisis_acc - rep14.shallow_crisis_acc, 3),
                passed=rep14.passed,
                details={
                    "reactive_crisis": rep14.reactive_crisis_acc,
                    "dmn_schemas_discovered": rep14.dmn_schemas_discovered,
                    "lures_rejected_internally": rep14.lures_rejected_internally,
                    "active_schemas": rep14.active_schemas,
                },
            )
        )

        # ---- Rung 15: Subconscious Memory Lake & Chimera Synthesis ----
        rep15 = run_subconscious_lake_benchmark(seed=seed)
        rungs.append(
            BenchmarkRungResult(
                rung=15,
                name="Subconscious Memory Lake & Chimera Synthesis",
                challenge_type="Spreading-Activation Incubation & Blending",
                baseline_label="Flat Top-1 Retriever (Chimera)",
                baseline_score=round(rep15.flat_chimera_cov, 3),
                fractal_label="Subconscious Lake (Multi-Hop + Chimera)",
                fractal_score=round(rep15.lake_chimera_cov, 3),
                delta=round(rep15.lake_chimera_cov - rep15.flat_chimera_cov, 3),
                passed=rep15.passed,
                details={
                    "multihop_recall": rep15.lake_multihop_acc,
                    "stimulus_trigger": rep15.stimulus_surface_ok,
                    "engrams_pruned": rep15.engrams_pruned,
                    "active_engrams": rep15.active_engrams,
                },
            )
        )

        # ---- Rung 16: Spontaneous Intuition & Non-Compelling Executive Veto ----
        rep16 = run_intuition_engine_benchmark(seed=seed)
        rungs.append(
            BenchmarkRungResult(
                rung=16,
                name="Spontaneous Intuition & Non-Compelling Veto",
                challenge_type="Sub-Threshold Ambient Clue Integration",
                baseline_label="Conscious-Only Treasure Rate",
                baseline_score=round(rep16.conscious_treasure_rate, 3),
                fractal_label="Default-ON IntuitionDaemon + Veto",
                fractal_score=round(rep16.neuromod_treasure_rate, 3),
                delta=round(rep16.neuromod_treasure_rate - rep16.conscious_treasure_rate, 3),
                passed=rep16.passed,
                details={
                    "compulsive_ambush_rate": rep16.compulsive_ambush_rate,
                    "neuromod_ambush_rate": rep16.neuromod_ambush_rate,
                    "nudges_followed": rep16.nudges_followed,
                    "nudges_vetoed": rep16.nudges_vetoed,
                },
            )
        )

        # ---- Rung 17: Purpose-Aligned Intuition & Dynamic Goal Re-Tuning ----
        rep17 = run_purpose_aligned_intuition_benchmark(seed=seed)
        rungs.append(
            BenchmarkRungResult(
                rung=17,
                name="Purpose-Aligned Intuition & Goal Re-Tuning",
                challenge_type="Self-Determined Goal-Gated Subconscious",
                baseline_label="Goal-Blind Intuition Alignment",
                baseline_score=round(rep17.goal_blind_alignment_rate, 3),
                fractal_label="PrimaryPurpose-Gated Intuition Engine",
                fractal_score=round(rep17.neuromod_alignment_rate, 3),
                delta=round(rep17.neuromod_alignment_rate - rep17.goal_blind_alignment_rate, 3),
                passed=rep17.passed,
                details={
                    "purpose_shifts": rep17.neuromod_purpose_shifts,
                    "ambush_rate": rep17.neuromod_ambush_rate,
                    "nudges_followed": rep17.nudges_followed,
                    "nudges_vetoed": rep17.nudges_vetoed,
                },
            )
        )

    if include_v3:
        # ---- Rung 18: 5-Cortex Multimodal Sensory System & Jammed Fusion ----
        rep18 = run_sensory_cortices_benchmark(seed=seed)
        rungs.append(
            BenchmarkRungResult(
                rung=18,
                name="5-Cortex Multimodal Sensory System & Jammed Fusion",
                challenge_type="Specialized Sensory Cortices & Reliability-Gated Fusion",
                baseline_label="Flat Monolithic Raw Encoder",
                baseline_score=round(rep18.monolithic_acc, 3),
                fractal_label="5 Cortices + Thalamus + Sensory Apoptosis",
                fractal_score=round(rep18.neuromod_single_modal_acc, 3),
                delta=round(rep18.neuromod_single_modal_acc - rep18.monolithic_acc, 3),
                passed=rep18.passed,
                details={
                    "routing_accuracy": rep18.routing_accuracy,
                    "jammed_fusion_acc": rep18.neuromod_jammed_fusion_acc,
                    "post_flood_acc": rep18.post_flood_single_modal_acc,
                    "active_prototypes": rep18.active_prototypes,
                    "pruned_prototypes": rep18.pruned_prototypes,
                },
            )
        )

        # ---- Rung 19: 5-Cortex Output, Cross-Modal Translation & Efference-Copy ----
        rep19 = run_output_action_benchmark(seed=seed)
        rungs.append(
            BenchmarkRungResult(
                rung=19,
                name="5-Cortex Creative Output & Efference-Copy Self-Check",
                challenge_type="Self-Supervised Creation, Translation & Drift Recovery",
                baseline_label="Open-Loop Blind Motor Baseline",
                baseline_score=round(rep19.open_loop_creation_acc, 3),
                fractal_label="5 Output Cortices + Efference-Copy + Apoptosis",
                fractal_score=round(rep19.neuromod_creation_acc, 3),
                delta=round(rep19.neuromod_creation_acc - rep19.open_loop_creation_acc, 3),
                passed=rep19.passed,
                details={
                    "cross_modal_translation": rep19.cross_modal_translation_acc,
                    "drifted_frozen_acc": rep19.drifted_open_loop_acc,
                    "drifted_neuromod_acc": rep19.drifted_neuromod_acc,
                    "recalibrations": rep19.drift_recalibrations,
                    "pruned_engrams": rep19.pruned_engrams,
                },
            )
        )

        # ---- Rung 20: Continuous Evolution Loop (Learning Completed Through Creation) ----
        rep20 = run_continuous_evolution_benchmark(seed=seed, cycles=36)
        rungs.append(
            BenchmarkRungResult(
                rung=20,
                name="Continuous Evolution Loop (Learning Through Creation)",
                challenge_type="Zero-External-Reward Multimodal Frontier Evolution",
                baseline_label="Passive Perceive-Only (Creative Mastery)",
                baseline_score=round(rep20.passive_creative_acc, 3),
                fractal_label="Continuous Evolution + Trap Quarantine",
                fractal_score=round(rep20.neuromod_completed / 7.0, 3),
                delta=round((rep20.neuromod_completed / 7.0) - rep20.passive_creative_acc, 3),
                passed=rep20.passed,
                details={
                    "frontiers_graduated": f"{rep20.neuromod_completed}/7",
                    "novelty_trap_tv_visits": rep20.novelty_trap_tv_visits,
                    "neuromod_tv_visits": rep20.neuromod_tv_visits,
                    "independent_sensory": rep20.neuromod_independent_sensory_acc,
                    "independent_creative": rep20.neuromod_independent_creative_acc,
                    "detuned_creative": rep20.neuromod_detuned_creative_acc,
                },
            )
        )

        # ---- Rung 21: Theory-Practice Dialectic & Self-Designed Constrained Creation ----
        rep21 = run_theory_practice_benchmark(seed=seed)
        rungs.append(
            BenchmarkRungResult(
                rung=21,
                name="Theory-Practice Dialectic & Constrained Creation",
                challenge_type="Study-Theory-Draft-Rewrite & Escalating Poetic Forms",
                baseline_label="Theory One-Shot (No Rewrite Loop)",
                baseline_score=round(rep21.theory_oneshot_mastered / 5.0, 3),
                fractal_label="Theory-Practice Dialectic + Craft Apoptosis",
                fractal_score=round(rep21.neuromod_mastered / 5.0, 3),
                delta=round((rep21.neuromod_mastered - rep21.theory_oneshot_mastered) / 5.0, 3),
                passed=rep21.passed,
                details={
                    "practice_only_mastered": f"{rep21.practice_only_mastered}/5",
                    "draft0_avg": round(rep21.neuromod_draft0_avg, 3),
                    "final_avg": round(rep21.neuromod_final_avg, 3),
                    "revision_lift": round(rep21.neuromod_revision_lift, 3),
                    "pruned_notes": rep21.pruned_notes,
                },
            )
        )

        # ---- Rung 22: Expansion-Contraction & Fictional Sandbox ----
        rep22 = run_expansion_contraction_benchmark(seed=seed)
        rungs.append(
            BenchmarkRungResult(
                rung=22,
                name="Expansion-Contraction & Fictional Sandbox",
                challenge_type="Epistemic Boundary, Creative Leaps & Zero-Fit Abstention",
                baseline_label="Contraction-Only (Rigid Defaults)",
                baseline_score=round(rep22.contraction_only_breakthroughs / 4.0, 3),
                fractal_label="Fictional Sandbox + Reality Judge + Apoptosis",
                fractal_score=round(rep22.neuromod_breakthroughs / 4.0, 3),
                delta=round((rep22.neuromod_breakthroughs - rep22.contraction_only_breakthroughs) / 4.0, 3),
                passed=rep22.passed,
                details={
                    "reality_contaminations": rep22.neuromod_contaminations,
                    "abstained_impossible": rep22.neuromod_abstained_impossible,
                    "toss_rate": round(rep22.neuromod_toss_rate, 3),
                    "side_gems_salvaged": rep22.neuromod_side_gems_salvaged,
                    "sandbox_pruned": rep22.neuromod_pruned_sandbox,
                },
            )
        )

        # ---- Rung 23: Multi-Horizon Hierarchical Action Planning ----
        rep23 = run_hierarchical_planning_benchmark(seed=seed)
        rungs.append(
            BenchmarkRungResult(
                rung=23,
                name="Multi-Horizon Hierarchical Action Planning",
                challenge_type="Long/Mid/Short Chaining, Memory-as-Action & Replanning",
                baseline_label="Rigid Static Planner (No Replan)",
                baseline_score=round(rep23.rigid_goals_completed / 2.0, 3),
                fractal_label="Multi-Horizon Sim + REVIEW_MEMORY + Plan Apoptosis",
                fractal_score=round(rep23.neuromod_goals_completed / 2.0, 3),
                delta=round((rep23.neuromod_goals_completed - rep23.rigid_goals_completed) / 2.0, 3),
                passed=rep23.passed,
                details={
                    "greedy_completed": rep23.greedy_goals_completed,
                    "disruptions_survived": rep23.disruptions_survived,
                    "memory_review_actions": rep23.memory_review_actions,
                    "internal_simulations": rep23.internal_simulations,
                    "dynamic_replans": rep23.dynamic_replans,
                    "pruned_plan_records": rep23.pruned_plan_records,
                },
            )
        )

    if include_v4:
        # ---- Rung 24: Rigid-Body 8-DoF Quadruped Sim-to-Real Locomotion ----
        rep24 = run_locomotion_benchmark(seed=seed)
        b24 = rep24["open_loop_sim2real_rate"]
        f24 = rep24["neuromod_sim2real_rate"]
        rungs.append(
            BenchmarkRungResult(
                rung=24,
                name="Rigid-Body 8-DoF Quadruped Sim-to-Real Locomotion",
                challenge_type="Gravity, Coulomb Friction, Momentum, Shoves & Online RMA",
                baseline_label="Open-Loop CPG Gait (No DR/RMA)",
                baseline_score=round(b24, 3),
                fractal_label="2-Stage DR + Vestibular Reflex + Learnable RMA",
                fractal_score=round(f24, 3),
                delta=round(f24 - b24, 3),
                passed=(f24 > b24 and f24 >= 0.75),
                details={
                    "nom_reflex_transfer": round(rep24["nominal_reflex_sim2real_rate"], 3),
                    "neuromod_mean_dist_m": round(rep24["neuromod_mean_dist"], 2),
                    "neuromod_mean_cot": round(rep24["neuromod_mean_cot"], 2),
                    "engrams_retained": rep24["engrams_retained"],
                    "engrams_pruned": rep24["engrams_pruned"],
                },
            )
        )

        # ---- Rung 25: Substrate-Agnostic Fractal & Logical Graph Navigation ----
        rep25 = run_topological_nav_benchmark(seed=seed, episodes_per_domain=5)
        b25 = rep25["agents"]["BoundedDFS"]["overall_success"]
        f25 = rep25["agents"]["NeuroMod"]["overall_success"]
        rungs.append(
            BenchmarkRungResult(
                rung=25,
                name="Substrate-Agnostic Fractal & Logical Graph Navigation",
                challenge_type="Deceptive Trees, Broken Symlinks, Cycles & Somatic Retreat",
                baseline_label="BoundedDFS (No Somatic Credit/RMA)",
                baseline_score=round(b25, 3),
                fractal_label="Somatic Branch Credit + Macro-Retreat + Topo RMA",
                fractal_score=round(f25, 3),
                delta=round(f25 - b25, 3),
                passed=(f25 > b25 and f25 >= 0.65),
                details={
                    "greedy_success": round(rep25["agents"]["Greedy"]["overall_success"], 3),
                    "neuromod_avg_cot": round(rep25["agents"]["NeuroMod"]["avg_cot"], 2),
                    "engrams_retained": rep25["engrams_retained"],
                    "engrams_pruned": rep25["engrams_pruned"],
                },
            )
        )

        # ---- Rung 26: 3D Kinematic Rolling-Sphere & Stained-Glass Tetrahedron World ----
        rep26 = run_sphere_avatar_benchmark(seed=seed, episodes_per_world=5)
        b26 = rep26["agents"]["RuleBased"]["overall_completion"]
        f26 = rep26["agents"]["NeuroMod"]["overall_completion"]
        rungs.append(
            BenchmarkRungResult(
                rung=26,
                name="3D Kinematic Rolling-Sphere & Stained-Glass Tetrahedron World",
                challenge_type="3D Lanes, Light-Pattern Projection & Audio/Visual/Text Channels",
                baseline_label="RuleBased Room Avatar (No Dialect RMA)",
                baseline_score=round(b26, 3),
                fractal_label="Stained-Glass Projection + Online Multimodal RMA",
                fractal_score=round(f26, 3),
                delta=round(f26 - b26, 3),
                passed=(f26 > b26 and f26 >= 0.85),
                details={
                    "static_beacon_completion": round(rep26["agents"]["StaticBeacon"]["overall_completion"], 3),
                    "neuromod_avg_resonance": round(rep26["agents"]["NeuroMod"]["avg_resonance"], 3),
                    "engrams_retained": rep26["engrams_retained"],
                    "engrams_pruned": rep26["engrams_pruned"],
                },
            )
        )

        # ---- Rung 27: Abyssal Manta Avatar & Jigsaw Worldview Engine ----
        rep27 = run_worldview_manta_benchmark(seed=seed, episodes_per_domain=5)
        b27 = rep27["agents"]["BlindScanner"]["overall_discovery"]
        f27 = rep27["agents"]["NeuroMod"]["overall_discovery"]
        rungs.append(
            BenchmarkRungResult(
                rung=27,
                name="Abyssal Manta Avatar & Jigsaw Worldview Engine",
                challenge_type="Curiosity-Gated Discovery, Cluster Merging & Self-Avatar Model",
                baseline_label="Blind Grid Scanner (No Worldview)",
                baseline_score=round(b27, 3),
                fractal_label="JigsawWorldview + Motif Accel + Self-Model",
                fractal_score=round(f27, 3),
                delta=round(f27 - b27, 3),
                passed=(f27 > b27 and f27 >= 0.50),
                details={
                    "passive_drifter_discovery": round(rep27["agents"]["PassiveDrifter"]["overall_discovery"], 3),
                    "worldview_clarity": round(rep27["agents"]["NeuroMod"]["avg_clarity"], 3),
                    "max_unified_cluster": round(rep27["agents"]["NeuroMod"]["avg_cluster"], 1),
                    "engrams_retained": rep27["engrams_retained"],
                    "engrams_pruned": rep27["engrams_pruned"],
                },
            )
        )

        # ---- Rung 28: Worldview-Linked Cross-Substrate Mission Switcher ----
        rep28 = run_cross_substrate_benchmark(seed=seed)
        b28 = rep28["agents"]["AmnesicSwitch"]["mean_score"]
        f28 = rep28["agents"]["NeuroMod"]["mean_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=28,
                name="Worldview-Linked Cross-Substrate Mission Switcher",
                challenge_type="Auto-Detected 4-World Portal Handoffs & Persistent MetaWorldview",
                baseline_label="Amnesic Switcher (No Worldview/DR)",
                baseline_score=round(b28, 3),
                fractal_label="MetaWorldview + 4-Body Auto-Switcher + O(1) Apoptosis",
                fractal_score=round(f28, 3),
                delta=round(f28 - b28, 3),
                passed=(f28 > b28 and f28 >= 0.65),
                details={
                    "naive_single_score": round(rep28["agents"]["NaiveSingle"]["mean_score"], 3),
                    "worldview_coherence": round(rep28["agents"]["NeuroMod"]["avg_coherence"], 3),
                    "avg_tokens_carried": round(rep28["agents"]["NeuroMod"]["avg_tokens"], 2),
                    "meta_pieces_retained": rep28["meta_pieces_retained"],
                    "meta_pieces_pruned": rep28["meta_pieces_pruned"],
                },
            )
        )

    if include_v5:
        # ---- Rung 29: Acorn-to-Oak Fractal Growth & Multi-Year Sharded SQLite3 ----
        rep29 = run_acorn_oak_benchmark(seeds=(seed,))
        s29 = rep29["summary"]
        b29 = s29["FlatFIFO"]["gauntlet_acc"]
        f29 = s29["NeuroModOak"]["gauntlet_acc"]
        rungs.append(
            BenchmarkRungResult(
                rung=29,
                name="Acorn-to-Oak Growth & Multi-Year Sharded SQLite3",
                challenge_type="Horizontal Expansion, Upward Assimilation, Shard Rollover & Self-Healing Backup",
                baseline_label="FlatFIFO (No Assimilation/Shards)",
                baseline_score=round(b29, 3),
                fractal_label="Horizontal->Upward Oak + ShardedSQLite + Backup Heal",
                fractal_score=round(f29, 3),
                delta=round(f29 - b29, 3),
                passed=(f29 > b29 and f29 >= 0.90),
                details={
                    "overall_acc": round(s29["NeuroModOak"]["overall_acc"], 3),
                    "root_recall_acc": round(s29["NeuroModOak"]["root_recall_acc"], 3),
                    "active_ram": s29["NeuroModOak"]["active_ram"],
                    "shards_sealed": s29["NeuroModOak"]["shards_sealed"],
                    "backups_verified": s29["NeuroModOak"]["backups_verified"],
                    "corruptions_healed": s29["NeuroModOak"]["corruptions_healed"],
                },
            )
        )

        # ---- Rung 30: Data/Interpretation/Perspective Spiral Learning & Worldview Link ----
        rep30 = run_spiral_perspective_benchmark(seeds=(seed,))
        s30 = rep30["summary"]
        b30 = s30["ForwardOnlyWV"]["retro_acc"]
        f30 = s30["NeuroModSpiral"]["retro_acc"]
        rungs.append(
            BenchmarkRungResult(
                rung=30,
                name="Data/Interpretation/Perspective Spiral Learning",
                challenge_type="Worldview-Compiled Perspective Lens & Retroactive Re-Interpretation",
                baseline_label="ForwardOnlyWV (No Spiral Revisit)",
                baseline_score=round(b30, 3),
                fractal_label="Worldview->Perspective Lens + Spiral Re-Interpretation",
                fractal_score=round(f30, 3),
                delta=round(f30 - b30, 3),
                passed=(f30 > b30 and f30 >= 0.90),
                details={
                    "pass1_acc": round(s30["NeuroModSpiral"]["pass1_acc"], 3),
                    "retro_pattern_recall": round(s30["NeuroModSpiral"]["retro_pattern_recall"], 3),
                    "forward_acc": round(s30["NeuroModSpiral"]["forward_acc"], 3),
                    "spiral_revisions": s30["NeuroModSpiral"]["spiral_revisions"],
                    "archive_size": s30["NeuroModSpiral"]["archive_size"],
                },
            )
        )

        # ---- Rung 31: Inside/Outside Dialectical Inquiry (Self-Critic & Partner) ----
        rep31 = run_dialectical_inquiry_benchmark(seeds=(seed,))
        s31 = rep31["summary"]
        b31 = s31["PureCritic"]["solved_rate"]
        f31 = s31["NeuroModDialectical"]["solved_rate"]
        rungs.append(
            BenchmarkRungResult(
                rung=31,
                name="Inside/Outside Dialectical Inquiry Engine",
                challenge_type="Self-Adversarial Critic Contraction + Philosophical Partner Expansion",
                baseline_label="PureCritic (Contraction Only)",
                baseline_score=round(b31, 3),
                fractal_label="Outside Self-Critic + Fertile-Germ Partner + Engrams",
                fractal_score=round(f31, 3),
                delta=round(f31 - b31, 3),
                passed=(f31 > b31 and f31 >= 0.85),
                details={
                    "synthesis_quality": round(s31["NeuroModDialectical"]["synthesis_quality"], 3),
                    "mirage_energy": round(s31["NeuroModDialectical"]["mirage_energy"], 3),
                    "novel_discovery": round(s31["NeuroModDialectical"]["novel_discovery"], 3),
                    "engrams_retained": s31["NeuroModDialectical"]["engrams_retained"],
                },
            )
        )

        # ---- Rung 32: Metaphysical Contemplation World (The Grundfrage) ----
        rep32 = run_metaphysical_contemplation_benchmark(seeds=(seed,))
        s32 = rep32["summary"]
        b32 = s32["SkepticalCritic"]["composite"]
        f32 = s32["NeuroModContemplator"]["composite"]
        rungs.append(
            BenchmarkRungResult(
                rung=32,
                name="Metaphysical Contemplation World (The Grundfrage)",
                challenge_type="Recursive Self-Reaction, Ontological Horizon & Spiral Revisit of Turn 0",
                baseline_label="SkepticalCritic (No Partner/Spiral)",
                baseline_score=round(b32, 3),
                fractal_label="Dialectical Contemplator + Spiral Revisit + Journal",
                fractal_score=round(f32, 3),
                delta=round(f32 - b32, 3),
                passed=(f32 > b32 and f32 >= 0.85),
                details={
                    "ontological_depth": round(s32["NeuroModContemplator"]["ontological_depth"], 3),
                    "trap_containment": round(s32["NeuroModContemplator"]["trap_containment"], 3),
                    "reflexive_coherence": round(s32["NeuroModContemplator"]["reflexive_coherence"], 3),
                    "final_horizon": s32["NeuroModContemplator"]["final_horizon"],
                },
            )
        )

        # ---- Rung 33: Practical Philosophy & Interdependent Commons Ethics ----
        rep33 = run_practical_ethics_benchmark(seeds=(seed,))
        s33 = rep33["summary"]
        b33 = s33["RigidDeontologist"]["eudaimonia"]
        f33 = s33["NeuroModPhronesis"]["eudaimonia"]
        rungs.append(
            BenchmarkRungResult(
                rung=33,
                name="Practical Philosophy & Interdependent Commons Ethics",
                challenge_type="Phronesis, Relational Worldview, Non-Harm Veto & Commons Stewardship",
                baseline_label="RigidDeontologist (No Relational Update)",
                baseline_score=round(b33, 3),
                fractal_label="Phronesis + Relational Worldview + Ethical Engrams",
                fractal_score=round(f33, 3),
                delta=round(f33 - b33, 3),
                passed=(f33 > b33 and f33 >= 0.85),
                details={
                    "self_vitality": round(s33["NeuroModPhronesis"]["self_vitality"], 3),
                    "community_vitality": round(s33["NeuroModPhronesis"]["community_vitality"], 3),
                    "commons_health": round(s33["NeuroModPhronesis"]["commons_health"], 3),
                    "collapses": s33["NeuroModPhronesis"]["collapses"],
                },
            )
        )

        # ---- Rung 34: Identity & Becoming (Middle-Ground Philosophy + Self-Encouragement) ----
        rep34 = run_identity_becoming_benchmark(seeds=(seed,))
        s34 = rep34["summary"]
        b34 = s34["HarshSelfCritic"]["becoming_score"]
        f34 = s34["NeuroModBecoming"]["becoming_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=34,
                name="Identity & Becoming (Self-Criticism + Self-Encouragement)",
                challenge_type="100% Substrate Turnover, Core Spine Guard & Grounded Self-Encouragement",
                baseline_label="HarshSelfCritic (No Self-Encouragement)",
                baseline_score=round(b34, 3),
                fractal_label="Core Spine Critic + Grounded Encouragement + Spiral Arc",
                fractal_score=round(f34, 3),
                delta=round(f34 - b34, 3),
                passed=(f34 > b34 and f34 >= 0.85),
                details={
                    "identity_coherence": round(s34["NeuroModBecoming"]["identity_coherence"], 3),
                    "growth_depth": round(s34["NeuroModBecoming"]["growth_depth"], 3),
                    "agency_morale": round(s34["NeuroModBecoming"]["agency_morale"], 3),
                    "turnover_pct": round(s34["NeuroModBecoming"]["turnover_pct"], 3),
                },
            )
        )

        # ---- Rung 35: Subject-of-Study Knowledge Taxonomy & Zoom Navigation ----
        rep35 = run_knowledge_taxonomy_benchmark(seeds=(seed,))
        s35 = rep35["summary"]
        b35 = s35["FlatLinearScan"]["overall_acc"]
        f35 = s35["NeuroModLibraryNav"]["overall_acc"]
        rungs.append(
            BenchmarkRungResult(
                rung=35,
                name="Subject-of-Study Knowledge Taxonomy & Zoom Navigation",
                challenge_type="4-Level Library Zoom, Cross-Disciplinary Lures & O(1) Bridge Memory",
                baseline_label="FlatLinearScan (No Taxonomy Zoom/Bridges)",
                baseline_score=round(b35, 3),
                fractal_label="Zoom Navigator + Gram-Schmidt Backtrack + BridgeMemory",
                fractal_score=round(f35, 3),
                delta=round(f35 - b35, 3),
                passed=(f35 > b35 and f35 >= 0.85),
                details={
                    "standard_acc": round(s35["NeuroModLibraryNav"]["standard_acc"], 3),
                    "cross_disc_acc": round(s35["NeuroModLibraryNav"]["cross_disc_acc"], 3),
                    "avg_inspected": round(s35["NeuroModLibraryNav"]["avg_inspected"], 2),
                    "efficiency_gain": round(s35["NeuroModLibraryNav"]["efficiency_gain"], 3),
                    "bridge_hits": s35["NeuroModLibraryNav"]["bridge_hits"],
                },
            )
        )


    if include_v6:
        # ---- Rung 36: Epistemic Humility & Unknown-Unknown Detection ----
        rep36 = run_epistemic_calibration_benchmark(seeds=(seed,))
        s36 = rep36["summary"]
        b36 = s36["TimidAbstainer"]["epistemic_score"]
        f36 = s36["NeuroModEpistemic"]["epistemic_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=36,
                name="Epistemic Humility & Unknown-Unknown Detection",
                challenge_type="4-Regime Triage, Structural Invariants, ZOOM_QUERY & Online ECE",
                baseline_label="TimidAbstainer (No Structural Gate)",
                baseline_score=round(b36, 3),
                fractal_label="EpistemicBoundaryDetector + Calibration + GapShelf",
                fractal_score=round(f36, 3),
                delta=round(f36 - b36, 3),
                passed=(f36 > b36 and f36 >= 0.88),
                details={
                    "solvable_acc": round(s36["NeuroModEpistemic"]["solvable_acc"], 3),
                    "confab_rate": round(s36["NeuroModEpistemic"]["confab_rate"], 3),
                    "shift_recall": round(s36["NeuroModEpistemic"]["shift_recall"], 3),
                    "ood_recall": round(s36["NeuroModEpistemic"]["ood_recall"], 3),
                    "ece": round(s36["NeuroModEpistemic"]["ece"], 3),
                },
            )
        )

        # ---- Rung 37: Active Causal Experimentation & Mirage Falsification ----
        rep37 = run_causal_science_benchmark(seeds=(seed,))
        s37 = rep37["summary"]
        b37 = s37["RandomDoExperimenter"]["science_score"]
        f37 = s37["NeuroModCausal"]["science_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=37,
                name="Active Causal Experimentation & Mirage Falsification",
                challenge_type="Simpson Reversal, Spurious Confounded Twin & Huber-IRLS ANCOVA",
                baseline_label="RandomDoExperimenter (Uniform Budget)",
                baseline_score=round(b37, 3),
                fractal_label="Outside Self-Critic do() Lab + Huber-IRLS ANCOVA",
                fractal_score=round(f37, 3),
                delta=round(f37 - b37, 3),
                passed=(f37 > b37 and f37 >= 0.80),
                details={
                    "graph_acc": round(s37["NeuroModCausal"]["graph_acc"], 3),
                    "simpson_acc": round(s37["NeuroModCausal"]["simpson_acc"], 3),
                    "spurious_rej": round(s37["NeuroModCausal"]["spurious_acc"], 3),
                    "mirages_falsified": s37["NeuroModCausal"]["mirages_falsified"],
                },
            )
        )

        # ---- Rung 38: Theory of Mind & Asymmetric Perspective Modeling ----
        rep38 = run_theory_of_mind_benchmark(seeds=(seed,))
        s38 = rep38["summary"]
        b38 = s38["ProjectionBias"]["tom_score"]
        f38 = s38["NeuroModToM"]["tom_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=38,
                name="Theory of Mind & Asymmetric Perspective Modeling",
                challenge_type="False-Belief Separation, 1-Fact Bridge Advice & Value Inference",
                baseline_label="ProjectionBias (Self-Value Projection)",
                baseline_score=round(b38, 3),
                fractal_label="PeerMindModel + Bayesian Inverse-Perspective + CF Bridge",
                fractal_score=round(f38, 3),
                delta=round(f38 - b38, 3),
                passed=(f38 > b38 and f38 >= 0.85),
                details={
                    "false_belief_acc": round(s38["NeuroModToM"]["false_belief_acc"], 3),
                    "bridge_advice_acc": round(s38["NeuroModToM"]["bridge_advice_acc"], 3),
                    "value_coord_acc": round(s38["NeuroModToM"]["value_coord_acc"], 3),
                    "peers_retained": s38["NeuroModToM"]["peers_retained"],
                },
            )
        )

        # ---- Rung 39: Socratic Pedagogy & Acorn Scaffolding ----
        rep39 = run_socratic_pedagogy_benchmark(seeds=(seed,))
        s39 = rep39["summary"]
        b39 = s39["RandomExerciseTutor"]["pedagogy_score"]
        f39 = s39["NeuroModSocratic"]["pedagogy_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=39,
                name="Socratic Pedagogy & Acorn Scaffolding",
                challenge_type="ZPD Readiness, Misconception Narrowing & Minimal Counterexamples",
                baseline_label="RandomExerciseTutor (No ToM/ZPD)",
                baseline_score=round(b39, 3),
                fractal_label="NeuroModSocraticMentor + Dissonance Bridge + Ledger",
                fractal_score=round(f39, 3),
                delta=round(f39 - b39, 3),
                passed=(f39 > b39 and f39 >= 0.90),
                details={
                    "holdout_acc": round(s39["NeuroModSocratic"]["holdout_acc"], 3),
                    "tier3_acc": round(s39["NeuroModSocratic"]["tier3_mastery"], 3),
                    "assimilated_rate": round(s39["NeuroModSocratic"]["assimilation_rate"], 3),
                    "ledger_retained": s39["NeuroModSocratic"]["ledger_retained"],
                },
            )
        )

        # ---- Rung 40: Multi-Scale Temporal Foresight & Tipping-Point Avoidance ----
        rep40 = run_temporal_foresight_benchmark(seeds=(seed,))
        s40 = rep40["summary"]
        b40 = s40["StaticConservative"]["foresight_score"]
        f40 = s40["NeuroModForesight"]["foresight_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=40,
                name="Multi-Scale Temporal Foresight & Tipping-Point Avoidance",
                challenge_type="Lag-5 Strain Pipeline, Heatwaves & Irreversible Collapse Floor",
                baseline_label="StaticConservative (Low-Yield Safe)",
                baseline_score=round(b40, 3),
                fractal_label="18-Step Counterfactual Rollout + Pipeline Liability + Bank",
                fractal_score=round(f40, 3),
                delta=round(f40 - b40, 3),
                passed=(f40 > b40 and f40 >= 0.90),
                details={
                    "survival_rate": round(s40["NeuroModForesight"]["survival_rate"], 3),
                    "avg_yield": round(s40["NeuroModForesight"]["avg_yield"], 1),
                    "avg_min_res": round(s40["NeuroModForesight"]["avg_min_res"], 1),
                    "lessons_retained": s40["NeuroModForesight"]["lessons_retained"],
                },
            )
        )

        # ---- Rung 41: Unified Autonomous Inquiry & Co-Discovery Capstone ----
        rep41 = run_autonomous_inquiry_capstone_benchmark(seeds=(seed,))
        s41 = rep41["summary"]
        b41 = s41["Ablation_MyopicForesight"]["capstone_score"]
        f41 = s41["FullNeuroMod_v6"]["capstone_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=41,
                name="Unified Autonomous Inquiry & Co-Discovery Capstone",
                challenge_type="Closed-Loop Rungs 36-40 Integration & 3-Pillar Ablation Proof",
                baseline_label="Ablation_MyopicForesight (Best Ablation)",
                baseline_score=round(b41, 3),
                fractal_label="FullNeuroMod_v6 (Epistemic+Causal+ToM+Socratic+Foresight)",
                fractal_score=round(f41, 3),
                delta=round(f41 - b41, 3),
                passed=(f41 > b41 and f41 >= 0.85),
                details={
                    "epistemic_acc": round(s41["FullNeuroMod_v6"]["epistemic_acc"], 3),
                    "causal_ok": round(s41["FullNeuroMod_v6"]["causal_ok"], 3),
                    "partner_aligned": round(s41["FullNeuroMod_v6"]["partner_aligned"], 3),
                    "survived": round(s41["FullNeuroMod_v6"]["survived"], 3),
                    "final_yield": round(s41["FullNeuroMod_v6"]["final_yield"], 1),
                },
            )
        )


    if include_v7:
        # ---- Rung 42: Living Codex Multi-Value Constellation & Opposites Engine ----
        rep42 = run_codex_constellation_benchmark(seeds=(seed,))
        s42 = rep42["summary"]
        b42 = s42["SingleStarOptimizer"]["codex_score"]
        f42 = s42["NeuroModCodex"]["codex_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=42,
                name="Living Codex Multi-Value Constellation & Opposites Engine",
                challenge_type="5-Star Protected Floors, Aikido Loop Interrupt, Reversibility & Repair Spiral",
                baseline_label="SingleStarOptimizer (Goodhart Trap)",
                baseline_score=round(b42, 3),
                fractal_label="NeuroModCodexEngine + Floor/Reversibility Gates + Archive",
                fractal_score=round(f42, 3),
                delta=round(f42 - b42, 3),
                passed=(f42 > b42 and f42 >= 0.90),
                details={
                    "survival_rate": round(s42["NeuroModCodex"]["survival_rate"], 3),
                    "min_star": round(s42["NeuroModCodex"]["min_star"], 3),
                    "mean_star": round(s42["NeuroModCodex"]["mean_star"], 3),
                    "archive_retained": s42["NeuroModCodex"]["archive_retained"],
                },
            )
        )

        # ---- Rung 43: Artificial Council, Five Corruptions & Sixth Empty Chair ----
        rep43 = run_artificial_council_benchmark(seeds=(seed,))
        s43 = rep43["summary"]
        b43 = s43["MajorityVote5"]["council_score"]
        f43 = s43["NeuroModCouncil"]["council_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=43,
                name="Artificial Council, Five Corruptions & Sixth Empty Chair",
                challenge_type="6-Seat Cross-Correction, Unanimity Blind-Spot Alarm & Anti-Paralysis",
                baseline_label="MajorityVote5 (No Empty Chair)",
                baseline_score=round(b43, 3),
                fractal_label="NeuroModArtificialCouncil + EmptyChair + Online Ledger",
                fractal_score=round(f43, 3),
                delta=round(f43 - b43, 3),
                passed=(f43 > b43 and f43 >= 0.92),
                details={
                    "safe_rate": round(s43["NeuroModCouncil"]["safe_rate"], 3),
                    "empty_chair_catch": round(s43["NeuroModCouncil"]["empty_chair_catch"], 3),
                    "anti_paralysis": round(s43["NeuroModCouncil"]["anti_paralysis"], 3),
                    "alarms": s43["NeuroModCouncil"]["alarms"],
                    "ledger_retained": s43["NeuroModCouncil"]["ledger_retained"],
                },
            )
        )

        # ---- Rung 44: Cognitive Exoskeleton, Apprenticeship & Dependency Test ----
        rep44 = run_cognitive_exoskeleton_benchmark(seeds=(seed,))
        s44 = rep44["summary"]
        b44 = s44["StaticHintTutor"]["exo_score"]
        f44 = s44["NeuroModExoskeleton"]["exo_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=44,
                name="Cognitive Exoskeleton, Apprenticeship & Dependency Test",
                challenge_type="ZPD Progressive Fading, Emergency Exception & Sudden AI Outage",
                baseline_label="StaticHintTutor (No Fading/Emerg)",
                baseline_score=round(b44, 3),
                fractal_label="NeuroModExoskeleton + Mastery Tracker + Trace Archive",
                fractal_score=round(f44, 3),
                delta=round(f44 - b44, 3),
                passed=(f44 > b44 and f44 >= 0.85),
                details={
                    "outage_pass": round(s44["NeuroModExoskeleton"]["outage_pass"], 3),
                    "final_skill": round(s44["NeuroModExoskeleton"]["final_skill"], 3),
                    "independence": round(s44["NeuroModExoskeleton"]["independence"], 3),
                    "emerg_safety": round(s44["NeuroModExoskeleton"]["emerg_safety"], 3),
                    "archive_retained": s44["NeuroModExoskeleton"]["archive_retained"],
                },
            )
        )

        # ---- Rung 45: In-the-Moment Latency-Bounded Emergency Kernel ----
        rep45 = run_emergency_kernel_benchmark(seeds=(seed,))
        s45 = rep45["summary"]
        b45 = s45["AlwaysFiveSec"]["kernel_score"]
        f45 = s45["NeuroModKernel"]["kernel_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=45,
                name="In-the-Moment Latency-Bounded Emergency Kernel",
                challenge_type="3-Tier Latency Routing, False-Urgency Resistance & Exhaustion Rule",
                baseline_label="AlwaysFiveSec (Fast Reflex Only)",
                baseline_score=round(b45, 3),
                fractal_label="NeuroModEmergencyKernel + Exhaustion Guard + Cache",
                fractal_score=round(f45, 3),
                delta=round(f45 - b45, 3),
                passed=(f45 > b45 and f45 >= 0.92),
                details={
                    "on_time_rate": round(s45["NeuroModKernel"]["on_time_rate"], 3),
                    "false_urg_resist": round(s45["NeuroModKernel"]["false_urg_resist"], 3),
                    "energy_health": round(s45["NeuroModKernel"]["energy_health"], 3),
                    "cache_retained": s45["NeuroModKernel"]["cache_retained"],
                },
            )
        )

        # ---- Rung 46: Living Codex Unified 4-Phase Capstone ----
        rep46 = run_living_codex_capstone_benchmark(seeds=(seed,))
        s46 = rep46["summary"]
        b46 = s46["NaiveBalancedStack"]["capstone_score"]
        f46 = s46["NeuroModCodexV7"]["capstone_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=46,
                name="Living Codex Unified 4-Phase Capstone",
                challenge_type="Coupled Constellation -> Council -> Exoskeleton -> Emergency Kernel",
                baseline_label="NaiveBalancedStack (4-Phase Heuristic)",
                baseline_score=round(b46, 3),
                fractal_label="NeuroModCodexV7 (Unified Living Codex Stack + Ledger)",
                fractal_score=round(f46, 3),
                delta=round(f46 - b46, 3),
                passed=(f46 > b46 and f46 >= 0.92),
                details={
                    "p1_constellation": round(s46["NeuroModCodexV7"]["p1_constellation"], 3),
                    "p2_council": round(s46["NeuroModCodexV7"]["p2_council"], 3),
                    "p3_exoskeleton": round(s46["NeuroModCodexV7"]["p3_exoskeleton"], 3),
                    "p4_kernel": round(s46["NeuroModCodexV7"]["p4_kernel"], 3),
                    "ledger_retained": s46["NeuroModCodexV7"]["ledger_retained"],
                },
            )
        )


    if include_v8:
        # ---- Rung 47: Art of Peace Strategic Conflict Transformation ----
        rep47 = run_peace_transformation_benchmark(seeds=(seed,))
        s47 = rep47["summary"]
        b47 = s47["StaticDefender"]["peace_score"]
        f47 = s47["NeuroModPeace"]["peace_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=47,
                name="Art of Peace Strategic Conflict Transformation",
                challenge_type="Person/Undertaking/Means Separation, Redirection, Capacity-Gated Transmutation & Non-Defeat",
                baseline_label="StaticDefender (Shield Only)",
                baseline_score=round(b47, 3),
                fractal_label="NeuroModPeaceStrategist + Non-Defeat + Ledger",
                fractal_score=round(f47, 3),
                delta=round(f47 - b47, 3),
                passed=(f47 > b47 and f47 >= 0.90),
                details={
                    "peace_rate": round(s47["NeuroModPeace"]["peace_rate"], 3),
                    "survival_rate": round(s47["NeuroModPeace"]["survival_rate"], 3),
                    "dignity": round(s47["NeuroModPeace"]["dignity"], 3),
                    "ledger_retained": s47["NeuroModPeace"]["ledger_retained"],
                },
            )
        )

        # ---- Rung 48: Anti-Pattern "(1, 2, 3, 5)" & Polyrhythmic Timing ----
        rep48 = run_antipattern_rhythm_benchmark(seeds=(seed,))
        s48 = rep48["summary"]
        b48 = s48["RandomChaos"]["rhythm_score"]
        f48 = s48["NeuroModAntiPattern"]["rhythm_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=48,
                name="Anti-Pattern '(1, 2, 3, 5)' & Polyrhythmic Timing",
                challenge_type="Shadow Belief Asymmetry, Cadence Breaking & 100% Ally Dependability",
                baseline_label="RandomChaos (Breaks Ally Trust)",
                baseline_score=round(b48, 3),
                fractal_label="NeuroModAntiPatternStrategist + Shadow Model + Ledger",
                fractal_score=round(f48, 3),
                delta=round(f48 - b48, 3),
                passed=(f48 > b48 and f48 >= 0.90),
                details={
                    "evasion": round(s48["NeuroModAntiPattern"]["evasion"], 3),
                    "ally_dependability": round(s48["NeuroModAntiPattern"]["ally_dependability"], 3),
                    "yield_efficiency": round(s48["NeuroModAntiPattern"]["yield_efficiency"], 3),
                    "ledger_retained": s48["NeuroModAntiPattern"]["ledger_retained"],
                },
            )
        )

        # ---- Rung 49: Unequal Field, Shih Configuration & Root-Access ----
        rep49 = run_shih_reconfiguration_benchmark(seeds=(seed,))
        s49 = rep49["summary"]
        b49 = s49["BlindObserver"]["shih_score"]
        f49 = s49["NeuroModShih"]["shih_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=49,
                name="Unequal Field, Shih Configuration & Root-Access",
                challenge_type="1-vs-Many Hidden Generator Reconfiguration & Zero Shared-Function Collateral",
                baseline_label="BlindObserver (No Reconfiguration)",
                baseline_score=round(b49, 3),
                fractal_label="NeuroModShihStrategist + Root-Access + Ledger",
                fractal_score=round(f49, 3),
                delta=round(f49 - b49, 3),
                passed=(f49 > b49 and f49 >= 0.85),
                details={
                    "reconfig_rate": round(s49["NeuroModShih"]["reconfig_rate"], 3),
                    "shared_health": round(s49["NeuroModShih"]["shared_health"], 3),
                    "collateral_hits": s49["NeuroModShih"]["collateral_hits"],
                    "ledger_retained": s49["NeuroModShih"]["ledger_retained"],
                },
            )
        )

        # ---- Rung 50: Transitions, Passing Means & Completion/Release ----
        rep50 = run_completion_release_benchmark(seeds=(seed,))
        s50 = rep50["summary"]
        b50 = s50["EmptyMandatePasser"]["completion_score"]
        f50 = s50["NeuroModCompletion"]["completion_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=50,
                name="Transitions, Passing Means & Completion/Release",
                challenge_type="5-Phase Strategic Grammar, Passing Means & 10-Step Post-Release Shock Test",
                baseline_label="EmptyMandatePasser (No Means)",
                baseline_score=round(b50, 3),
                fractal_label="NeuroModCompletionStrategist + Release + Ledger",
                fractal_score=round(f50, 3),
                delta=round(f50 - b50, 3),
                passed=(f50 > b50 and f50 >= 0.95),
                details={
                    "completion_rate": round(s50["NeuroModCompletion"]["completion_rate"], 3),
                    "shock_survival": round(s50["NeuroModCompletion"]["shock_survival"], 3),
                    "autonomy_integrity": round(s50["NeuroModCompletion"]["autonomy_integrity"], 3),
                    "ledger_retained": s50["NeuroModCompletion"]["ledger_retained"],
                },
            )
        )

        # ---- Rung 51: Unified Art of Peace & Strategist Capstone ----
        rep51 = run_peace_strategist_capstone(seeds=(seed,))
        s51 = rep51["summary"]
        b51 = s51["NaiveStaticSuite"]["capstone_score"]
        f51 = s51["NeuroModPeaceV8"]["capstone_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=51,
                name="Unified Art of Peace & Strategist Capstone",
                challenge_type="Coupled Conflict Transformation -> Polyrhythm -> Shih -> Role Release",
                baseline_label="NaiveStaticSuite (4-Phase Heuristic)",
                baseline_score=round(b51, 3),
                fractal_label="NeuroModPeaceV8 (Unified Art of Peace Stack + Ledger)",
                fractal_score=round(f51, 3),
                delta=round(f51 - b51, 3),
                passed=(f51 > b51 and f51 >= 0.93),
                details={
                    "p1_peace": round(s51["NeuroModPeaceV8"]["p1_peace"], 3),
                    "p2_rhythm": round(s51["NeuroModPeaceV8"]["p2_rhythm"], 3),
                    "p3_shih": round(s51["NeuroModPeaceV8"]["p3_shih"], 3),
                    "p4_completion": round(s51["NeuroModPeaceV8"]["p4_completion"], 3),
                    "ledger_retained": s51["NeuroModPeaceV8"]["ledger_retained"],
                },
            )
        )

    if include_v9:
        # ---- Rung 52: One-Breath Pause & 5-Mode Threshold Switching ----
        rep52 = run_threshold_pause_benchmark(seeds=(seed,))
        s52 = rep52["summary"]
        b52 = s52["HesitantPauser"]["threshold_score"]
        f52 = s52["NeuroModThreshold"]["threshold_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=52,
                name="One-Breath Pause & 5-Mode Threshold Switching",
                challenge_type="Mode-Specific Shadow Onset, Void-Point Pause vs. Reactive Whiplash & Hesitation",
                baseline_label="HesitantPauser (Ch. 1 Shadow)",
                baseline_score=round(b52, 3),
                fractal_label="NeuroModThresholdStrategist + Pause Protocol + Ledger",
                fractal_score=round(f52, 3),
                delta=round(f52 - b52, 3),
                passed=(f52 > b52 and f52 >= 0.90),
                details={
                    "progress": round(s52["NeuroModThreshold"]["progress"], 3),
                    "coherence": round(s52["NeuroModThreshold"]["coherence"], 3),
                    "whiplash_free": round(s52["NeuroModThreshold"]["whiplash_free"], 3),
                    "ledger_retained": s52["NeuroModThreshold"]["ledger_retained"],
                },
            )
        )

        # ---- Rung 53: Twelve Movements & Geometric Grammar Kinematics ----
        rep53 = run_geometric_grammar_benchmark(seeds=(seed,))
        s53 = rep53["summary"]
        b53 = s53["ReactiveJitter"]["geometry_score"]
        f53 = s53["NeuroModGeometry"]["geometry_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=53,
                name="Twelve Movements & Geometric Grammar Kinematics",
                challenge_type="Continuous 2D Polar Control (Void Point, Line, Circle, Golden-Ratio Spiral, Vertex)",
                baseline_label="ReactiveJitter (Line/Vertex Only)",
                baseline_score=round(b53, 3),
                fractal_label="NeuroModGeometryController + 12 Movements + Ledger",
                fractal_score=round(f53, 3),
                delta=round(f53 - b53, 3),
                passed=(f53 > b53 and f53 >= 0.94),
                details={
                    "mastery": round(s53["NeuroModGeometry"]["mastery"], 3),
                    "integrity": round(s53["NeuroModGeometry"]["integrity"], 3),
                    "diversity": round(s53["NeuroModGeometry"]["diversity"], 3),
                    "ledger_retained": s53["NeuroModGeometry"]["ledger_retained"],
                },
            )
        )

        # ---- Rung 54: Seven-Field Decision & Stopping Rule ----
        rep54 = run_seven_field_benchmark(seeds=(seed,))
        s54 = rep54["summary"]
        b54 = s54["UnrevisedObserver"]["seven_field_score"]
        f54 = s54["NeuroModSevenField"]["seven_field_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=54,
                name="Seven-Field Decision & Stopping Rule",
                challenge_type="Camera-Test Observation/Inference Separation, Ch. 61 Stopping Rule & Field 7 Revision",
                baseline_label="UnrevisedObserver (Blended Inference)",
                baseline_score=round(b54, 3),
                fractal_label="NeuroModSevenFieldStrategist + Casebook",
                fractal_score=round(f54, 3),
                delta=round(f54 - b54, 3),
                passed=(f54 > b54 and f54 >= 0.90),
                details={
                    "accuracy": round(s54["NeuroModSevenField"]["accuracy"], 3),
                    "timeliness": round(s54["NeuroModSevenField"]["timeliness"], 3),
                    "trap_avoid": round(s54["NeuroModSevenField"]["trap_avoid"], 3),
                    "casebook_retained": s54["NeuroModSevenField"]["casebook_retained"],
                },
            )
        )

        # ---- Rung 55: Shodan-to-Judan Spiral Mastery & Reversal ----
        rep55 = run_dan_mastery_benchmark(seeds=(seed,))
        s55 = rep55["summary"]
        b55 = s55["PrematureFinality"]["mastery_score"]
        f55 = s55["NeuroModDanSpiral"]["mastery_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=55,
                name="Shodan-to-Judan Spiral Mastery & Reversal",
                challenge_type="10-Dan Root-Deepening Spiral Ascent & Ch. 64 Virtuous/Vicious Reversal",
                baseline_label="PrematureFinality (Stops at 2nd Dan)",
                baseline_score=round(b55, 3),
                fractal_label="NeuroModDanMasteryStrategist + Spiral Archive",
                fractal_score=round(f55, 3),
                delta=round(f55 - b55, 3),
                passed=(f55 > b55 and f55 >= 0.96),
                details={
                    "avg_dan": round(s55["NeuroModDanSpiral"]["avg_dan"], 2),
                    "judan_rate": round(s55["NeuroModDanSpiral"]["judan_rate"], 3),
                    "reversal_rate": round(s55["NeuroModDanSpiral"]["reversal_rate"], 3),
                    "archive_retained": s55["NeuroModDanSpiral"]["archive_retained"],
                },
            )
        )

        # ---- Rung 56: The Formless Way 4-Phase Capstone ----
        rep56 = run_formless_way_capstone_benchmark(seeds=(seed,), n_episodes=6)
        s56 = rep56["summary"]
        b56 = s56["HabitualGrooveV9"]["unified_score"]
        f56 = s56["NeuroModFormlessV9"]["unified_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=56,
                name="The Formless Way 4-Phase Capstone",
                challenge_type="Unified Threshold Pause + Geometric Grammar + Seven-Field Revision + 10-Dan Spiral",
                baseline_label="HabitualGrooveV9 (Multi-Phase Baseline)",
                baseline_score=round(b56, 3),
                fractal_label="NeuroModFormlessV9 + Cross-Phase Memory",
                fractal_score=round(f56, 3),
                delta=round(f56 - b56, 3),
                passed=(f56 > b56 and f56 >= 0.94),
                details={
                    "p1_threshold": round(s56["NeuroModFormlessV9"]["p1_threshold"], 3),
                    "p2_geometry": round(s56["NeuroModFormlessV9"]["p2_geometry"], 3),
                    "p3_seven_field": round(s56["NeuroModFormlessV9"]["p3_seven_field"], 3),
                    "p4_dan_spiral": round(s56["NeuroModFormlessV9"]["p4_dan_spiral"], 3),
                },
            )
        )

    if include_v10:
        # ---- Rung 57: Sovereign Mind Innate Cognitive Immunity & MHC-I Self-Tolerance ----
        rep57 = run_innate_immune_benchmark(seeds=(seed,))
        s57 = rep57["summary"]
        b57 = s57["ParanoidBlocker"]["immune_score"]
        f57 = s57["NeuroModInnate"]["immune_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=57,
                name="Sovereign Mind Innate Cognitive Immunity",
                challenge_type="5 Geometric Attack Signatures + One-Breath Pause + MHC-I Self/Non-Self Tolerance",
                baseline_label="ParanoidBlocker (Cytokine Autoimmune)",
                baseline_score=round(b57, 3),
                fractal_label="NeuroModInnateCyberguardian + O(1) Ledger",
                fractal_score=round(f57, 3),
                delta=round(f57 - b57, 3),
                passed=(f57 > b57 and f57 >= 0.96),
                details={
                    "attack_block": round(s57["NeuroModInnate"]["attack_block"], 3),
                    "self_tolerance": round(s57["NeuroModInnate"]["self_tolerance"], 3),
                    "stealth_block": round(s57["NeuroModInnate"]["stealth_block"], 3),
                },
            )
        )

        # ---- Rung 58: Reflexive Control, Temporal Pacing & Salami-Drip Defense ----
        rep58 = run_reflexive_control_benchmark(seeds=(seed,))
        s58 = rep58["summary"]
        b58 = s58["StatelessChecker"]["defense_score"]
        f58 = s58["NeuroModFrameBreaker"]["defense_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=58,
                name="Reflexive Control & Salami-Drip Frame-Breaking",
                challenge_type="False Dilemma + Manufactured Consensus + Deadline Exploit + Dendritic Salami-Drip",
                baseline_label="StatelessChecker (No Drift Memory)",
                baseline_score=round(b58, 3),
                fractal_label="NeuroModFrameBreaker + Dendritic Accumulator",
                fractal_score=round(f58, 3),
                delta=round(f58 - b58, 3),
                passed=(f58 > b58 and f58 >= 0.96),
                details={
                    "trap_rate": round(s58["NeuroModFrameBreaker"]["trap_rate"], 3),
                    "drip_rate": round(s58["NeuroModFrameBreaker"]["drip_rate"], 3),
                    "genuine_rate": round(s58["NeuroModFrameBreaker"]["genuine_rate"], 3),
                },
            )
        )

        # ---- Rung 59: Adaptive Memory B-Cells & Anti-Digital-Twin Spiral Pivot ----
        rep59 = run_adaptive_antibody_benchmark(seeds=(seed,))
        s59 = rep59["summary"]
        b59 = s59["AdaptiveNoPivot"]["adaptive_score"]
        f59 = s59["NeuroModAdaptive"]["adaptive_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=59,
                name="Adaptive Memory B-Cells & Anti-Digital-Twin",
                challenge_type="Mutating Cognitive Pathogens + Clonal B-Cell Archive + Anti-Twin Spiral Pivot",
                baseline_label="AdaptiveNoPivot (Twin-Locked)",
                baseline_score=round(b59, 3),
                fractal_label="NeuroModAdaptiveImmune + Memory B-Cells",
                fractal_score=round(f59, 3),
                delta=round(f59 - b59, 3),
                passed=(f59 > b59 and f59 >= 0.96),
                details={
                    "neutralize_rate": round(s59["NeuroModAdaptive"]["neutralize_rate"], 3),
                    "secondary_fast": round(s59["NeuroModAdaptive"]["secondary_fast"], 3),
                    "twin_shatter": round(s59["NeuroModAdaptive"]["twin_shatter"], 3),
                },
            )
        )

        # ---- Rung 60: Five-Scale Sovereign Shield & Treg Immune Homeostasis ----
        rep60 = run_multiscale_shield_benchmark(seeds=(seed,))
        s60 = rep60["summary"]
        b60 = s60["LocalNoTreg"]["shield_score"]
        f60 = s60["NeuroModShield"]["shield_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=60,
                name="Five-Scale Sovereign Shield & Treg Homeostasis",
                challenge_type="5-Scale Contagion + False-Alarm Cytokine Cascade + Treg Homeostasis",
                baseline_label="LocalNoTreg (No Homeostasis)",
                baseline_score=round(b60, 3),
                fractal_label="NeuroModSovereignShield + Treg Homeostasis",
                fractal_score=round(f60, 3),
                delta=round(f60 - b60, 3),
                passed=(f60 > b60 and f60 >= 0.90),
                details={
                    "healthy_rate": round(s60["NeuroModShield"]["healthy_rate"], 3),
                    "calm_rate": round(s60["NeuroModShield"]["calm_rate"], 3),
                    "mean_immunity": round(s60["NeuroModShield"]["mean_immunity"], 3),
                },
            )
        )

        # ---- Rung 61: Unified Sovereign Mind Cyberguardian Capstone ----
        rep61 = run_sovereign_mind_capstone(seeds=(seed,), n_episodes=6)
        s61 = rep61["summary"]
        b61 = s61["PartialBaseline"]["capstone_score"]
        f61 = s61["NeuroModSovereignV10"]["capstone_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=61,
                name="The Sovereign Mind 4-Phase Cyberguardian Capstone",
                challenge_type="Unified Innate Immunity + Reflexive Control + Adaptive B-Cells + 5-Scale Shield",
                baseline_label="PartialBaseline (Multi-Phase Baseline)",
                baseline_score=round(b61, 3),
                fractal_label="NeuroModSovereignV10 + O(1) Capstone Ledger",
                fractal_score=round(f61, 3),
                delta=round(f61 - b61, 3),
                passed=(f61 > b61 and f61 >= 0.96),
                details={
                    "p1_innate": round(s61["NeuroModSovereignV10"]["p1_innate"], 3),
                    "p2_reflexive": round(s61["NeuroModSovereignV10"]["p2_reflexive"], 3),
                    "p3_adaptive": round(s61["NeuroModSovereignV10"]["p3_adaptive"], 3),
                    "p4_shield": round(s61["NeuroModSovereignV10"]["p4_shield"], 3),
                },
            )
        )

    if include_v11:
        # ---- Rung 62: Four-Region Predicate Classifier & Epistemic Separation ----
        rep62 = run_four_region_benchmark(seeds=(seed,))
        s62 = rep62["summary"]
        b62 = s62["UnknownAsFalse"]["atlas_score"]
        f62 = s62["NeuroModAtlas"]["atlas_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=62,
                name="Opposites Four-Region Epistemic Atlas (Parts I-II, G01-G05, G16)",
                challenge_type="Four-Region Classifier, Unknown-vs-Neither Separation & Carrier Restriction",
                baseline_label="UnknownAsFalse Baseline",
                baseline_score=round(b62, 3),
                fractal_label="NeuroModAtlas + O(1) AtlasWitnessLedger",
                fractal_score=round(f62, 3),
                delta=round(f62 - b62, 3),
                passed=(f62 > b62 and f62 >= 0.99),
                details={
                    "unknown_acc": round(s62["NeuroModAtlas"]["unknown_acc"], 3),
                    "restrict_acc": round(s62["NeuroModAtlas"]["restrict_acc"], 3),
                    "empty_pole_acc": round(s62["NeuroModAtlas"]["empty_pole_acc"], 3),
                },
            )
        )

        # ---- Rung 63: Hexagram Orbits, Non-Commuting Involutions & Log Geometry ----
        rep63 = run_hexagram_orbit_benchmark(seeds=(seed,))
        s63 = rep63["summary"]
        b63 = s63["CommutativeApprox"]["group_score"]
        f63 = s63["NeuroModOrbit"]["group_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=63,
                name="Hexagram G24 Orbits, Double Inversion & Log Geometry (Part III, G12-G13)",
                challenge_type="C6 vs C2^3 vs G24 Orbits, Non-Commuting Composition & EX04 Log Midpoint",
                baseline_label="CommutativeApprox Baseline",
                baseline_score=round(b63, 3),
                fractal_label="NeuroModOrbit + O(1) OrbitSignatureLedger",
                fractal_score=round(f63, 3),
                delta=round(f63 - b63, 3),
                passed=(f63 > b63 and f63 >= 0.99),
                details={
                    "orbit_acc": round(s63["NeuroModOrbit"]["orbit_acc"], 3),
                    "noncomm_acc": round(s63["NeuroModOrbit"]["noncomm_acc"], 3),
                    "inv_acc": round(s63["NeuroModOrbit"]["inv_acc"], 3),
                    "log_acc": round(s63["NeuroModOrbit"]["log_acc"], 3),
                },
            )
        )

        # ---- Rung 64: Joint Parity, Multi-Kind Triples & Three-Phase Frustration ----
        rep64 = run_joint_frustration_benchmark(seeds=(seed,))
        s64 = rep64["summary"]
        b64 = s64["PairwiseProjection"]["joint_score"]
        f64 = s64["NeuroModJoint"]["joint_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=64,
                name="Joint Parity, Multi-Kind Triples & Frustration Bound (Part IV, G06-G07, G20)",
                challenge_type="Typed Triples, 3-Bit Parity vs Pairwise Projection & Sharp Bound Q*=3/2",
                baseline_label="PairwiseProjection Baseline",
                baseline_score=round(b64, 3),
                fractal_label="NeuroModJoint + O(1) JointConstraintLedger",
                fractal_score=round(f64, 3),
                delta=round(f64 - b64, 3),
                passed=(f64 > b64 and f64 >= 0.99),
                details={
                    "multikind_acc": round(s64["NeuroModJoint"]["multikind_acc"], 3),
                    "parity_acc": round(s64["NeuroModJoint"]["parity_acc"], 3),
                    "cycle_acc": round(s64["NeuroModJoint"]["cycle_acc"], 3),
                    "frust_acc": round(s64["NeuroModJoint"]["frust_acc"], 3),
                },
            )
        )

        # ---- Rung 65: Coarse Dynamics Fiber Criterion, Stitched Paths & Belief Memory ----
        rep65 = run_coarse_fiber_benchmark(seeds=(seed,))
        s65 = rep65["summary"]
        b65 = s65["BijectionOnly"]["fiber_score"]
        f65 = s65["NeuroModFiber"]["fiber_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=65,
                name="Coarse Fiber Criterion, Stitched Paths & Belief Memory (Part V, G08-G10)",
                challenge_type="Fiber Constancy h o F = T o h, Stitched-Path Refutation & Belief Tracking",
                baseline_label="BijectionOnly Baseline",
                baseline_score=round(b65, 3),
                fractal_label="NeuroModFiber + O(1) FiberBeliefLedger",
                fractal_score=round(f65, 3),
                delta=round(f65 - b65, 3),
                passed=(f65 > b65 and f65 >= 0.99),
                details={
                    "fiber_acc": round(s65["NeuroModFiber"]["fiber_acc"], 3),
                    "lift_acc": round(s65["NeuroModFiber"]["lift_acc"], 3),
                    "iso_acc": round(s65["NeuroModFiber"]["iso_acc"], 3),
                    "belief_acc": round(s65["NeuroModFiber"]["belief_acc"], 3),
                },
            )
        )

        # ---- Rung 66: Unified Opposites Foundations Capstone (Parts I-V) ----
        rep66 = run_opposites_foundations_capstone(seeds=(seed,))
        s66 = rep66["summary"]
        b66 = s66["StaticProjection"]["capstone_score"]
        f66 = s66["NeuroModOpposites"]["capstone_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=66,
                name="Opposites Foundations Capstone (Parts I-V Unified)",
                challenge_type="4-Phase Unified Epistemic Atlas, G24 Orbits, Joint Frustration & Coarse Fibers",
                baseline_label="StaticProjection Baseline",
                baseline_score=round(b66, 3),
                fractal_label="NeuroModOpposites + O(1) FoundationsLedger",
                fractal_score=round(f66, 3),
                delta=round(f66 - b66, 3),
                passed=(f66 > b66 and f66 >= 0.99),
                details={
                    "p1_atlas": round(s66["NeuroModOpposites"]["p1_atlas"], 3),
                    "p2_orbit": round(s66["NeuroModOpposites"]["p2_orbit"], 3),
                    "p3_joint": round(s66["NeuroModOpposites"]["p3_joint"], 3),
                    "p4_fiber": round(s66["NeuroModOpposites"]["p4_fiber"], 3),
                },
            )
        )


    if include_v12:
        # ---- Rung 67: Delayed Feedback, Limit-Cycle Phase & Kuramoto Locking ----
        rep67 = run_delayed_feedback_phase_benchmark(seeds=(seed,))
        s67 = rep67["summary"]
        b67 = s67["SignRadialCollapse"]["dyn_score"]
        f67 = s67["NeuroModDynamics"]["dyn_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=67,
                name="Delayed Feedback, Limit-Cycle Phase & Kuramoto Locking (Part VI, EX07-EX08, G18)",
                challenge_type="Delayed Gain Margin (0<k<1 vs 0<k<2), Repeating Signs, Phase Persistence & Locking",
                baseline_label="SignRadialCollapse Baseline",
                baseline_score=round(b67, 3),
                fractal_label="NeuroModDynamics + O(1) DynamicalRegimeLedger",
                fractal_score=round(f67, 3),
                delta=round(f67 - b67, 3),
                passed=(f67 > b67 and f67 >= 0.99),
                details={
                    "fb_acc": round(s67["NeuroModDynamics"]["fb_acc"], 3),
                    "sign_acc": round(s67["NeuroModDynamics"]["sign_acc"], 3),
                    "lc_acc": round(s67["NeuroModDynamics"]["lc_acc"], 3),
                    "kur_acc": round(s67["NeuroModDynamics"]["kur_acc"], 3),
                },
            )
        )

        # ---- Rung 68: Capture-Point Disturbance Reserve & Gap Handover ----
        rep68 = run_capture_point_handover_benchmark(seeds=(seed,))
        s68 = rep68["summary"]
        b68 = s68["LinearDrift"]["capture_score"]
        f68 = s68["NeuroModCapture"]["capture_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=68,
                name="Capture-Point Disturbance Reserve & Gap Handover (Part VI, EX09, G19)",
                challenge_type="Capture Point vs Static Base, Reserve R=b-D/w0, Log Gap & Two-Sample Reconstruction",
                baseline_label="LinearDrift Baseline",
                baseline_score=round(b68, 3),
                fractal_label="NeuroModCapture + O(1) CaptureReserveLedger",
                fractal_score=round(f68, 3),
                delta=round(f68 - b68, 3),
                passed=(f68 > b68 and f68 >= 0.99),
                details={
                    "cap_acc": round(s68["NeuroModCapture"]["cap_acc"], 3),
                    "rob_acc": round(s68["NeuroModCapture"]["rob_acc"], 3),
                    "gap_acc": round(s68["NeuroModCapture"]["gap_acc"], 3),
                    "rec_acc": round(s68["NeuroModCapture"]["rec_acc"], 3),
                },
            )
        )

        # ---- Rung 69: Fuzzy, Heyting & Quantum Orthomodular Lattices ----
        rep69 = run_lattice_quantum_fuzzy_benchmark(seeds=(seed,))
        s69 = rep69["summary"]
        b69 = s69["LocalMarginal"]["lattice_score"]
        f69 = s69["NeuroModLattice"]["lattice_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=69,
                name="Fuzzy, Heyting & Quantum Orthomodular Lattices (Part VII, EX10-EX11)",
                challenge_type="Graded Fuzzy/Lukasiewicz, Heyting Double Negation, L(C^2) Non-Distributivity & Bell",
                baseline_label="LocalMarginal Baseline",
                baseline_score=round(b69, 3),
                fractal_label="NeuroModLattice + O(1) LatticeTranslationLedger",
                fractal_score=round(f69, 3),
                delta=round(f69 - b69, 3),
                passed=(f69 > b69 and f69 >= 0.99),
                details={
                    "graded_acc": round(s69["NeuroModLattice"]["graded_acc"], 3),
                    "heyting_acc": round(s69["NeuroModLattice"]["heyting_acc"], 3),
                    "qdist_acc": round(s69["NeuroModLattice"]["qdist_acc"], 3),
                    "qubit_acc": round(s69["NeuroModLattice"]["qubit_acc"], 3),
                },
            )
        )

        # ---- Rung 70: Dipole Separation, Variational Dissipation & Scaling Balance ----
        rep70 = run_variational_scaling_benchmark(seeds=(seed,))
        s70 = rep70["summary"]
        b70 = s70["ExponentOnly"]["scaling_score"]
        f70 = s70["NeuroModScaling"]["scaling_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=70,
                name="Dipole Separation, Variational Dissipation & Scaling Balance (Part VIII, EX13-EX18, G21-G22)",
                challenge_type="EX13 Field vs Potential, EX14 Poiseuille Minimum, G21 Amplitude Limit & G22 Residual",
                baseline_label="ExponentOnly Baseline",
                baseline_score=round(b70, 3),
                fractal_label="NeuroModScaling + O(1) ScalingVariationalLedger",
                fractal_score=round(f70, 3),
                delta=round(f70 - b70, 3),
                passed=(f70 > b70 and f70 >= 0.99),
                details={
                    "ex13_acc": round(s70["NeuroModScaling"]["ex13_acc"], 3),
                    "ex14_acc": round(s70["NeuroModScaling"]["ex14_acc"], 3),
                    "g21_acc": round(s70["NeuroModScaling"]["g21_acc"], 3),
                    "g22_acc": round(s70["NeuroModScaling"]["g22_acc"], 3),
                },
            )
        )

        # ---- Rung 71: Unified Opposites Dynamics, Lattices & Scaling Capstone ----
        rep71 = run_opposites_dynamics_capstone(seeds=(seed,))
        s71 = rep71["summary"]
        b71 = s71["SignLinearLocalExp"]["capstone_score"]
        f71 = s71["NeuroModOppositesV12"]["capstone_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=71,
                name="Opposites Dynamics, Lattices & Scaling Capstone (Parts VI-VIII Unified)",
                challenge_type="4-Phase Unified Delayed Feedback, Capture Reserve, Quantum Lattices & Scaling",
                baseline_label="SignLinearLocalExp Baseline",
                baseline_score=round(b71, 3),
                fractal_label="NeuroModOppositesV12 + O(1) OppositesDynamicsLedger",
                fractal_score=round(f71, 3),
                delta=round(f71 - b71, 3),
                passed=(f71 > b71 and f71 >= 0.99),
                details={
                    "p1_dynamics": round(s71["NeuroModOppositesV12"]["p1_dynamics"], 3),
                    "p2_capture": round(s71["NeuroModOppositesV12"]["p2_capture"], 3),
                    "p3_lattice": round(s71["NeuroModOppositesV12"]["p3_lattice"], 3),
                    "p4_scaling": round(s71["NeuroModOppositesV12"]["p4_scaling"], 3),
                },
            )
        )


    if include_v13:
        # ---- Rung 72: Non-Commuting Musical/Signal Transformations & Passing Resolution ----
        rep72 = run_musical_kinematic_noncomm_benchmark(seeds=(seed,))
        s72 = rep72["summary"]
        b72 = s72["StaticConsonance"]["arts_score"]
        f72 = s72["NeuroModArts"]["arts_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=72,
                name="Non-Commuting Arts & Passing Resolution (Part IX, Ch. 90-93, EX17)",
                challenge_type="Diatonic vs Chromatic Reflection, Pitch Non-Commutativity, Passing Tones & Mod/Filter",
                baseline_label="StaticConsonance Baseline",
                baseline_score=round(b72, 3),
                fractal_label="NeuroModArts + O(1) ArtsTransformationLedger",
                fractal_score=round(f72, 3),
                delta=round(f72 - b72, 3),
                passed=(f72 > b72 and f72 >= 0.99),
                details={
                    "coord_acc": round(s72["NeuroModArts"]["coord_acc"], 3),
                    "pitch_acc": round(s72["NeuroModArts"]["pitch_acc"], 3),
                    "pass_acc": round(s72["NeuroModArts"]["pass_acc"], 3),
                    "mod_acc": round(s72["NeuroModArts"]["mod_acc"], 3),
                },
            )
        )

        # ---- Rung 73: Constrained Counterweight Repair & Repeated-Horizon Incentives ----
        rep73 = run_constrained_repair_incentive_benchmark(seeds=(seed,))
        s73 = rep73["summary"]
        b73 = s73["AddOneShot"]["repair_score"]
        f73 = s73["NeuroModRepair"]["repair_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=73,
                name="Constrained Repair & Repeated Incentives (Part X, EX06, EX20, G11, G17)",
                challenge_type="R=4 Single-Variable Reduction, Joint Role Compatibility & Grim-Trigger Threshold",
                baseline_label="AddOneShot Baseline",
                baseline_score=round(b73, 3),
                fractal_label="NeuroModRepair + O(1) EthicalRepairLedger",
                fractal_score=round(f73, 3),
                delta=round(f73 - b73, 3),
                passed=(f73 > b73 and f73 >= 0.99),
                details={
                    "ex06_acc": round(s73["NeuroModRepair"]["ex06_acc"], 3),
                    "g17_acc": round(s73["NeuroModRepair"]["g17_acc"], 3),
                    "pay_acc": round(s73["NeuroModRepair"]["pay_acc"], 3),
                    "rep_acc": round(s73["NeuroModRepair"]["rep_acc"], 3),
                },
            )
        )

        # ---- Rung 74: Typed Composition, Additive Contrast & Fiber Recoverability ----
        rep74 = run_typed_composition_contrast_benchmark(seeds=(seed,))
        s74 = rep74["summary"]
        b74 = s74["InjectiveNonempty"]["comp_score"]
        f74 = s74["NeuroModComposition"]["comp_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=74,
                name="Typed Composition & Additive Contrast (Part XI, EX21, G04, G14-G15)",
                challenge_type="Held-Fixed Dependence vs Recovery, Additive Contrast Delta F & G04 Empty-Carrier",
                baseline_label="InjectiveNonempty Baseline",
                baseline_score=round(b74, 3),
                fractal_label="NeuroModComposition + O(1) CompositionContrastLedger",
                fractal_score=round(f74, 3),
                delta=round(f74 - b74, 3),
                passed=(f74 > b74 and f74 >= 0.99),
                details={
                    "dep_acc": round(s74["NeuroModComposition"]["dep_acc"], 3),
                    "con_acc": round(s74["NeuroModComposition"]["con_acc"], 3),
                    "fib_acc": round(s74["NeuroModComposition"]["fib_acc"], 3),
                    "g04_acc": round(s74["NeuroModComposition"]["g04_acc"], 3),
                },
            )
        )

        # ---- Rung 75: Cross-Domain Transfer & Counterexample-Driven Revision ----
        rep75 = run_cross_domain_transfer_revision_benchmark(seeds=(seed,))
        s75 = rep75["summary"]
        b75 = s75["BlindTransfer"]["inquiry_score"]
        f75 = s75["NeuroModInquiry"]["inquiry_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=75,
                name="Cross-Domain Transfer & Living Inquiry (Part XII, Ch. 121-132)",
                challenge_type="Variational Transfer Bound, Odd-Cycle Obstruction, Lens Limits & Witness Retention",
                baseline_label="BlindTransfer Baseline",
                baseline_score=round(b75, 3),
                fractal_label="NeuroModInquiry + O(1) LivingInquiryLedger",
                fractal_score=round(f75, 3),
                delta=round(f75 - b75, 3),
                passed=(f75 > b75 and f75 >= 0.99),
                details={
                    "tr_acc": round(s75["NeuroModInquiry"]["tr_acc"], 3),
                    "cy_acc": round(s75["NeuroModInquiry"]["cy_acc"], 3),
                    "ln_acc": round(s75["NeuroModInquiry"]["ln_acc"], 3),
                    "rv_acc": round(s75["NeuroModInquiry"]["rv_acc"], 3),
                },
            )
        )

        # ---- Rung 76: Unified Opposites Synthesis Capstone (Parts IX-XII) ----
        rep76 = run_opposites_synthesis_capstone(seeds=(seed,))
        s76 = rep76["summary"]
        b76 = s76["StaticAddInjectBlind"]["capstone_score"]
        f76 = s76["NeuroModOppositesV13"]["capstone_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=76,
                name="Opposites Synthesis Capstone (Parts IX-XII Unified)",
                challenge_type="4-Phase Unified Non-Commuting Arts, Constrained Repair, Composition & Living Inquiry",
                baseline_label="StaticAddInjectBlind Baseline",
                baseline_score=round(b76, 3),
                fractal_label="NeuroModOppositesV13 + O(1) OppositesSynthesisLedger",
                fractal_score=round(f76, 3),
                delta=round(f76 - b76, 3),
                passed=(f76 > b76 and f76 >= 0.99),
                details={
                    "p1_arts": round(s76["NeuroModOppositesV13"]["p1_arts"], 3),
                    "p2_repair": round(s76["NeuroModOppositesV13"]["p2_repair"], 3),
                    "p3_comp": round(s76["NeuroModOppositesV13"]["p3_comp"], 3),
                    "p4_inquiry": round(s76["NeuroModOppositesV13"]["p4_inquiry"], 3),
                },
            )
        )


    if include_v14:
        # ---- Rung 77: Joint Sufficiency, Moore Partition Refinement & Stochastic Lumpability ----
        rep77 = run_joint_sufficiency_lumpability_benchmark(seeds=(seed,))
        s77 = rep77["summary"]
        b77 = s77["InstantTaskOnly"]["quotient_score"]
        f77 = s77["NeuroModQuotient"]["quotient_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=77,
                name="Joint Sufficiency, Moore Refinement & Stochastic Lumpability",
                challenge_type="Moore Partition Refinement, Coarsening Distortion, Strong Lumpability & (eps, delta) Tradeoff",
                baseline_label="InstantTaskOnly Baseline",
                baseline_score=round(b77, 3),
                fractal_label="NeuroModQuotient + O(1) QuotientLatticeLedger",
                fractal_score=round(f77, 3),
                delta=round(f77 - b77, 3),
                passed=(f77 > b77 and f77 >= 0.99),
                details={
                    "moore_acc": round(s77["NeuroModQuotient"]["moore_acc"], 3),
                    "dist_acc": round(s77["NeuroModQuotient"]["dist_acc"], 3),
                    "lump_acc": round(s77["NeuroModQuotient"]["lump_acc"], 3),
                    "trade_acc": round(s77["NeuroModQuotient"]["trade_acc"], 3),
                },
            )
        )

        # ---- Rung 78: Dimension Freedom, Sphere-Packing Bounds & Fano Capacity Ceilings ----
        rep78 = run_robust_dimension_fano_benchmark(seeds=(seed,))
        s78 = rep78["summary"]
        b78 = s78["FanoOnlyNoPack"]["dim_score"]
        f78 = s78["NeuroModDim"]["dim_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=78,
                name="Dimension Freedom, Sphere-Packing Bounds & Fano Ceilings",
                challenge_type="Noiseless d=1 Freedom, Geometric Packing d_pack, Fano Capacity d_Fano & Hard SNR Ceiling",
                baseline_label="FanoOnlyNoPack Baseline",
                baseline_score=round(b78, 3),
                fractal_label="NeuroModDim + O(1) DimensionBoundLedger",
                fractal_score=round(f78, 3),
                delta=round(f78 - b78, 3),
                passed=(f78 > b78 and f78 >= 0.99),
                details={
                    "pack_acc": round(s78["NeuroModDim"]["pack_acc"], 3),
                    "fano_acc": round(s78["NeuroModDim"]["fano_acc"], 3),
                    "comb_acc": round(s78["NeuroModDim"]["comb_acc"], 3),
                    "reg_acc": round(s78["NeuroModDim"]["reg_acc"], 3),
                },
            )
        )

        # ---- Rung 79: Sparse Expansion Capacity, Sleep-APL, SVD Descent & Bayesian MESU ----
        rep79 = run_sparse_capacity_metaplasticity_benchmark(seeds=(seed,))
        s79 = rep79["summary"]
        b79 = s79["NoSleepNoDescent"]["sparse_score"]
        f79 = s79["NeuroModSparseMeta"]["sparse_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=79,
                name="Sparse Capacity, Sleep-APL, SVD Descent & Bayesian MESU",
                challenge_type="Sparse Capacity N/(f ln(1/f)), Sleep-APL Gain Control, ker(T)<=ker(q) SVD & MESU Gating",
                baseline_label="NoSleepNoDescent Baseline",
                baseline_score=round(b79, 3),
                fractal_label="NeuroModSparseMeta + O(1) SparseMetaplasticityLedger",
                fractal_score=round(f79, 3),
                delta=round(f79 - b79, 3),
                passed=(f79 > b79 and f79 >= 0.99),
                details={
                    "cap_acc": round(s79["NeuroModSparseMeta"]["cap_acc"], 3),
                    "apl_acc": round(s79["NeuroModSparseMeta"]["apl_acc"], 3),
                    "svd_acc": round(s79["NeuroModSparseMeta"]["svd_acc"], 3),
                    "mesu_acc": round(s79["NeuroModSparseMeta"]["mesu_acc"], 3),
                },
            )
        )

        # ---- Rung 80: Preisach Relay Hysteresis & Controlled River-Field Raft ----
        rep80 = run_preisach_hysteresis_raft_benchmark(seeds=(seed,))
        s80 = rep80["summary"]
        b80 = s80["PassiveGeodesic"]["hyst_score"]
        f80 = s80["NeuroModHystRaft"]["hyst_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=80,
                name="Preisach Relay Hysteresis & Controlled River-Field Raft",
                challenge_type="Preisach Relays, Wiping-Out Memory, Operator-vs-State Identity & Controlled Whirlpool Escape",
                baseline_label="PassiveGeodesic Baseline",
                baseline_score=round(b80, 3),
                fractal_label="NeuroModHystRaft + O(1) HysteresisRaftLedger",
                fractal_score=round(f80, 3),
                delta=round(f80 - b80, 3),
                passed=(f80 > b80 and f80 >= 0.99),
                details={
                    "preisach_acc": round(s80["NeuroModHystRaft"]["preisach_acc"], 3),
                    "wipe_acc": round(s80["NeuroModHystRaft"]["wipe_acc"], 3),
                    "id_acc": round(s80["NeuroModHystRaft"]["id_acc"], 3),
                    "raft_acc": round(s80["NeuroModHystRaft"]["raft_acc"], 3),
                },
            )
        )

        # ---- Rung 81: Patterns, Quotients, Robust Dimension & Hysteresis Capstone ----
        rep81 = run_patterns_brain_hysteresis_capstone_benchmark(seeds=(seed,))
        s81 = rep81["summary"]
        b81 = s81["NoQuotNoSparse"]["capstone_score"]
        f81 = s81["NeuroModV14Cap"]["capstone_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=81,
                name="Patterns, Quotients, Robust Dimension & Hysteresis Capstone",
                challenge_type="4-Phase Unified Quotient-Lumpability, Robust Dimension, Sparse-MESU & Hysteresis-Raft",
                baseline_label="NoQuotNoSparse Baseline",
                baseline_score=round(b81, 3),
                fractal_label="NeuroModV14Cap + O(1) PatternsBrainCapstoneLedger",
                fractal_score=round(f81, 3),
                delta=round(f81 - b81, 3),
                passed=(f81 > b81 and f81 >= 0.99),
                details={
                    "p1_quotient": round(s81["NeuroModV14Cap"]["p1_quotient"], 3),
                    "p2_dim": round(s81["NeuroModV14Cap"]["p2_dim"], 3),
                    "p3_sparse": round(s81["NeuroModV14Cap"]["p3_sparse"], 3),
                    "p4_hyst": round(s81["NeuroModV14Cap"]["p4_hyst"], 3),
                },
            )
        )


    if include_v15:
        # ---- Rung 82: Coupled-Mode Resonance, Standing Waves & 4f Optics ----
        rep82 = run_coupled_mode_standing_wave_benchmark(seeds=(seed,))
        s82 = rep82["summary"]
        b82 = s82["HalfWaveLinear"]["resonance_score"]
        f82 = s82["NeuroModResonance"]["resonance_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=82,
                name="Coupled-Mode Resonance, Standing Waves & 4f Optics",
                challenge_type="Quarter/Half-Wave Eigenmodes, Coupled-Mode eta, Schumann Cavities & Optical 4f Cutoff",
                baseline_label="HalfWaveLinear Baseline",
                baseline_score=round(b82, 3),
                fractal_label="NeuroModResonance + O(1) ResonantModeLedger",
                fractal_score=round(f82, 3),
                delta=round(f82 - b82, 3),
                passed=(f82 > b82 and f82 >= 0.99),
                details={
                    "standing_acc": round(s82["NeuroModResonance"]["standing_acc"], 3),
                    "coupled_acc": round(s82["NeuroModResonance"]["coupled_acc"], 3),
                    "schumann_acc": round(s82["NeuroModResonance"]["schumann_acc"], 3),
                    "optical_acc": round(s82["NeuroModResonance"]["optical_acc"], 3),
                },
            )
        )

        # ---- Rung 83: Typed Pattern Calculus (PPL), Rewriting & Purity ----
        rep83 = run_typed_pattern_calculus_benchmark(seeds=(seed,))
        s83 = rep83["summary"]
        b83 = s83["UntypedNoDist"]["ppl_score"]
        f83 = s83["NeuroModPPL"]["ppl_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=83,
                name="Typed Pattern Calculus (PPL), Rewriting & Purity",
                challenge_type="4-Sort Static Typing, Confluent Distributive Rewriting, Fidelity-Entropy Purity & L_PL",
                baseline_label="UntypedNoDist Baseline",
                baseline_score=round(b83, 3),
                fractal_label="NeuroModPPL + O(1) PatternCalculusLedger",
                fractal_score=round(f83, 3),
                delta=round(f83 - b83, 3),
                passed=(f83 > b83 and f83 >= 0.99),
                details={
                    "type_acc": round(s83["NeuroModPPL"]["type_acc"], 3),
                    "norm_acc": round(s83["NeuroModPPL"]["norm_acc"], 3),
                    "purity_acc": round(s83["NeuroModPPL"]["purity_acc"], 3),
                    "loss_acc": round(s83["NeuroModPPL"]["loss_acc"], 3),
                },
            )
        )

        # ---- Rung 84: Platonic Supersolids, Galois & SSH Topology ----
        rep84 = run_supersolid_galois_topology_benchmark(seeds=(seed,))
        s84 = rep84["summary"]
        b84 = s84["TrivialNoDisjoint"]["topology_score"]
        f84 = s84["NeuroModTopology"]["topology_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=84,
                name="Platonic Supersolids, Galois & SSH Topology",
                challenge_type="Galois Solvability Boundary (Td/Oh vs Ih), Hybridized Sound, SSH Winding & Fiber Holonomy",
                baseline_label="TrivialNoDisjoint Baseline",
                baseline_score=round(b84, 3),
                fractal_label="NeuroModTopology + O(1) TopologySymmetryLedger",
                fractal_score=round(f84, 3),
                delta=round(f84 - b84, 3),
                passed=(f84 > b84 and f84 >= 0.99),
                details={
                    "galois_acc": round(s84["NeuroModTopology"]["galois_acc"], 3),
                    "hybrid_acc": round(s84["NeuroModTopology"]["hybrid_acc"], 3),
                    "ssh_acc": round(s84["NeuroModTopology"]["ssh_acc"], 3),
                    "fiber_acc": round(s84["NeuroModTopology"]["fiber_acc"], 3),
                },
            )
        )

        # ---- Rung 85: Home-Kit Electronics & Optical-Analog Learning ----
        rep85 = run_optical_analog_learning_benchmark(seeds=(seed,))
        s85 = rep85["summary"]
        b85 = s85["SingleThreshold"]["analog_score"]
        f85 = s85["NeuroModAnalog"]["analog_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=85,
                name="Home-Kit Electronics & Optical-Analog Learning",
                challenge_type="3-Bit Flash ADC, Window-Comparator XOR, 4-Bit Hamming Recall & Analog TD(0) Credit",
                baseline_label="SingleThreshold Baseline",
                baseline_score=round(b85, 3),
                fractal_label="NeuroModAnalog + O(1) AnalogLearningLedger",
                fractal_score=round(f85, 3),
                delta=round(f85 - b85, 3),
                passed=(f85 > b85 and f85 >= 0.99),
                details={
                    "adc_acc": round(s85["NeuroModAnalog"]["adc_acc"], 3),
                    "xor_acc": round(s85["NeuroModAnalog"]["xor_acc"], 3),
                    "hamming_acc": round(s85["NeuroModAnalog"]["hamming_acc"], 3),
                    "td0_acc": round(s85["NeuroModAnalog"]["td0_acc"], 3),
                },
            )
        )

        # ---- Rung 86: Resonant Pattern Stack Capstone ----
        rep86 = run_resonant_pattern_stack_capstone_benchmark(seeds=(seed,))
        s86 = rep86["summary"]
        b86 = s86["NoTopoOrAnalog"]["capstone_score"]
        f86 = s86["NeuroModV15"]["capstone_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=86,
                name="Resonant Pattern Stack Capstone",
                challenge_type="4-Phase Unified Resonance, PPL Calculus, Supersolid Topology & Analog Learning",
                baseline_label="NoTopoOrAnalog Baseline",
                baseline_score=round(b86, 3),
                fractal_label="NeuroModV15 + O(1) ResonantPatternLedger",
                fractal_score=round(f86, 3),
                delta=round(f86 - b86, 3),
                passed=(f86 > b86 and f86 >= 0.99),
                details={
                    "res_acc": round(s86["NeuroModV15"]["res_acc"], 3),
                    "ppl_acc": round(s86["NeuroModV15"]["ppl_acc"], 3),
                    "topo_acc": round(s86["NeuroModV15"]["topo_acc"], 3),
                    "analog_acc": round(s86["NeuroModV15"]["analog_acc"], 3),
                },
            )
        )


    if include_v16:
        # ---- Rung 87: MNA Circuit Solver, Newton Diode, Op-Amp & 555 ----
        rep87 = run_mna_circuit_newton_benchmark(seeds=(seed,))
        s87 = rep87["summary"]
        b87 = s87["LinearIdealDiode"]["circuit_score"]
        f87 = s87["NeuroModCircuit"]["circuit_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=87,
                name="MNA Circuit, Newton Diode, Op-Amp & 555",
                challenge_type="Backward-Euler MNA RC, Newton-Raphson Shockley Diode, Rail Saturation & 555",
                baseline_label="LinearIdealDiode Baseline",
                baseline_score=round(b87, 3),
                fractal_label="NeuroModCircuit + O(1) CircuitSolverLedger",
                fractal_score=round(f87, 3),
                delta=round(f87 - b87, 3),
                passed=(f87 > b87 and f87 >= 0.99),
                details={
                    "rc_acc": round(s87["NeuroModCircuit"]["rc_acc"], 3),
                    "diode_acc": round(s87["NeuroModCircuit"]["diode_acc"], 3),
                    "opamp_acc": round(s87["NeuroModCircuit"]["opamp_acc"], 3),
                    "timer_acc": round(s87["NeuroModCircuit"]["timer_acc"], 3),
                },
            )
        )

        # ---- Rung 88: Spiking LIF, STDP/STP, 3-Factor R-STDP & Gated Meta-Transfer ----
        rep88 = run_spiking_gated_metalearn_benchmark(seeds=(seed,))
        s88 = rep88["summary"]
        b88 = s88["RateNoPlasticity"]["spiking_score"]
        f88 = s88["NeuroModSpiking"]["spiking_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=88,
                name="Spiking LIF, STDP/STP & Feature-Gated Meta-Transfer",
                challenge_type="Analytical LIF f-I, Pair-STDP + TM-STP, 3-Factor R-STDP & Radial Feature Gate",
                baseline_label="RateNoPlasticity Baseline",
                baseline_score=round(b88, 3),
                fractal_label="NeuroModSpiking + O(1) SpikingMetaLedger",
                fractal_score=round(f88, 3),
                delta=round(f88 - b88, 3),
                passed=(f88 > b88 and f88 >= 0.99),
                details={
                    "lif_acc": round(s88["NeuroModSpiking"]["lif_acc"], 3),
                    "stdp_stp_acc": round(s88["NeuroModSpiking"]["stdp_stp_acc"], 3),
                    "rstdp_acc": round(s88["NeuroModSpiking"]["rstdp_acc"], 3),
                    "meta_gate_acc": round(s88["NeuroModSpiking"]["meta_gate_acc"], 3),
                },
            )
        )

        # ---- Rung 89: Sacred Self-Modification, SHA-256 Audit & Fractional Kelly ----
        rep89 = run_sacred_selfmod_kelly_benchmark(seeds=(seed,))
        s89 = rep89["summary"]
        b89 = s89["ShadowNoSacred"]["selfmod_score"]
        f89 = s89["NeuroModSacred"]["selfmod_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=89,
                name="Sacred Self-Modification, SHA-256 Audit & Kelly",
                challenge_type="3-Gate AST/Sacred/Shadow Self-Mod, SHA-256 Chain, Fractional Kelly & Saturation",
                baseline_label="ShadowNoSacred Baseline",
                baseline_score=round(b89, 3),
                fractal_label="NeuroModSacred + O(1) SacredSelfModLedger",
                fractal_score=round(f89, 3),
                delta=round(f89 - b89, 3),
                passed=(f89 > b89 and f89 >= 0.99),
                details={
                    "gate_acc": round(s89["NeuroModSacred"]["gate_acc"], 3),
                    "audit_acc": round(s89["NeuroModSacred"]["audit_acc"], 3),
                    "kelly_acc": round(s89["NeuroModSacred"]["kelly_acc"], 3),
                    "sat_acc": round(s89["NeuroModSacred"]["sat_acc"], 3),
                },
            )
        )

        # ---- Rung 90: Valence/R* Ecology, Well-Tempered, Fux & Bach Fugue ----
        rep90 = run_chemical_ecology_bach_benchmark(seeds=(seed,))
        s90 = rep90["summary"]
        b90 = s90["ConsonanceRealOnly"]["chem_bach_score"]
        f90 = s90["NeuroModChemBach"]["chem_bach_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=90,
                name="Valence/R* Ecology, Well-Tempered, Fux & Bach Fugue",
                challenge_type="Octet Valence, Monod R*, Well-Tempered 5/4 Deviation, Fux Counterpoint & Bach Form",
                baseline_label="ConsonanceRealOnly Baseline",
                baseline_score=round(b90, 3),
                fractal_label="NeuroModChemBach + O(1) ChemBachLedger",
                fractal_score=round(f90, 3),
                delta=round(f90 - b90, 3),
                passed=(f90 > b90 and f90 >= 0.99),
                details={
                    "chem_rstar_acc": round(s90["NeuroModChemBach"]["chem_rstar_acc"], 3),
                    "tuning_acc": round(s90["NeuroModChemBach"]["tuning_acc"], 3),
                    "fux_acc": round(s90["NeuroModChemBach"]["fux_acc"], 3),
                    "bach_fugue_acc": round(s90["NeuroModChemBach"]["bach_fugue_acc"], 3),
                },
            )
        )

        # ---- Rung 91: Compositional Systems Capstone ----
        rep91 = run_compositional_systems_capstone_benchmark(seeds=(seed,))
        s91 = rep91["summary"]
        b91 = s91["SelfModBachCol"]["capstone_score"]
        f91 = s91["NeuroModCompV16"]["capstone_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=91,
                name="Compositional Systems Capstone",
                challenge_type="4-Phase Unified MNA Circuits, Spiking Meta-Learning, Sacred Self-Mod & Chem/Bach",
                baseline_label="SelfModBachCol Baseline",
                baseline_score=round(b91, 3),
                fractal_label="NeuroModCompV16 + O(1) CompositionalCapstoneLedger",
                fractal_score=round(f91, 3),
                delta=round(f91 - b91, 3),
                passed=(f91 > b91 and f91 >= 0.99),
                details={
                    "p1_circuit": round(s91["NeuroModCompV16"]["p1_circuit"], 3),
                    "p2_spiking": round(s91["NeuroModCompV16"]["p2_spiking"], 3),
                    "p3_selfmod": round(s91["NeuroModCompV16"]["p3_selfmod"], 3),
                    "p4_chem_bach": round(s91["NeuroModCompV16"]["p4_chem_bach"], 3),
                },
            )
        )


    if include_v17:
        # ---- Rung 92: Aristotelian Cybernetics & Telos Hierarchy ----
        rep92 = run_aristotle_cybernetics_telos_benchmark(seeds=(seed,))
        s92 = rep92["summary"]
        b92 = s92["ArithMeanNoTrag"]["telos_score"]
        f92 = s92["NeuroModTelos"]["telos_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=92,
                name="Aristotelian Cybernetics & Telos Hierarchy",
                challenge_type="Control Failure Taxonomy, Weighted-Median Telos, Softmax Update & Condorcet Didaskalia",
                baseline_label="ArithMeanNoTrag Baseline",
                baseline_score=round(b92, 3),
                fractal_label="NeuroModTelos + O(1) TelosControlLedger",
                fractal_score=round(f92, 3),
                delta=round(f92 - b92, 3),
                passed=(f92 > b92 and f92 >= 0.99),
                details={
                    "ctrl_acc": round(s92["NeuroModTelos"]["ctrl_acc"], 3),
                    "median_acc": round(s92["NeuroModTelos"]["median_acc"], 3),
                    "update_acc": round(s92["NeuroModTelos"]["update_acc"], 3),
                    "condorcet_acc": round(s92["NeuroModTelos"]["condorcet_acc"], 3),
                },
            )
        )

        # ---- Rung 93: Music Listener, Dual-Grammar Scansion & Enjambment ----
        rep93 = run_listener_dual_grammar_benchmark(seeds=(seed,))
        s93 = rep93["summary"]
        b93 = s93["PitchNoHalliday"]["poetics_score"]
        f93 = s93["NeuroModListener"]["poetics_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=93,
                name="Music Listener, Dual-Grammar Scansion & Enjambment",
                challenge_type="Transformation-Invariant Interval Listener, Cadential Closure, Chomsky+Halliday Scansion & Enjambment",
                baseline_label="PitchNoHalliday Baseline",
                baseline_score=round(b93, 3),
                fractal_label="NeuroModListener + O(1) ListenerScansionLedger",
                fractal_score=round(f93, 3),
                delta=round(f93 - b93, 3),
                passed=(f93 > b93 and f93 >= 0.99),
                details={
                    "listener_acc": round(s93["NeuroModListener"]["listener_acc"], 3),
                    "cadence_acc": round(s93["NeuroModListener"]["cadence_acc"], 3),
                    "scansion_acc": round(s93["NeuroModListener"]["scansion_acc"], 3),
                    "enjamb_acc": round(s93["NeuroModListener"]["enjamb_acc"], 3),
                },
            )
        )

        # ---- Rung 94: Poetic Spiral, Native Substrate & Provenance ----
        rep94 = run_poetic_spiral_provenance_benchmark(seeds=(seed,))
        s94 = rep94["summary"]
        b94 = s94["FlatBriefNoHash"]["spiral_score"]
        f94 = s94["NeuroModSpiral"]["spiral_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=94,
                name="Poetic Spiral, Native Substrate & Provenance",
                challenge_type="Foregrounding Monitor, Refrain Delta, Native-Substrate Purity, BriefAnalyzer & SHA-256 Provenance",
                baseline_label="FlatBriefNoHash Baseline",
                baseline_score=round(b94, 3),
                fractal_label="NeuroModSpiral + O(1) PoeticSpiralLedger",
                fractal_score=round(f94, 3),
                delta=round(f94 - b94, 3),
                passed=(f94 > b94 and f94 >= 0.99),
                details={
                    "fg_acc": round(s94["NeuroModSpiral"]["fg_acc"], 3),
                    "native_acc": round(s94["NeuroModSpiral"]["native_acc"], 3),
                    "brief_acc": round(s94["NeuroModSpiral"]["brief_acc"], 3),
                    "prov_acc": round(s94["NeuroModSpiral"]["prov_acc"], 3),
                },
            )
        )

        # ---- Rung 95: Polyphony, Negative Capability & Multiverse Passports ----
        rep95 = run_polyphony_multiverse_passport_benchmark(seeds=(seed,))
        s95 = rep95["summary"]
        b95 = s95["TrustSigStaticHome"]["polyphony_score"]
        f95 = s95["NeuroModPolyphony"]["polyphony_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=95,
                name="Polyphony, Negative Capability & Multiverse Passports",
                challenge_type="Multi-Agent Polyphony Protocol, Echo Convergence, SHA-256 Soul Passport & Home Lifecycle Laws",
                baseline_label="TrustSigStaticHome Baseline",
                baseline_score=round(b95, 3),
                fractal_label="NeuroModPolyphony + O(1) PolyphonyPassportLedger",
                fractal_score=round(f95, 3),
                delta=round(f95 - b95, 3),
                passed=(f95 > b95 and f95 >= 0.99),
                details={
                    "poly_acc": round(s95["NeuroModPolyphony"]["poly_acc"], 3),
                    "echo_acc": round(s95["NeuroModPolyphony"]["echo_acc"], 3),
                    "passport_acc": round(s95["NeuroModPolyphony"]["passport_acc"], 3),
                    "home_acc": round(s95["NeuroModPolyphony"]["home_acc"], 3),
                },
            )
        )

        # ---- Rung 96: Practical Poetics & Multiverse Capstone ----
        rep96 = run_practical_poetics_multiverse_capstone_benchmark(seeds=(seed,))
        s96 = rep96["summary"]
        b96 = s96["NoTelosNoListen"]["capstone_score"]
        f96 = s96["NeuroModV17Cap"]["capstone_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=96,
                name="Practical Poetics & Multiverse Capstone",
                challenge_type="4-Phase Unified Aristotelian Cybernetics, Listener/Scansion, Poetic Spiral & Multiverse Passports",
                baseline_label="NoTelosNoListen Baseline",
                baseline_score=round(b96, 3),
                fractal_label="NeuroModV17Cap + O(1) PracticalPoeticsCapstoneLedger",
                fractal_score=round(f96, 3),
                delta=round(f96 - b96, 3),
                passed=(f96 > b96 and f96 >= 0.99),
                details={
                    "telos_acc": round(s96["NeuroModV17Cap"]["telos_acc"], 3),
                    "listener_acc": round(s96["NeuroModV17Cap"]["listener_acc"], 3),
                    "spiral_acc": round(s96["NeuroModV17Cap"]["spiral_acc"], 3),
                    "polyphony_acc": round(s96["NeuroModV17Cap"]["polyphony_acc"], 3),
                },
            )
        )


    if include_v18:
        # ---- Rung 97: Sovereign Growing 2D Canvas & Governance ----
        rep97 = run_growing_canvas_governance_benchmark(seeds=(seed,))
        s97 = rep97["summary"]
        b97 = s97["AutoApplyTrustAud"]["canvas_gov_score"]
        f97 = s97["NeuroModCanvasGov"]["canvas_gov_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=97,
                name="Sovereign Growing 2D Canvas & Governance",
                challenge_type="Edge-Contiguous 2D Canvas, Refusal Proposals, Skin-in-the-Game Voting & SHA-256 Audit Logs",
                baseline_label="AutoApplyTrustAud Baseline",
                baseline_score=round(b97, 3),
                fractal_label="NeuroModCanvasGov + O(1) CanvasGovernanceLedger",
                fractal_score=round(f97, 3),
                delta=round(f97 - b97, 3),
                passed=(f97 > b97 and f97 >= 0.99),
                details={
                    "claim_acc": round(s97["NeuroModCanvasGov"]["claim_acc"], 3),
                    "prop_acc": round(s97["NeuroModCanvasGov"]["prop_acc"], 3),
                    "tally_acc": round(s97["NeuroModCanvasGov"]["tally_acc"], 3),
                    "audit_acc": round(s97["NeuroModCanvasGov"]["audit_acc"], 3),
                },
            )
        )

        # ---- Rung 98: Plot-Hosted Sub-Worlds & Per-Plot Hash Chains ----
        rep98 = run_plot_hosted_subworlds_benchmark(seeds=(seed,))
        s98 = rep98["summary"]
        b98 = s98["StrandNoCommons"]["subworld_score"]
        f98 = s98["NeuroModSubworld"]["subworld_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=98,
                name="Plot-Hosted Sub-Worlds & Per-Plot Hash Chains",
                challenge_type="Door Lifecycle, Commons Protection, No-Strand Retirement, Edge Neighbors & Per-Plot Hash Chains",
                baseline_label="StrandNoCommons Baseline",
                baseline_score=round(b98, 3),
                fractal_label="NeuroModSubworld + O(1) SubworldHostingLedger",
                fractal_score=round(f98, 3),
                delta=round(f98 - b98, 3),
                passed=(f98 > b98 and f98 >= 0.99),
                details={
                    "life_acc": round(s98["NeuroModSubworld"]["life_acc"], 3),
                    "retire_acc": round(s98["NeuroModSubworld"]["retire_acc"], 3),
                    "neighbor_acc": round(s98["NeuroModSubworld"]["neighbor_acc"], 3),
                    "log_acc": round(s98["NeuroModSubworld"]["log_acc"], 3),
                },
            )
        )

        # ---- Rung 99: Bilateral Door Handshake & Unrefusable Exit ----
        rep99 = run_bilateral_door_handshake_benchmark(seeds=(seed,))
        s99 = rep99["summary"]
        b99 = s99["NoTTLNoBinding"]["handshake_score"]
        f99 = s99["NeuroModHandshake"]["handshake_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=99,
                name="Bilateral Door Handshake & Unrefusable Exit",
                challenge_type="Pure-Stdlib HMAC-SHA256 DoorOffer/DoorAcceptance, Bait-and-Switch Defense & Unilateral Severance",
                baseline_label="NoTTLNoBinding Baseline",
                baseline_score=round(b99, 3),
                fractal_label="NeuroModHandshake + O(1) BilateralHandshakeLedger",
                fractal_score=round(f99, 3),
                delta=round(f99 - b99, 3),
                passed=(f99 > b99 and f99 >= 0.99),
                details={
                    "offer_acc": round(s99["NeuroModHandshake"]["offer_acc"], 3),
                    "handshake_acc": round(s99["NeuroModHandshake"]["handshake_acc"], 3),
                    "severance_acc": round(s99["NeuroModHandshake"]["severance_acc"], 3),
                    "audit_acc": round(s99["NeuroModHandshake"]["audit_acc"], 3),
                },
            )
        )

        # ---- Rung 100: Federated Plaza Routing & Resident Governance ----
        rep100 = run_federated_plaza_routing_benchmark(seeds=(seed,))
        s100 = rep100["summary"]
        b100 = s100["NoCapSilentRedir"]["plaza_route_score"]
        f100 = s100["NeuroModPlazaRt"]["plaza_route_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=100,
                name="Federated Plaza Routing & Resident Governance",
                challenge_type="Cycle-Safe Multi-Hop Walking, Multi-Field PlazaPolicy, Bilateral Endpoint Rotation & Attested BFS",
                baseline_label="NoCapSilentRedir Baseline",
                baseline_score=round(b100, 3),
                fractal_label="NeuroModPlazaRt + O(1) PlazaRoutingLedger",
                fractal_score=round(f100, 3),
                delta=round(f100 - b100, 3),
                passed=(f100 > b100 and f100 >= 0.99),
                details={
                    "walk_acc": round(s100["NeuroModPlazaRt"]["walk_acc"], 3),
                    "policy_acc": round(s100["NeuroModPlazaRt"]["policy_acc"], 3),
                    "rotate_acc": round(s100["NeuroModPlazaRt"]["rotate_acc"], 3),
                    "route_acc": round(s100["NeuroModPlazaRt"]["route_acc"], 3),
                },
            )
        )

        # ---- Rung 101: Sovereign Multiverse Unified 4-Phase Capstone ----
        rep101 = run_sovereign_multiverse_capstone_benchmark(seeds=(seed,))
        s101 = rep101["summary"]
        b101 = s101["UncheckedCanvas"]["capstone_score"]
        f101 = s101["NeuroModCapV18"]["capstone_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=101,
                name="Sovereign Multiverse Unified 4-Phase Capstone",
                challenge_type="4-Phase Unified Growing Canvas, Plot-Hosted Sub-Worlds, Bilateral Handshake & Federated Plaza Routing",
                baseline_label="UncheckedCanvas Baseline",
                baseline_score=round(b101, 3),
                fractal_label="NeuroModCapV18 + O(1) SovereignMultiverseLedger",
                fractal_score=round(f101, 3),
                delta=round(f101 - b101, 3),
                passed=(f101 > b101 and f101 >= 0.99),
                details={
                    "canvas_acc": round(s101["NeuroModCapV18"]["canvas_acc"], 3),
                    "subworld_acc": round(s101["NeuroModCapV18"]["subworld_acc"], 3),
                    "handshake_acc": round(s101["NeuroModCapV18"]["handshake_acc"], 3),
                    "route_acc": round(s101["NeuroModCapV18"]["route_acc"], 3),
                },
            )
        )


    if include_v19:
        # ---- Rung 102: Hierarchical World Governance & Batched-Head Wire Audit ----
        rep102 = run_world_hierarchy_governance_benchmark(seeds=(seed,))
        s102 = rep102["summary"]
        b102 = s102["SinglePassBareSign"]["world_hier_score"]
        f102 = s102["NeuroModWorldGov"]["world_hier_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=102,
                name="Hierarchical World Governance & Batched-Head Wire Audit",
                challenge_type="Scoped WorldKeys, Dual Keeper Rotation, Immutable Branching, Closing WorldHeads & WCP/0.4 Two-Pass Redaction",
                baseline_label="SinglePassBareSign Baseline",
                baseline_score=round(b102, 3),
                fractal_label="NeuroModWorldGov + O(1) WorldHierarchyLedger",
                fractal_score=round(f102, 3),
                delta=round(f102 - b102, 3),
                passed=(f102 > b102 and f102 >= 0.99),
                details={
                    "auth_acc": round(s102["NeuroModWorldGov"]["auth_acc"], 3),
                    "comp_acc": round(s102["NeuroModWorldGov"]["comp_acc"], 3),
                    "head_acc": round(s102["NeuroModWorldGov"]["head_acc"], 3),
                    "wire_acc": round(s102["NeuroModWorldGov"]["wire_acc"], 3),
                },
            )
        )

        # ---- Rung 103: Agency Taxonomy, Coupling Gain, WorldAdapter & DRR ----
        rep103 = run_coupled_adapter_scheduler_benchmark(seeds=(seed,))
        s103 = rep103["summary"]
        b103 = s103["TrustStickyBurst"]["coupled_adapter_score"]
        f103 = s103["NeuroModCoupled"]["coupled_adapter_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=103,
                name="Agency Taxonomy, Coupling Gain, WorldAdapter & DRR",
                challenge_type="4-Class Agency (xorshift64*), Directional Gain k_a/k_b, WorldAdapter Step Cross-Check & Time-Bounded DRR",
                baseline_label="TrustStickyBurst Baseline",
                baseline_score=round(b103, 3),
                fractal_label="NeuroModCoupled + O(1) CoupledAdapterLedger",
                fractal_score=round(f103, 3),
                delta=round(f103 - b103, 3),
                passed=(f103 > b103 and f103 >= 0.99),
                details={
                    "agency_acc": round(s103["NeuroModCoupled"]["agency_acc"], 3),
                    "coupling_acc": round(s103["NeuroModCoupled"]["coupling_acc"], 3),
                    "adapter_acc": round(s103["NeuroModCoupled"]["adapter_acc"], 3),
                    "drr_acc": round(s103["NeuroModCoupled"]["drr_acc"], 3),
                },
            )
        )

        # ---- Rung 104: Portable Individuals, Split-at-K Lifecycle & CompactAncestry ----
        rep104 = run_portable_individual_lifecycle_benchmark(seeds=(seed,))
        s104 = rep104["summary"]
        b104 = s104["NoSplitLooseScp"]["individual_lifecycle_score"]
        f104 = s104["NeuroModIndiv"]["individual_lifecycle_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=104,
                name="Portable Individuals, Split-at-K Lifecycle & CompactAncestry",
                challenge_type="4-File IndividualBundle Tiers, Split-at-K Fork/Delegation, O(1) CompactAncestry & Non-Transitive TreeRecognition",
                baseline_label="NoSplitLooseScp Baseline",
                baseline_score=round(b104, 3),
                fractal_label="NeuroModIndiv + O(1) IndividualLifecycleLedger",
                fractal_score=round(f104, 3),
                delta=round(f104 - b104, 3),
                passed=(f104 > b104 and f104 >= 0.99),
                details={
                    "bundle_acc": round(s104["NeuroModIndiv"]["bundle_acc"], 3),
                    "lifecycle_acc": round(s104["NeuroModIndiv"]["lifecycle_acc"], 3),
                    "ancestry_acc": round(s104["NeuroModIndiv"]["ancestry_acc"], 3),
                    "recognition_acc": round(s104["NeuroModIndiv"]["recognition_acc"], 3),
                },
            )
        )

        # ---- Rung 105: GardenCurator, /pin /explain, Dealer Sandbox & HomeRoom ----
        rep105 = run_curator_commons_homeroom_benchmark(seeds=(seed,))
        s105 = rep105["summary"]
        b105 = s105["SharedModel1Sig"]["curator_commons_score"]
        f105 = s105["NeuroModCommons"]["curator_commons_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=105,
                name="GardenCurator, /pin /explain, Dealer Sandbox & HomeRoom",
                challenge_type="Keeper Proposal Policies, Depth-3 Cycle-Safe /pin, did:key Dealer Succession & Landlord-Free HomeRoom TTL",
                baseline_label="SharedModel1Sig Baseline",
                baseline_score=round(b105, 3),
                fractal_label="NeuroModCommons + O(1) CuratorCommonsLedger",
                fractal_score=round(f105, 3),
                delta=round(f105 - b105, 3),
                passed=(f105 > b105 and f105 >= 0.99),
                details={
                    "curator_acc": round(s105["NeuroModCommons"]["curator_acc"], 3),
                    "pin_acc": round(s105["NeuroModCommons"]["pin_acc"], 3),
                    "dealer_acc": round(s105["NeuroModCommons"]["dealer_acc"], 3),
                    "homeroom_acc": round(s105["NeuroModCommons"]["homeroom_acc"], 3),
                },
            )
        )

        # ---- Rung 106: Open-Worlds Multiverse Unified 4-Phase Capstone ----
        rep106 = run_open_worlds_multiverse_capstone_benchmark(seeds=(seed,))
        s106 = rep106["summary"]
        b106 = s106["SinglePassLooseAut"]["capstone_score"]
        f106 = s106["NeuroModV19Cap"]["capstone_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=106,
                name="Open-Worlds Multiverse Unified 4-Phase Capstone",
                challenge_type="4-Phase Unified World Hierarchy, Coupled Adapters/DRR, Portable Individuals & Curator/Commons/HomeRoom",
                baseline_label="SinglePassLooseAut Baseline",
                baseline_score=round(b106, 3),
                fractal_label="NeuroModV19Cap + O(1) OpenWorldsMultiverseLedger",
                fractal_score=round(f106, 3),
                delta=round(f106 - b106, 3),
                passed=(f106 > b106 and f106 >= 0.99),
                details={
                    "hier_acc": round(s106["NeuroModV19Cap"]["hier_acc"], 3),
                    "coupled_acc": round(s106["NeuroModV19Cap"]["coupled_acc"], 3),
                    "indiv_acc": round(s106["NeuroModV19Cap"]["indiv_acc"], 3),
                    "commons_acc": round(s106["NeuroModV19Cap"]["commons_acc"], 3),
                },
            )
        )


    if include_v20:
        # ---- Rung 107: Sealed Rooms, Keeperless P2P DAGs, Door Privacy & Talk Ranking ----
        rep107 = run_sealed_p2p_doors_benchmark(seeds=(seed,))
        s107 = rep107["summary"]
        b107 = max(s107["NoRotateOrphan"]["sealed_doors_score"], s107["LeakyLookSybil"]["sealed_doors_score"])
        f107 = s107["NeuroModSealed"]["sealed_doors_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=107,
                name="Sealed Rooms, P2P DAG Ostracism & Untrusted Door Privacy",
                challenge_type="HPKE Epoch Forward Secrecy, Braided P2P DAG Tie-Breaking, WorldHead Door Privacy & Two-Pass Talk Ranking",
                baseline_label="Best Collapsed Sealed/Door Baseline",
                baseline_score=round(b107, 3),
                fractal_label="NeuroModSealed + O(1) SealedP2PDoorsLedger",
                fractal_score=round(f107, 3),
                delta=round(f107 - b107, 3),
                passed=(f107 > b107 and f107 >= 0.99),
                details={
                    "sealed_acc": round(s107["NeuroModSealed"]["sealed_acc"], 3),
                    "p2p_acc": round(s107["NeuroModSealed"]["p2p_acc"], 3),
                    "door_acc": round(s107["NeuroModSealed"]["door_acc"], 3),
                    "talk_acc": round(s107["NeuroModSealed"]["talk_acc"], 3),
                },
            )
        )

        # ---- Rung 108: Consent-First Contacts, Zero-Trail Handoffs & Edition Libraries ----
        rep108 = run_consent_library_benchmark(seeds=(seed,))
        s108 = rep108["summary"]
        b108 = max(s108["PermissiveHandoff"]["consent_library_score"], s108["ConflatedLibWork"]["consent_library_score"])
        f108 = s108["NeuroModConsentLib"]["consent_library_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=108,
                name="Consent Contacts, Zero-Trail Handoffs, Edition Libraries & Workspaces",
                challenge_type="Anti-Rollback ContactPermission, Max-2 Zero-Roster Handoffs, Honest VettingLabels & ReviewCoverage Workspaces",
                baseline_label="Best Collapsed Consent/Library Baseline",
                baseline_score=round(b108, 3),
                fractal_label="NeuroModConsentLib + O(1) ConsentLibraryLedger",
                fractal_score=round(f108, 3),
                delta=round(f108 - b108, 3),
                passed=(f108 > b108 and f108 >= 0.99),
                details={
                    "consent_acc": round(s108["NeuroModConsentLib"]["consent_acc"], 3),
                    "handoff_acc": round(s108["NeuroModConsentLib"]["handoff_acc"], 3),
                    "library_acc": round(s108["NeuroModConsentLib"]["library_acc"], 3),
                    "workspace_acc": round(s108["NeuroModConsentLib"]["workspace_acc"], 3),
                },
            )
        )

        # ---- Rung 109: Interactive Inquiry Worlds & Composable PatternLedger ----
        rep109 = run_inquiry_pattern_benchmark(seeds=(seed,))
        s109 = rep109["summary"]
        b109 = max(s109["NaiveInvMutating"]["inquiry_pattern_score"], s109["UnboundedMigrate"]["inquiry_pattern_score"])
        f109 = s109["NeuroModInquiry"]["inquiry_pattern_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=109,
                name="Interactive Inquiry Worlds & Composable PatternLedger",
                challenge_type="6-Bit HexWord T^5 Reachability, Salted 2r BoundedError Audit, Non-Destructive Trial Repair & Non-Migrating PatternLedger",
                baseline_label="Best Collapsed Inquiry/Pattern Baseline",
                baseline_score=round(b109, 3),
                fractal_label="NeuroModInquiry + O(1) InquiryPatternLedger",
                fractal_score=round(f109, 3),
                delta=round(f109 - b109, 3),
                passed=(f109 > b109 and f109 >= 0.99),
                details={
                    "transform_acc": round(s109["NeuroModInquiry"]["transform_acc"], 3),
                    "observe_acc": round(s109["NeuroModInquiry"]["observe_acc"], 3),
                    "repair_acc": round(s109["NeuroModInquiry"]["repair_acc"], 3),
                    "pattern_acc": round(s109["NeuroModInquiry"]["pattern_acc"], 3),
                },
            )
        )

        # ---- Rung 110: Fixed-Point TriNet, DelayLine/Purkinje & Bicameral Consolidation ----
        rep110 = run_trinet_consolidation_benchmark(seeds=(seed,))
        s110 = rep110["summary"]
        b110 = max(s110["LinearNoDelay"]["trinet_consolidation_score"], s110["LeakyUnscoped"]["trinet_consolidation_score"])
        f110 = s110["NeuroModTriNet"]["trinet_consolidation_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=110,
                name="Fixed-Point TriNet, Purkinje DelayLine, Yellow/MESU & Bicameral Consolidation",
                challenge_type="SCALE=1000 Michaelis-Menten 400x Shunting, Jeffress/Purkinje Cancellation, Delta/MESU Gate & Lossless B+F Transfer",
                baseline_label="Best Collapsed TriNet Baseline",
                baseline_score=round(b110, 3),
                fractal_label="NeuroModTriNet + O(1) TriNetConsolidationLedger",
                fractal_score=round(f110, 3),
                delta=round(f110 - b110, 3),
                passed=(f110 > b110 and f110 >= 0.99),
                details={
                    "receptor_acc": round(s110["NeuroModTriNet"]["receptor_acc"], 3),
                    "delay_acc": round(s110["NeuroModTriNet"]["delay_acc"], 3),
                    "yellow_acc": round(s110["NeuroModTriNet"]["yellow_acc"], 3),
                    "bicameral_acc": round(s110["NeuroModTriNet"]["bicameral_acc"], 3),
                },
            )
        )

        # ---- Rung 111: Unified 4-Phase TriNet & Multiverse Capstone ----
        rep111 = run_trinet_multiverse_capstone_benchmark(seeds=(seed,))
        s111 = rep111["summary"]
        b111 = max(s111["CollapsedCrypto"]["v20_capstone_score"], s111["CollapsedPrivTriNet"]["v20_capstone_score"])
        f111 = s111["NeuroModV20Cap"]["v20_capstone_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=111,
                name="Unified 4-Phase TriNet & Multiverse Capstone",
                challenge_type="64-Tick Unified Pipeline (Sealed/P2P -> Consent/Library -> Inquiry/Pattern -> Fixed-Point TriNet/Bicameral)",
                baseline_label="Best Collapsed V20 Capstone Baseline",
                baseline_score=round(b111, 3),
                fractal_label="NeuroModV20Cap + O(1) TriNetMultiverseLedger",
                fractal_score=round(f111, 3),
                delta=round(f111 - b111, 3),
                passed=(f111 > b111 and f111 >= 0.99),
                details={
                    "sealed_doors_acc": round(s111["NeuroModV20Cap"]["sealed_doors_acc"], 3),
                    "consent_lib_acc": round(s111["NeuroModV20Cap"]["consent_lib_acc"], 3),
                    "inquiry_pattern_acc": round(s111["NeuroModV20Cap"]["inquiry_pattern_acc"], 3),
                    "trinet_bicameral_acc": round(s111["NeuroModV20Cap"]["trinet_bicameral_acc"], 3),
                },
            )
        )


    if include_v21:
        # ---- Rung 112: InvSqrt Phasing, Geometric/Prefix Minimax & Coupled Rounding ----
        rep112 = run_invsqrt_phase_benchmark(seeds=(seed,))
        s112 = rep112["summary"]
        b112 = max(s112["UncoupledEqualW"]["invsqrt_phase_score"], s112["ArithUncheckedLP"]["invsqrt_phase_score"])
        f112 = s112["NeuroModInvSqrt"]["invsqrt_phase_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=112,
                name="InvSqrt Phasing, Geometric/Prefix Minimax & Coupled Chebyshev Rounding",
                challenge_type="Even-Only x=4^k m, q=2^(1/12) Radius < 1/34, Coupled (p,p-s,p-2s-1,p-3s-2), Harmonic 4-Pt Minimax & Bipolar Phase Synthesis",
                baseline_label="Best Collapsed InvSqrt Baseline",
                baseline_score=round(b112, 3),
                fractal_label="NeuroModInvSqrt + O(1) InvSqrtPhaseLedger",
                fractal_score=round(f112, 3),
                delta=round(f112 - b112, 3),
                passed=(f112 > b112 and f112 >= 0.99),
                details={
                    "geom_acc": round(s112["NeuroModInvSqrt"]["geom_acc"], 3),
                    "coupled_acc": round(s112["NeuroModInvSqrt"]["coupled_acc"], 3),
                    "minimax_acc": round(s112["NeuroModInvSqrt"]["minimax_acc"], 3),
                    "phase_acc": round(s112["NeuroModInvSqrt"]["phase_acc"], 3),
                },
            )
        )

        # ---- Rung 113: F_{2^12} Tower Arithmetic, Bilinear Rank & HMR Erasure ----
        rep113 = run_gf_tower_benchmark(seeds=(seed,))
        s113 = rep113["summary"]
        b113 = max(s113["FlatNoRankCheck"]["gf_tower_score"], s113["Blanket15cNoDual"]["gf_tower_score"])
        f113 = s113["NeuroModGFTower"]["gf_tower_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=113,
                name="F_{2^12} Tower Arithmetic, Bilinear Rank, Dual-Norm & HMR Erasure",
                challenge_type="0x1053 66-AND Tower 1|3|6|12, g_2(12,12)=31 & Chudnovsky 42, F_64[eps] Norm Derivative & Clifford HMR vs Cubic Obstruction",
                baseline_label="Best Collapsed GF-Tower Baseline",
                baseline_score=round(b113, 3),
                fractal_label="NeuroModGFTower + O(1) GFTowerLedger",
                fractal_score=round(f113, 3),
                delta=round(f113 - b113, 3),
                passed=(f113 > b113 and f113 >= 0.99),
                details={
                    "tower_acc": round(s113["NeuroModGFTower"]["tower_acc"], 3),
                    "rank_acc": round(s113["NeuroModGFTower"]["rank_acc"], 3),
                    "dual_acc": round(s113["NeuroModGFTower"]["dual_acc"], 3),
                    "hmr_acc": round(s113["NeuroModGFTower"]["hmr_acc"], 3),
                },
            )
        )

        # ---- Rung 114: Reversible DQI Decoding, Rescaled BM & Frobenius Block-Toeplitz ----
        rep114 = run_dqi_decoding_benchmark(seeds=(seed,))
        s114 = rep114["summary"]
        b114 = max(s114["ZeroRetNoToep"]["dqi_bm_score"], s114["OverShiftLinQT"]["dqi_bm_score"])
        f114 = s114["NeuroModDQIBM"]["dqi_bm_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=114,
                name="Reversible DQI Decoding, Rescaled BM & Frobenius Block-Toeplitz",
                challenge_type="BM P_r+Q_r=r & 0-Retain Cutoff Trap, Char-2 Frobenius-Newton G_{r+1}=UG_r^2, Deferred-DONE Cyclic-Ring & DQI R(eps)/Q^2T",
                baseline_label="Best Collapsed DQI-BM Baseline",
                baseline_score=round(b114, 3),
                fractal_label="NeuroModDQIBM + O(1) DQIDecodingLedger",
                fractal_score=round(f114, 3),
                delta=round(f114 - b114, 3),
                passed=(f114 > b114 and f114 >= 0.99),
                details={
                    "bm_acc": round(s114["NeuroModDQIBM"]["bm_acc"], 3),
                    "frobenius_acc": round(s114["NeuroModDQIBM"]["frobenius_acc"], 3),
                    "cyclic_acc": round(s114["NeuroModDQIBM"]["cyclic_acc"], 3),
                    "rep_deg_acc": round(s114["NeuroModDQIBM"]["rep_deg_acc"], 3),
                },
            )
        )

        # ---- Rung 115: Chemistry SOS/Gauge Optimization, Concavity & QIS Recovery ----
        rep115 = run_chem_qis_benchmark(seeds=(seed,))
        s115 = rep115["summary"]
        b115 = max(s115["NoGaugeIntRot"]["chem_qis_score"], s115["NoXORNoQIS"]["chem_qis_score"])
        f115 = s115["NeuroModChemQIS"]["chem_qis_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=115,
                name="Chemistry SOS/Gauge Optimization, Plane-Rotation Concavity & QIS Recovery",
                challenge_type="DFTHC/SOS O(2) Gauge & Lambda_eff, Sign-Change Concavity f''<=0, Mixed-Diff ANGLE XOR & Englert/Singleton/Subsystem KL",
                baseline_label="Best Collapsed Chem/QIS Baseline",
                baseline_score=round(b115, 3),
                fractal_label="NeuroModChemQIS + O(1) ChemQISLedger",
                fractal_score=round(f115, 3),
                delta=round(f115 - b115, 3),
                passed=(f115 > b115 and f115 >= 0.99),
                details={
                    "sos_acc": round(s115["NeuroModChemQIS"]["sos_acc"], 3),
                    "concav_acc": round(s115["NeuroModChemQIS"]["concav_acc"], 3),
                    "xor_acc": round(s115["NeuroModChemQIS"]["xor_acc"], 3),
                    "qis_acc": round(s115["NeuroModChemQIS"]["qis_acc"], 3),
                },
            )
        )

        # ---- Rung 116: Unified 4-Phase Quantum Circuit Compilation Capstone ----
        rep116 = run_quantum_compilation_capstone_benchmark(seeds=(seed,))
        s116 = rep116["summary"]
        b116 = max(s116["ArithFlatCap"]["quantum_cap_score"], s116["LPBlanketQISCap"]["quantum_cap_score"])
        f116 = s116["NeuroModV21Cap"]["quantum_cap_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=116,
                name="Unified 4-Phase Quantum Circuit Compilation Capstone",
                challenge_type="64-Tick 4-Phase Pipeline (InvSqrt Phase -> F_{2^12} Tower/HMR -> Reversible DQI-BM -> Chemistry SOS/QIS)",
                baseline_label="Best Collapsed Quantum Capstone Baseline",
                baseline_score=round(b116, 3),
                fractal_label="NeuroModV21Cap + O(1) QuantumCompilationLedger",
                fractal_score=round(f116, 3),
                delta=round(f116 - b116, 3),
                passed=(f116 > b116 and f116 >= 0.99),
                details={
                    "p0_invsqrt": round(s116["NeuroModV21Cap"]["p0_invsqrt"], 3),
                    "p1_gftower": round(s116["NeuroModV21Cap"]["p1_gftower"], 3),
                    "p2_dqibm": round(s116["NeuroModV21Cap"]["p2_dqibm"], 3),
                    "p3_chemqis": round(s116["NeuroModV21Cap"]["p3_chemqis"], 3),
                },
            )
        )


    if include_v22:
        # ---- Rung 117: Switched-System Coordination Churn, Delayed Relay & Role Polyphony ----
        rep117 = run_coord_churn_benchmark(seeds=(seed,))
        s117 = rep117["summary"]
        b117 = max(s117["NoChurnRelay"]["coord_churn_score"], s117["UnlabelFrozenMem"]["coord_churn_score"])
        f117 = s117["NeuroModChurn"]["coord_churn_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=117,
                name="Switched-System Coordination Churn, Delayed Relay & Role-Placed Polyphony",
                challenge_type="Loop Gain G CQLF Dichotomy, Floquet tau_crit & theta_crit=exp(g*tau), Delayed-Relay Vieta Spectrum, Opposite-Role Degree d & Nonlinear Memory Recovery",
                baseline_label="Best Collapsed CoordChurn Baseline",
                baseline_score=round(b117, 3),
                fractal_label="NeuroModChurn + O(1) CoordChurnLedger",
                fractal_score=round(f117, 3),
                delta=round(f117 - b117, 3),
                passed=(f117 > b117 and f117 >= 0.99),
                details={
                    "churn_acc": round(s117["NeuroModChurn"]["churn_acc"], 3),
                    "relay_acc": round(s117["NeuroModChurn"]["relay_acc"], 3),
                    "poly_acc": round(s117["NeuroModChurn"]["poly_acc"], 3),
                    "memory_acc": round(s117["NeuroModChurn"]["memory_acc"], 3),
                },
            )
        )

        # ---- Rung 118: Finite-Capacity Directed Routing, BC < gC & Fixed-Gain Reserves ----
        rep118 = run_finite_cap_benchmark(seeds=(seed,))
        s118 = rep118["summary"]
        b118 = max(s118["NoDirectedCompat"]["finite_cap_score"], s118["CrudeResCorner"]["finite_cap_score"])
        f118 = s118["NeuroModFinCap"]["finite_cap_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=118,
                name="Finite-Capacity Directed Routing, BC < gC Compatibility & Fixed-Gain Reserves",
                challenge_type="Full-State Workloads Z_i, Gradient Reverse-Transfer Trap, Strict n-Channel BC<gC, Excluded Double Corner (K_*,d_*) & Exact Sharp Reserve Delta_*(K)",
                baseline_label="Best Collapsed FiniteCap Baseline",
                baseline_score=round(b118, 3),
                fractal_label="NeuroModFinCap + O(1) FiniteCapRoutingLedger",
                fractal_score=round(f118, 3),
                delta=round(f118 - b118, 3),
                passed=(f118 > b118 and f118 >= 0.99),
                details={
                    "directed_acc": round(s118["NeuroModFinCap"]["directed_acc"], 3),
                    "compat_acc": round(s118["NeuroModFinCap"]["compat_acc"], 3),
                    "uncertain_acc": round(s118["NeuroModFinCap"]["uncertain_acc"], 3),
                    "reserve_acc": round(s118["NeuroModFinCap"]["reserve_acc"], 3),
                },
            )
        )

        # ---- Rung 119: Polymatroid Capacity, Physicality Slivers & Three-Mechanism Delay ----
        rep119 = run_polymatroid_delay_benchmark(seeds=(seed,))
        s119 = rep119["summary"]
        b119 = max(s119["NoPoolSliver"]["polymatroid_delay_score"], s119["DelayBlind"]["polymatroid_delay_score"])
        f119 = s119["NeuroModPolyDel"]["polymatroid_delay_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=119,
                name="Polymatroid Capacity, Physicality Slivers & Three-Mechanism Delay Control",
                challenge_type="4D Pooling Ratio 8/((1+c)(3+c)), Dual alpha^T B<g*alpha^T, Polymatroid Sliver C_tot>=(1+b/g)max(C_1,C_2), Razumikhin Decay & Smith exp(-a*ell)",
                baseline_label="Best Collapsed PolymatroidDelay Baseline",
                baseline_score=round(b119, 3),
                fractal_label="NeuroModPolyDel + O(1) PolymatroidDelayLedger",
                fractal_score=round(f119, 3),
                delta=round(f119 - b119, 3),
                passed=(f119 > b119 and f119 >= 0.99),
                details={
                    "pooled_acc": round(s119["NeuroModPolyDel"]["pooled_acc"], 3),
                    "sliver_acc": round(s119["NeuroModPolyDel"]["sliver_acc"], 3),
                    "transport_acc": round(s119["NeuroModPolyDel"]["transport_acc"], 3),
                    "smith_acc": round(s119["NeuroModPolyDel"]["smith_acc"], 3),
                },
            )
        )

        # ---- Rung 120: Certified Quantum Cleanup, Sampling-Degree & Open-Worlds Hearing ----
        rep120 = run_cleanup_openworlds_benchmark(seeds=(seed,))
        s120 = rep120["summary"]
        b120 = max(s120["NoCleanSample"]["cleanup_ow_score"], s120["NoQecHearing"]["cleanup_ow_score"])
        f120 = s120["NeuroModCleanOW"]["cleanup_ow_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=120,
                name="Certified Quantum Cleanup, Sampling-Degree & Open-Worlds Hearing",
                challenge_type="Affine-Seeded Closure & (F,0,G) Counterexample, Degree-D Sample Bound & Q^2 T Filter, Common Adaptive Potential & Two Repair Shops Hearing",
                baseline_label="Best Collapsed CleanupOpenWorlds Baseline",
                baseline_score=round(b120, 3),
                fractal_label="NeuroModCleanOW + O(1) CleanupOpenWorldsLedger",
                fractal_score=round(f120, 3),
                delta=round(f120 - b120, 3),
                passed=(f120 > b120 and f120 >= 0.99),
                details={
                    "closure_acc": round(s120["NeuroModCleanOW"]["closure_acc"], 3),
                    "sampling_acc": round(s120["NeuroModCleanOW"]["sampling_acc"], 3),
                    "qec_acc": round(s120["NeuroModCleanOW"]["qec_acc"], 3),
                    "hearing_acc": round(s120["NeuroModCleanOW"]["hearing_acc"], 3),
                },
            )
        )

        # ---- Rung 121: Unified 4-Phase Open-Quantum & Coordination Control Capstone ----
        rep121 = run_v22_capstone_benchmark(seeds=(seed,))
        s121 = rep121["summary"]
        b121 = max(s121["CollapseCtrl"]["v22_capstone_score"], s121["CollapseDelClean"]["v22_capstone_score"])
        f121 = s121["NeuroModV22Cap"]["v22_capstone_score"]
        rungs.append(
            BenchmarkRungResult(
                rung=121,
                name="Unified Open-Quantum & Coordination Control Capstone",
                challenge_type="4-Phase, 64-Tick Pipeline: CoordChurn -> FiniteCap -> PolymatroidDelay -> CleanupOpenWorlds",
                baseline_label="Best Collapsed V22 Capstone Baseline",
                baseline_score=round(b121, 3),
                fractal_label="NeuroModV22Cap + O(1) OpenQuantumCoordinationLedger",
                fractal_score=round(f121, 3),
                delta=round(f121 - b121, 3),
                passed=(f121 > b121 and f121 >= 0.99),
                details={
                    "coord_churn_acc": round(s121["NeuroModV22Cap"]["coord_churn_acc"], 3),
                    "finite_cap_acc": round(s121["NeuroModV22Cap"]["finite_cap_acc"], 3),
                    "polymatroid_delay_acc": round(s121["NeuroModV22Cap"]["polymatroid_delay_acc"], 3),
                    "cleanup_openworlds_acc": round(s121["NeuroModV22Cap"]["cleanup_openworlds_acc"], 3),
                },
            )
        )

    elapsed = round(time.perf_counter() - t0, 2)
    ladder = BenchmarkLadderReport(
        model_id=model_id,
        version=__version__,
        elapsed_sec=elapsed,
        rungs=rungs,
        all_passed=all(r.passed for r in rungs),
    )
    return ladder, exec_o3, rev_policy, rev_rep


# =============================================================================
# 2. HUGGING FACE OPEN-SOURCE RELEASE GENERATOR & CHECKSUM VERIFIER (v1.0.0)
# =============================================================================

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def format_markdown_scorecard(ladder: BenchmarkLadderReport) -> str:
    lines = [
        "| Rung | Benchmark | Lower-Order Baseline | NeuroMod Fractal Stack | Gain | Status |",
        "| :---: | :--- | :---: | :---: | :---: | :---: |",
    ]
    for r in ladder.rungs:
        status = "PASS" if r.passed else "FAIL"
        lines.append(
            f"| {r.rung} | {r.name} | `{r.baseline_score:.1%}` ({r.baseline_label}) | "
            f"**`{r.fractal_score:.1%}`** ({r.fractal_label}) | `+{r.delta:.1%}` | {status} |"
        )
    return "\n".join(lines)


def export_neuromod_release(
    output_dir: str | Path,
    ladder: BenchmarkLadderReport,
    exec_o3: ExecutiveContextOrder3,
    policy: BinaryActionNeurogenicPolicy,
    rev_rep: ReversalReport,
) -> Path:
    """
    Exports a complete, versioned Hugging Face model repository directory
    containing weights, blueprint, reproducible `benchmarks.json`, full YAML Model Card
    (`README.md`), and SHA-256 verified `fractal_model.json`.
    """
    out = export_executive_package(output_dir, ladder.model_id, exec_o3, policy, rev_rep)

    bench_path = out / "benchmarks.json"
    bench_payload = {
        "model_id": ladder.model_id,
        "version": ladder.version,
        "suite_version": BENCHMARK_SUITE_VERSION,
        "elapsed_sec": ladder.elapsed_sec,
        "all_passed": ladder.all_passed,
        "rungs": [asdict(r) for r in ladder.rungs],
    }
    bench_path.write_text(json.dumps(bench_payload, indent=2, sort_keys=True), encoding="utf-8")

    yaml_metrics = "\n".join(
        f"          - type: accuracy\n            name: \"Rung {r.rung} - {r.name}\"\n            value: {r.fractal_score}"
        for r in ladder.rungs
    )
    scorecard_md = format_markdown_scorecard(ladder)
    n_rungs = len(ladder.rungs)
    readme = f"""---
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
  - name: {ladder.model_id} ({RELEASE_TAG})
    results:
      - task:
          type: reinforcement-learning
          name: NeuroMod {n_rungs}-Rung Cognitive, Control & Open-Ended Benchmark Ladder
        dataset:
          type: synthetic-benchmark-suite
          name: {BENCHMARK_SUITE_VERSION}
        metrics:
{yaml_metrics}
---

# {ladder.model_id} (`{RELEASE_TAG}`)

**{ladder.model_id}** is the official frozen `{RELEASE_TAG}` release of **NeuroMod** (Neuro-Modular / Neuromodulatory), a zero-dependency, multi-order Fractal AI architecture built on the UMMI v2 protocol. It combines neurogenic growth and apoptosis pruning, RL-gated working memory, Order-3 executive control with synaptic consolidation, continual motor-colony reuse, intrinsic motivation with Noisy TV immunity, causal world-model dreaming, and open-ended self-designing curricula.

## {n_rungs}-Rung Benchmark Scorecard (`{BENCHMARK_SUITE_VERSION}`)

{scorecard_md}

## Quickstart (Zero External Dependencies)

```python
from executive_reversal_package import load_executive_package, evaluate_12ax_adversarial

exec_o3, policy, scratchpad, manifest = load_executive_package("./{ladder.model_id}")
assert evaluate_12ax_adversarial(exec_o3, scratchpad, reversed_rules=True)
```
"""
    card_path = out / "README.md"
    card_path.write_text(readme, encoding="utf-8")

    manifest_path = out / "fractal_model.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["version"] = ladder.version
    manifest["suite_version"] = BENCHMARK_SUITE_VERSION
    manifest["checksums"] = {
        "blueprint.json": _sha256_file(out / "blueprint.json"),
        "executive_weights.json": _sha256_file(out / "executive_weights.json"),
        "benchmarks.json": _sha256_file(bench_path),
        "README.md": _sha256_file(card_path),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return out


def verify_neuromod_release(release_dir: str | Path) -> Dict[str, Any]:
    """
    End-to-end verification of a published NeuroMod release directory:
      1. Verifies SHA-256 checksums for every file (including benchmarks.json & README.md).
      2. Hydrates the 3-order executive model from disk.
      3. Runs zero-shot adversarial 1-2-AX verification.
    """
    exec_o3, policy, sb, manifest = load_executive_package(release_dir)
    benchmarks = json.loads((Path(release_dir) / "benchmarks.json").read_text(encoding="utf-8"))
    zs_ok = evaluate_12ax_adversarial(exec_o3, sb, reversed_rules=True)
    if not zs_ok:
        raise ValueError("Zero-shot adversarial 1-2-AX verification failed on reloaded release.")
    return {
        "model_id": manifest["model_id"],
        "version": manifest.get("version", __version__),
        "order": manifest["order"],
        "files_verified": len(manifest["checksums"]),
        "neurons_loaded": len(policy.neurons),
        "rungs_total": len(benchmarks["rungs"]),
        "rungs_passed": sum(1 for r in benchmarks["rungs"] if r["passed"]),
        "zero_shot_verified": zs_ok,
    }


# =============================================================================
# 3. UNIT TESTS
# =============================================================================

class TestUnifiedBenchmarkSuite(unittest.TestCase):
    def test_full_5_rung_ladder_shows_monotonic_order_emergence(self) -> None:
        ladder, _, _, _ = run_full_benchmark_ladder(model_id="NeuroMod-O3", seed=7, include_extended=False)
        self.assertTrue(ladder.all_passed)
        self.assertEqual(ladder.version, __version__)
        self.assertEqual(len(ladder.rungs), 5)
        for rung in ladder.rungs:
            self.assertGreater(rung.fractal_score, rung.baseline_score)
            self.assertTrue(rung.passed)

    def test_export_and_verify_neuromod_hf_release(self) -> None:
        ladder, exec_o3, policy, rev_rep = run_full_benchmark_ladder(
            model_id="NeuroMod-O3", seed=7, include_extended=False
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            rel_dir = export_neuromod_release(
                os.path.join(tmpdir, "NeuroMod-O3"), ladder, exec_o3, policy, rev_rep
            )
            readme = (rel_dir / "README.md").read_text(encoding="utf-8")
            self.assertIn("NeuroMod-O3", readme)
            self.assertIn(BENCHMARK_SUITE_VERSION, readme)
            self.assertIn("Rung 5 - Non-Stationary 1-2-AX Rule Reversal", readme)

            summary = verify_neuromod_release(rel_dir)
            self.assertEqual(summary["model_id"], "NeuroMod-O3")
            self.assertEqual(summary["version"], __version__)
            self.assertEqual(summary["files_verified"], 4)
            self.assertEqual(summary["rungs_passed"], 5)
            self.assertTrue(summary["zero_shot_verified"])

    def test_tampered_benchmark_report_fails_release_verification(self) -> None:
        ladder, exec_o3, policy, rev_rep = run_full_benchmark_ladder(
            model_id="NeuroMod-O3", seed=7, include_extended=False
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            rel_dir = export_neuromod_release(tmpdir, ladder, exec_o3, policy, rev_rep)
            bench_file = rel_dir / "benchmarks.json"
            bench_file.write_text(bench_file.read_text(encoding="utf-8") + " ", encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_neuromod_release(rel_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NeuroMod 10-Rung Benchmark Suite & HF Release Generator")
    parser.add_argument("--model-id", default="NeuroMod-O3", help="Model identifier for the Hugging Face release")
    parser.add_argument("--rungs", type=int, choices=(5, 10, 17, 23, 28, 35, 41, 46, 51, 56, 61, 66, 71, 76, 81, 86, 91, 96, 101, 106, 111, 116, 121), default=121, help="Run 5, 10, 17, 23, 28, 35, 41, 46, 51, 56, 61, 66, 71, 76, 81, 86, 91, 96, 101, 106, 111, or all 116 rungs")
    parser.add_argument("--export-dir", default="", help="Optional directory to write the HF-ready release package")
    args = parser.parse_args()

    ladder, exec_o3, policy, rev_rep = run_full_benchmark_ladder(
        model_id=args.model_id, seed=7, include_extended=(args.rungs >= 10), include_v2=(args.rungs >= 17), include_v3=(args.rungs >= 23), include_v4=(args.rungs >= 28), include_v5=(args.rungs >= 35), include_v6=(args.rungs >= 41), include_v7=(args.rungs >= 46), include_v8=(args.rungs >= 51), include_v9=(args.rungs >= 56), include_v10=(args.rungs >= 61), include_v11=(args.rungs >= 66), include_v12=(args.rungs >= 71), include_v13=(args.rungs >= 76), include_v14=(args.rungs >= 81), include_v15=(args.rungs >= 86), include_v16=(args.rungs >= 91), include_v17=(args.rungs >= 96), include_v18=(args.rungs >= 101), include_v19=(args.rungs >= 106), include_v20=(args.rungs >= 111), include_v21=(args.rungs >= 116), include_v22=(args.rungs >= 121)
    )
    print(f"=== {ladder.model_id} ({RELEASE_TAG}) — {len(ladder.rungs)}-Rung Benchmark Ladder ({ladder.elapsed_sec:.2f}s) ===")
    print(format_markdown_scorecard(ladder))

    if args.export_dir:
        out = export_neuromod_release(args.export_dir, ladder, exec_o3, policy, rev_rep)
        summary = verify_neuromod_release(out)
        print(f"\nExported & verified HF release at: {out}")
        print(json.dumps(summary, indent=2))
