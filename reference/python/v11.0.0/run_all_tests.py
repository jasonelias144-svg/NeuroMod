from __future__ import annotations

import sys
import unittest

TEST_MODULES = [
    "test_fractal_suite",
    "fractal_hardened",
    "sqlite_memory",
    "cls_module_memory",
    "bounded_memory",
    "domain_classifier",
    "parallel_ensemble",
    "fractal_registry",
    "order_promotion",
    "subsumption_kernel",
    "fractal_blueprint",
    "architecture_mutator",
    "architecture_canary",
    "self_evolving_runtime",
    "fractal_package",
    "neurogenic_kernel",
    "neurogenic_colony",
    "substrate_resolvers",
    "fractal_serve",
    "simulation_gym",
    "interactive_gym",
    "hard_challenges",
    "pomdp_memory_challenge",
    "gated_memory_challenge",
    "hierarchical_12ax_challenge",
    "executive_reversal_package",
    "fractal_benchmark_suite",
    "continuous_pomdp_cartpole",
    "continuous_regime_shift",
    "intrinsic_motivation_sandbox",
    "world_model_imagination",
    "open_ended_curriculum",
    "multi_agent_society",
    "emergent_communication",
    "homeostatic_division_of_labor",
    "interior_simulation_theater",
    "subconscious_memory_lake",
    "intuition_engine",
    "purpose_aligned_intuition",
    "sensory_cortices",
    "output_action_cortices",
    "continuous_evolution_engine",
    "theory_practice_dialectic",
    "expansion_contraction_sandbox",
    "hierarchical_action_planner",
    "physics_locomotion_sim",
    "topological_navigation_sim",
    "sphere_avatar_world",
    "worldview_manta_sim",
    "cross_substrate_switcher",
    "acorn_oak_growth_sim",
    "spiral_perspective_sim",
    "dialectical_inquiry_sim",
    "metaphysical_contemplation_sim",
    "practical_ethics_sim",
    "identity_becoming_sim",
    "knowledge_taxonomy_nav_sim",
    "epistemic_calibration_sim",
    "causal_science_sim",
    "theory_of_mind_sim",
    "socratic_pedagogy_sim",
    "temporal_foresight_sim",
    "autonomous_inquiry_capstone",
    "codex_constellation_sim",
    "artificial_council_sim",
    "cognitive_exoskeleton_sim",
    "emergency_kernel_sim",
    "living_codex_capstone",
    "peace_transformation_sim",
    "antipattern_rhythm_sim",
    "shih_reconfiguration_sim",
    "completion_release_sim",
    "peace_strategist_capstone",
    "threshold_pause_sim",
    "geometric_grammar_sim",
    "seven_field_revision_sim",
    "dan_mastery_spiral_sim",
    "formless_way_capstone",
    "cognitive_immune_innate_sim",
    "reflexive_control_defense_sim",
    "adaptive_antibody_twin_sim",
    "multiscale_sovereign_shield_sim",
    "sovereign_mind_capstone",
    "opposites_four_region_sim",
    "hexagram_orbit_involution_sim",
    "joint_frustration_parity_sim",
    "coarse_fiber_lifting_sim",
    "opposites_foundations_capstone",
    "neuromod_cli",
]


def main() -> int:
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for mod_name in TEST_MODULES:
        suite.addTests(loader.loadTestsFromName(mod_name))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
