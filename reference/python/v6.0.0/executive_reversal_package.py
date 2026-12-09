from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fractal_hardened import ThreadSafeScratchpad
from fractal_ummi_v2 import Budget, DownwardPriors, Request
from hard_challenges import TraceNeuron
from hierarchical_12ax_challenge import (
    ACT_NON_TARGET,
    ACT_TARGET,
    BinaryActionNeurogenicPolicy,
    ExecutiveContextOrder3,
    INNER_CUES,
    InnerWorkingMemoryOrder2,
    OUTER_CUES,
    OneTwoAXEnv,
)
from order1_substrate import SwappableOrder1Module


# =============================================================================
# 1. NON-STATIONARY 1-2-AX RULE-REVERSAL ENVIRONMENT (Prefrontal Set-Shifting)
# =============================================================================

class ReversibleOneTwoAXEnv(OneTwoAXEnv):
    """
    Non-stationary extension of the canonical 1-2-AX benchmark:
      - Phase A (`reversed_rules=False`): Context 1 -> A->X, Context 2 -> B->Y
      - Phase B (`reversed_rules=True`):  Context 1 -> B->Y, Context 2 -> A->X
    The hierarchical working-memory structure (outer context vs. inner cue) stays
    identical, while the Order-1 response mapping completely inverts mid-life.
    """

    def __init__(
        self,
        pairs_per_block: int = 4,
        blocks_per_episode: int = 2,
        reversed_rules: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__(pairs_per_block=pairs_per_block, blocks_per_episode=blocks_per_episode, seed=seed)
        self.reversed_rules = reversed_rules

    def _build_episode(self, custom_stream: Optional[List[str]] = None) -> None:
        super()._build_episode(custom_stream=custom_stream)
        if not self.reversed_rules:
            return
        # Recompute targets & lures under reversed mapping: 1 -> B->Y, 2 -> A->X
        self.targets = []
        self.is_probe = []
        self.is_lure = []
        cur_outer: Optional[str] = None
        cur_inner: Optional[str] = None
        for sym in self.stream:
            if sym in OUTER_CUES:
                cur_outer = sym
                self.targets.append(ACT_NON_TARGET)
                self.is_probe.append(False)
                self.is_lure.append(False)
            elif sym in INNER_CUES:
                cur_inner = sym
                self.targets.append(ACT_NON_TARGET)
                self.is_probe.append(False)
                self.is_lure.append(False)
            else:
                is_tgt = (cur_outer == "1" and cur_inner == "B" and sym == "Y") or (
                    cur_outer == "2" and cur_inner == "A" and sym == "X"
                )
                is_cross_lure = (cur_outer == "1" and cur_inner == "A" and sym == "X") or (
                    cur_outer == "2" and cur_inner == "B" and sym == "Y"
                )
                is_intra_lure = (cur_outer == "1" and cur_inner in ("A", "C") and sym == "Y") or (
                    cur_outer == "2" and cur_inner in ("B", "C") and sym == "X"
                )
                self.targets.append(ACT_TARGET if is_tgt else ACT_NON_TARGET)
                self.is_probe.append(True)
                self.is_lure.append(is_cross_lure or is_intra_lure)


# =============================================================================
# 2. SET-SHIFTING EXECUTIVE MONITOR + RULE-REVERSAL BENCHMARK
# =============================================================================

@dataclass(frozen=True)
class ReversalReport:
    phase_a_accuracy: float
    phase_a_adv_passed: bool
    reversal_shock_accuracy: float
    set_shift_detected_at_ep: Optional[int]
    phase_b_recovery_accuracy: float
    phase_b_adv_passed: bool
    gates_preserved_across_shift: bool
    outer_gate: Dict[str, str]
    inner_gate: Dict[str, str]
    neurons_active: int
    neurons_pruned: int


def evaluate_12ax_adversarial(
    agent: ExecutiveContextOrder3,
    sb: ThreadSafeScratchpad,
    reversed_rules: bool = False,
) -> bool:
    """Zero-exploration deterministic check across cross-context AND intra-context lures."""
    env = ReversibleOneTwoAXEnv(reversed_rules=reversed_rules, seed=0)
    streams = [
        ["1", "C", "X", "B", "Y", "B", "X", "A", "X", "2", "C", "Y", "A", "X", "A", "Y", "B", "Y"],
        ["2", "A", "X", "A", "Y", "B", "X", "B", "Y", "1", "B", "Y", "B", "X", "A", "Y", "A", "X"],
    ]
    for stream in streams:
        obs = env.reset(custom_stream=stream)
        ep_ref = sb.create()
        done = False
        while not done:
            res = agent.invoke(
                Request(
                    "choose_action",
                    {"state": obs, "outer_gate_eps": 0.0, "inner_gate_eps": 0.0, "record_gate": False},
                    ep_ref,
                    Budget(agent.manifest.order, 2000, 100),
                    DownwardPriors(exploration_temp=0.0),
                )
            )
            obs, _, done, info = env.step(int(res.output["action_idx"]))
            if info["is_probe"] and not info["correct"]:
                return False
    return True


def trigger_set_shift_plasticity(policy: BinaryActionNeurogenicPolicy) -> None:
    """
    Downward neuromodulatory set-shift pulse: preserves the grown neuronal topology
    (and consolidated Order-3/Order-2 gates), while clearing stale Order-1 Q-weights
    and visit counts so the reversed mapping is acquired cleanly without interference.
    """
    for neuron in policy.neurons.values():
        neuron.q_weights = [0.0] * len(neuron.q_weights)
        neuron.visit_counts = [0] * len(neuron.visit_counts)


def run_12ax_rule_reversal(
    phase_a_episodes: int = 900,
    phase_b_episodes: int = 220,
    seed: int = 7,
) -> Tuple[ReversalReport, ExecutiveContextOrder3, BinaryActionNeurogenicPolicy, ThreadSafeScratchpad]:
    sb = ThreadSafeScratchpad()
    policy = BinaryActionNeurogenicPolicy(seed=seed, alpha=0.40, replay_sweeps=0, max_neurons=512)
    inner_o2 = InnerWorkingMemoryOrder2("inner-o2", SwappableOrder1Module("o1", ["12ax"], sb, policy), sb, seed=seed)
    exec_o3 = ExecutiveContextOrder3("exec-o3", inner_o2, sb, seed=seed)

    env = ReversibleOneTwoAXEnv(pairs_per_block=4, blocks_per_episode=2, reversed_rules=False, seed=seed)
    flushed = False
    pruned_count = 0
    phase_a_probes: List[int] = []

    # ---- PHASE A: Acquire canonical 1-2-AX hierarchy from scratch ----
    for ep in range(phase_a_episodes):
        obs = env.reset()
        ep_ref = sb.create()
        policy.reset_episode()
        frac = ep / max(1, phase_a_episodes - 1)

        o3_eps = max(0.02, 0.70 * (1.0 - frac / 0.45)) if frac < 0.45 else 0.02
        o2_eps = max(0.02, 0.70 * (1.0 - frac / 0.65)) if frac < 0.65 else 0.02
        policy_eps = 0.60 - (frac / 0.85) * 0.45 if frac < 0.85 else 0.15 - ((frac - 0.85) / 0.15) * 0.13

        if not flushed and frac >= 0.65:
            flushed = True
            pruned_count = policy.prune_and_flush(min_activations=15)

        done = False
        while not done:
            res = exec_o3.invoke(
                Request(
                    "choose_action",
                    {"state": obs, "outer_gate_eps": o3_eps, "inner_gate_eps": o2_eps, "record_gate": True},
                    ep_ref,
                    Budget(exec_o3.manifest.order, 2000, 100),
                    DownwardPriors(exploration_temp=policy_eps),
                )
            )
            eff = res.output["effective_state"]
            a_idx = int(res.output["action_idx"])
            next_obs, reward, done, info = env.step(a_idx)
            policy.observe_transition(eff, a_idx, reward, ("TERM",), True)
            exec_o3.observe_step_outcome(ep_ref, reward, bool(info["is_probe"]))
            if info["is_probe"]:
                phase_a_probes.append(1 if info["correct"] else 0)
            obs = next_obs

    phase_a_acc = sum(phase_a_probes[-120:]) / max(1, len(phase_a_probes[-120:]))
    phase_a_adv = evaluate_12ax_adversarial(exec_o3, sb, reversed_rules=False)

    # Synaptic consolidation snapshot of matured Order-3 / Order-2 gates
    consolidated_outer_q = {k: list(v) for k, v in exec_o3.gate_q.items()}
    consolidated_inner_q = {k: list(v) for k, v in exec_o3.inner_o2.gate_q.items()}
    pre_shift_outer = exec_o3.learned_outer_gate()
    pre_shift_inner = exec_o3.learned_inner_gate()

    # ---- PHASE B: Sudden Mid-Life Rule Reversal (1 -> B->Y, 2 -> A->X) ----
    env.reversed_rules = True
    phase_b_probes: List[int] = []
    rolling_window: List[int] = []
    set_shift_ep: Optional[int] = None
    gates_frozen = False

    for ep in range(phase_b_episodes):
        obs = env.reset()
        ep_ref = sb.create()
        policy.reset_episode()

        # After set-shift detection, boost Order-1 exploration briefly then anneal rapidly
        if set_shift_ep is None:
            policy_eps = 0.02
        else:
            since_shift = (ep - set_shift_ep) / max(1, phase_b_episodes - set_shift_ep - 1)
            policy_eps = max(0.02, 0.50 * (1.0 - since_shift))

        done = False
        while not done:
            res = exec_o3.invoke(
                Request(
                    "choose_action",
                    {"state": obs, "outer_gate_eps": 0.0, "inner_gate_eps": 0.0, "record_gate": not gates_frozen},
                    ep_ref,
                    Budget(exec_o3.manifest.order, 2000, 100),
                    DownwardPriors(exploration_temp=policy_eps),
                )
            )
            eff = res.output["effective_state"]
            a_idx = int(res.output["action_idx"])
            next_obs, reward, done, info = env.step(a_idx)
            policy.observe_transition(eff, a_idx, reward, ("TERM",), True)
            if not gates_frozen:
                exec_o3.observe_step_outcome(ep_ref, reward, bool(info["is_probe"]))
            if info["is_probe"]:
                c = 1 if info["correct"] else 0
                phase_b_probes.append(c)
                rolling_window.append(c)
                if len(rolling_window) > 24:
                    rolling_window.pop(0)
            obs = next_obs

        # Upward prediction-error spike detector:
        # Restores consolidated O3/O2 structural gates from shock damage, freezes them,
        # and fires a downward set-shift plasticity pulse into Order-1!
        if set_shift_ep is None and len(rolling_window) >= 16 and (sum(rolling_window) / len(rolling_window)) < 0.55:
            set_shift_ep = ep
            exec_o3.gate_q = {k: list(v) for k, v in consolidated_outer_q.items()}
            exec_o3.inner_o2.gate_q = {k: list(v) for k, v in consolidated_inner_q.items()}
            gates_frozen = True
            trigger_set_shift_plasticity(policy)

    shock_acc = sum(phase_b_probes[:24]) / max(1, len(phase_b_probes[:24]))
    recovery_acc = sum(phase_b_probes[-120:]) / max(1, len(phase_b_probes[-120:]))
    phase_b_adv = evaluate_12ax_adversarial(exec_o3, sb, reversed_rules=True)
    post_shift_outer = exec_o3.learned_outer_gate()
    post_shift_inner = exec_o3.learned_inner_gate()

    report = ReversalReport(
        phase_a_accuracy=round(phase_a_acc, 3),
        phase_a_adv_passed=phase_a_adv,
        reversal_shock_accuracy=round(shock_acc, 3),
        set_shift_detected_at_ep=set_shift_ep,
        phase_b_recovery_accuracy=round(recovery_acc, 3),
        phase_b_adv_passed=phase_b_adv,
        gates_preserved_across_shift=(pre_shift_outer == post_shift_outer and pre_shift_inner == post_shift_inner),
        outer_gate=post_shift_outer,
        inner_gate=post_shift_inner,
        neurons_active=len(policy.neurons),
        neurons_pruned=pruned_count,
    )
    return report, exec_o3, policy, sb


# =============================================================================
# 3. OPEN-SOURCE HUGGING FACE PACKAGE EXPORTER & VERIFIED LOADER
# =============================================================================

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def export_executive_package(
    output_dir: str | Path,
    model_id: str,
    exec_o3: ExecutiveContextOrder3,
    policy: BinaryActionNeurogenicPolicy,
    report: ReversalReport,
) -> Path:
    """
    Exports a trained 3-order Executive Working-Memory stack into a portable,
    checksum-verified Hugging Face–ready directory:
      - blueprint.json         (3-order architectural topology)
      - executive_weights.json (Order-3 outer gate + Order-2 inner gate + Order-1 neurons)
      - README.md              (Hugging Face YAML Model Card with benchmark metrics)
      - fractal_model.json     (Package manifest + SHA-256 checksums for every file)
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    policy_name = getattr(policy, "_name", "cls-neurogenic-rl")

    blueprint = {
        "schema": "fractal-ummi-v2",
        "model_id": model_id,
        "order": 3,
        "hierarchy": [
            {"order": 3, "type": "ExecutiveContextOrder3", "id": exec_o3.manifest.id},
            {"order": 2, "type": "InnerWorkingMemoryOrder2", "id": exec_o3.inner_o2.manifest.id},
            {"order": 1, "type": "BinaryActionNeurogenicPolicy", "id": policy_name},
        ],
    }
    weights = {
        "order3_outer_gate": {
            "gate_q": exec_o3.gate_q,
            "gate_alpha": exec_o3.gate_alpha,
            "early_churn_penalty": exec_o3.early_churn_penalty,
        },
        "order2_inner_gate": {
            "gate_q": exec_o3.inner_o2.gate_q,
            "gate_alpha": exec_o3.inner_o2.gate_alpha,
        },
        "order1_policy": {
            "name": policy_name,
            "alpha": policy.alpha,
            "gamma": policy.gamma,
            "curiosity_beta": policy.curiosity_beta,
            "max_neurons": policy.max_neurons,
            "neurons": [
                {
                    "neuron_id": n.neuron_id,
                    "center": list(n.center) if isinstance(n.center, tuple) else n.center,
                    "q_weights": list(n.q_weights),
                    "visit_counts": list(n.visit_counts),
                    "activations": n.activations,
                    "is_stem": n.is_stem,
                }
                for n in policy.neurons.values()
            ],
        },
    }

    bp_path = out / "blueprint.json"
    wt_path = out / "executive_weights.json"
    card_path = out / "README.md"
    manifest_path = out / "fractal_model.json"

    bp_path.write_text(json.dumps(blueprint, indent=2, sort_keys=True), encoding="utf-8")
    wt_path.write_text(json.dumps(weights, indent=2, sort_keys=True), encoding="utf-8")

    model_card = f"""---
license: apache-2.0
library_name: fractal-ummi-v2
tags:
  - fractal-ai
  - neurogenic
  - working-memory
  - pbwm
  - 1-2-ax
  - zero-dependency
model-index:
  - name: {model_id}
    results:
      - task:
          type: reinforcement-learning
          name: 1-2-AX Hierarchical Working Memory & Rule Reversal
        dataset:
          type: synthetic-benchmark
          name: ReversibleOneTwoAXEnv
        metrics:
          - type: accuracy
            name: Phase A Probe Accuracy
            value: {report.phase_a_accuracy}
          - type: accuracy
            name: Phase B Reversal Recovery Accuracy
            value: {report.phase_b_recovery_accuracy}
          - type: count
            name: Active Order-1 Neurons
            value: {report.neurons_active}
---

# {model_id}

3-Order Neurogenic Executive Working-Memory model trained on the canonical **1-2-AX** benchmark and **Non-Stationary Rule Reversal** (`1 -> B->Y`, `2 -> A->X`).

## Benchmark Summary
- **Phase A (Canonical 1-2-AX):** `{report.phase_a_accuracy:.1%}` probe accuracy (adversarial passed: `{report.phase_a_adv_passed}`)
- **Phase B Reversal Shock:** dropped to `{report.reversal_shock_accuracy:.1%}`, set-shift detected at episode `{report.set_shift_detected_at_ep}`
- **Phase B Recovery (Fast Transfer):** `{report.phase_b_recovery_accuracy:.1%}` probe accuracy (adversarial passed: `{report.phase_b_adv_passed}`)
- **Gate Structure Preserved Across Shift:** `{report.gates_preserved_across_shift}`
- **Learned Order-3 Outer Gate:** `{report.outer_gate}`
- **Active / Pruned Order-1 Neurons:** `{report.neurons_active}` active / `{report.neurons_pruned}` pruned via apoptosis
"""
    card_path.write_text(model_card, encoding="utf-8")

    checksums = {
        "blueprint.json": _sha256_file(bp_path),
        "executive_weights.json": _sha256_file(wt_path),
        "README.md": _sha256_file(card_path),
    }
    manifest = {
        "format_version": "1.0",
        "model_id": model_id,
        "order": 3,
        "checksums": checksums,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return out


def load_executive_package(
    package_dir: str | Path,
) -> Tuple[ExecutiveContextOrder3, BinaryActionNeurogenicPolicy, ThreadSafeScratchpad, Dict[str, Any]]:
    """
    Verifies SHA-256 integrity of every file in the package, then hydrates a fresh
    3-order `ExecutiveContextOrder3` stack ready for zero-shot inference.
    """
    pkg = Path(package_dir)
    manifest = json.loads((pkg / "fractal_model.json").read_text(encoding="utf-8"))
    for rel_name, expected_sha in manifest["checksums"].items():
        fpath = pkg / rel_name
        if not fpath.exists():
            raise ValueError(f"Missing package file: {rel_name}")
        actual_sha = _sha256_file(fpath)
        if actual_sha != expected_sha:
            raise ValueError(f"Integrity check failed for {rel_name}: expected {expected_sha}, got {actual_sha}")

    blueprint = json.loads((pkg / "blueprint.json").read_text(encoding="utf-8"))
    weights = json.loads((pkg / "executive_weights.json").read_text(encoding="utf-8"))

    sb = ThreadSafeScratchpad()
    p_cfg = weights["order1_policy"]
    policy = BinaryActionNeurogenicPolicy(
        name=p_cfg["name"],
        alpha=float(p_cfg["alpha"]),
        gamma=float(p_cfg["gamma"]),
        curiosity_beta=float(p_cfg["curiosity_beta"]),
        replay_sweeps=0,
        max_neurons=int(p_cfg["max_neurons"]),
    )
    policy.neurons.clear()
    for nd in p_cfg["neurons"]:
        center = tuple(nd["center"]) if isinstance(nd["center"], list) else nd["center"]
        policy.neurons[center] = TraceNeuron(
            neuron_id=nd["neuron_id"],
            center=center,
            q_weights=[float(w) for w in nd["q_weights"]],
            visit_counts=[int(c) for c in nd["visit_counts"]],
            activations=int(nd["activations"]),
            is_stem=bool(nd["is_stem"]),
        )

    o1 = SwappableOrder1Module("o1-reloaded", ["12ax"], sb, policy)
    o2_cfg = weights["order2_inner_gate"]
    inner_o2 = InnerWorkingMemoryOrder2(
        blueprint["hierarchy"][1]["id"], o1, sb, gate_alpha=float(o2_cfg["gate_alpha"])
    )
    inner_o2.gate_q = {k: [float(v[0]), float(v[1])] for k, v in o2_cfg["gate_q"].items()}

    o3_cfg = weights["order3_outer_gate"]
    exec_o3 = ExecutiveContextOrder3(
        blueprint["hierarchy"][0]["id"],
        inner_o2,
        sb,
        gate_alpha=float(o3_cfg["gate_alpha"]),
        early_churn_penalty=float(o3_cfg["early_churn_penalty"]),
    )
    exec_o3.gate_q = {k: [float(v[0]), float(v[1])] for k, v in o3_cfg["gate_q"].items()}

    return exec_o3, policy, sb, manifest


# =============================================================================
# 4. UNIT TESTS: RULE REVERSAL + STRUCTURAL TRANSFER + HF PACKAGE ROUND-TRIP
# =============================================================================

class TestExecutiveReversalAndPackaging(unittest.TestCase):
    def test_rule_reversal_triggers_set_shift_preserves_gates_and_recovers_fast(self) -> None:
        rep, _, _, _ = run_12ax_rule_reversal(phase_a_episodes=900, phase_b_episodes=220, seed=7)

        self.assertTrue(rep.phase_a_adv_passed)
        self.assertGreaterEqual(rep.phase_a_accuracy, 0.90)
        # Reversal genuinely breaks old policy first (shock < 60%)
        self.assertLess(rep.reversal_shock_accuracy, 0.60)
        self.assertIsNotNone(rep.set_shift_detected_at_ep)
        self.assertLessEqual(rep.set_shift_detected_at_ep, 20)
        # Fast positive transfer: recovers in 220 episodes while preserving O3/O2 gates
        self.assertTrue(rep.gates_preserved_across_shift)
        self.assertTrue(rep.phase_b_adv_passed)
        self.assertGreaterEqual(rep.phase_b_recovery_accuracy, 0.90)

    def test_export_verify_and_zero_shot_reload_hf_executive_package(self) -> None:
        rep, exec_o3, policy, _ = run_12ax_rule_reversal(phase_a_episodes=900, phase_b_episodes=220, seed=7)
        with tempfile.TemporaryDirectory() as tmpdir:
            pkg_dir = export_executive_package(
                os.path.join(tmpdir, "fractal-12ax-o3"),
                "fractal-12ax-executive-o3",
                exec_o3,
                policy,
                rep,
            )
            card_text = (pkg_dir / "README.md").read_text(encoding="utf-8")
            self.assertIn("license: apache-2.0", card_text)
            self.assertIn("ReversibleOneTwoAXEnv", card_text)

            reloaded_o3, reloaded_policy, reloaded_sb, manifest = load_executive_package(pkg_dir)
            self.assertEqual(manifest["order"], 3)
            self.assertEqual(len(reloaded_policy.neurons), len(policy.neurons))
            # Zero-shot evaluation on strict reversed adversarial suite with ZERO extra training
            self.assertTrue(evaluate_12ax_adversarial(reloaded_o3, reloaded_sb, reversed_rules=True))

    def test_tampered_weights_fail_package_integrity_check(self) -> None:
        rep, exec_o3, policy, _ = run_12ax_rule_reversal(phase_a_episodes=300, phase_b_episodes=60, seed=7)
        with tempfile.TemporaryDirectory() as tmpdir:
            pkg_dir = export_executive_package(tmpdir, "tamper-test-o3", exec_o3, policy, rep)
            wt_file = pkg_dir / "executive_weights.json"
            wt_file.write_text(wt_file.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_executive_package(pkg_dir)


if __name__ == "__main__":
    rep, exec_o3, policy, _ = run_12ax_rule_reversal(phase_a_episodes=900, phase_b_episodes=220, seed=7)
    print("=== Non-Stationary 1-2-AX Rule Reversal (Prefrontal Set-Shifting) ===")
    print(f"Phase A (1->AX, 2->BY) : acc={rep.phase_a_accuracy:.1%} | adv_passed={rep.phase_a_adv_passed}")
    print(f"Phase B Reversal Shock : shock_acc={rep.reversal_shock_accuracy:.1%} | set_shift_detected_ep={rep.set_shift_detected_at_ep}")
    print(f"Phase B Recovery (220e): acc={rep.phase_b_recovery_accuracy:.1%} | adv_passed={rep.phase_b_adv_passed}")
    print(f"Gates Preserved        : {rep.gates_preserved_across_shift}")
    print(f"Order-3 Outer Gate     : {rep.outer_gate}")
    print(f"Neurons Active/Pruned  : {rep.neurons_active} active / {rep.neurons_pruned} pruned")

    with tempfile.TemporaryDirectory() as tmpdir:
        pkg_dir = export_executive_package(tmpdir, "fractal-12ax-executive-o3", exec_o3, policy, rep)
        reloaded_o3, _, reloaded_sb, _ = load_executive_package(pkg_dir)
        zs_ok = evaluate_12ax_adversarial(reloaded_o3, reloaded_sb, reversed_rules=True)
        print(f"HF Package Reload      : verified SHA-256 | zero_shot_reversed_adv={zs_ok}")
