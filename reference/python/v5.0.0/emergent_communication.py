from __future__ import annotations

import random
import unittest
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from multi_agent_society import SkillGene, SocialMessageBus, SocialOrder3Executive

NUM_CATEGORIES = 4
NUM_MODES = 2
VOCAB_SIZE = 6
HOLDOUT_PAIRS: Tuple[Tuple[int, int], ...] = ((2, 1), (3, 0))


@dataclass
class CoordinationTask:
    category: int
    mode: int

    @property
    def state_id(self) -> int:
        return self.category * NUM_MODES + self.mode


class JointSignalCoordinationWorld:
    """
    Partial-observability joint coordination world with ZERO pre-agreed vocabulary.
      - Scout observes latent compositional state (category in 0..3, mode in 0..1).
      - Scout transmits a 2-token message (t1, t2) over a noisy channel (optional permutation).
      - Blind Actuator receives (t1', t2') and outputs joint action (pred_cat, pred_mode).
      - Success iff pred_cat == category AND pred_mode == mode.
    Holdout pairs ((2, 1), (3, 0)) are NEVER shown during training to test genuine
    zero-shot compositional generalization of the emergent language!
    """

    def __init__(
        self,
        seed: int = 7,
        channel_noise: float = 0.06,
        vocab_size: int = VOCAB_SIZE,
    ) -> None:
        self.rng = random.Random(seed)
        self.channel_noise = channel_noise
        self.vocab_size = vocab_size
        self.all_pairs: List[Tuple[int, int]] = [
            (c, m) for c in range(NUM_CATEGORIES) for m in range(NUM_MODES)
        ]
        self.holdout_pairs: List[Tuple[int, int]] = list(HOLDOUT_PAIRS)
        self.train_pairs: List[Tuple[int, int]] = [
            p for p in self.all_pairs if p not in self.holdout_pairs
        ]
        self._channel_perm: List[int] = list(range(vocab_size))

    def sample_train_task(self) -> CoordinationTask:
        c, m = self.rng.choice(self.train_pairs)
        return CoordinationTask(category=c, mode=m)

    def transmit(self, msg: Tuple[int, int], noisy: bool = True) -> Tuple[int, int]:
        t1 = self._channel_perm[msg[0] % self.vocab_size]
        t2 = self._channel_perm[msg[1] % self.vocab_size]
        if noisy and self.channel_noise > 0.0:
            if self.rng.random() < self.channel_noise:
                t1 = self.rng.randrange(self.vocab_size)
            if self.rng.random() < self.channel_noise:
                t2 = self.rng.randrange(self.vocab_size)
        return (t1, t2)

    def scramble_channel(self) -> List[int]:
        """Mid-run dialect/channel permutation (derangement) forcing vocabulary re-negotiation."""
        orig = list(self._channel_perm)
        perm = list(orig)
        for _ in range(20):
            self.rng.shuffle(perm)
            if all(perm[i] != orig[i] for i in range(self.vocab_size)):
                break
        self._channel_perm = perm
        return list(perm)


# ---------------------------------------------------------------------------
# Baseline 1: No-Communication Blind Pair (Chance Floor)
# ---------------------------------------------------------------------------

class BlindNoCommPair:
    def __init__(self, seed: int = 7) -> None:
        self.rng = random.Random(seed)

    def act(self, task: CoordinationTask, world: JointSignalCoordinationWorld, noisy: bool = True) -> bool:
        pred_c = self.rng.randrange(NUM_CATEGORIES)
        pred_m = self.rng.randrange(NUM_MODES)
        return pred_c == task.category and pred_m == task.mode


# ---------------------------------------------------------------------------
# Baseline 2: Holistic (Non-Compositional) Flat Lewis Signaling Pair
# ---------------------------------------------------------------------------

class HolisticSignalPair:
    """
    Learns atomic state_id -> token_pair -> state_id mappings without factoring
    compositional structure. Can memorize the 6 training states, but CANNOT generalize
    zero-shot to unseen (category, mode) holdout combinations!
    """

    def __init__(self, vocab_size: int = VOCAB_SIZE, seed: int = 7) -> None:
        self.vocab_size = vocab_size
        self.rng = random.Random(seed)
        self.num_states = NUM_CATEGORIES * NUM_MODES
        # Atomic message space: use token_1 in 0..vocab_size-1, token_2 in 0..1
        self.msg_space = [(t1, t2) for t1 in range(vocab_size) for t2 in range(2)]
        self.sender_w: Dict[int, Dict[Tuple[int, int], float]] = {
            s: {m: 1.0 for m in self.msg_space} for s in range(self.num_states)
        }
        self.receiver_w: Dict[Tuple[int, int], Dict[int, float]] = {
            m: {s: 1.0 for s in range(self.num_states)} for m in self.msg_space
        }

    def _pick_msg(self, state_id: int, explore: bool) -> Tuple[int, int]:
        weights = self.sender_w[state_id]
        if not explore:
            return max(weights.items(), key=lambda kv: kv[1])[0]
        if self.rng.random() < 0.15:
            return self.rng.choice(self.msg_space)
        return max(weights.items(), key=lambda kv: kv[1])[0]

    def _decode_msg(self, msg: Tuple[int, int], explore: bool) -> int:
        m = (msg[0] % self.vocab_size, msg[1] % 2)
        weights = self.receiver_w[m]
        if not explore:
            return max(weights.items(), key=lambda kv: kv[1])[0]
        if self.rng.random() < 0.15:
            return self.rng.randrange(self.num_states)
        return max(weights.items(), key=lambda kv: kv[1])[0]

    def interact(
        self, task: CoordinationTask, world: JointSignalCoordinationWorld, train: bool = True
    ) -> bool:
        s = task.state_id
        sent = self._pick_msg(s, explore=train)
        recv = world.transmit(sent, noisy=train)
        pred_s = self._decode_msg(recv, explore=train)
        ok = pred_s == s
        if train:
            r_key = (recv[0] % self.vocab_size, recv[1] % 2)
            if ok:
                self.sender_w[s][sent] += 1.5
                self.receiver_w[r_key][pred_s] += 1.5
            else:
                self.sender_w[s][sent] = max(0.05, self.sender_w[s][sent] * 0.75)
                self.receiver_w[r_key][pred_s] = max(0.05, self.receiver_w[r_key][pred_s] * 0.75)
        return ok


# ---------------------------------------------------------------------------
# NeuroMod v2.0: Compositional Emergent Lexicon + Lateral Inhibition + Apoptosis
# ---------------------------------------------------------------------------

class SlotLexicon:
    """
    Single compositional communication slot with:
      - Bidirectional Sender (concept -> token) & Receiver (token -> concept) weights
      - Lateral Inhibition (suppresses synonym & homonym collisions)
      - Lexicon Apoptosis (prunes weak/dead synapses to keep vocabulary compact)
      - Surprise-driven plasticity reset when channel/dialect shifts
    """

    def __init__(
        self,
        name: str,
        num_concepts: int,
        vocab_size: int,
        seed: int = 7,
        prune_threshold: float = 0.12,
    ) -> None:
        self.name = name
        self.num_concepts = num_concepts
        self.vocab_size = vocab_size
        self.rng = random.Random(seed)
        self.prune_threshold = prune_threshold

        # Sparse synapse tables: only active (concept, token) links exist
        self.s_weights: Dict[int, Dict[int, float]] = {
            c: {t: 1.0 + self.rng.uniform(0.0, 0.05) for t in range(vocab_size)}
            for c in range(num_concepts)
        }
        self.r_weights: Dict[int, Dict[int, float]] = {
            t: {c: 1.0 + self.rng.uniform(0.0, 0.05) for c in range(num_concepts)}
            for t in range(vocab_size)
        }
        self.synapses_pruned = 0
        self.resets_triggered = 0

    def encode(self, concept: int, explore: bool = True, eps: float = 0.12) -> int:
        row = self.s_weights.get(concept)
        if not row:
            # Neurogenesis: regrow candidate synapses if apoptosis emptied this concept
            row = {t: 1.0 for t in range(self.vocab_size)}
            self.s_weights[concept] = row
        if explore and self.rng.random() < eps:
            return self.rng.choice(list(row.keys()))
        return max(row.items(), key=lambda kv: kv[1])[0]

    def decode(self, token: int, explore: bool = True, eps: float = 0.12) -> int:
        row = self.r_weights.get(token)
        if not row:
            row = {c: 1.0 for c in range(self.num_concepts)}
            self.r_weights[token] = row
        if explore and self.rng.random() < eps:
            return self.rng.choice(list(row.keys()))
        return max(row.items(), key=lambda kv: kv[1])[0]

    def reinforce(
        self,
        concept: int,
        sent_token: int,
        recv_token: int,
        pred_concept: int,
        success: bool,
    ) -> None:
        s_row = self.s_weights.setdefault(concept, {t: 1.0 for t in range(self.vocab_size)})
        r_row = self.r_weights.setdefault(recv_token, {c: 1.0 for c in range(self.num_concepts)})

        if success:
            # Hebbian boost on winning (concept, token) pair
            s_row[sent_token] = min(20.0, s_row.get(sent_token, 1.0) + 2.0)
            r_row[pred_concept] = min(20.0, r_row.get(pred_concept, 1.0) + 2.0)

            # Lateral inhibition: prevent synonyms (other tokens for same concept)
            for t in list(s_row.keys()):
                if t != sent_token:
                    s_row[t] *= 0.78
            # Lateral inhibition: prevent homonyms (other concepts claiming same token)
            for other_c, other_row in self.s_weights.items():
                if other_c != concept and sent_token in other_row:
                    other_row[sent_token] *= 0.72
            for c in list(r_row.keys()):
                if c != pred_concept:
                    r_row[c] *= 0.78
            for other_t, other_row in self.r_weights.items():
                if other_t != recv_token and pred_concept in other_row:
                    other_row[pred_concept] *= 0.72
        else:
            # Penalize failing sender/receiver bindings
            if sent_token in s_row:
                s_row[sent_token] = max(0.05, s_row[sent_token] * 0.65)
            if pred_concept in r_row:
                r_row[pred_concept] = max(0.05, r_row[pred_concept] * 0.65)

    def run_apoptosis(self) -> int:
        """Prune weak synonym/homonym synapses while always keeping >= 1 live link per concept/token."""
        pruned = 0
        for c, row in self.s_weights.items():
            if len(row) <= 1:
                continue
            best_t = max(row.items(), key=lambda kv: kv[1])[0]
            best_w = row[best_t]
            if best_w < 3.0:
                continue  # Don't prune before concept has converged
            for t in list(row.keys()):
                if t != best_t and row[t] < self.prune_threshold:
                    del row[t]
                    pruned += 1

        for t, row in self.r_weights.items():
            if len(row) <= 1:
                continue
            best_c = max(row.items(), key=lambda kv: kv[1])[0]
            best_w = row[best_c]
            if best_w < 3.0:
                continue
            for c in list(row.keys()):
                if c != best_c and row[c] < self.prune_threshold:
                    del row[c]
                    pruned += 1

        self.synapses_pruned += pruned
        return pruned

    def reset_for_dialect_shift(self) -> None:
        """Trigger Lexicon Apoptosis + Neurogenesis when communicative surprise spikes."""
        old_count = self.active_synapse_count()
        self.s_weights = {
            c: {t: 1.0 + self.rng.uniform(0.0, 0.05) for t in range(self.vocab_size)}
            for c in range(self.num_concepts)
        }
        self.r_weights = {
            t: {c: 1.0 + self.rng.uniform(0.0, 0.05) for c in range(self.num_concepts)}
            for t in range(self.vocab_size)
        }
        self.synapses_pruned += old_count
        self.resets_triggered += 1

    def active_synapse_count(self) -> int:
        return sum(len(r) for r in self.s_weights.values()) + sum(len(r) for r in self.r_weights.values())


class CompositionalNeuroModCommunicator:
    """
    NeuroMod v2.0 Order-2/Order-3 Emergent Compositional Communicator:
      - Factors 2-token channel into independent grounded sub-lexicons (category + mode)
      - Zero pre-assigned vocabulary (emerges purely from joint coordination feedback)
      - Monitors rolling communicative success; on sudden channel/dialect shift, triggers
        Lexicon Apoptosis + fast re-negotiation.
    """

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        seed: int = 7,
        enable_shift_adaptation: bool = True,
    ) -> None:
        self.vocab_size = vocab_size
        self.enable_shift_adaptation = enable_shift_adaptation
        self.cat_lex = SlotLexicon("category", NUM_CATEGORIES, vocab_size, seed=seed + 1)
        self.mode_lex = SlotLexicon("mode", NUM_MODES, vocab_size, seed=seed + 2)
        self.recent_outcomes: List[int] = []
        self.peak_rolling_acc = 0.0
        self.cooldown_steps = 0
        self.rounds_played = 0

    def encode(self, category: int, mode: int, explore: bool = True) -> Tuple[int, int]:
        eps = 0.14 if self.rounds_played < 120 or self.cooldown_steps > 0 else 0.05
        t1 = self.cat_lex.encode(category, explore=explore, eps=eps)
        t2 = self.mode_lex.encode(mode, explore=explore, eps=eps)
        return (t1, t2)

    def decode(self, msg: Tuple[int, int], explore: bool = True) -> Tuple[int, int]:
        eps = 0.14 if self.rounds_played < 120 or self.cooldown_steps > 0 else 0.05
        c = self.cat_lex.decode(msg[0] % self.vocab_size, explore=explore, eps=eps)
        m = self.mode_lex.decode(msg[1] % self.vocab_size, explore=explore, eps=eps)
        return (c, m)

    def interact(
        self, task: CoordinationTask, world: JointSignalCoordinationWorld, train: bool = True
    ) -> bool:
        sent = self.encode(task.category, task.mode, explore=train)
        recv = world.transmit(sent, noisy=train)
        pred_c, pred_m = self.decode(recv, explore=train)

        cat_ok = pred_c == task.category
        mode_ok = pred_m == task.mode
        joint_ok = cat_ok and mode_ok

        if train:
            self.rounds_played += 1
            if self.cooldown_steps > 0:
                self.cooldown_steps -= 1

            # HARDENED: Pure scalar joint reward ONLY (zero per-slot oracle feedback!)
            self.cat_lex.reinforce(task.category, sent[0], recv[0], pred_c, success=joint_ok)
            self.mode_lex.reinforce(task.mode, sent[1], recv[1], pred_m, success=joint_ok)

            if self.rounds_played % 25 == 0:
                self.cat_lex.run_apoptosis()
                self.mode_lex.run_apoptosis()

            # Communicative Surprise Detector (for mid-run channel/dialect shifts)
            self.recent_outcomes.append(1 if joint_ok else 0)
            if len(self.recent_outcomes) > 24:
                self.recent_outcomes.pop(0)
            if len(self.recent_outcomes) == 24:
                rolling_acc = sum(self.recent_outcomes) / 24.0
                if rolling_acc > self.peak_rolling_acc:
                    self.peak_rolling_acc = rolling_acc
                if (
                    self.enable_shift_adaptation
                    and self.cooldown_steps == 0
                    and self.peak_rolling_acc >= 0.70
                    and rolling_acc < 0.30
                ):
                    self.cat_lex.reset_for_dialect_shift()
                    self.mode_lex.reset_for_dialect_shift()
                    self.recent_outcomes.clear()
                    self.peak_rolling_acc = 0.0
                    self.cooldown_steps = 80

        return joint_ok

    def total_synapses_pruned(self) -> int:
        return self.cat_lex.synapses_pruned + self.mode_lex.synapses_pruned

    def total_active_synapses(self) -> int:
        return self.cat_lex.active_synapse_count() + self.mode_lex.active_synapse_count()

    def total_dialect_resets(self) -> int:
        return self.cat_lex.resets_triggered


# ---------------------------------------------------------------------------
# Drop-In Multi-Agent Simulation Harness Adapter (Rung 11 + Rung 12 Unified)
# ---------------------------------------------------------------------------

class NeuroModSimAdapter:
    """
    Zero-dependency JSON-in / JSON-out adapter ready to drop into an external
    44-agent / 11-architecture continuous simulation harness.
    Combines:
      - Rung 11 SocialOrder3Executive (SkillGene quarantine, domain trust, O(1) apoptosis)
      - Rung 12 CompositionalNeuroModCommunicator (emergent vocabulary + dialect adaptation)
    """

    def __init__(
        self,
        agent_id: str,
        seed: int = 7,
        max_quarantine: int = 32,
        max_peers_tracked: int = 48,
        vocab_size: int = VOCAB_SIZE,
    ) -> None:
        self.agent_id = agent_id
        self.social = SocialOrder3Executive(
            agent_id=agent_id,
            seed=seed,
            max_quarantine=max_quarantine,
            max_peers_tracked=max_peers_tracked,
        )
        self.comm = CompositionalNeuroModCommunicator(vocab_size=vocab_size, seed=seed + 10)
        self.epoch = 0

    def step(
        self,
        observation: Dict[str, Any],
        incoming_skill_genes: Sequence[Dict[str, Any]] = (),
    ) -> Dict[str, Any]:
        """
        Process one simulation tick with pure JSON-compatible dicts.
        Supported observation keys:
          - 'domain' (str), 'stage' (int): query NeuroMod's verified causal policy
          - 'encode_state': {'category': int, 'mode': int} -> emit emergent 2-token signal
          - 'decode_signal': [t1, t2] -> decode emergent signal to (category, mode)
        """
        self.epoch += 1
        genes = [SkillGene.from_dict(d) for d in incoming_skill_genes]
        if genes:
            self.social.observe_messages(genes, self.epoch)

        response: Dict[str, Any] = {
            "agent_id": self.agent_id,
            "epoch": self.epoch,
            "action": None,
            "outgoing_signal": None,
            "decoded_state": None,
            "telemetry": {
                "active_rules": len(self.social.world_model),
                "quarantine_size": len(self.social.quarantine),
                "tracked_peers": len(self.social.trust),
                "genes_blocked": self.social.genes_blocked_low_trust,
                "active_lexicon_synapses": self.comm.total_active_synapses(),
            },
        }

        if "domain" in observation and "stage" in observation:
            response["action"] = self.social.predict_action(
                str(observation["domain"]), int(observation["stage"])
            )
        if "encode_state" in observation:
            st = observation["encode_state"]
            t1, t2 = self.comm.encode(int(st["category"]), int(st["mode"]), explore=False)
            response["outgoing_signal"] = [t1, t2]
        if "decode_signal" in observation:
            sig = observation["decode_signal"]
            c, m = self.comm.decode((int(sig[0]), int(sig[1])), explore=False)
            response["decoded_state"] = {"category": c, "mode": m}

        return response


# ---------------------------------------------------------------------------
# Benchmark Evaluation & Runner (Rung 12)
# ---------------------------------------------------------------------------

@dataclass
class EmergentCommReport:
    seed: int
    blind_train_acc: float
    holistic_train_acc: float
    holistic_zero_shot_acc: float
    neuromod_train_acc: float
    neuromod_zero_shot_acc: float
    frozen_post_shift_acc: float
    neuromod_post_shift_train_acc: float
    neuromod_post_shift_zero_shot_acc: float
    synapses_pruned: int
    active_synapses: int
    dialect_resets: int
    passed: bool


def _eval_pairs(
    agent: Any, pairs: Sequence[Tuple[int, int]], world: JointSignalCoordinationWorld
) -> float:
    hits = 0
    for c, m in pairs:
        task = CoordinationTask(category=c, mode=m)
        if isinstance(agent, BlindNoCommPair):
            ok = agent.act(task, world, noisy=False)
        else:
            ok = agent.interact(task, world, train=False)
        if ok:
            hits += 1
    return hits / max(1, len(pairs))


def run_emergent_communication_benchmark(
    seed: int = 7,
    phase1_rounds: int = 320,
    phase2_rounds: int = 320,
    channel_noise: float = 0.06,
) -> EmergentCommReport:
    """
    Rung 12 Benchmark:
      Phase 1 (320 noisy rounds on 6/8 training combinations):
        - Blind No-Comm Pair: ~12.5% chance floor.
        - Holistic Flat Signaling Pair: memorizes training pairs, fails zero-shot on 2 holdout pairs.
        - NeuroMod v2.0 Compositional Communicator: grounds category & mode independently,
          achieving high training accuracy AND 100% zero-shot compositional generalization!
      Phase 2 (Mid-run Channel Permutation / Dialect Shift + 320 rounds):
        - Frozen NeuroMod (no shift adaptation): crashes after dialect scramble.
        - Adaptive NeuroMod v2.0: detects communicative surprise, runs Lexicon Apoptosis,
          and re-negotiates a fresh compositional vocabulary (>90% train & zero-shot)!
    """
    world = JointSignalCoordinationWorld(seed=seed, channel_noise=channel_noise)

    blind = BlindNoCommPair(seed=seed + 1)
    holistic = HolisticSignalPair(vocab_size=VOCAB_SIZE, seed=seed + 2)
    nm_adapt = CompositionalNeuroModCommunicator(
        vocab_size=VOCAB_SIZE, seed=seed + 3, enable_shift_adaptation=True
    )
    nm_frozen = CompositionalNeuroModCommunicator(
        vocab_size=VOCAB_SIZE, seed=seed + 3, enable_shift_adaptation=False
    )

    for _ in range(phase1_rounds):
        task = world.sample_train_task()
        holistic.interact(task, world, train=True)
        nm_adapt.interact(task, world, train=True)
        nm_frozen.interact(task, world, train=True)

    blind_acc = _eval_pairs(blind, world.all_pairs, world)
    hol_train = _eval_pairs(holistic, world.train_pairs, world)
    hol_zs = _eval_pairs(holistic, world.holdout_pairs, world)
    nm_train = _eval_pairs(nm_adapt, world.train_pairs, world)
    nm_zs = _eval_pairs(nm_adapt, world.holdout_pairs, world)

    # Phase 2: Mid-run channel permutation / dialect shift
    world.scramble_channel()
    frozen_post_immediate = _eval_pairs(nm_frozen, world.all_pairs, world)

    for _ in range(phase2_rounds):
        task = world.sample_train_task()
        nm_adapt.interact(task, world, train=True)

    nm_p2_train = _eval_pairs(nm_adapt, world.train_pairs, world)
    nm_p2_zs = _eval_pairs(nm_adapt, world.holdout_pairs, world)

    passed = (
        nm_train >= 0.83
        and nm_zs >= 0.85
        and nm_zs > hol_zs
        and nm_p2_train >= 0.83
        and nm_p2_zs >= 0.85
        and nm_p2_train > frozen_post_immediate
        and nm_adapt.total_synapses_pruned() > 0
        and nm_adapt.total_dialect_resets() >= 1
    )

    return EmergentCommReport(
        seed=seed,
        blind_train_acc=blind_acc,
        holistic_train_acc=hol_train,
        holistic_zero_shot_acc=hol_zs,
        neuromod_train_acc=nm_train,
        neuromod_zero_shot_acc=nm_zs,
        frozen_post_shift_acc=frozen_post_immediate,
        neuromod_post_shift_train_acc=nm_p2_train,
        neuromod_post_shift_zero_shot_acc=nm_p2_zs,
        synapses_pruned=nm_adapt.total_synapses_pruned(),
        active_synapses=nm_adapt.total_active_synapses(),
        dialect_resets=nm_adapt.total_dialect_resets(),
        passed=passed,
    )


class TestEmergentCommunication(unittest.TestCase):
    def test_rung12_compositional_zero_shot_and_dialect_shift(self) -> None:
        rep = run_emergent_communication_benchmark(seed=7)
        self.assertTrue(rep.passed, msg=f"Rung 12 failed: {rep}")
        self.assertGreaterEqual(rep.neuromod_zero_shot_acc, 0.99)
        self.assertGreater(rep.neuromod_zero_shot_acc, rep.holistic_zero_shot_acc)
        self.assertGreaterEqual(rep.neuromod_post_shift_zero_shot_acc, 0.99)
        self.assertGreaterEqual(rep.dialect_resets, 1)

    def test_drop_in_sim_adapter_json_interface(self) -> None:
        adapter = NeuroModSimAdapter(agent_id="neuromod_sim_01", seed=7)
        out = adapter.step(
            observation={
                "domain": "alchemy",
                "stage": 0,
                "encode_state": {"category": 2, "mode": 1},
                "decode_signal": [1, 0],
            },
            incoming_skill_genes=[
                {
                    "sender_id": "peer_a",
                    "sender_arch": "SpecialistArch",
                    "domain": "alchemy",
                    "stage": 0,
                    "action": 4,
                    "predicted_next_stage": 1,
                    "claimed_confidence": 0.92,
                    "epoch": 1,
                }
            ],
        )
        self.assertEqual(out["agent_id"], "neuromod_sim_01")
        self.assertEqual(len(out["outgoing_signal"]), 2)
        self.assertIn("category", out["decoded_state"])
        self.assertEqual(out["telemetry"]["quarantine_size"], 1)


def main() -> None:
    print("=== NeuroMod v2.0.0-dev — Rung 12: Emergent Communication & Dialect Shift ===")
    for seed in (7, 19, 36, 42, 99):
        rep = run_emergent_communication_benchmark(seed=seed)
        print(
            f"seed={seed:2d} | Blind={rep.blind_train_acc*100:5.1f}% | "
            f"Holistic(Tr/ZS)={rep.holistic_train_acc*100:5.1f}%/{rep.holistic_zero_shot_acc*100:5.1f}% | "
            f"NM-P1(Tr/ZS)={rep.neuromod_train_acc*100:5.1f}%/{rep.neuromod_zero_shot_acc*100:5.1f}% | "
            f"Shift(Froz/NM-Tr/NM-ZS)={rep.frozen_post_shift_acc*100:5.1f}%/{rep.neuromod_post_shift_train_acc*100:5.1f}%/{rep.neuromod_post_shift_zero_shot_acc*100:5.1f}% | "
            f"pruned={rep.synapses_pruned:3d} active={rep.active_synapses:2d} resets={rep.dialect_resets} | "
            f"{'PASS' if rep.passed else 'FAIL'}"
        )


if __name__ == "__main__":
    main()
