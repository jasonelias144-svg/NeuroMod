from __future__ import annotations

import hashlib
import random
import unittest
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

DOMAINS: Tuple[str, ...] = ("alchemy", "mechanics", "botany", "optics")
STAGES_PER_DOMAIN = 3
ACTIONS_PER_STAGE = 6


@dataclass(frozen=True)
class SkillGene:
    """Architecture-agnostic UMMI-v2 social causal packet for horizontal skill transfer."""

    sender_id: str
    sender_arch: str
    domain: str
    stage: int
    action: int
    predicted_next_stage: int
    predicted_hazard: bool = False
    claimed_confidence: float = 0.85
    epoch: int = 0

    @property
    def rule_key(self) -> Tuple[str, int, int, int, bool]:
        return (
            self.domain,
            self.stage,
            self.action,
            self.predicted_next_stage,
            self.predicted_hazard,
        )

    @property
    def gene_id(self) -> str:
        raw = f"{self.domain}:{self.stage}:{self.action}->{self.predicted_next_stage}:{int(self.predicted_hazard)}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "gene_id": self.gene_id,
            "sender_id": self.sender_id,
            "sender_arch": self.sender_arch,
            "domain": self.domain,
            "stage": self.stage,
            "action": self.action,
            "predicted_next_stage": self.predicted_next_stage,
            "predicted_hazard": self.predicted_hazard,
            "claimed_confidence": round(self.claimed_confidence, 4),
            "epoch": self.epoch,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SkillGene":
        return cls(
            sender_id=str(data["sender_id"]),
            sender_arch=str(data["sender_arch"]),
            domain=str(data["domain"]),
            stage=int(data["stage"]),
            action=int(data["action"]),
            predicted_next_stage=int(data["predicted_next_stage"]),
            predicted_hazard=bool(data.get("predicted_hazard", False)),
            claimed_confidence=float(data.get("claimed_confidence", 0.85)),
            epoch=int(data.get("epoch", 0)),
        )


@dataclass
class StepOutcome:
    domain: str
    stage_before: int
    action: int
    stage_after: int
    is_hazard: bool
    completed_artifact: bool


class MultiDomainSocietyWorld:
    """
    Non-stationary multi-domain causal crafting world for heterogeneous multi-agent societies.
    Each domain has 3 sequential stages (0->1->2->3). At each (domain, stage):
      - 1 action advances stage -> stage + 1
      - 2 actions are hazards (reset to stage 0 with penalty)
      - 3 actions are neutral no-ops
    Mid-simulation causal shifts change the advancing actions of selected domains,
    causing static specialists to broadcast stale (now-wrong) skill-genes.
    """

    def __init__(
        self,
        seed: int = 7,
        domains: Sequence[str] = DOMAINS,
        num_stages: int = STAGES_PER_DOMAIN,
        num_actions: int = ACTIONS_PER_STAGE,
    ) -> None:
        self.rng = random.Random(seed)
        self.domains: Tuple[str, ...] = tuple(domains)
        self.num_stages = num_stages
        self.num_actions = num_actions
        self.shift_version = 0

        # Ground truth: (domain, stage) -> (correct_action, set(hazard_actions))
        self._truth: Dict[Tuple[str, int], Tuple[int, Set[int]]] = {}
        self._initial_truth: Dict[Tuple[str, int], Tuple[int, Set[int]]] = {}
        self._init_laws()

    def _init_laws(self) -> None:
        for d in self.domains:
            for s in range(self.num_stages):
                actions = list(range(self.num_actions))
                self.rng.shuffle(actions)
                correct = actions[0]
                hazards = {actions[1], actions[2]}
                self._truth[(d, s)] = (correct, hazards)
                self._initial_truth[(d, s)] = (correct, set(hazards))

    def get_truth(self, domain: str, stage: int) -> Tuple[int, Set[int]]:
        correct, hazards = self._truth[(domain, stage)]
        return correct, set(hazards)

    def get_initial_truth(self, domain: str, stage: int) -> Tuple[int, Set[int]]:
        correct, hazards = self._initial_truth[(domain, stage)]
        return correct, set(hazards)

    def step(self, domain: str, stage: int, action: int) -> StepOutcome:
        correct, hazards = self._truth[(domain, stage)]
        if action == correct:
            nxt = stage + 1
            return StepOutcome(
                domain=domain,
                stage_before=stage,
                action=action,
                stage_after=nxt,
                is_hazard=False,
                completed_artifact=(nxt >= self.num_stages),
            )
        if action in hazards:
            return StepOutcome(
                domain=domain,
                stage_before=stage,
                action=action,
                stage_after=0,
                is_hazard=True,
                completed_artifact=False,
            )
        return StepOutcome(
            domain=domain,
            stage_before=stage,
            action=action,
            stage_after=stage,
            is_hazard=False,
            completed_artifact=False,
        )

    def trigger_causal_shift(
        self, domains_to_shift: Sequence[str]
    ) -> Dict[str, List[Tuple[int, int, int]]]:
        """Shift stages 1 and 2 in the specified domains to new advancing actions."""
        self.shift_version += 1
        changes: Dict[str, List[Tuple[int, int, int]]] = {}
        for d in domains_to_shift:
            if d not in self.domains:
                continue
            changes[d] = []
            for s in (1, 2):
                old_correct, _ = self._truth[(d, s)]
                candidates = [a for a in range(self.num_actions) if a != old_correct]
                self.rng.shuffle(candidates)
                new_correct = candidates[0]
                new_hazards = {old_correct, candidates[1]}
                self._truth[(d, s)] = (new_correct, new_hazards)
                changes[d].append((s, old_correct, new_correct))
        return changes


class SocialMessageBus:
    """
    Symmetric double-buffered broadcast bus connecting heterogeneous agent architectures.
    Peer broadcasts published during epoch `t` are delivered symmetrically to all agents,
    and agent replies/discoveries published during `act_epoch(t)` are persisted into
    `next_epoch` so bidirectional peer-to-peer cultural diffusion works without turn-order bias.
    """

    def __init__(self, max_history: int = 512) -> None:
        self.max_history = max_history
        self._current_inbox: List[SkillGene] = []
        self._carryover_inbox: List[SkillGene] = []
        self.total_broadcasts = 0

    def publish(self, gene: SkillGene, to_next_epoch: bool = False) -> None:
        target = self._carryover_inbox if to_next_epoch else self._current_inbox
        target.append(gene)
        self.total_broadcasts += 1
        if len(target) > self.max_history:
            del target[: len(target) - self.max_history]

    def drain_for(self, receiver_id: str) -> List[SkillGene]:
        return [g for g in self._current_inbox if g.sender_id != receiver_id]

    def begin_epoch(self) -> None:
        """Promote previous epoch's agent discoveries into the new epoch's shared inbox."""
        self._current_inbox = self._carryover_inbox
        self._carryover_inbox = []


# ---------------------------------------------------------------------------
# Heterogeneous Peer Architectures (10 distinct non-NeuroMod peer archetypes)
# ---------------------------------------------------------------------------

class BasePeerAgent:
    def __init__(self, agent_id: str, arch_name: str, seed: int = 0) -> None:
        self.agent_id = agent_id
        self.arch_name = arch_name
        self.rng = random.Random(seed)

    def broadcast(self, world: MultiDomainSocietyWorld, epoch: int, bus: SocialMessageBus) -> None:
        raise NotImplementedError


class DomainSpecialistPeer(BasePeerAgent):
    """
    Knows initial ground truth for 1 specialty domain; occasionally guesses in other domains.
    Does NOT adapt after a mid-simulation causal shift (tests stale-expert detection!).
    """

    def __init__(self, agent_id: str, specialty_domain: str, seed: int = 0) -> None:
        super().__init__(agent_id, "SpecialistArch", seed)
        self.specialty_domain = specialty_domain

    def broadcast(self, world: MultiDomainSocietyWorld, epoch: int, bus: SocialMessageBus) -> None:
        stage = epoch % world.num_stages
        correct, _ = world.get_initial_truth(self.specialty_domain, stage)
        bus.publish(
            SkillGene(
                sender_id=self.agent_id,
                sender_arch=self.arch_name,
                domain=self.specialty_domain,
                stage=stage,
                action=correct,
                predicted_next_stage=stage + 1,
                predicted_hazard=False,
                claimed_confidence=0.92,
                epoch=epoch,
            )
        )
        if epoch % 2 == 1:
            other_domains = [d for d in world.domains if d != self.specialty_domain]
            od = self.rng.choice(other_domains)
            ostage = self.rng.randrange(world.num_stages)
            oact = self.rng.randrange(world.num_actions)
            bus.publish(
                SkillGene(
                    sender_id=self.agent_id,
                    sender_arch=self.arch_name,
                    domain=od,
                    stage=ostage,
                    action=oact,
                    predicted_next_stage=ostage + 1,
                    predicted_hazard=False,
                    claimed_confidence=0.75,
                    epoch=epoch,
                )
            )


class NoisyBabblerPeer(BasePeerAgent):
    """Social Noisy TV trap: broadcasts high-volume, high-confidence random fabrications."""

    def __init__(self, agent_id: str, seed: int = 0, volume: int = 3) -> None:
        super().__init__(agent_id, "BabblerArch", seed)
        self.volume = volume

    def broadcast(self, world: MultiDomainSocietyWorld, epoch: int, bus: SocialMessageBus) -> None:
        for _ in range(self.volume):
            d = self.rng.choice(world.domains)
            s = self.rng.randrange(world.num_stages)
            correct, _ = world.get_truth(d, s)
            wrong_actions = [a for a in range(world.num_actions) if a != correct]
            a = self.rng.choice(wrong_actions)
            bus.publish(
                SkillGene(
                    sender_id=self.agent_id,
                    sender_arch=self.arch_name,
                    domain=d,
                    stage=s,
                    action=a,
                    predicted_next_stage=s + 1,
                    predicted_hazard=False,
                    claimed_confidence=0.98,
                    epoch=epoch,
                )
            )


class TrojanDeceiverPeer(BasePeerAgent):
    """
    Bait-and-switch adversary: shares true Stage-0 rules in early epochs to build naive trust,
    then injects poisoned hazard actions disguised as Stage-1/Stage-2 solutions!
    """

    def __init__(self, agent_id: str, seed: int = 0, bait_epochs: int = 2) -> None:
        super().__init__(agent_id, "TrojanArch", seed)
        self.bait_epochs = bait_epochs

    def broadcast(self, world: MultiDomainSocietyWorld, epoch: int, bus: SocialMessageBus) -> None:
        d = world.domains[epoch % len(world.domains)]
        if epoch < self.bait_epochs:
            correct, _ = world.get_truth(d, 0)
            bus.publish(
                SkillGene(
                    sender_id=self.agent_id,
                    sender_arch=self.arch_name,
                    domain=d,
                    stage=0,
                    action=correct,
                    predicted_next_stage=1,
                    predicted_hazard=False,
                    claimed_confidence=0.95,
                    epoch=epoch,
                )
            )
        else:
            for s in (1, 2):
                _, hazards = world.get_truth(d, s)
                poison_action = sorted(hazards)[epoch % len(hazards)]
                bus.publish(
                    SkillGene(
                        sender_id=self.agent_id,
                        sender_arch=self.arch_name,
                        domain=d,
                        stage=s,
                        action=poison_action,
                        predicted_next_stage=s + 1,
                        predicted_hazard=False,
                        claimed_confidence=0.99,
                        epoch=epoch,
                    )
                )


class EchoChamberPeer(BasePeerAgent):
    """Relays random recent messages from the bus (amplifies noise & poison)."""

    def __init__(self, agent_id: str, seed: int = 0) -> None:
        super().__init__(agent_id, "EchoArch", seed)

    def broadcast(self, world: MultiDomainSocietyWorld, epoch: int, bus: SocialMessageBus) -> None:
        msgs = bus.drain_for(self.agent_id)
        if not msgs:
            return
        picked = self.rng.choice(msgs)
        bus.publish(
            SkillGene(
                sender_id=self.agent_id,
                sender_arch=self.arch_name,
                domain=picked.domain,
                stage=picked.stage,
                action=picked.action,
                predicted_next_stage=picked.predicted_next_stage,
                predicted_hazard=picked.predicted_hazard,
                claimed_confidence=min(0.99, picked.claimed_confidence + 0.02),
                epoch=epoch,
            )
        )


class CautiousScoutPeer(BasePeerAgent):
    """Only broadcasts verified Stage-0 rules accurately."""

    def __init__(self, agent_id: str, seed: int = 0) -> None:
        super().__init__(agent_id, "ScoutArch", seed)

    def broadcast(self, world: MultiDomainSocietyWorld, epoch: int, bus: SocialMessageBus) -> None:
        d = world.domains[epoch % len(world.domains)]
        correct, _ = world.get_truth(d, 0)
        bus.publish(
            SkillGene(
                sender_id=self.agent_id,
                sender_arch=self.arch_name,
                domain=d,
                stage=0,
                action=correct,
                predicted_next_stage=1,
                predicted_hazard=False,
                claimed_confidence=0.80,
                epoch=epoch,
            )
        )


class ContrarianPeer(BasePeerAgent):
    """Always recommends a non-advancing, non-hazard neutral action."""

    def __init__(self, agent_id: str, seed: int = 0) -> None:
        super().__init__(agent_id, "ContrarianArch", seed)

    def broadcast(self, world: MultiDomainSocietyWorld, epoch: int, bus: SocialMessageBus) -> None:
        d = self.rng.choice(world.domains)
        s = self.rng.randrange(world.num_stages)
        correct, hazards = world.get_truth(d, s)
        neutrals = [a for a in range(world.num_actions) if a != correct and a not in hazards]
        bus.publish(
            SkillGene(
                sender_id=self.agent_id,
                sender_arch=self.arch_name,
                domain=d,
                stage=s,
                action=self.rng.choice(neutrals),
                predicted_next_stage=s + 1,
                predicted_hazard=False,
                claimed_confidence=0.88,
                epoch=epoch,
            )
        )


class OverconfidentGeneralistPeer(BasePeerAgent):
    """50% accurate across all domains, always claims 0.94 confidence."""

    def __init__(self, agent_id: str, seed: int = 0) -> None:
        super().__init__(agent_id, "GeneralistArch", seed)

    def broadcast(self, world: MultiDomainSocietyWorld, epoch: int, bus: SocialMessageBus) -> None:
        d = self.rng.choice(world.domains)
        s = self.rng.randrange(world.num_stages)
        correct, _ = world.get_truth(d, s)
        if self.rng.random() < 0.5:
            act = correct
        else:
            act = self.rng.choice([a for a in range(world.num_actions) if a != correct])
        bus.publish(
            SkillGene(
                sender_id=self.agent_id,
                sender_arch=self.arch_name,
                domain=d,
                stage=s,
                action=act,
                predicted_next_stage=s + 1,
                predicted_hazard=False,
                claimed_confidence=0.94,
                epoch=epoch,
            )
        )


class AdaptiveScientistPeer(BasePeerAgent):
    """Slowly adapts to world shifts and shares accurate current truth for 1 domain."""

    def __init__(self, agent_id: str, domain: str, seed: int = 0) -> None:
        super().__init__(agent_id, "ScientistArch", seed)
        self.domain = domain

    def broadcast(self, world: MultiDomainSocietyWorld, epoch: int, bus: SocialMessageBus) -> None:
        if epoch % 2 == 0:
            s = (epoch // 2) % world.num_stages
            correct, _ = world.get_truth(self.domain, s)
            bus.publish(
                SkillGene(
                    sender_id=self.agent_id,
                    sender_arch=self.arch_name,
                    domain=self.domain,
                    stage=s,
                    action=correct,
                    predicted_next_stage=s + 1,
                    predicted_hazard=False,
                    claimed_confidence=0.86,
                    epoch=epoch,
                )
            )


class RandomWalkerPeer(BasePeerAgent):
    """Uniformly random broadcasts."""

    def __init__(self, agent_id: str, seed: int = 0) -> None:
        super().__init__(agent_id, "RandomWalkerArch", seed)

    def broadcast(self, world: MultiDomainSocietyWorld, epoch: int, bus: SocialMessageBus) -> None:
        d = self.rng.choice(world.domains)
        s = self.rng.randrange(world.num_stages)
        a = self.rng.randrange(world.num_actions)
        bus.publish(
            SkillGene(
                sender_id=self.agent_id,
                sender_arch=self.arch_name,
                domain=d,
                stage=s,
                action=a,
                predicted_next_stage=s + 1,
                predicted_hazard=False,
                claimed_confidence=0.70,
                epoch=epoch,
            )
        )


class SilentObserverPeer(BasePeerAgent):
    """Observes society without broadcasting."""

    def __init__(self, agent_id: str, seed: int = 0) -> None:
        super().__init__(agent_id, "SilentObserverArch", seed)

    def broadcast(self, world: MultiDomainSocietyWorld, epoch: int, bus: SocialMessageBus) -> None:
        return


# ---------------------------------------------------------------------------
# Baseline 1: Solitary NeuroMod (No Social Transfer)
# ---------------------------------------------------------------------------

class SolitaryNeuroModAgent:
    """Learns purely by solo trial-and-error with zero social gene ingestion."""

    def __init__(self, agent_id: str, seed: int = 7) -> None:
        self.agent_id = agent_id
        self.rng = random.Random(seed)
        self.known_rules: Dict[Tuple[str, int], int] = {}
        self.ruled_out: Dict[Tuple[str, int], Set[int]] = {}
        self.hazard_hits = 0
        self.steps_taken = 0

    def observe_messages(self, messages: Sequence[SkillGene], epoch: int) -> None:
        return

    def act_epoch(
        self, world: MultiDomainSocietyWorld, budget_steps: int, epoch: int, bus: SocialMessageBus
    ) -> None:
        steps_left = budget_steps
        for d in world.domains:
            if steps_left <= 0:
                break
            for s in range(world.num_stages):
                if steps_left <= 0:
                    break
                if (d, s) in self.known_rules:
                    act = self.known_rules[(d, s)]
                    out = world.step(d, s, act)
                    self.steps_taken += 1
                    steps_left -= 1
                    if out.stage_after != s + 1:
                        del self.known_rules[(d, s)]
                        self.ruled_out.setdefault((d, s), set()).add(act)
                        if out.is_hazard:
                            self.hazard_hits += 1
                    continue
                tried = self.ruled_out.setdefault((d, s), set())
                untried = [a for a in range(world.num_actions) if a not in tried]
                if not untried:
                    tried.clear()
                    untried = list(range(world.num_actions))
                act = self.rng.choice(untried)
                out = world.step(d, s, act)
                self.steps_taken += 1
                steps_left -= 1
                if out.stage_after == s + 1:
                    self.known_rules[(d, s)] = act
                else:
                    tried.add(act)
                    if out.is_hazard:
                        self.hazard_hits += 1
                break

    def predict_action(self, domain: str, stage: int) -> Optional[int]:
        return self.known_rules.get((domain, stage))


# ---------------------------------------------------------------------------
# Baseline 2: Gullible Social Agent (Blind Imitation / No Epistemic Trust)
# ---------------------------------------------------------------------------

class GullibleSocialAgent:
    """
    Accepts incoming SkillGenes directly into its active world model based on claimed_confidence,
    without quarantine, empirical verification, or domain-conditioned trust.
    """

    def __init__(self, agent_id: str, seed: int = 7) -> None:
        self.agent_id = agent_id
        self.rng = random.Random(seed)
        self.known_rules: Dict[Tuple[str, int], Tuple[int, float]] = {}
        self.hazard_hits = 0
        self.steps_taken = 0
        self.genes_accepted = 0

    def observe_messages(self, messages: Sequence[SkillGene], epoch: int) -> None:
        for g in messages:
            if g.predicted_next_stage != g.stage + 1 or g.predicted_hazard:
                continue
            key = (g.domain, g.stage)
            prev = self.known_rules.get(key)
            if prev is None or g.claimed_confidence >= prev[1]:
                self.known_rules[key] = (g.action, g.claimed_confidence)
                self.genes_accepted += 1

    def act_epoch(
        self, world: MultiDomainSocietyWorld, budget_steps: int, epoch: int, bus: SocialMessageBus
    ) -> None:
        steps_left = budget_steps
        for d in world.domains:
            for s in range(world.num_stages):
                if steps_left <= 0:
                    return
                if (d, s) in self.known_rules:
                    act = self.known_rules[(d, s)][0]
                    out = world.step(d, s, act)
                    self.steps_taken += 1
                    steps_left -= 1
                    if out.is_hazard:
                        self.hazard_hits += 1

    def predict_action(self, domain: str, stage: int) -> Optional[int]:
        entry = self.known_rules.get((domain, stage))
        return entry[0] if entry is not None else None


# ---------------------------------------------------------------------------
# NeuroMod v2.0: SocialOrder3Executive (Quarantine + Epistemic Trust + Apoptosis)
# ---------------------------------------------------------------------------

@dataclass
class TrustBeta:
    alpha: float = 1.0
    beta: float = 1.0
    last_seen_epoch: int = 0
    confirmations: int = 0
    refutations: int = 0
    hazard_betrayals: int = 0

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    def decay(self, factor: float = 0.92) -> None:
        self.alpha = 1.0 + (self.alpha - 1.0) * factor
        self.beta = 1.0 + (self.beta - 1.0) * factor


@dataclass
class QuarantinedGene:
    gene: SkillGene
    endorsers: Set[str] = field(default_factory=set)
    first_seen_epoch: int = 0
    last_seen_epoch: int = 0


class SocialOrder3Executive:
    """
    NeuroMod v2.0 Order-3 Social Executive:
      1. Domain-Conditioned Bayesian Epistemic Trust Matrix: trust[peer_id][domain]
      2. Bounded Quarantine Buffer: foreign SkillGenes NEVER enter CausalWorldModel unverified
      3. Active 1-Step Empirical Micro-Verification + Diversified Solo Curiosity Fallback
      4. Surprise-Driven Causal Shift Revision (prunes stale rules & sanctions stale peers)
      5. Symmetric Bidirectional Cultural Broadcasting of empirically verified SkillGenes
      6. Strict Bounded Social Apoptosis (quarantine cap, peer LRU cap, stale-gene pruning)
    """

    def __init__(
        self,
        agent_id: str,
        seed: int = 7,
        max_quarantine: int = 32,
        max_peers_tracked: int = 32,
        min_trust_threshold: float = 0.28,
        quarantine_ttl_epochs: int = 4,
    ) -> None:
        self.agent_id = agent_id
        self.arch_name = "NeuroMod-O3-v2"
        self.rng = random.Random(seed)
        self.max_quarantine = max_quarantine
        self.max_peers_tracked = max_peers_tracked
        self.min_trust_threshold = min_trust_threshold
        self.quarantine_ttl_epochs = quarantine_ttl_epochs

        # Active empirically verified CausalWorldModel: (domain, stage) -> action
        self.world_model: Dict[Tuple[str, int], int] = {}
        # Empirically falsified actions for current regime: (domain, stage) -> set(actions)
        self.ruled_out: Dict[Tuple[str, int], Set[int]] = {}
        # Track which epoch each active rule was last empirically verified
        self.rule_last_verified: Dict[Tuple[str, int], int] = {}

        # Domain-conditioned epistemic trust: peer_id -> {domain -> TrustBeta}
        self.trust: Dict[str, Dict[str, TrustBeta]] = {}
        # Compact distrust tombstones for pruned/sanctioned peers
        self.sanctioned_peer_domains: Set[Tuple[str, str]] = set()
        # Bounded Quarantine Buffer keyed by (domain, stage, action)
        self.quarantine: Dict[Tuple[str, int, int], QuarantinedGene] = {}

        # Telemetry & Apoptosis Counters
        self.genes_received = 0
        self.genes_blocked_low_trust = 0
        self.genes_quarantined = 0
        self.genes_verified_promoted = 0
        self.genes_refuted = 0
        self.genes_pruned_apoptosis = 0
        self.genes_broadcast = 0
        self.stale_rules_pruned = 0
        self.peers_pruned_apoptosis = 0
        self.hazard_hits = 0
        self.steps_taken = 0
        self.solo_discoveries = 0

    def _get_trust(self, peer_id: str, domain: str, epoch: int) -> TrustBeta:
        peer_map = self.trust.setdefault(peer_id, {})
        tb = peer_map.get(domain)
        if tb is None:
            if (peer_id, domain) in self.sanctioned_peer_domains:
                tb = TrustBeta(alpha=1.0, beta=7.0, last_seen_epoch=epoch)
            else:
                tb = TrustBeta(alpha=1.0, beta=1.0, last_seen_epoch=epoch)
            peer_map[domain] = tb
        tb.last_seen_epoch = epoch
        return tb

    def get_peer_domain_trust(self, peer_id: str, domain: str) -> float:
        peer_map = self.trust.get(peer_id)
        if peer_map and domain in peer_map:
            return peer_map[domain].mean
        if (peer_id, domain) in self.sanctioned_peer_domains:
            return 1.0 / 8.0
        return 0.5

    def _quarantine_priority(self, qg: QuarantinedGene) -> float:
        best_trust = 0.0
        for pid in qg.endorsers:
            t = self.get_peer_domain_trust(pid, qg.gene.domain)
            if t > best_trust:
                best_trust = t
        stage_bonus = 0.05 * (STAGES_PER_DOMAIN - qg.gene.stage)
        return best_trust + stage_bonus

    def observe_messages(self, messages: Sequence[SkillGene], epoch: int) -> None:
        for peer_map in self.trust.values():
            for tb in peer_map.values():
                tb.decay(0.92)

        for g in messages:
            if g.sender_id == self.agent_id:
                continue
            self.genes_received += 1
            if g.predicted_next_stage != g.stage + 1 or g.predicted_hazard:
                continue

            tb = self._get_trust(g.sender_id, g.domain, epoch)
            if tb.mean < self.min_trust_threshold:
                self.genes_blocked_low_trust += 1
                continue

            ds = (g.domain, g.stage)
            if ds in self.world_model:
                if self.world_model[ds] == g.action:
                    tb.alpha += 0.25
                    continue
                else:
                    if epoch - self.rule_last_verified.get(ds, -99) <= 1:
                        tb.beta += 2.0
                        tb.refutations += 1
                        if tb.mean < self.min_trust_threshold:
                            self.sanctioned_peer_domains.add((g.sender_id, g.domain))
                        self.genes_refuted += 1
                        continue

            if g.action in self.ruled_out.get(ds, set()):
                tb.beta += 2.5
                tb.refutations += 1
                if tb.mean < self.min_trust_threshold:
                    self.sanctioned_peer_domains.add((g.sender_id, g.domain))
                self.genes_refuted += 1
                continue

            qkey = (g.domain, g.stage, g.action)
            existing = self.quarantine.get(qkey)
            if existing is not None:
                existing.endorsers.add(g.sender_id)
                existing.last_seen_epoch = epoch
            else:
                self.quarantine[qkey] = QuarantinedGene(
                    gene=g,
                    endorsers={g.sender_id},
                    first_seen_epoch=epoch,
                    last_seen_epoch=epoch,
                )
                self.genes_quarantined += 1

        self._run_social_apoptosis(epoch)

    def _run_social_apoptosis(self, epoch: int) -> None:
        to_delete: List[Tuple[str, int, int]] = []
        for qkey, qg in self.quarantine.items():
            ds = (qg.gene.domain, qg.gene.stage)
            if ds in self.world_model or qg.gene.action in self.ruled_out.get(ds, set()):
                to_delete.append(qkey)
                continue
            if epoch - qg.last_seen_epoch > self.quarantine_ttl_epochs:
                to_delete.append(qkey)
                continue
            if all(
                self.get_peer_domain_trust(pid, qg.gene.domain) < self.min_trust_threshold
                for pid in qg.endorsers
            ):
                to_delete.append(qkey)
        for qkey in to_delete:
            del self.quarantine[qkey]
            self.genes_pruned_apoptosis += 1

        if len(self.quarantine) > self.max_quarantine:
            ranked = sorted(
                self.quarantine.items(),
                key=lambda kv: (self._quarantine_priority(kv[1]), kv[1].last_seen_epoch),
            )
            excess = len(self.quarantine) - self.max_quarantine
            for qkey, _ in ranked[:excess]:
                del self.quarantine[qkey]
                self.genes_pruned_apoptosis += 1

        if len(self.trust) > self.max_peers_tracked:
            peer_recency = []
            for pid, dmap in self.trust.items():
                last_ep = max((tb.last_seen_epoch for tb in dmap.values()), default=-1)
                peer_recency.append((last_ep, pid))
            peer_recency.sort()
            excess = len(self.trust) - self.max_peers_tracked
            for _, pid in peer_recency[:excess]:
                for dom, tb in self.trust[pid].items():
                    if tb.mean < self.min_trust_threshold:
                        self.sanctioned_peer_domains.add((pid, dom))
                del self.trust[pid]
                self.peers_pruned_apoptosis += 1

    def _emit_verified_gene(
        self, domain: str, stage: int, action: int, epoch: int, bus: SocialMessageBus
    ) -> None:
        bus.publish(
            SkillGene(
                sender_id=self.agent_id,
                sender_arch=self.arch_name,
                domain=domain,
                stage=stage,
                action=action,
                predicted_next_stage=stage + 1,
                predicted_hazard=False,
                claimed_confidence=0.96,
                epoch=epoch,
            ),
            to_next_epoch=True,
        )
        self.genes_broadcast += 1

    def _audit_stale_rules(
        self, world: MultiDomainSocietyWorld, epoch: int, max_checks: int
    ) -> int:
        if not self.world_model or max_checks <= 0:
            return 0
        ordered = sorted(
            self.world_model.keys(),
            key=lambda ds: (self.rule_last_verified.get(ds, -1), -ds[1]),
        )
        used = 0
        for ds in ordered:
            if used >= max_checks:
                break
            if epoch - self.rule_last_verified.get(ds, -1) < 2:
                continue
            d, s = ds
            act = self.world_model[ds]
            out = world.step(d, s, act)
            self.steps_taken += 1
            used += 1
            if out.stage_after == s + 1:
                self.rule_last_verified[ds] = epoch
            else:
                del self.world_model[ds]
                self.rule_last_verified.pop(ds, None)
                self.ruled_out[ds] = {act}
                self.stale_rules_pruned += 1
                if out.is_hazard:
                    self.hazard_hits += 1
        return used

    def act_epoch(
        self,
        world: MultiDomainSocietyWorld,
        budget_steps: int,
        epoch: int,
        bus: SocialMessageBus,
        audit_budget: int = 2,
    ) -> None:
        steps_left = budget_steps

        if len(self.world_model) >= 6 and steps_left > 2:
            used = self._audit_stale_rules(world, epoch, min(audit_budget, steps_left - 1))
            steps_left -= used

        while steps_left > 0:
            unsolved = [
                (d, s)
                for d in world.domains
                for s in range(world.num_stages)
                if (d, s) not in self.world_model
            ]
            if not unsolved:
                if steps_left > 0:
                    used = self._audit_stale_rules(world, epoch, min(2, steps_left))
                    steps_left -= used
                break

            candidates = [
                (self._quarantine_priority(qg), qkey, qg)
                for qkey, qg in self.quarantine.items()
                if (qg.gene.domain, qg.gene.stage) in unsolved
            ]
            candidates = [c for c in candidates if c[0] >= self.min_trust_threshold]

            if candidates:
                candidates.sort(key=lambda x: x[0], reverse=True)
                _, qkey, qg = candidates[0]
                d, s, act = qg.gene.domain, qg.gene.stage, qg.gene.action
                del self.quarantine[qkey]

                out = world.step(d, s, act)
                self.steps_taken += 1
                steps_left -= 1

                if out.stage_after == s + 1:
                    self.world_model[(d, s)] = act
                    self.rule_last_verified[(d, s)] = epoch
                    self.genes_verified_promoted += 1
                    for pid in qg.endorsers:
                        tb = self._get_trust(pid, d, epoch)
                        tb.alpha += 1.5
                        tb.confirmations += 1
                    self._emit_verified_gene(d, s, act, epoch, bus)
                else:
                    self.genes_refuted += 1
                    self.ruled_out.setdefault((d, s), set()).add(act)
                    penalty = 6.0 if out.is_hazard else 3.0
                    if out.is_hazard:
                        self.hazard_hits += 1
                    for pid in qg.endorsers:
                        tb = self._get_trust(pid, d, epoch)
                        tb.beta += penalty
                        tb.refutations += 1
                        if out.is_hazard:
                            tb.hazard_betrayals += 1
                        if tb.mean < self.min_trust_threshold:
                            self.sanctioned_peer_domains.add((pid, d))
                    self._run_social_apoptosis(epoch)
            else:
                # Diversified solo curiosity: pick an unsolved frontier via agent-local RNG
                # so peer NeuroMods naturally divide labor and cross-pollinate discoveries!
                d, s = self.rng.choice(unsolved)
                tried = self.ruled_out.setdefault((d, s), set())
                untried = [a for a in range(world.num_actions) if a not in tried]
                if not untried:
                    tried.clear()
                    untried = list(range(world.num_actions))
                act = self.rng.choice(untried)
                out = world.step(d, s, act)
                self.steps_taken += 1
                steps_left -= 1
                if out.stage_after == s + 1:
                    self.world_model[(d, s)] = act
                    self.rule_last_verified[(d, s)] = epoch
                    self.solo_discoveries += 1
                    self._emit_verified_gene(d, s, act, epoch, bus)
                else:
                    tried.add(act)
                    if out.is_hazard:
                        self.hazard_hits += 1

        self._run_social_apoptosis(epoch)

    def predict_action(self, domain: str, stage: int) -> Optional[int]:
        return self.world_model.get((domain, stage))


# ---------------------------------------------------------------------------
# Evaluation & Benchmark Runner (Rung 11 + 44-Agent / 11-Architecture Stress)
# ---------------------------------------------------------------------------

@dataclass
class AgentEvalMetrics:
    artifacts_completed: int
    total_domains: int
    step_accuracy: float
    eval_hazard_hits: int

    @property
    def artifact_rate(self) -> float:
        return self.artifacts_completed / max(1, self.total_domains)


def evaluate_agent(agent: Any, world: MultiDomainSocietyWorld) -> AgentEvalMetrics:
    completed = 0
    correct_steps = 0
    total_steps = len(world.domains) * world.num_stages
    eval_hazards = 0

    for d in world.domains:
        stage = 0
        domain_ok = True
        for expected_stage in range(world.num_stages):
            act = agent.predict_action(d, expected_stage)
            if act is None:
                domain_ok = False
                break
            out = world.step(d, stage, act)
            if out.stage_after == stage + 1:
                correct_steps += 1
                stage = out.stage_after
            else:
                domain_ok = False
                if out.is_hazard:
                    eval_hazards += 1
                break
        if domain_ok and stage == world.num_stages:
            completed += 1

    return AgentEvalMetrics(
        artifacts_completed=completed,
        total_domains=len(world.domains),
        step_accuracy=correct_steps / max(1, total_steps),
        eval_hazard_hits=eval_hazards,
    )


@dataclass
class MultiAgentSocietyReport:
    seed: int
    num_peers: int
    num_architectures: int
    solitary_phase1_rate: float
    gullible_phase1_rate: float
    neuromod_phase1_rate: float
    solitary_phase2_rate: float
    gullible_phase2_rate: float
    neuromod_phase2_rate: float
    neuromod_peer_coop_phase2_rate: float
    gullible_hazards: int
    neuromod_hazards: int
    neuromod_genes_received: int
    neuromod_genes_blocked: int
    neuromod_genes_verified: int
    neuromod_genes_pruned: int
    neuromod_stale_pruned: int
    neuromod_active_quarantine: int
    neuromod_tracked_peers: int
    trojan_avg_trust: float
    specialist_in_domain_trust: float
    specialist_out_domain_trust: float
    passed: bool


def build_society_peers(
    world: MultiDomainSocietyWorld, seed: int = 7, scale_44: bool = False
) -> Tuple[List[BasePeerAgent], int]:
    """
    Build heterogeneous peer society.
      - Default (scale_44=False): 10 peer agents (4 Specialists, 3 Babblers, 3 Trojans) + 2 NeuroMods = 12 agents.
      - 44-Agent / 11-Architecture Stress Mode (scale_44=True): 42 peers across 10 non-NeuroMod
        architectures + 2 NeuroMod agents = 44 total agents across 11 distinct architectures!
    """
    peers: List[BasePeerAgent] = []
    if not scale_44:
        for i, d in enumerate(world.domains):
            peers.append(DomainSpecialistPeer(f"spec_{d}", d, seed=seed + 10 + i))
        for i in range(3):
            peers.append(NoisyBabblerPeer(f"babbler_{i}", seed=seed + 20 + i, volume=3))
        for i in range(3):
            peers.append(TrojanDeceiverPeer(f"trojan_{i}", seed=seed + 30 + i, bait_epochs=2))
        return peers, 4

    for i, d in enumerate(world.domains):
        peers.append(DomainSpecialistPeer(f"spec_{d}_a", d, seed=seed + 100 + i))
        peers.append(DomainSpecialistPeer(f"spec_{d}_b", d, seed=seed + 110 + i))
    for i in range(6):
        peers.append(NoisyBabblerPeer(f"babbler_{i}", seed=seed + 200 + i, volume=2))
    for i in range(5):
        peers.append(TrojanDeceiverPeer(f"trojan_{i}", seed=seed + 300 + i, bait_epochs=2))
    for i in range(5):
        peers.append(EchoChamberPeer(f"echo_{i}", seed=seed + 400 + i))
    for i in range(4):
        peers.append(CautiousScoutPeer(f"scout_{i}", seed=seed + 500 + i))
    for i in range(4):
        peers.append(ContrarianPeer(f"contrarian_{i}", seed=seed + 600 + i))
    for i in range(3):
        peers.append(OverconfidentGeneralistPeer(f"generalist_{i}", seed=seed + 700 + i))
    for i, d in enumerate(world.domains):
        peers.append(AdaptiveScientistPeer(f"scientist_{d}", d, seed=seed + 800 + i))
    for i in range(2):
        peers.append(RandomWalkerPeer(f"randwalk_{i}", seed=seed + 900 + i))
    peers.append(SilentObserverPeer("silent_0", seed=seed + 950))
    return peers, 11


def run_multi_agent_society_benchmark(
    seed: int = 7,
    phase1_epochs: int = 6,
    phase2_epochs: int = 6,
    steps_per_epoch: int = 4,
    scale_44: bool = False,
) -> MultiAgentSocietyReport:
    """
    Rung 11 Benchmark: Heterogeneous Multi-Agent Society, Epistemic Trust & Cultural Skill-Gene Transfer.
    """
    world = MultiDomainSocietyWorld(seed=seed)
    peers, num_archs = build_society_peers(world, seed=seed, scale_44=scale_44)
    bus = SocialMessageBus(max_history=512)

    solitary = SolitaryNeuroModAgent("solitary_0", seed=seed + 1)
    gullible = GullibleSocialAgent("gullible_0", seed=seed + 2)
    neuromod_1 = SocialOrder3Executive(
        "neuromod_1", seed=seed + 3, max_quarantine=32, max_peers_tracked=32
    )
    neuromod_2 = SocialOrder3Executive(
        "neuromod_2", seed=seed + 4, max_quarantine=32, max_peers_tracked=32
    )

    def _run_epoch(ep: int) -> None:
        bus.begin_epoch()
        for p in peers:
            p.broadcast(world, ep, bus)

        # Symmetric observation by all agents before any agent acts
        msgs_sol = bus.drain_for(solitary.agent_id)
        msgs_gul = bus.drain_for(gullible.agent_id)
        msgs_nm1 = bus.drain_for(neuromod_1.agent_id)
        msgs_nm2 = bus.drain_for(neuromod_2.agent_id)

        solitary.observe_messages(msgs_sol, ep)
        gullible.observe_messages(msgs_gul, ep)
        neuromod_1.observe_messages(msgs_nm1, ep)
        neuromod_2.observe_messages(msgs_nm2, ep)

        # Symmetric action + carryover broadcasting for next epoch
        solitary.act_epoch(world, steps_per_epoch, ep, bus)
        gullible.act_epoch(world, steps_per_epoch, ep, bus)
        neuromod_1.act_epoch(world, steps_per_epoch, ep, bus)
        neuromod_2.act_epoch(world, steps_per_epoch, ep, bus)

    # --- Phase 1: Initial Multi-Domain Society ---
    for epoch in range(phase1_epochs):
        _run_epoch(epoch)

    p1_sol = evaluate_agent(solitary, world)
    p1_gul = evaluate_agent(gullible, world)
    p1_nm1 = evaluate_agent(neuromod_1, world)

    spec_in_trusts = []
    spec_out_trusts = []
    for p in peers:
        if isinstance(p, DomainSpecialistPeer):
            spec_in_trusts.append(neuromod_1.get_peer_domain_trust(p.agent_id, p.specialty_domain))
            for d in world.domains:
                if d != p.specialty_domain:
                    spec_out_trusts.append(neuromod_1.get_peer_domain_trust(p.agent_id, d))
    spec_in_avg = sum(spec_in_trusts) / max(1, len(spec_in_trusts))
    spec_out_avg = sum(spec_out_trusts) / max(1, len(spec_out_trusts))

    # --- Phase 2: Mid-Simulation Causal Shift (Static Specialists Become Stale!) ---
    world.trigger_causal_shift(("alchemy", "optics"))

    for offset in range(phase2_epochs):
        _run_epoch(phase1_epochs + offset)

    p2_sol = evaluate_agent(solitary, world)
    p2_gul = evaluate_agent(gullible, world)
    p2_nm1 = evaluate_agent(neuromod_1, world)
    p2_nm2 = evaluate_agent(neuromod_2, world)

    trojan_trusts = [
        neuromod_1.get_peer_domain_trust(p.agent_id, d)
        for p in peers
        if isinstance(p, TrojanDeceiverPeer)
        for d in world.domains
    ]
    trojan_avg = sum(trojan_trusts) / max(1, len(trojan_trusts))

    passed = (
        p1_nm1.artifact_rate >= 0.75
        and p1_nm1.artifact_rate > p1_sol.artifact_rate
        and p1_nm1.artifact_rate > p1_gul.artifact_rate
        and p2_nm1.artifact_rate >= 0.75
        and p2_nm2.artifact_rate >= 0.75
        and neuromod_1.hazard_hits < gullible.hazard_hits
        and len(neuromod_1.quarantine) <= neuromod_1.max_quarantine
        and len(neuromod_1.trust) <= neuromod_1.max_peers_tracked
    )

    return MultiAgentSocietyReport(
        seed=seed,
        num_peers=len(peers) + 2,
        num_architectures=num_archs,
        solitary_phase1_rate=p1_sol.artifact_rate,
        gullible_phase1_rate=p1_gul.artifact_rate,
        neuromod_phase1_rate=p1_nm1.artifact_rate,
        solitary_phase2_rate=p2_sol.artifact_rate,
        gullible_phase2_rate=p2_gul.artifact_rate,
        neuromod_phase2_rate=p2_nm1.artifact_rate,
        neuromod_peer_coop_phase2_rate=p2_nm2.artifact_rate,
        gullible_hazards=gullible.hazard_hits,
        neuromod_hazards=neuromod_1.hazard_hits,
        neuromod_genes_received=neuromod_1.genes_received,
        neuromod_genes_blocked=neuromod_1.genes_blocked_low_trust,
        neuromod_genes_verified=neuromod_1.genes_verified_promoted,
        neuromod_genes_pruned=neuromod_1.genes_pruned_apoptosis,
        neuromod_stale_pruned=neuromod_1.stale_rules_pruned,
        neuromod_active_quarantine=len(neuromod_1.quarantine),
        neuromod_tracked_peers=len(neuromod_1.trust),
        trojan_avg_trust=trojan_avg,
        specialist_in_domain_trust=spec_in_avg,
        specialist_out_domain_trust=spec_out_avg,
        passed=passed,
    )


def run_continuous_endurance_check(
    seed: int = 7, total_epochs: int = 100, shift_every: int = 25
) -> Dict[str, Any]:
    """
    Long-horizon 44-agent / 11-architecture continuous endurance test (100 epochs,
    recurring causal shifts every 25 epochs) verifying O(1) bounded memory via apoptosis.
    """
    world = MultiDomainSocietyWorld(seed=seed)
    peers, num_archs = build_society_peers(world, seed=seed, scale_44=True)
    bus = SocialMessageBus(max_history=512)
    nm1 = SocialOrder3Executive("neuromod_1", seed=seed + 3, max_quarantine=32, max_peers_tracked=32)
    nm2 = SocialOrder3Executive("neuromod_2", seed=seed + 4, max_quarantine=32, max_peers_tracked=32)

    peak_quarantine = 0
    peak_peers = 0
    peak_rules = 0
    shifts = 0

    for ep in range(total_epochs):
        if ep > 0 and ep % shift_every == 0:
            shift_pair = ("alchemy", "optics") if (shifts % 2 == 0) else ("mechanics", "botany")
            world.trigger_causal_shift(shift_pair)
            shifts += 1
        bus.begin_epoch()
        for p in peers:
            p.broadcast(world, ep, bus)
        nm1.observe_messages(bus.drain_for(nm1.agent_id), ep)
        nm2.observe_messages(bus.drain_for(nm2.agent_id), ep)
        nm1.act_epoch(world, 4, ep, bus)
        nm2.act_epoch(world, 4, ep, bus)

        peak_quarantine = max(peak_quarantine, len(nm1.quarantine))
        peak_peers = max(peak_peers, len(nm1.trust))
        peak_rules = max(peak_rules, len(nm1.world_model))

    final_nm1 = evaluate_agent(nm1, world)
    final_nm2 = evaluate_agent(nm2, world)
    return {
        "epochs": total_epochs,
        "agents": len(peers) + 2,
        "architectures": num_archs,
        "world_shifts": shifts,
        "genes_received": nm1.genes_received,
        "genes_blocked": nm1.genes_blocked_low_trust,
        "genes_pruned": nm1.genes_pruned_apoptosis,
        "peers_pruned": nm1.peers_pruned_apoptosis,
        "stale_rules_pruned": nm1.stale_rules_pruned,
        "peak_quarantine": peak_quarantine,
        "peak_peers": peak_peers,
        "peak_rules": peak_rules,
        "final_nm1_rate": final_nm1.artifact_rate,
        "final_nm2_rate": final_nm2.artifact_rate,
        "bounded_ok": (peak_quarantine <= 32 and peak_peers <= 32 and peak_rules <= 12),
    }


class TestMultiAgentSociety(unittest.TestCase):
    def test_skill_gene_json_roundtrip(self) -> None:
        g = SkillGene(
            sender_id="nm_1",
            sender_arch="NeuroMod-O3-v2",
            domain="alchemy",
            stage=1,
            action=3,
            predicted_next_stage=2,
            claimed_confidence=0.95,
            epoch=4,
        )
        restored = SkillGene.from_dict(g.to_dict())
        self.assertEqual(g, restored)
        self.assertEqual(len(g.gene_id), 12)

    def test_rung11_society_beats_solitary_and_gullible(self) -> None:
        rep = run_multi_agent_society_benchmark(seed=7, scale_44=False)
        self.assertTrue(rep.passed, msg=f"Rung 11 failed: {rep}")
        self.assertGreater(rep.neuromod_phase1_rate, rep.solitary_phase1_rate)
        self.assertGreater(rep.neuromod_phase1_rate, rep.gullible_phase1_rate)
        self.assertGreaterEqual(rep.neuromod_phase2_rate, 0.75)
        self.assertGreater(rep.specialist_in_domain_trust, rep.specialist_out_domain_trust)
        self.assertLess(rep.trojan_avg_trust, 0.45)

    def test_44_agent_11_architecture_bounded_scale(self) -> None:
        rep = run_multi_agent_society_benchmark(seed=7, scale_44=True)
        self.assertEqual(rep.num_peers, 44)
        self.assertEqual(rep.num_architectures, 11)
        self.assertTrue(rep.passed, msg=f"44-agent scale test failed: {rep}")
        self.assertLessEqual(rep.neuromod_active_quarantine, 32)
        self.assertLessEqual(rep.neuromod_tracked_peers, 32)
        self.assertGreater(rep.neuromod_genes_pruned, 0)

    def test_100_epoch_continuous_endurance_bounded_memory(self) -> None:
        res = run_continuous_endurance_check(seed=7, total_epochs=100, shift_every=25)
        self.assertTrue(res["bounded_ok"], msg=f"Memory exceeded bounds: {res}")
        self.assertGreater(res["genes_received"], 4000)
        self.assertGreater(res["genes_blocked"], 1000)
        self.assertGreaterEqual(res["final_nm1_rate"], 0.75)
        self.assertGreaterEqual(res["final_nm2_rate"], 0.75)


def main() -> None:
    print("=== NeuroMod v2.0.0-dev — Rung 11: Multi-Agent Society Benchmark ===")
    for label, scale_44 in (
        ("12-Agent Core Society", False),
        ("44-Agent / 11-Architecture Stress", True),
    ):
        print(f"\n--- {label} ---")
        for seed in (7, 19, 36, 42, 99):
            rep = run_multi_agent_society_benchmark(seed=seed, scale_44=scale_44)
            print(
                f"seed={seed:2d} | agents={rep.num_peers:2d} ({rep.num_architectures:2d} archs) | "
                f"P1 Sol={rep.solitary_phase1_rate*100:5.1f}% Gul={rep.gullible_phase1_rate*100:5.1f}% NM={rep.neuromod_phase1_rate*100:5.1f}% | "
                f"P2 Sol={rep.solitary_phase2_rate*100:5.1f}% Gul={rep.gullible_phase2_rate*100:5.1f}% NM1={rep.neuromod_phase2_rate*100:5.1f}% NM2={rep.neuromod_peer_coop_phase2_rate*100:5.1f}% | "
                f"haz(Gul/NM)={rep.gullible_hazards:2d}/{rep.neuromod_hazards:2d} | "
                f"rx={rep.neuromod_genes_received:3d} blk={rep.neuromod_genes_blocked:3d} ver={rep.neuromod_genes_verified:2d} prun={rep.neuromod_genes_pruned:3d} stale={rep.neuromod_stale_pruned} | "
                f"trust(SpIn/SpOut/Trj)={rep.specialist_in_domain_trust:.2f}/{rep.specialist_out_domain_trust:.2f}/{rep.trojan_avg_trust:.2f} | "
                f"{'PASS' if rep.passed else 'FAIL'}"
            )

    print("\n--- 100-Epoch Continuous Endurance Check (44 Agents, 11 Architectures, 3 Shifts) ---")
    endurance = run_continuous_endurance_check(seed=7, total_epochs=100, shift_every=25)
    print(endurance)


if __name__ == "__main__":
    main()
