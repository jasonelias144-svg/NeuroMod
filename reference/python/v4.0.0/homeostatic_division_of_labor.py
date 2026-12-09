from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from multi_agent_society import MultiDomainSocietyWorld, SkillGene, SocialMessageBus

BIOMES: Tuple[str, ...] = ("forage", "alchemy", "mechanics", "optics")
DISCOVERY_BIOMES: Tuple[str, ...] = ("alchemy", "mechanics", "optics")
ROLES: Tuple[str, ...] = ("FORAGER", "SCOUT", "VERIFIER", "DREAMER")


@dataclass
class NeuromodulatorState:
    """Internal biological homeostasis drives for a NeuroMod v2.0 agent."""

    energy: float = 0.85            # Survival reserve [0..1]; <= 0 causes starvation event
    dopamine: float = 0.50          # Learning progress / curiosity drive [0..1]
    norepinephrine: float = 0.15    # Surprise / causal-shift arousal [0..1]
    sleep_pressure: float = 0.0     # Homeostatic fatigue / trace pressure [0..1]


@dataclass
class RoleTelemetry:
    agent_id: str
    role: str
    biome: str
    epoch: int


class HomeostaticColonyWorld:
    """
    Non-stationary, energy-constrained multi-biome colony world for Rung 13:
      - 'forage' biome: verified harvest actions replenish energy (+0.28 personal, +0.08 shared colony pool).
      - 'alchemy', 'mechanics', 'optics': 3-stage causal crafting chains (0->1->2->3, 6 actions/stage).
      - Every waking action costs metabolic energy (0.075); hazards cost extra energy (0.14).
      - At mid-simulation shift (epoch == shift_epoch), 'alchemy' and 'optics' laws scramble
        and 'forage' stage-1 shifts, testing dynamic role reallocation + survival resilience.
    """

    def __init__(self, seed: int = 7) -> None:
        self.core = MultiDomainSocietyWorld(seed=seed, domains=BIOMES, num_stages=3, num_actions=6)
        self.colony_energy_pool: float = 0.40

    @property
    def domains(self) -> Tuple[str, ...]:
        return self.core.domains

    @property
    def num_stages(self) -> int:
        return self.core.num_stages

    @property
    def num_actions(self) -> int:
        return self.core.num_actions

    def step(self, domain: str, stage: int, action: int) -> Tuple[Any, float]:
        out = self.core.step(domain, stage, action)
        energy_delta = -0.075
        if out.is_hazard:
            energy_delta -= 0.14
        elif domain == "forage" and out.stage_after == stage + 1:
            energy_delta += 0.30
            self.colony_energy_pool = min(1.5, self.colony_energy_pool + 0.10)
        return out, energy_delta

    def draw_colony_energy(self, amount: float) -> float:
        taken = min(amount, self.colony_energy_pool)
        self.colony_energy_pool -= taken
        return taken

    def trigger_midlife_catastrophe(self) -> None:
        self.core.trigger_causal_shift(("alchemy", "optics"))
        # Also shift forage stage 1 so foragers must adapt!
        self.core.trigger_causal_shift(("forage",))


# ---------------------------------------------------------------------------
# Baseline 1: Pure-Curiosity Cohort (No Homeostasis -> Starves)
# ---------------------------------------------------------------------------

class CuriosityOnlyAgent:
    def __init__(self, agent_id: str, seed: int = 7) -> None:
        self.agent_id = agent_id
        self.rng = random.Random(seed)
        self.energy = 0.85
        self.starvations = 0
        self.world_model: Dict[Tuple[str, int], int] = {}
        self.ruled_out: Dict[Tuple[str, int], Set[int]] = {}
        self.episodic_traces: List[Tuple[str, int, int, int]] = []

    def act_epoch(self, world: HomeostaticColonyWorld, epoch: int, bus: SocialMessageBus) -> None:
        for _ in range(3):
            # Always chases unsolved discovery biomes, ignoring energy depletion!
            unsolved = [
                (d, s)
                for d in DISCOVERY_BIOMES
                for s in range(world.num_stages)
                if (d, s) not in self.world_model
            ]
            if unsolved:
                d, s = self.rng.choice(unsolved)
                tried = self.ruled_out.setdefault((d, s), set())
                untried = [a for a in range(world.num_actions) if a not in tried]
                if not untried:
                    tried.clear()
                    untried = list(range(world.num_actions))
                act = self.rng.choice(untried)
            else:
                d = self.rng.choice(DISCOVERY_BIOMES)
                s = self.rng.randrange(world.num_stages)
                act = self.world_model.get((d, s), 0)

            out, e_delta = world.step(d, s, act)
            self.episodic_traces.append((d, s, act, out.stage_after))
            self.energy += e_delta
            if out.stage_after == s + 1:
                self.world_model[(d, s)] = act
            else:
                if (d, s) in self.world_model and self.world_model[(d, s)] == act:
                    del self.world_model[(d, s)]
                self.ruled_out.setdefault((d, s), set()).add(act)

            if self.energy <= 0.0:
                self.starvations += 1
                self.energy = 0.35  # Emergency respawn penalty

    def predict_action(self, domain: str, stage: int) -> Optional[int]:
        return self.world_model.get((domain, stage))


# ---------------------------------------------------------------------------
# Baseline 2: Pure-Survival Cohort (No Curiosity -> Stagnates on Forage)
# ---------------------------------------------------------------------------

class SurvivalOnlyAgent:
    def __init__(self, agent_id: str, seed: int = 7) -> None:
        self.agent_id = agent_id
        self.rng = random.Random(seed)
        self.energy = 0.85
        self.starvations = 0
        self.world_model: Dict[Tuple[str, int], int] = {}
        self.ruled_out: Dict[Tuple[str, int], Set[int]] = {}
        self.episodic_traces: List[Tuple[str, int, int, int]] = []

    def act_epoch(self, world: HomeostaticColonyWorld, epoch: int, bus: SocialMessageBus) -> None:
        for _ in range(3):
            # Conservatively camps on 'forage' forever; zero intrinsic drive to explore other biomes
            d = "forage"
            s = epoch % world.num_stages
            if (d, s) in self.world_model:
                act = self.world_model[(d, s)]
            else:
                tried = self.ruled_out.setdefault((d, s), set())
                untried = [a for a in range(world.num_actions) if a not in tried]
                if not untried:
                    tried.clear()
                    untried = list(range(world.num_actions))
                act = self.rng.choice(untried)

            out, e_delta = world.step(d, s, act)
            self.episodic_traces.append((d, s, act, out.stage_after))
            self.energy = min(1.0, self.energy + e_delta)
            if out.stage_after == s + 1:
                self.world_model[(d, s)] = act
            else:
                if (d, s) in self.world_model and self.world_model[(d, s)] == act:
                    del self.world_model[(d, s)]
                self.ruled_out.setdefault((d, s), set()).add(act)

            if self.energy <= 0.0:
                self.starvations += 1
                self.energy = 0.35

    def predict_action(self, domain: str, stage: int) -> Optional[int]:
        return self.world_model.get((domain, stage))


# ---------------------------------------------------------------------------
# NeuroMod v2.0: Homeostatic Self-Organizing Agent (Division of Labor + Sleep)
# ---------------------------------------------------------------------------

class HomeostaticNeuroModAgent:
    """
    Identical-start NeuroMod v2.0 agent with:
      1. 4-Hormone Homeostasis (Energy, Dopamine, Norepinephrine, Sleep Pressure)
      2. Response-Threshold Stigmergic Division of Labor (FORAGER / SCOUT / VERIFIER / DREAMER)
         -- Zero hardcoded roles! Agents spontaneously specialize based on internal drives
            + observed peer activity, and dynamically re-specialize after midlife shifts.
      3. Autonomous Offline Sleep-Wake Consolidation (replays high-value traces & runs
         strict O(1) Episodic + Quarantine Apoptosis, staggering sleep across the cohort).
    """

    def __init__(
        self,
        agent_id: str,
        seed: int = 7,
        max_traces: int = 36,
        max_quarantine: int = 24,
    ) -> None:
        self.agent_id = agent_id
        self.arch_name = "NeuroMod-Homeostatic-v2"
        self.rng = random.Random(seed)
        self.max_traces = max_traces
        self.max_quarantine = max_quarantine

        self.drives = NeuromodulatorState(
            energy=0.85,
            dopamine=0.50,
            norepinephrine=0.15,
            sleep_pressure=self.rng.uniform(0.0, 0.25),  # slight natural phase offset
        )

        # Adaptive response thresholds (lower = stronger specialization affinity)
        self.role_thresholds: Dict[str, float] = {
            "FORAGER": 0.50 + self.rng.uniform(-0.04, 0.04),
            "SCOUT": 0.50 + self.rng.uniform(-0.04, 0.04),
            "VERIFIER": 0.50 + self.rng.uniform(-0.04, 0.04),
        }
        self.biome_affinity: Dict[str, float] = {
            b: 0.50 + self.rng.uniform(-0.05, 0.05) for b in DISCOVERY_BIOMES
        }

        self.world_model: Dict[Tuple[str, int], int] = {}
        self.rule_last_verified: Dict[Tuple[str, int], int] = {}
        self.ruled_out: Dict[Tuple[str, int], Set[int]] = {}
        self.quarantine: Dict[Tuple[str, int, int], SkillGene] = {}
        self.episodic_traces: List[Tuple[str, int, int, int, bool]] = []

        # Telemetry
        self.starvations = 0
        self.sleep_cycles = 0
        self.traces_replayed = 0
        self.traces_pruned_apoptosis = 0
        self.genes_shared = 0
        self.genes_verified = 0
        self.stale_rules_pruned = 0
        self.role_counts: Dict[str, int] = {r: 0 for r in ROLES}
        self.last_role: str = "SCOUT"
        self.last_biome: str = "alchemy"

    def observe_social_and_roles(
        self,
        messages: Sequence[SkillGene],
        peer_roles: Sequence[RoleTelemetry],
        epoch: int,
    ) -> Tuple[Dict[str, int], Dict[str, int]]:
        """Ingest peer SkillGenes into Quarantine & tally peer role/biome coverage."""
        for g in messages:
            if g.sender_id == self.agent_id:
                continue
            ds = (g.domain, g.stage)
            if ds in self.world_model and self.world_model[ds] == g.action:
                continue
            if g.action in self.ruled_out.get(ds, set()):
                continue
            qkey = (g.domain, g.stage, g.action)
            self.quarantine[qkey] = g

        # Keep quarantine strictly bounded
        if len(self.quarantine) > self.max_quarantine:
            keys = list(self.quarantine.keys())
            for k in keys[: len(self.quarantine) - self.max_quarantine]:
                del self.quarantine[k]

        role_tally: Dict[str, int] = {r: 0 for r in ROLES}
        biome_tally: Dict[str, int] = {b: 0 for b in BIOMES}
        for rt in peer_roles:
            if rt.agent_id == self.agent_id:
                continue
            role_tally[rt.role] = role_tally.get(rt.role, 0) + 1
            biome_tally[rt.biome] = biome_tally.get(rt.biome, 0) + 1
        return role_tally, biome_tally

    def _select_emergent_role(
        self,
        world: HomeostaticColonyWorld,
        role_tally: Dict[str, int],
    ) -> str:
        # 1. Hard survival reflex if personal energy is critically low
        if self.drives.energy < 0.52:
            return "FORAGER"

        # 2. Autonomous staggered sleep-wake consolidation when fatigue/traces are high
        #    (avoid sleeping if another peer is already dreaming AND energy is tight)
        if (
            self.drives.sleep_pressure >= 0.78
            and self.drives.energy >= 0.48
            and role_tally.get("DREAMER", 0) == 0
        ):
            return "DREAMER"

        # 3. Compute stimuli for FORAGER, SCOUT, VERIFIER via response-threshold stigmergy
        foragers_active = role_tally.get("FORAGER", 0)
        scouts_active = role_tally.get("SCOUT", 0)
        verifiers_active = role_tally.get("VERIFIER", 0)

        # Forage stimulus increases when colony pool is low or no peer is foraging
        forage_stimulus = (
            (1.0 - self.drives.energy) * 0.9
            + max(0.0, 0.55 - world.colony_energy_pool) * 0.8
            + (0.35 if foragers_active == 0 else -0.18 * foragers_active)
        )

        # Scout stimulus increases with unsolved discovery frontiers + norepinephrine surprise
        unsolved_disc = sum(
            1
            for d in DISCOVERY_BIOMES
            for s in range(world.num_stages)
            if (d, s) not in self.world_model
        )
        scout_stimulus = (
            0.35
            + 0.08 * unsolved_disc
            + 0.45 * self.drives.norepinephrine
            + 0.20 * self.drives.dopamine
            - 0.14 * scouts_active
        )

        # Verifier stimulus increases when Quarantine holds unverified peer SkillGenes
        unsolved_q = sum(
            1
            for (d, s, _) in self.quarantine.keys()
            if (d, s) not in self.world_model
        )
        verifier_stimulus = (
            (0.45 + 0.14 * min(5, unsolved_q) - 0.16 * verifiers_active)
            if unsolved_q > 0
            else 0.05
        )

        # Response-threshold scoring: S^2 / (S^2 + theta^2)
        def _resp(stim: float, theta: float) -> float:
            s = max(0.01, stim)
            return (s * s) / (s * s + theta * theta)

        scores = {
            "FORAGER": _resp(forage_stimulus, self.role_thresholds["FORAGER"]),
            "SCOUT": _resp(scout_stimulus, self.role_thresholds["SCOUT"]),
            "VERIFIER": _resp(verifier_stimulus, self.role_thresholds["VERIFIER"]),
        }
        chosen = max(scores.items(), key=lambda kv: kv[1])[0]

        # Plastic threshold reinforcement (ant/bee self-organization):
        # performing a role lowers its threshold slightly; unused roles drift back toward 0.5
        for r in ("FORAGER", "SCOUT", "VERIFIER"):
            if r == chosen:
                self.role_thresholds[r] = max(0.22, self.role_thresholds[r] - 0.03)
            else:
                self.role_thresholds[r] = min(0.78, self.role_thresholds[r] + 0.012)
        return chosen

    def _run_sleep_consolidation(self, epoch: int, bus: SocialMessageBus) -> None:
        """Offline Sleep-Wake Cycle: replay verified traces, broadcast distilled genes, run apoptosis."""
        self.sleep_cycles += 1

        # 1. Replay successful episodic traces & re-broadcast distilled SkillGenes
        success_traces = [tr for tr in self.episodic_traces if tr[4]]
        for d, s, act, _, _ in success_traces[-6:]:
            self.traces_replayed += 1
            if self.world_model.get((d, s)) == act:
                bus.publish(
                    SkillGene(
                        sender_id=self.agent_id,
                        sender_arch=self.arch_name,
                        domain=d,
                        stage=s,
                        action=act,
                        predicted_next_stage=s + 1,
                        claimed_confidence=0.97,
                        epoch=epoch,
                    ),
                    to_next_epoch=True,
                )
                self.genes_shared += 1

        # 2. Synaptic & Episodic Apoptosis: prune redundant/old traces down to compact core
        if len(self.episodic_traces) > 8:
            pruned = len(self.episodic_traces) - 8
            self.episodic_traces = self.episodic_traces[-8:]
            self.traces_pruned_apoptosis += pruned

        # 3. Prune obsolete quarantine genes
        for qkey in list(self.quarantine.keys()):
            d, s, act = qkey
            if (d, s) in self.world_model or act in self.ruled_out.get((d, s), set()):
                del self.quarantine[qkey]
                self.traces_pruned_apoptosis += 1

        # 4. Restore homeostasis (clear sleep pressure, recover metabolic reserve)
        self.drives.sleep_pressure = 0.0
        self.drives.energy = min(1.0, self.drives.energy + 0.14)
        self.drives.norepinephrine *= 0.70

    def _execute_step(
        self,
        world: HomeostaticColonyWorld,
        domain: str,
        stage: int,
        action: int,
        epoch: int,
        bus: SocialMessageBus,
        from_quarantine: bool = False,
    ) -> bool:
        out, e_delta = world.step(domain, stage, action)
        self.drives.energy = min(1.0, self.drives.energy + e_delta)

        # Draw from shared colony pool if personal energy dips low
        if self.drives.energy < 0.45 and world.colony_energy_pool > 0.0:
            self.drives.energy = min(1.0, self.drives.energy + world.draw_colony_energy(0.25))

        if self.drives.energy <= 0.0:
            self.starvations += 1
            self.drives.energy = 0.35

        succeeded = out.stage_after == stage + 1
        self.episodic_traces.append((domain, stage, action, out.stage_after, succeeded))
        if len(self.episodic_traces) > self.max_traces:
            self.episodic_traces.pop(0)
            self.traces_pruned_apoptosis += 1

        ds = (domain, stage)
        if succeeded:
            is_new = ds not in self.world_model
            self.world_model[ds] = action
            self.rule_last_verified[ds] = epoch
            if is_new:
                self.drives.dopamine = min(1.0, self.drives.dopamine + 0.18)
                if from_quarantine:
                    self.genes_verified += 1
                bus.publish(
                    SkillGene(
                        sender_id=self.agent_id,
                        sender_arch=self.arch_name,
                        domain=domain,
                        stage=stage,
                        action=action,
                        predicted_next_stage=stage + 1,
                        claimed_confidence=0.95,
                        epoch=epoch,
                    ),
                    to_next_epoch=True,
                )
                self.genes_shared += 1
            else:
                self.drives.dopamine = max(0.15, self.drives.dopamine * 0.96)
        else:
            # Causal shift surprise if a previously verified rule just failed!
            if ds in self.world_model and self.world_model[ds] == action:
                del self.world_model[ds]
                self.rule_last_verified.pop(ds, None)
                self.ruled_out[ds] = {action}
                self.stale_rules_pruned += 1
                self.drives.norepinephrine = min(1.0, self.drives.norepinephrine + 0.55)
            else:
                self.ruled_out.setdefault(ds, set()).add(action)
        return succeeded

    def act_epoch(
        self,
        world: HomeostaticColonyWorld,
        epoch: int,
        bus: SocialMessageBus,
        role_tally: Dict[str, int],
        biome_tally: Dict[str, int],
        steps_per_epoch: int = 3,
    ) -> RoleTelemetry:
        role = self._select_emergent_role(world, role_tally)
        self.last_role = role
        self.role_counts[role] += 1

        if role == "DREAMER":
            self._run_sleep_consolidation(epoch, bus)
            self.last_biome = "sleep"
            return RoleTelemetry(self.agent_id, role, "sleep", epoch)

        active_biome = "forage"
        for step_idx in range(steps_per_epoch):
            # Intra-epoch cortisol reflex: interrupt exploration immediately if energy dips low
            if self.drives.energy < 0.46 and role != "FORAGER":
                role = "FORAGER"
            if role == "FORAGER":
                active_biome = "forage"
                # Prefer known verified forage stage; else verify quarantined forage SkillGene; else solo probe
                known_f = [s for s in range(world.num_stages) if ("forage", s) in self.world_model]
                if known_f:
                    s = known_f[step_idx % len(known_f)]
                    act = self.world_model[("forage", s)]
                    self._execute_step(world, "forage", s, act, epoch, bus)
                else:
                    q_forage = [
                        (qkey, g)
                        for qkey, g in self.quarantine.items()
                        if g.domain == "forage" and (g.domain, g.stage) not in self.world_model
                    ]
                    if q_forage:
                        qkey, g = q_forage[0]
                        del self.quarantine[qkey]
                        self._execute_step(
                            world, "forage", g.stage, g.action, epoch, bus, from_quarantine=True
                        )
                    else:
                        s = 0
                        tried = self.ruled_out.setdefault(("forage", s), set())
                        untried = [a for a in range(world.num_actions) if a not in tried]
                        if not untried:
                            tried.clear()
                            untried = list(range(world.num_actions))
                        act = self.rng.choice(untried)
                        self._execute_step(world, "forage", s, act, epoch, bus)

            elif role == "VERIFIER":
                # Pick an unverified quarantined gene for an unsolved (domain, stage)
                q_cands = [
                    (qkey, g)
                    for qkey, g in self.quarantine.items()
                    if (g.domain, g.stage) not in self.world_model
                ]
                if q_cands:
                    qkey, g = q_cands[0]
                    del self.quarantine[qkey]
                    active_biome = g.domain
                    self._execute_step(
                        world, g.domain, g.stage, g.action, epoch, bus, from_quarantine=True
                    )
                else:
                    # Fallback to auditing oldest rule to catch midlife causal shifts!
                    if self.world_model:
                        oldest_ds = min(
                            self.world_model.keys(),
                            key=lambda ds: self.rule_last_verified.get(ds, -1),
                        )
                        active_biome = oldest_ds[0]
                        self._execute_step(
                            world, oldest_ds[0], oldest_ds[1], self.world_model[oldest_ds], epoch, bus
                        )
                    else:
                        role = "SCOUT"

            if role == "SCOUT":
                # Choose an unsolved discovery biome with highest (affinity - peer_crowding)
                unsolved_by_biome: Dict[str, List[int]] = {}
                for b in DISCOVERY_BIOMES:
                    stages = [s for s in range(world.num_stages) if (b, s) not in self.world_model]
                    if stages:
                        unsolved_by_biome[b] = stages

                if unsolved_by_biome:
                    best_b = max(
                        unsolved_by_biome.keys(),
                        key=lambda b: self.biome_affinity[b] - 0.25 * biome_tally.get(b, 0),
                    )
                    active_biome = best_b
                    s = unsolved_by_biome[best_b][0]
                    tried = self.ruled_out.setdefault((best_b, s), set())
                    untried = [a for a in range(world.num_actions) if a not in tried]
                    if not untried:
                        tried.clear()
                        untried = list(range(world.num_actions))
                    act = self.rng.choice(untried)
                    ok = self._execute_step(world, best_b, s, act, epoch, bus)
                    if ok:
                        self.biome_affinity[best_b] = min(0.95, self.biome_affinity[best_b] + 0.08)
                else:
                    # All discovery biomes currently mastered -> audit oldest discovery rule
                    disc_rules = [ds for ds in self.world_model if ds[0] in DISCOVERY_BIOMES]
                    if disc_rules:
                        oldest_ds = min(
                            disc_rules, key=lambda ds: self.rule_last_verified.get(ds, -1)
                        )
                        active_biome = oldest_ds[0]
                        self._execute_step(
                            world, oldest_ds[0], oldest_ds[1], self.world_model[oldest_ds], epoch, bus
                        )

            # Accumulate homeostatic sleep pressure & decay norepinephrine
            self.drives.sleep_pressure = min(
                1.0, self.drives.sleep_pressure + 0.055 + 0.002 * len(self.episodic_traces)
            )
            self.drives.norepinephrine = max(0.08, self.drives.norepinephrine * 0.90)

        self.last_biome = active_biome
        return RoleTelemetry(self.agent_id, role, active_biome, epoch)

    def predict_action(self, domain: str, stage: int) -> Optional[int]:
        return self.world_model.get((domain, stage))


# ---------------------------------------------------------------------------
# Evaluation & Benchmark Runner (Rung 13)
# ---------------------------------------------------------------------------

def _cohort_discovery_mastery(agents: Sequence[Any], world: HomeostaticColonyWorld) -> float:
    """Average fraction of the 3 discovery biomes (alchemy, mechanics, optics) mastered per agent."""
    total_completed = 0
    total_possible = len(agents) * len(DISCOVERY_BIOMES)
    for ag in agents:
        for d in DISCOVERY_BIOMES:
            ok = True
            for s in range(world.num_stages):
                act = ag.predict_action(d, s)
                if act is None:
                    ok = False
                    break
                out = world.core.step(d, s, act)
                if out.stage_after != s + 1:
                    ok = False
                    break
            if ok:
                total_completed += 1
    return total_completed / max(1, total_possible)


def _role_diversity_entropy(agents: Sequence[HomeostaticNeuroModAgent]) -> float:
    """Normalized Shannon entropy [0..1] across emergent role usage across the cohort."""
    totals = {r: sum(a.role_counts[r] for a in agents) for r in ROLES}
    grand = sum(totals.values())
    if grand == 0:
        return 0.0
    h = 0.0
    for cnt in totals.values():
        if cnt > 0:
            p = cnt / grand
            h -= p * math.log2(p)
    return h / math.log2(len(ROLES))


@dataclass
class HomeostaticDivisionReport:
    seed: int
    curiosity_mastery: float
    curiosity_starvations: int
    survival_mastery: float
    survival_starvations: int
    neuromod_pre_shift_mastery: float
    neuromod_post_shift_mastery: float
    neuromod_starvations: int
    neuromod_role_entropy: float
    neuromod_sleep_cycles: int
    neuromod_traces_pruned: int
    neuromod_peak_traces: int
    neuromod_genes_verified: int
    neuromod_stale_pruned: int
    passed: bool


def run_homeostatic_division_benchmark(
    seed: int = 7,
    total_epochs: int = 80,
    shift_epoch: int = 40,
    cohort_size: int = 4,
) -> HomeostaticDivisionReport:
    """
    Rung 13 Benchmark: 4-Agent Cohort over 80 continuous epochs with a mid-simulation catastrophe
    at epoch 40 (shifting 'alchemy', 'optics', and 'forage').
      - Curiosity-Only Cohort: discovers biomes but repeatedly starves to death.
      - Survival-Only Cohort: zero starvations, but 0% discovery mastery (total stagnation).
      - Homeostatic NeuroMod v2.0 Cohort: self-organizes into FORAGER/SCOUT/VERIFIER/DREAMER
        without hardcoded roles, hits high discovery mastery pre- and post-shift, sustains
        0 starvations, and enforces strict O(1) bounded episodic memory via sleep apoptosis.
    """
    # Run each cohort in its own identical seeded clone of the world
    w_cur = HomeostaticColonyWorld(seed=seed)
    w_sur = HomeostaticColonyWorld(seed=seed)
    w_nm = HomeostaticColonyWorld(seed=seed)

    bus_cur = SocialMessageBus()
    bus_sur = SocialMessageBus()
    bus_nm = SocialMessageBus()

    cur_agents = [CuriosityOnlyAgent(f"cur_{i}", seed=seed + 10 + i) for i in range(cohort_size)]
    sur_agents = [SurvivalOnlyAgent(f"sur_{i}", seed=seed + 20 + i) for i in range(cohort_size)]
    nm_agents = [
        HomeostaticNeuroModAgent(f"nm_{i}", seed=seed + 30 + i, max_traces=36, max_quarantine=24)
        for i in range(cohort_size)
    ]

    prev_roles: List[RoleTelemetry] = []
    pre_shift_mastery = 0.0
    peak_traces = 0

    for ep in range(total_epochs):
        if ep == shift_epoch:
            pre_shift_mastery = _cohort_discovery_mastery(nm_agents, w_nm)
            w_cur.trigger_midlife_catastrophe()
            w_sur.trigger_midlife_catastrophe()
            w_nm.trigger_midlife_catastrophe()

        # Curiosity-only & Survival-only baselines
        for a in cur_agents:
            a.act_epoch(w_cur, ep, bus_cur)
        for a in sur_agents:
            a.act_epoch(w_sur, ep, bus_sur)

        # Homeostatic NeuroMod cohort (symmetric bus + stigmergic role telemetry)
        bus_nm.begin_epoch()
        new_roles: List[RoleTelemetry] = []
        # Observe symmetrically first
        tallies = []
        for a in nm_agents:
            rt, bt = a.observe_social_and_roles(bus_nm.drain_for(a.agent_id), prev_roles, ep)
            tallies.append((rt, bt))
        # Act with live intra-epoch dreamer awareness so sleep cycles stagger naturally
        live_roles = list(prev_roles)
        for a, (rt, bt) in zip(nm_agents, tallies):
            # Update live dreamer count so two agents don't sleep on the exact same tick
            rt["DREAMER"] = sum(1 for x in new_roles if x.role == "DREAMER")
            tel = a.act_epoch(w_nm, ep, bus_nm, rt, bt, steps_per_epoch=3)
            new_roles.append(tel)
            peak_traces = max(peak_traces, len(a.episodic_traces))
        prev_roles = new_roles

    cur_mastery = _cohort_discovery_mastery(cur_agents, w_cur)
    sur_mastery = _cohort_discovery_mastery(sur_agents, w_sur)
    nm_post_mastery = _cohort_discovery_mastery(nm_agents, w_nm)

    cur_starv = sum(a.starvations for a in cur_agents)
    sur_starv = sum(a.starvations for a in sur_agents)
    nm_starv = sum(a.starvations for a in nm_agents)
    role_entropy = _role_diversity_entropy(nm_agents)
    total_sleeps = sum(a.sleep_cycles for a in nm_agents)
    total_pruned = sum(a.traces_pruned_apoptosis for a in nm_agents)
    total_verified = sum(a.genes_verified for a in nm_agents)
    total_stale = sum(a.stale_rules_pruned for a in nm_agents)

    passed = (
        pre_shift_mastery >= 0.80
        and nm_post_mastery >= 0.80
        and nm_post_mastery > sur_mastery
        and nm_starv == 0
        and cur_starv > 0
        and role_entropy >= 0.65
        and total_sleeps >= 4
        and peak_traces <= 36
        and total_pruned > 0
    )

    return HomeostaticDivisionReport(
        seed=seed,
        curiosity_mastery=cur_mastery,
        curiosity_starvations=cur_starv,
        survival_mastery=sur_mastery,
        survival_starvations=sur_starv,
        neuromod_pre_shift_mastery=pre_shift_mastery,
        neuromod_post_shift_mastery=nm_post_mastery,
        neuromod_starvations=nm_starv,
        neuromod_role_entropy=role_entropy,
        neuromod_sleep_cycles=total_sleeps,
        neuromod_traces_pruned=total_pruned,
        neuromod_peak_traces=peak_traces,
        neuromod_genes_verified=total_verified,
        neuromod_stale_pruned=total_stale,
        passed=passed,
    )


class TestHomeostaticDivisionOfLabor(unittest.TestCase):
    def test_rung13_homeostatic_self_organization_and_sleep_consolidation(self) -> None:
        rep = run_homeostatic_division_benchmark(seed=7)
        self.assertTrue(rep.passed, msg=f"Rung 13 failed: {rep}")
        self.assertEqual(rep.neuromod_starvations, 0)
        self.assertGreater(rep.curiosity_starvations, 10)
        self.assertEqual(rep.survival_mastery, 0.0)
        self.assertGreaterEqual(rep.neuromod_pre_shift_mastery, 0.80)
        self.assertGreaterEqual(rep.neuromod_post_shift_mastery, 0.80)
        self.assertGreaterEqual(rep.neuromod_role_entropy, 0.65)
        self.assertLessEqual(rep.neuromod_peak_traces, 36)


def main() -> None:
    print("=== NeuroMod v2.0.0-dev — Rung 13: Homeostatic Division of Labor & Sleep-Wake ===")
    for seed in (7, 19, 36, 42, 99):
        rep = run_homeostatic_division_benchmark(seed=seed)
        print(
            f"seed={seed:2d} | Cur(Mast/Starv)={rep.curiosity_mastery*100:5.1f}%/{rep.curiosity_starvations:3d} | "
            f"Sur(Mast/Starv)={rep.survival_mastery*100:5.1f}%/{rep.survival_starvations:2d} | "
            f"NM(Pre/Post/Starv)={rep.neuromod_pre_shift_mastery*100:5.1f}%/{rep.neuromod_post_shift_mastery*100:5.1f}%/{rep.neuromod_starvations:2d} | "
            f"roleH={rep.neuromod_role_entropy:.2f} sleeps={rep.neuromod_sleep_cycles:2d} ver={rep.neuromod_genes_verified:2d} "
            f"pruned={rep.neuromod_traces_pruned:3d} peakTr={rep.neuromod_peak_traces:2d} stale={rep.neuromod_stale_pruned:2d} | "
            f"{'PASS' if rep.passed else 'FAIL'}"
        )


if __name__ == "__main__":
    main()
