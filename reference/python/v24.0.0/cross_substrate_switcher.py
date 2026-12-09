from __future__ import annotations

import math
import random
import unittest
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

# Direct live imports from all four NeuroMod v4.0.0 substrates (Rungs 24-27)
from physics_locomotion_sim import (
    GaitGenome,
    NOMINAL_DOMAIN as PHYS_NOMINAL,
    NeuroModLocomotionTrainer,
    PlanarQuadrupedPhysicsEngine,
    QuadrupedCPGController,
    SIM_TO_REAL_BENCHMARKS,
    evaluate_controller as eval_physics_rollout,
)
from topological_navigation_sim import (
    BoundedDFSNavigator,
    FractalTopologyWorld,
    GreedyHeuristicNavigator,
    NavigationGenome,
    NeuroModTopologicalNavigator,
    NeuroModTopologyTrainer,
    TOPOLOGY_BENCHMARKS,
    evaluate_navigator,
)
from sphere_avatar_world import (
    AvatarGenome,
    KinematicAvatarWorld,
    NeuroModAvatarTrainer,
    NeuroModSphereAvatar,
    RuleBasedRoomAvatar,
    StaticBeaconAvatar,
    UNSEEN_WORLD_BENCHMARKS,
    evaluate_avatar,
)
from worldview_manta_sim import (
    AbyssalOceanWorld,
    BlindGridScannerBaseline,
    JigsawWorldview,
    NeuroModWorldviewManta,
    NeuroModWorldviewTrainer,
    PassiveDrifterBaseline,
    UNSEEN_ABYSS_BENCHMARKS,
    WorldviewGenome,
    evaluate_manta,
)


# ---------------------------------------------------------------------------
# 1. Persistent MetaWorldview (Cross-Substrate Jigsaw & Body-Schema Memory)
# ---------------------------------------------------------------------------

SUBSTRATE_TOPOLOGICAL = "TOPOLOGICAL_GRAPH"
SUBSTRATE_SPHERE_3D = "KINEMATIC_SPHERE_3D"
SUBSTRATE_ABYSS_MANTA = "ABYSSAL_MANTA_FLUID"
SUBSTRATE_PHYSICS_QUAD = "RIGID_BODY_QUADRUPED"

BODY_SCHEMAS: Dict[str, str] = {
    SUBSTRATE_TOPOLOGICAL: "NONE_DISCRETE_DECISION",
    SUBSTRATE_SPHERE_3D: "ROLLING_SPHERE_TETRAHEDRON",
    SUBSTRATE_ABYSS_MANTA: "BIOLUMINESCENT_MANTA_GLIDER",
    SUBSTRATE_PHYSICS_QUAD: "ARTICULATED_QUADRUPED_8DOF",
}


@dataclass(frozen=True)
class MetaPuzzlePiece:
    """Substrate-invariant jigsaw piece distilled from an episode in any world."""
    piece_id: int
    substrate: str
    body_schema: str
    domain_name: str
    stage_score: float         # Normalized [0, 1] mission achievement in this substrate
    hostility_est: float       # Inferred adversity (slip, deception, detours, shoves) [0, 1]
    clarity_est: float         # Local understanding / resonance / stability [0, 1]
    carried_token: str         # Artifact or insight carried out of this world
    salience: float


class MetaWorldview:
    """Persistent, substrate-invariant Jigsaw Worldview shared across all 4 avatars.

    Maintains:
      1. A strictly O(1) bounded bank of MetaPuzzlePieces (max_pieces=12, apoptosis).
      2. Rolling cross-substrate hostility & clarity priors that warm-start the
         next avatar's online adaptation when switching through a portal.
      3. Carried mission tokens/insights unlocked in earlier worlds.
      4. Active body-schema registry so NeuroMod always knows which avatar it
         currently inhabits.
    """

    def __init__(self, max_pieces: int = 12) -> None:
        self.max_pieces = max_pieces
        self.pieces: List[MetaPuzzlePiece] = []
        self.pruned_pieces: int = 0
        self._next_id: int = 0
        self.active_substrate: str = SUBSTRATE_TOPOLOGICAL
        self.active_body_schema: str = BODY_SCHEMAS[SUBSTRATE_TOPOLOGICAL]
        self.hostility_prior: float = 0.35
        self.clarity_prior: float = 0.50
        self.carried_tokens: List[str] = []
        self.switch_count: int = 0

    def reset_mission(self) -> None:
        self.carried_tokens = []
        self.switch_count = 0
        self.hostility_prior = 0.35
        self.clarity_prior = 0.50

    def switch_body_schema(self, detected_substrate: str) -> str:
        """Updates the active avatar body-schema in the worldview upon portal entry."""
        if detected_substrate != self.active_substrate:
            self.switch_count += 1
        self.active_substrate = detected_substrate
        self.active_body_schema = BODY_SCHEMAS.get(detected_substrate, "UNKNOWN_BODY")
        return self.active_body_schema

    def integrate_stage_piece(
        self,
        substrate: str,
        domain_name: str,
        stage_score: float,
        hostility_est: float,
        clarity_est: float,
        carried_token: str,
    ) -> MetaPuzzlePiece:
        """Snaps a new high-clarity cross-substrate piece into the MetaWorldview."""
        salience = 1.0 + 2.0 * hostility_est + 1.5 * stage_score
        piece = MetaPuzzlePiece(
            piece_id=self._next_id,
            substrate=substrate,
            body_schema=BODY_SCHEMAS.get(substrate, "UNKNOWN_BODY"),
            domain_name=domain_name,
            stage_score=stage_score,
            hostility_est=hostility_est,
            clarity_est=clarity_est,
            carried_token=carried_token,
            salience=salience,
        )
        self._next_id += 1
        self.pieces.append(piece)

        # Update cross-substrate priors (jigsaw acceleration across portals!)
        self.hostility_prior = 0.55 * self.hostility_prior + 0.45 * hostility_est
        self.clarity_prior = 0.55 * self.clarity_prior + 0.45 * clarity_est
        if carried_token and carried_token not in self.carried_tokens:
            self.carried_tokens.append(carried_token)

        # Strict O(1) Worldview Apoptosis
        while len(self.pieces) > self.max_pieces:
            victim_idx = min(range(len(self.pieces)), key=lambda i: (self.pieces[i].salience, self.pieces[i].piece_id))
            self.pieces.pop(victim_idx)
            self.pruned_pieces += 1

        return piece

    def worldview_coherence(self) -> float:
        """Measures how unified the cross-substrate jigsaw picture has become [0, 1]."""
        covered = {p.substrate for p in self.pieces}
        coverage_frac = len(covered) / 4.0
        return 0.50 * coverage_frac + 0.50 * self.clarity_prior


# ---------------------------------------------------------------------------
# 2. Automatic Substrate Probe & Cross-Substrate Campaign Specification
# ---------------------------------------------------------------------------

def detect_substrate(domain_obj: Any) -> str:
    """Automatically identifies which world/body substrate an incoming domain belongs to."""
    cls_name = type(domain_obj).__name__
    if cls_name == "TopologyDomain":
        return SUBSTRATE_TOPOLOGICAL
    if cls_name == "WorldDomain":
        return SUBSTRATE_SPHERE_3D
    if cls_name == "AbyssalDomain":
        return SUBSTRATE_ABYSS_MANTA
    if cls_name == "PhysicsDomain":
        return SUBSTRATE_PHYSICS_QUAD
    raise ValueError(f"Unrecognized substrate domain type: {cls_name}")


@dataclass(frozen=True)
class CrossSubstrateCampaign:
    """A 4-stage multi-world mission spanning all four NeuroMod v4.0.0 substrates."""
    name: str
    topo_domain: Any
    sphere_domain: Any
    abyss_domain: Any
    physics_domain: Any


CAMPAIGN_BENCHMARKS: Tuple[CrossSubstrateCampaign, ...] = (
    CrossSubstrateCampaign(
        name="CAMPAIGN_1_FRACTAL_TO_ICE",
        topo_domain=TOPOLOGY_BENCHMARKS[0],       # FRACTAL_FILESYSTEM
        sphere_domain=UNSEEN_WORLD_BENCHMARKS[0], # CROWDED_SALON_SHIFT
        abyss_domain=UNSEEN_ABYSS_BENCHMARKS[0],  # TWILIGHT_CORAL_LABYRINTH
        physics_domain=SIM_TO_REAL_BENCHMARKS[0], # SLIPPERY_ICE
    ),
    CrossSubstrateCampaign(
        name="CAMPAIGN_2_DECEPTION_TO_SHOVE",
        topo_domain=TOPOLOGY_BENCHMARKS[1],       # DECEPTIVE_DECISION_TREE
        sphere_domain=UNSEEN_WORLD_BENCHMARKS[1], # NOISY_CROSSMODAL_STUDIO
        abyss_domain=UNSEEN_ABYSS_BENCHMARKS[1],  # THERMAL_RIFT_CURRENT
        physics_domain=SIM_TO_REAL_BENCHMARKS[2], # SHOVE_AND_LATENCY
    ),
    CrossSubstrateCampaign(
        name="CAMPAIGN_3_CYCLES_TO_UPHILL",
        topo_domain=TOPOLOGY_BENCHMARKS[2],       # CYCLIC_DYNAMIC_GRAPH
        sphere_domain=UNSEEN_WORLD_BENCHMARKS[2], # DYNAMIC_LANE_DETOUR
        abyss_domain=UNSEEN_ABYSS_BENCHMARKS[2],  # SHIFTING_ABYSS_REVERSAL
        physics_domain=SIM_TO_REAL_BENCHMARKS[1], # HEAVY_UPHILL_PAYLOAD
    ),
    CrossSubstrateCampaign(
        name="CAMPAIGN_4_UNSEEN_GAUNTLET",
        topo_domain=TOPOLOGY_BENCHMARKS[3],       # UNSEEN_FRACTAL_HYBRID
        sphere_domain=UNSEEN_WORLD_BENCHMARKS[3], # UNSEEN_FESTIVAL_COMBO
        abyss_domain=UNSEEN_ABYSS_BENCHMARKS[3],  # UNSEEN_TRENCH_COMBO
        physics_domain=SIM_TO_REAL_BENCHMARKS[3], # UNSEEN_REALITY_COMBO
    ),
)


# ---------------------------------------------------------------------------
# 3. Switcher Engram Bank (Strict O(1) Apoptosis)
# ---------------------------------------------------------------------------

@dataclass
class SwitcherEngram:
    engram_id: int
    seed: int
    topo_genome: NavigationGenome
    sphere_genome: AvatarGenome
    abyss_genome: WorldviewGenome
    phys_genome: GaitGenome
    meta_fitness: float


class SwitcherEngramBank:
    """Strictly O(1) bounded memory of multi-substrate specialist engram bundles."""

    def __init__(self, max_engrams: int = 10) -> None:
        self.max_engrams = max_engrams
        self.engrams: List[SwitcherEngram] = []
        self.pruned_count: int = 0
        self._next_id: int = 0

    def record(
        self,
        seed: int,
        topo_g: NavigationGenome,
        sphere_g: AvatarGenome,
        abyss_g: WorldviewGenome,
        phys_g: GaitGenome,
        meta_fitness: float,
    ) -> None:
        self.engrams.append(
            SwitcherEngram(self._next_id, seed, topo_g, sphere_g, abyss_g, phys_g, meta_fitness)
        )
        self._next_id += 1
        self.engrams.sort(key=lambda e: e.meta_fitness, reverse=True)
        while len(self.engrams) > self.max_engrams:
            self.engrams.pop()
            self.pruned_count += 1


# ---------------------------------------------------------------------------
# 4. Three Cross-Substrate Agents (Baselines vs. NeuroMod Worldview Switcher)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CampaignResult:
    campaign_name: str
    stage_scores: Tuple[float, float, float, float]  # (topo, sphere, abyss, physics)
    mean_score: float
    full_pass_stages: int
    worldview_coherence: float
    body_switches: int
    tokens_carried: int


class NaiveSingleModeAgent:
    """Baseline 1: Static/unadapted local policies with zero worldview carryover."""

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self.open_loop_gait = GaitGenome()

    def run_campaign(self, campaign: CrossSubstrateCampaign, eval_seed: int) -> CampaignResult:
        # Stage 1: Logical Graph (Greedy)
        m1 = evaluate_navigator(GreedyHeuristicNavigator(seed=eval_seed), campaign.topo_domain, eval_seed)
        s1 = 1.0 if m1.reached else 0.0

        # Stage 2: 3D Rolling Sphere (StaticBeacon)
        m2 = evaluate_avatar(StaticBeaconAvatar(), campaign.sphere_domain, eval_seed + 1)
        s2 = m2.completion_rate

        # Stage 3: Abyssal Manta (PassiveDrifter)
        m3 = evaluate_manta(PassiveDrifterBaseline(seed=eval_seed + 2), campaign.abyss_domain, eval_seed + 2)
        s3 = m3.discovery_rate

        # Stage 4: Physics Quadruped (OpenLoop untuned gait)
        eng = PlanarQuadrupedPhysicsEngine()
        ctrl = QuadrupedCPGController(self.open_loop_gait, use_reflex=False, use_online_rma=False)
        m4 = eval_physics_rollout(eng, ctrl, campaign.physics_domain, duration_s=6.0, seed=eval_seed + 3)
        s4 = 1.0 if (not m4.fallen and m4.distance_m >= 2.5) else max(0.0, min(0.8, m4.distance_m / 3.0) * (0.3 if m4.fallen else 1.0))

        scores = (s1, s2, s3, s4)
        passes = sum(1 for sc in scores if sc >= 0.55)
        return CampaignResult(campaign.name, scores, sum(scores) / 4.0, passes, 0.0, 0, 0)


class AmnesicSwitcherBaseline:
    """Baseline 2: Switches between unadapted/rule-based controllers with NO worldview memory."""

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self.nom_gait = GaitGenome()

    def run_campaign(self, campaign: CrossSubstrateCampaign, eval_seed: int) -> CampaignResult:
        m1 = evaluate_navigator(BoundedDFSNavigator(max_visited=48), campaign.topo_domain, eval_seed)
        s1 = 1.0 if m1.reached else 0.0

        m2 = evaluate_avatar(RuleBasedRoomAvatar(), campaign.sphere_domain, eval_seed + 1)
        s2 = m2.completion_rate

        m3 = evaluate_manta(BlindGridScannerBaseline(), campaign.abyss_domain, eval_seed + 2)
        s3 = m3.discovery_rate

        eng = PlanarQuadrupedPhysicsEngine()
        ctrl = QuadrupedCPGController(self.nom_gait, use_reflex=True, use_online_rma=False)
        m4 = eval_physics_rollout(eng, ctrl, campaign.physics_domain, duration_s=6.0, seed=eval_seed + 3)
        s4 = 1.0 if (not m4.fallen and m4.distance_m >= 2.5) else max(0.0, min(0.8, m4.distance_m / 3.0) * (0.3 if m4.fallen else 1.0))

        scores = (s1, s2, s3, s4)
        passes = sum(1 for sc in scores if sc >= 0.55)
        return CampaignResult(campaign.name, scores, sum(scores) / 4.0, passes, 0.0, 3, 0)


class NeuroModWorldviewSwitcher:
    """NeuroMod v4.0.0 Worldview-Linked Cross-Substrate Mission Switcher.

    Automatically detects each substrate, swaps its active avatar body-schema in
    the persistent MetaWorldview, transfers hostility/clarity priors to warm-start
    the next avatar's online RMA adaptation, and enforces strict O(1) apoptosis.
    """

    def __init__(
        self,
        topo_genome: NavigationGenome,
        sphere_genome: AvatarGenome,
        abyss_genome: WorldviewGenome,
        phys_genome: GaitGenome,
        max_meta_pieces: int = 12,
    ) -> None:
        self.topo_genome = topo_genome
        self.sphere_genome = sphere_genome
        self.abyss_genome = abyss_genome
        self.phys_genome = phys_genome
        self.worldview = MetaWorldview(max_pieces=max_meta_pieces)

    def _run_stage(self, domain_obj: Any, eval_seed: int) -> Tuple[float, float, float, str]:
        """Auto-detects substrate, switches body schema, and runs worldview-informed control."""
        substrate = detect_substrate(domain_obj)
        self.worldview.switch_body_schema(substrate)

        if substrate == SUBSTRATE_TOPOLOGICAL:
            nav = NeuroModTopologicalNavigator(self.topo_genome, max_working_nodes=48)
            m = evaluate_navigator(nav, domain_obj, eval_seed)
            score = 1.0 if m.reached else max(0.0, 0.25 * (1.0 - m.steps / max(1, domain_obj.step_budget)))
            hostility = min(1.0, (m.slip_events + m.stability_hits) / 18.0)
            clarity = 1.0 if m.reached else 0.45
            token = f"route_key:{domain_obj.name}" if m.reached else ""
            return score, hostility, clarity, token

        if substrate == SUBSTRATE_SPHERE_3D:
            # Warm-start smoothing from MetaWorldview hostility prior
            adj = AvatarGenome.from_vector(self.sphere_genome.to_vector())
            if self.worldview.hostility_prior > 0.45:
                adj.rma_dialect_gain = min(1.35, adj.rma_dialect_gain * 1.05)
            ctrl = NeuroModSphereAvatar(adj, max_room_memory=16)
            m = evaluate_avatar(ctrl, domain_obj, eval_seed)
            score = m.completion_rate
            hostility = min(1.0, m.violations / 4.0 + (1.0 - m.avg_resonance))
            clarity = m.avg_resonance
            token = "stained_glass_harmony" if m.completion_rate >= 0.75 else ""
            return score, hostility, clarity, token

        if substrate == SUBSTRATE_ABYSS_MANTA:
            # Warm-start curiosity probe threshold using MetaWorldview hostility prior
            adj_w = WorldviewGenome.from_vector(self.abyss_genome.to_vector())
            if self.worldview.hostility_prior > 0.45:
                adj_w.self_comp_gain = min(1.4, adj_w.self_comp_gain * 1.10)
            ctrl = NeuroModWorldviewManta(adj_w, max_pieces=48)
            m = evaluate_manta(ctrl, domain_obj, eval_seed)
            score = m.discovery_rate
            hostility = min(1.0, m.worldview_revisions / 6.0 + 0.35 * m.self_model_err)
            clarity = m.worldview_clarity
            token = "abyssal_crystal_map" if m.discovery_rate >= 0.50 else ""
            return score, hostility, clarity, token

        if substrate == SUBSTRATE_PHYSICS_QUAD:
            eng = PlanarQuadrupedPhysicsEngine()
            ctrl = QuadrupedCPGController(self.phys_genome, use_reflex=True, use_online_rma=True)
            m = eval_physics_rollout(eng, ctrl, domain_obj, duration_s=6.0, seed=eval_seed)
            passed = (not m.fallen) and (m.distance_m >= 2.5)
            score = 1.0 if passed else max(0.0, min(0.85, m.distance_m / 3.0) * (0.3 if m.fallen else 1.0))
            hostility = min(1.0, 0.25 + (0.65 if m.fallen else 0.0) + max(0.0, (m.cost_of_transport - 1.5) * 0.15))
            clarity = 1.0 if passed else 0.35
            token = f"payload_delivered:{domain_obj.name}" if passed else ""
            return score, hostility, clarity, token

        raise ValueError(f"Unsupported substrate: {substrate}")

    def run_campaign(self, campaign: CrossSubstrateCampaign, eval_seed: int) -> CampaignResult:
        self.worldview.reset_mission()
        stages = (
            campaign.topo_domain,
            campaign.sphere_domain,
            campaign.abyss_domain,
            campaign.physics_domain,
        )
        scores: List[float] = []
        for idx, dom in enumerate(stages):
            sc, host, clar, tok = self._run_stage(dom, eval_seed + idx)
            sub = detect_substrate(dom)
            self.worldview.integrate_stage_piece(sub, dom.name, sc, host, clar, tok)
            scores.append(sc)

        passes = sum(1 for sc in scores if sc >= 0.55)
        return CampaignResult(
            campaign_name=campaign.name,
            stage_scores=(scores[0], scores[1], scores[2], scores[3]),
            mean_score=sum(scores) / 4.0,
            full_pass_stages=passes,
            worldview_coherence=self.worldview.worldview_coherence(),
            body_switches=self.worldview.switch_count,
            tokens_carried=len(self.worldview.carried_tokens),
        )


# ---------------------------------------------------------------------------
# 5. Multi-Seed Omnimodal Benchmark Suite
# ---------------------------------------------------------------------------

def train_seed_switcher(seed: int, bank: SwitcherEngramBank) -> NeuroModWorldviewSwitcher:
    """Trains all four NeuroMod v4.0.0 substrate specialists for a seed and binds them."""
    topo_g = NeuroModTopologyTrainer(seed=seed, max_engrams=10).train()
    sphere_g = NeuroModAvatarTrainer(seed=seed, max_engrams=10).train()
    abyss_g = NeuroModWorldviewTrainer(seed=seed, max_engrams=10).train()
    phys_trainer = NeuroModLocomotionTrainer(seed=seed, max_engrams=10)
    phys_g = phys_trainer.train(use_domain_randomization=True, use_reflex=True, use_online_rma=True, generations=8, population=5)

    bank.record(seed, topo_g, sphere_g, abyss_g, phys_g, meta_fitness=1.0)
    return NeuroModWorldviewSwitcher(topo_g, sphere_g, abyss_g, phys_g, max_meta_pieces=12)


def run_seed_benchmark(seed: int, bank: Optional[SwitcherEngramBank] = None) -> Dict[str, Any]:
    if bank is None:
        bank = SwitcherEngramBank(max_engrams=10)
    nm_switcher = train_seed_switcher(seed, bank)
    agents = {
        "NaiveSingle": NaiveSingleModeAgent(seed=seed),
        "AmnesicSwitch": AmnesicSwitcherBaseline(seed=seed),
        "NeuroMod": nm_switcher,
    }

    out: Dict[str, Any] = {
        "seed": seed,
        "meta_pieces_retained": 0,
        "meta_pieces_pruned": 0,
        "agents": {},
    }

    for name, agent in agents.items():
        results: List[CampaignResult] = []
        for c_idx, camp in enumerate(CAMPAIGN_BENCHMARKS):
            eval_seed = seed * 1000 + c_idx * 100 + 53
            results.append(agent.run_campaign(camp, eval_seed))

        mean_score = sum(r.mean_score for r in results) / len(results)
        stage_means = tuple(
            sum(r.stage_scores[i] for r in results) / len(results)
            for i in range(4)
        )
        avg_passes = sum(r.full_pass_stages for r in results) / len(results)
        avg_coh = sum(r.worldview_coherence for r in results) / len(results)
        avg_tok = sum(r.tokens_carried for r in results) / len(results)
        out["agents"][name] = {
            "mean_score": mean_score,
            "stage_means": stage_means,
            "avg_passes": avg_passes,
            "avg_coherence": avg_coh,
            "avg_tokens": avg_tok,
            "per_campaign": {r.campaign_name: r.mean_score for r in results},
        }

    out["meta_pieces_retained"] = len(nm_switcher.worldview.pieces)
    out["meta_pieces_pruned"] = nm_switcher.worldview.pruned_pieces
    return out


def main() -> None:
    seeds = (7, 19, 36, 42, 99)
    bank = SwitcherEngramBank(max_engrams=10)
    print("=" * 98)
    print("NeuroMod v4.0.0 — Rung 28: Worldview-Linked Cross-Substrate Mission Switcher (All 4 Worlds)")
    print("=" * 98)

    agg = {n: {"mean": [], "stages": [[], [], [], []], "passes": [], "coh": [], "tok": []}
           for n in ("NaiveSingle", "AmnesicSwitch", "NeuroMod")}
    camp_agg = {n: {c.name: [] for c in CAMPAIGN_BENCHMARKS} for n in ("NaiveSingle", "AmnesicSwitch", "NeuroMod")}
    ret_list: List[int] = []
    pruned_list: List[int] = []

    for s in seeds:
        res = run_seed_benchmark(seed=s, bank=bank)
        ret_list.append(res["meta_pieces_retained"])
        pruned_list.append(res["meta_pieces_pruned"])
        ns = res["agents"]["NaiveSingle"]
        am = res["agents"]["AmnesicSwitch"]
        nm = res["agents"]["NeuroMod"]
        print(
            f"Seed {s:>2} | Naive: {ns['mean_score']*100:5.1f}% ({ns['avg_passes']:.2f}/4) "
            f"| AmnesicSwitch: {am['mean_score']*100:5.1f}% ({am['avg_passes']:.2f}/4) "
            f"| NeuroMod: {nm['mean_score']*100:5.1f}% ({nm['avg_passes']:.2f}/4, "
            f"coh={nm['avg_coherence']*100:4.1f}%, pieces={res['meta_pieces_retained']}/{res['meta_pieces_pruned']}p)"
        )
        for name in ("NaiveSingle", "AmnesicSwitch", "NeuroMod"):
            a = res["agents"][name]
            agg[name]["mean"].append(a["mean_score"])
            agg[name]["passes"].append(a["avg_passes"])
            agg[name]["coh"].append(a["avg_coherence"])
            agg[name]["tok"].append(a["avg_tokens"])
            for i in range(4):
                agg[name]["stages"][i].append(a["stage_means"][i])
            for c in CAMPAIGN_BENCHMARKS:
                camp_agg[name][c.name].append(a["per_campaign"][c.name])

    print("-" * 98)
    print("5-Seed Aggregate Means (20 full 4-world campaigns = 80 live substrate episodes per agent):")
    for name in ("NaiveSingle", "AmnesicSwitch", "NeuroMod"):
        ms = sum(agg[name]["mean"]) / len(seeds) * 100.0
        ps = sum(agg[name]["passes"]) / len(seeds)
        ch = sum(agg[name]["coh"]) / len(seeds) * 100.0
        tk = sum(agg[name]["tok"]) / len(seeds)
        s_str = " / ".join(f"{sum(agg[name]['stages'][i])/len(seeds)*100:4.1f}%" for i in range(4))
        print(f"  {name:<14}: {ms:5.1f}% overall | {ps:.2f}/4 stages | stages [Topo/Sph/Aby/Phy]={s_str} | coh={ch:4.1f}% | tok={tk:.2f}")
    print(
        f"  Worldview Cap : {sum(ret_list)/len(seeds):.1f} retained / "
        f"{sum(pruned_list)/len(seeds):.1f} pruned MetaPuzzlePieces (strict O(1) cap = 12)"
    )
    print("-" * 98)
    print("Per-Campaign 5-Seed Overall Scores:")
    for c in CAMPAIGN_BENCHMARKS:
        n1 = sum(camp_agg["NaiveSingle"][c.name]) / len(seeds) * 100.0
        n2 = sum(camp_agg["AmnesicSwitch"][c.name]) / len(seeds) * 100.0
        n3 = sum(camp_agg["NeuroMod"][c.name]) / len(seeds) * 100.0
        print(f"  {c.name:<30} | Naive: {n1:5.1f}% | AmnesicSwitch: {n2:5.1f}% | NeuroMod: {n3:5.1f}%")


# ---------------------------------------------------------------------------
# 6. Unit Tests
# ---------------------------------------------------------------------------

class TestCrossSubstrateSwitcher(unittest.TestCase):
    def test_substrate_auto_detection_and_body_schema_switching(self) -> None:
        wv = MetaWorldview(max_pieces=6)
        self.assertEqual(detect_substrate(TOPOLOGY_BENCHMARKS[0]), SUBSTRATE_TOPOLOGICAL)
        self.assertEqual(detect_substrate(UNSEEN_WORLD_BENCHMARKS[0]), SUBSTRATE_SPHERE_3D)
        self.assertEqual(detect_substrate(UNSEEN_ABYSS_BENCHMARKS[0]), SUBSTRATE_ABYSS_MANTA)
        self.assertEqual(detect_substrate(SIM_TO_REAL_BENCHMARKS[0]), SUBSTRATE_PHYSICS_QUAD)

        self.assertEqual(wv.switch_body_schema(SUBSTRATE_SPHERE_3D), "ROLLING_SPHERE_TETRAHEDRON")
        self.assertEqual(wv.switch_body_schema(SUBSTRATE_ABYSS_MANTA), "BIOLUMINESCENT_MANTA_GLIDER")
        self.assertEqual(wv.switch_body_schema(SUBSTRATE_PHYSICS_QUAD), "ARTICULATED_QUADRUPED_8DOF")
        self.assertEqual(wv.switch_count, 3)

    def test_strict_o1_meta_worldview_and_engram_apoptosis(self) -> None:
        wv = MetaWorldview(max_pieces=6)
        for i in range(18):
            wv.integrate_stage_piece(SUBSTRATE_TOPOLOGICAL, f"D{i}", 0.7, 0.3, 0.8, f"tok_{i}")
        self.assertEqual(len(wv.pieces), 6)
        self.assertEqual(wv.pruned_pieces, 12)

        bank = SwitcherEngramBank(max_engrams=4)
        for i in range(10):
            bank.record(i, NavigationGenome(), AvatarGenome(), WorldviewGenome(), GaitGenome(), float(i))
        self.assertEqual(len(bank.engrams), 4)
        self.assertEqual(bank.pruned_count, 6)

    def test_neuromod_switcher_beats_baselines_end_to_end(self) -> None:
        res = run_seed_benchmark(seed=7)
        nm = res["agents"]["NeuroMod"]["mean_score"]
        ns = res["agents"]["NaiveSingle"]["mean_score"]
        am = res["agents"]["AmnesicSwitch"]["mean_score"]
        self.assertGreater(nm, ns)
        self.assertGreater(nm, am)
        self.assertGreaterEqual(nm, 0.65)
        self.assertGreater(res["agents"]["NeuroMod"]["avg_coherence"], 0.70)


if __name__ == "__main__":
    main()
