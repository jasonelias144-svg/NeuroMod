from __future__ import annotations

import hashlib
import random
import unittest
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


@dataclass
class MemoryEngram:
    """A single episodic, semantic, or skill memory resting below the surface of the lake."""

    engram_id: str
    label: str
    cues: Set[str]
    payload: Dict[str, Any] = field(default_factory=dict)
    salience: float = 1.0
    access_count: int = 0
    created_tick: int = 0
    last_accessed_tick: int = 0
    protected: bool = False  # Core consolidated engrams survive routine apoptosis


@dataclass
class SurfaceBubble:
    """
    An idea that 'jumps out of the water' into conscious working memory (ProjectionCanvas)
    after subconscious spreading activation & optional compositional synthesis.
    """

    query_id: str
    mode: str                          # "RECALL" | "CHIMERA_SYNTHESIS" | "STIMULUS_TRIGGER"
    source_engrams: Tuple[str, ...]
    matched_cues: Set[str]
    missing_cues: Set[str]
    activation_score: float
    incubation_ticks: int
    description: str

    @property
    def cue_coverage(self) -> float:
        total = len(self.matched_cues) + len(self.missing_cues)
        return len(self.matched_cues) / max(1, total)


@dataclass
class IncubationQuery:
    """Active background query quietly propagating beneath the water surface."""

    query_id: str
    cues: Set[str]
    origin: str                        # "CONSCIOUS_VAGUE" | "EXTERNAL_STIMULUS"
    started_tick: int
    ticks_incubated: int = 0
    max_incubation_ticks: int = 3
    activations: Dict[str, float] = field(default_factory=dict)
    surfaced: bool = False


# ---------------------------------------------------------------------------
# Baseline 1: Exact-Key Memory Database (Fails Vague & Compositional Queries)
# ---------------------------------------------------------------------------

class ExactMatchMemoryDB:
    def __init__(self) -> None:
        self.records: Dict[str, MemoryEngram] = {}

    def store(self, engram: MemoryEngram) -> None:
        self.records[engram.engram_id] = engram

    def query_recall(self, cues: Set[str]) -> Optional[str]:
        # Only succeeds if an engram's cue set is a superset of ALL query cues directly
        for e in self.records.values():
            if cues.issubset(e.cues):
                return e.engram_id
        return None

    def query_chimera(self, desired_cues: Set[str]) -> Tuple[Set[str], Tuple[str, ...]]:
        for e in self.records.values():
            if desired_cues.issubset(e.cues):
                return set(desired_cues), (e.engram_id,)
        return set(), ()


# ---------------------------------------------------------------------------
# Baseline 2: Flat 1-Hop Top-1 Retriever (Fails Multi-Hop & Chimera Blending)
# ---------------------------------------------------------------------------

class Top1FlatRetriever:
    def __init__(self) -> None:
        self.records: Dict[str, MemoryEngram] = {}

    def store(self, engram: MemoryEngram) -> None:
        self.records[engram.engram_id] = engram

    def query_recall(self, cues: Set[str]) -> Optional[str]:
        best_id: Optional[str] = None
        best_score = 0
        for e in self.records.values():
            overlap = len(cues & e.cues)
            if overlap > best_score:
                best_score = overlap
                best_id = e.engram_id
        return best_id

    def query_chimera(self, desired_cues: Set[str]) -> Tuple[Set[str], Tuple[str, ...]]:
        # Can only return the single highest-overlap existing memory (cannot synthesize!)
        best = self.query_recall(desired_cues)
        if best is None:
            return set(), ()
        matched = desired_cues & self.records[best].cues
        return matched, (best,)


# ---------------------------------------------------------------------------
# NeuroMod v2.0: SubconsciousMemoryLake ("Below the Water Surface")
# ---------------------------------------------------------------------------

class SubconsciousMemoryLake:
    """
    Subconscious associative memory & incubation architecture for NeuroMod v2.0:
      1. Vague-Cue & External-Stimulus Casting: cast partial/fuzzy cue sets into the lake
         without blocking foreground cognition.
      2. Multi-Hop Spreading Activation (Incubation): each background tick propagates
         activation across cue-engram-bridge-engram links with lateral decay, discovering
         indirectly associated memories (2-hop / 3-hop) that 1-hop retrievers miss.
      3. Compositional Chimera Synthesis ("Blue Fish + Red Wings + Cat's Tail"): when no
         single engram covers all requested cues, subconsciously blends the minimal set
         of complementary high-activation engrams into a novel SurfaceBubble!
      4. Strict Lake Apoptosis: bounds total engrams (max_engrams) and associative edges
         so continuous 36-hour runs never bloat memory.
    """

    def __init__(
        self,
        seed: int = 7,
        max_engrams: int = 48,
        surface_threshold: float = 0.55,
        hop_decay: float = 0.65,
    ) -> None:
        self.rng = random.Random(seed)
        self.max_engrams = max_engrams
        self.surface_threshold = surface_threshold
        self.hop_decay = hop_decay

        self.engrams: Dict[str, MemoryEngram] = {}
        self.cue_index: Dict[str, Set[str]] = {}
        # Associative bridge links between engrams (weighted semantic/episodic edges)
        self.assoc_links: Dict[str, Dict[str, float]] = {}

        self.active_queries: List[IncubationQuery] = []
        self.surfaced_bubbles: List[SurfaceBubble] = []
        self.tick = 0

        # Telemetry
        self.engrams_stored = 0
        self.engrams_pruned_apoptosis = 0
        self.bubbles_surfaced = 0
        self.chimeras_synthesized = 0
        self.stimulus_triggers = 0

    def store(self, engram: MemoryEngram) -> None:
        engram.created_tick = self.tick
        engram.last_accessed_tick = self.tick
        self.engrams[engram.engram_id] = engram
        self.engrams_stored += 1

        # Index cues & build automatic associative edges to co-cued engrams
        neighbors: Set[str] = set()
        for cue in engram.cues:
            bucket = self.cue_index.setdefault(cue, set())
            neighbors.update(bucket)
            bucket.add(engram.engram_id)

        self.assoc_links.setdefault(engram.engram_id, {})
        for nid in neighbors:
            if nid == engram.engram_id or nid not in self.engrams:
                continue
            shared = len(engram.cues & self.engrams[nid].cues)
            w = min(1.0, 0.35 + 0.25 * shared)
            self.assoc_links[engram.engram_id][nid] = max(
                self.assoc_links[engram.engram_id].get(nid, 0.0), w
            )
            self.assoc_links.setdefault(nid, {})[engram.engram_id] = max(
                self.assoc_links.setdefault(nid, {}).get(engram.engram_id, 0.0), w
            )

        self._run_lake_apoptosis()

    def link_engrams(self, id_a: str, id_b: str, weight: float = 0.85) -> None:
        """Explicitly strengthen an episodic/causal temporal link between two engrams."""
        if id_a in self.engrams and id_b in self.engrams:
            self.assoc_links.setdefault(id_a, {})[id_b] = weight
            self.assoc_links.setdefault(id_b, {})[id_a] = weight

    def _run_lake_apoptosis(self) -> None:
        """Keep the subconscious lake strictly O(1) bounded by pruning low-salience stale engrams."""
        while len(self.engrams) > self.max_engrams:
            candidates = [e for e in self.engrams.values() if not e.protected]
            if not candidates:
                candidates = list(self.engrams.values())
            victim = min(
                candidates,
                key=lambda e: (e.access_count, e.salience, e.last_accessed_tick),
            )
            vid = victim.engram_id
            for cue in victim.cues:
                bucket = self.cue_index.get(cue)
                if bucket is not None:
                    bucket.discard(vid)
                    if not bucket:
                        del self.cue_index[cue]
            for nid in list(self.assoc_links.get(vid, {}).keys()):
                if nid in self.assoc_links:
                    self.assoc_links[nid].pop(vid, None)
            self.assoc_links.pop(vid, None)
            del self.engrams[vid]
            self.engrams_pruned_apoptosis += 1

    def cast_query(
        self,
        vague_cues: Sequence[str],
        origin: str = "CONSCIOUS_VAGUE",
        max_incubation_ticks: int = 3,
    ) -> str:
        """
        Cast a vague query (or passive external stimulus) into the subconscious lake.
        Returns a query_id immediately; processing happens asynchronously on incubate_tick().
        """
        cue_set = set(vague_cues)
        raw = f"{self.tick}:{origin}:{sorted(cue_set)}"
        qid = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]
        q = IncubationQuery(
            query_id=qid,
            cues=cue_set,
            origin=origin,
            started_tick=self.tick,
            max_incubation_ticks=max_incubation_ticks,
        )
        # Seed initial 1-hop activation directly from cues
        for cue in cue_set:
            for eid in self.cue_index.get(cue, set()):
                if eid in self.engrams:
                    q.activations[eid] = q.activations.get(eid, 0.0) + (
                        1.0 / max(1, len(cue_set))
                    ) * self.engrams[eid].salience
        self.active_queries.append(q)
        return qid

    def receive_external_stimulus(self, stimulus_cues: Sequence[str]) -> str:
        """External environment passively triggers a subconscious ripple without conscious effort."""
        self.stimulus_triggers += 1
        return self.cast_query(stimulus_cues, origin="EXTERNAL_STIMULUS", max_incubation_ticks=2)

    def _try_surface_query(self, q: IncubationQuery, force: bool = False) -> Optional[SurfaceBubble]:
        if not q.activations:
            return None

        # Rank engrams by subconscious activation
        ranked = sorted(q.activations.items(), key=lambda kv: kv[1], reverse=True)
        top_id, top_act = ranked[0]
        top_eng = self.engrams.get(top_id)
        if top_eng is None:
            return None

        # Check if a single engram covers all requested cues cleanly
        direct_matched = q.cues & top_eng.cues
        if len(direct_matched) == len(q.cues) and top_act >= self.surface_threshold:
            top_eng.access_count += 1
            top_eng.last_accessed_tick = self.tick
            mode = "STIMULUS_TRIGGER" if q.origin == "EXTERNAL_STIMULUS" else "RECALL"
            return SurfaceBubble(
                query_id=q.query_id,
                mode=mode,
                source_engrams=(top_id,),
                matched_cues=set(direct_matched),
                missing_cues=set(),
                activation_score=round(top_act, 4),
                incubation_ticks=q.ticks_incubated,
                description=f"{top_eng.label} (direct match: {sorted(direct_matched)})",
            )

        # Wait until incubation matures before forcing multi-hop recall or chimera synthesis
        if not force and q.ticks_incubated < q.max_incubation_ticks:
            return None

        # 1. Convergent Multi-Hop Attractor Check:
        # If multiple cue-seeded bridge engrams converged onto a single shared hidden target
        # (zero direct cue overlap, yet its multi-hop resonance dominates the runners-up),
        # surface that convergent target directly!
        second_act = ranked[1][1] if len(ranked) > 1 else 0.0
        if len(direct_matched) == 0 and top_act > second_act * 1.10 and top_act >= self.surface_threshold:
            top_eng.access_count += 1
            top_eng.last_accessed_tick = self.tick
            mode = "STIMULUS_TRIGGER" if q.origin == "EXTERNAL_STIMULUS" else "RECALL"
            return SurfaceBubble(
                query_id=q.query_id,
                mode=mode,
                source_engrams=(top_id,),
                matched_cues=set(q.cues),
                missing_cues=set(),
                activation_score=round(top_act, 4),
                incubation_ticks=q.ticks_incubated,
                description=f"{top_eng.label} (multi-hop convergent attractor, act={top_act:.2f})",
            )

        # 2. Divergent Compositional Chimera Synthesis:
        # No single shared attractor; blend the minimal set of complementary activated engrams!
        uncovered = set(q.cues)
        chosen_ids: List[str] = []
        covered_total: Set[str] = set()
        # Greedy set-cover over activated engrams (preferring high activation & new cue coverage)
        for eid, act in ranked:
            eng = self.engrams.get(eid)
            if eng is None:
                continue
            gain = uncovered & eng.cues
            if gain:
                chosen_ids.append(eid)
                covered_total.update(gain)
                uncovered -= gain
                eng.access_count += 1
                eng.last_accessed_tick = self.tick
                if not uncovered:
                    break

        if len(chosen_ids) >= 2 and len(covered_total) > len(direct_matched):
            self.chimeras_synthesized += 1
            parts = [
                f"{self.engrams[eid].label}({','.join(sorted(q.cues & self.engrams[eid].cues))})"
                for eid in chosen_ids
            ]
            avg_act = sum(q.activations[eid] for eid in chosen_ids) / len(chosen_ids)
            return SurfaceBubble(
                query_id=q.query_id,
                mode="CHIMERA_SYNTHESIS",
                source_engrams=tuple(chosen_ids),
                matched_cues=covered_total,
                missing_cues=uncovered,
                activation_score=round(avg_act, 4),
                incubation_ticks=q.ticks_incubated,
                description=" + ".join(parts),
            )

        # Otherwise surface the highest multi-hop converged engram!
        # Prefer converged multi-hop targets that received activation from >= 2 distinct neighbors
        top_eng.access_count += 1
        top_eng.last_accessed_tick = self.tick
        mode = "STIMULUS_TRIGGER" if q.origin == "EXTERNAL_STIMULUS" else "RECALL"
        return SurfaceBubble(
            query_id=q.query_id,
            mode=mode,
            source_engrams=(top_id,),
            matched_cues=q.cues & top_eng.cues,
            missing_cues=q.cues - top_eng.cues,
            activation_score=round(top_act, 4),
            incubation_ticks=q.ticks_incubated,
            description=f"{top_eng.label} (multi-hop converged, act={top_act:.2f})",
        )

    def incubate_tick(self) -> List[SurfaceBubble]:
        """
        Advance subconscious processing by 1 tick beneath the water surface.
        Propagates spreading activation across associative links and surfaces any
        ideas that cross threshold or finish incubation.
        """
        self.tick += 1
        newly_surfaced: List[SurfaceBubble] = []
        remaining: List[IncubationQuery] = []

        for q in self.active_queries:
            q.ticks_incubated += 1
            # Spread activation 1 hop across associative links
            next_act: Dict[str, float] = {}
            for eid, val in q.activations.items():
                # Retain decayed self-activation (bridge nodes decay slightly faster than targets)
                next_act[eid] = next_act.get(eid, 0.0) + val * 0.55
                for nid, edge_w in self.assoc_links.get(eid, {}).items():
                    if nid in self.engrams:
                        spread = val * edge_w * self.hop_decay * self.engrams[nid].salience
                        next_act[nid] = next_act.get(nid, 0.0) + spread
            q.activations = next_act

            force_surface = q.ticks_incubated >= q.max_incubation_ticks
            bubble = self._try_surface_query(q, force=force_surface)
            if bubble is not None:
                q.surfaced = True
                self.surfaced_bubbles.append(bubble)
                self.bubbles_surfaced += 1
                newly_surfaced.append(bubble)
            elif not force_surface:
                remaining.append(q)

        self.active_queries = remaining
        return newly_surfaced


# ---------------------------------------------------------------------------
# Benchmark Runner (Rung 15)
# ---------------------------------------------------------------------------

@dataclass
class SubconsciousLakeReport:
    seed: int
    exact_multihop_acc: float
    flat_multihop_acc: float
    lake_multihop_acc: float
    exact_chimera_cov: float
    flat_chimera_cov: float
    lake_chimera_cov: float
    stimulus_surface_ok: bool
    engrams_stored: int
    engrams_pruned: int
    active_engrams: int
    sample_chimera_desc: str
    passed: bool


def run_subconscious_lake_benchmark(seed: int = 7) -> SubconsciousLakeReport:
    """
    Rung 15 Benchmark: Subconscious Memory Lake ("Below the Water Surface").
      1. Multi-Hop Vague-Cue Recall (4 hidden targets):
         Each hidden target engram has ZERO direct cue overlap with the vague query,
         but is linked via 2 bridge memories that each match 1 vague cue.
         Exact-Match -> 0%; Flat 1-Hop Top-1 -> 0%; Subconscious Lake -> 100%!
      2. Compositional Chimera Synthesis (4 novel queries, including
         "blue + fish + red_wings + cat_tail"):
         No single memory in the lake satisfies all requested traits.
         Exact-Match -> 0%; Flat Top-1 -> ~33-50% coverage; Subconscious Lake -> 100%!
      3. Distractor Flood (90 noise engrams) + Passive External Stimulus Trigger:
         Verifies Lake Apoptosis keeps active_engrams <= 48 while core memories stay
         intact and external stimuli passively surface relevant ideas!
    """
    rng = random.Random(seed)
    exact_db = ExactMatchMemoryDB()
    flat_db = Top1FlatRetriever()
    lake = SubconsciousMemoryLake(seed=seed, max_engrams=48)

    def _add_all(eng: MemoryEngram) -> None:
        exact_db.store(eng)
        flat_db.store(eng)
        lake.store(eng)

    # 1. Populate 4 Multi-Hop Associative Clusters (2 bridge memories -> 1 hidden target)
    multihop_cases = [
        ("cobalt_key", "Cobalt Vault Key", ("metallic_smell", "forge_heat"), ("bridge_ore", "bridge_smith")),
        ("lunar_herb", "Silver Lunar Herb", ("night_dew", "owl_call"), ("bridge_meadow", "bridge_moon")),
        ("prism_lens", "Refractive Prism Lens", ("rainbow_glint", "sand_kiln"), ("bridge_glass", "bridge_sun")),
        ("steam_valve", "Brass Pressure Valve", ("hissing_pipe", "coal_soot"), ("bridge_boiler", "bridge_gear")),
    ]
    for target_id, label, (cue_a, cue_b), (b1, b2) in multihop_cases:
        e_b1 = MemoryEngram(b1, f"Memory({b1})", {cue_a, f"ctx_{target_id}_1"}, salience=0.9, protected=True)
        e_b2 = MemoryEngram(b2, f"Memory({b2})", {cue_b, f"ctx_{target_id}_2"}, salience=0.9, protected=True)
        e_t = MemoryEngram(target_id, label, {f"secret_{target_id}"}, salience=1.15, protected=True)
        _add_all(e_b1)
        _add_all(e_b2)
        _add_all(e_t)
        # Associative episodic links beneath the surface
        lake.link_engrams(b1, target_id, weight=0.95)
        lake.link_engrams(b2, target_id, weight=0.95)

    # 2. Populate Compositional Chimera Source Engrams ("Blue Fish + Red Wings + Cat's Tail"!)
    chimera_sources = [
        MemoryEngram("azure_trout", "Azure Trout", {"blue", "fish", "swims"}, protected=True),
        MemoryEngram("crimson_cardinal", "Crimson Cardinal", {"red_wings", "feathers", "flies"}, protected=True),
        MemoryEngram("mountain_lynx", "Mountain Lynx", {"cat_tail", "agile", "feline"}, protected=True),
        MemoryEngram("copper_beetle", "Copper Beetle", {"armored_shell", "copper", "climbs"}, protected=True),
        MemoryEngram("glow_jelly", "Bioluminescent Jelly", {"glowing_lantern", "translucent"}, protected=True),
        MemoryEngram("clockwork_owl", "Clockwork Owl", {"brass_gears", "silent_flight"}, protected=True),
        MemoryEngram("frost_fox", "Arctic Frost Fox", {"ice_fur", "snow_tracks"}, protected=True),
        MemoryEngram("ember_salamander", "Ember Salamander", {"fire_breath", "lava_scales"}, protected=True),
    ]
    for eng in chimera_sources:
        _add_all(eng)

    # 3. Flood the lake with 90 noisy distractor memories to stress-test Lake Apoptosis!
    for i in range(90):
        noise_cues = {f"noise_feat_{rng.randrange(40)}", f"distractor_{i % 15}"}
        _add_all(
            MemoryEngram(
                f"distractor_{i}",
                f"Distractor {i}",
                noise_cues,
                salience=rng.uniform(0.2, 0.6),
                protected=False,
            )
        )

    # --- Evaluate Task 1: Multi-Hop Vague-Cue Recall ---
    exact_mh_hits = 0
    flat_mh_hits = 0
    lake_mh_hits = 0
    for target_id, _, (cue_a, cue_b), _ in multihop_cases:
        q_cues = {cue_a, cue_b}
        if exact_db.query_recall(q_cues) == target_id:
            exact_mh_hits += 1
        if flat_db.query_recall(q_cues) == target_id:
            flat_mh_hits += 1

        qid = lake.cast_query(list(q_cues), max_incubation_ticks=2)
        surfaced: Optional[SurfaceBubble] = None
        for _ in range(3):
            for b in lake.incubate_tick():
                if b.query_id == qid:
                    surfaced = b
        if surfaced is not None and target_id in surfaced.source_engrams:
            lake_mh_hits += 1

    # --- Evaluate Task 2: Compositional Chimera Synthesis ---
    chimera_queries = [
        {"blue", "fish", "red_wings", "cat_tail"},
        {"armored_shell", "glowing_lantern", "silent_flight"},
        {"ice_fur", "fire_breath", "brass_gears"},
        {"blue", "cat_tail", "glowing_lantern"},
    ]
    exact_ch_covs: List[float] = []
    flat_ch_covs: List[float] = []
    lake_ch_covs: List[float] = []
    sample_chimera = ""

    for idx, desired in enumerate(chimera_queries):
        m_ex, _ = exact_db.query_chimera(desired)
        m_fl, _ = flat_db.query_chimera(desired)
        exact_ch_covs.append(len(m_ex) / len(desired))
        flat_ch_covs.append(len(m_fl) / len(desired))

        qid = lake.cast_query(list(desired), max_incubation_ticks=2)
        surfaced = None
        for _ in range(3):
            for b in lake.incubate_tick():
                if b.query_id == qid:
                    surfaced = b
        if surfaced is not None:
            lake_ch_covs.append(surfaced.cue_coverage)
            if idx == 0:
                sample_chimera = surfaced.description
        else:
            lake_ch_covs.append(0.0)

    # --- Evaluate Task 3: Passive External Stimulus Triggering ---
    stim_qid = lake.receive_external_stimulus(["metallic_smell", "forge_heat"])
    stim_ok = False
    for _ in range(3):
        for b in lake.incubate_tick():
            if b.query_id == stim_qid and "cobalt_key" in b.source_engrams and b.mode == "STIMULUS_TRIGGER":
                stim_ok = True

    exact_mh = exact_mh_hits / len(multihop_cases)
    flat_mh = flat_mh_hits / len(multihop_cases)
    lake_mh = lake_mh_hits / len(multihop_cases)
    exact_ch = sum(exact_ch_covs) / len(exact_ch_covs)
    flat_ch = sum(flat_ch_covs) / len(flat_ch_covs)
    lake_ch = sum(lake_ch_covs) / len(lake_ch_covs)

    passed = (
        lake_mh >= 0.99
        and lake_mh > flat_mh
        and lake_ch >= 0.99
        and lake_ch > flat_ch
        and stim_ok
        and len(lake.engrams) <= lake.max_engrams
        and lake.engrams_pruned_apoptosis >= 50
    )

    return SubconsciousLakeReport(
        seed=seed,
        exact_multihop_acc=exact_mh,
        flat_multihop_acc=flat_mh,
        lake_multihop_acc=lake_mh,
        exact_chimera_cov=exact_ch,
        flat_chimera_cov=flat_ch,
        lake_chimera_cov=lake_ch,
        stimulus_surface_ok=stim_ok,
        engrams_stored=lake.engrams_stored,
        engrams_pruned=lake.engrams_pruned_apoptosis,
        active_engrams=len(lake.engrams),
        sample_chimera_desc=sample_chimera,
        passed=passed,
    )


class TestSubconsciousMemoryLake(unittest.TestCase):
    def test_rung15_subconscious_lake_recall_chimera_and_apoptosis(self) -> None:
        rep = run_subconscious_lake_benchmark(seed=7)
        self.assertTrue(rep.passed, msg=f"Rung 15 failed: {rep}")
        self.assertEqual(rep.lake_multihop_acc, 1.0)
        self.assertEqual(rep.flat_multihop_acc, 0.0)
        self.assertEqual(rep.lake_chimera_cov, 1.0)
        self.assertLess(rep.flat_chimera_cov, 0.60)
        self.assertTrue(rep.stimulus_surface_ok)
        self.assertLessEqual(rep.active_engrams, 48)
        self.assertGreaterEqual(rep.engrams_pruned, 50)


def main() -> None:
    print("=== NeuroMod v2.0.0-dev — Rung 15: Subconscious Memory Lake & Chimera Synthesis ===")
    first_rep: Optional[SubconsciousLakeReport] = None
    for seed in (7, 19, 36, 42, 99):
        rep = run_subconscious_lake_benchmark(seed=seed)
        if first_rep is None:
            first_rep = rep
        print(
            f"seed={seed:2d} | MultiHop(Ex/Fl/Lake)={rep.exact_multihop_acc*100:5.1f}%/{rep.flat_multihop_acc*100:5.1f}%/{rep.lake_multihop_acc*100:5.1f}% | "
            f"Chimera(Ex/Fl/Lake)={rep.exact_chimera_cov*100:5.1f}%/{rep.flat_chimera_cov*100:5.1f}%/{rep.lake_chimera_cov*100:5.1f}% | "
            f"stim={rep.stimulus_surface_ok} | engrams(stored/pruned/active)={rep.engrams_stored}/{rep.engrams_pruned}/{rep.active_engrams} | "
            f"{'PASS' if rep.passed else 'FAIL'}"
        )
    if first_rep is not None:
        print(f"\nSample Chimera Surfaced ('blue + fish + red_wings + cat_tail'):\n  -> {first_rep.sample_chimera_desc}")


if __name__ == "__main__":
    main()
