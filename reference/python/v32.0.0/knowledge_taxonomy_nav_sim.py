"""
NeuroMod v5.0.0 — Rung 35: Interactive Knowledge Taxonomy & Library Map Navigation
==================================================================================

Connects logical branch navigation (Rung 25) directly with hierarchical memory
(Rung 29 Acorn-to-Oak + Rung 30 Worldview) by building a 4-level Subject-of-Study
Taxonomy ("a map for a library"):
    Root -> 4 Broad Divisions -> 16 Disciplines -> 48 Subfields -> 144 Volumes

Key capabilities:
  1. Interactive One-Level Zoom (`zoom_in`, `zoom_out`):
     - Starts at the broadest division of knowledge and zooms in one level at a
       time using bottom-up assimilated centroid signatures—avoiding brute-force
       O(N) full-library scans.
  2. Somatic Coherence Check & Backtracking:
     - Detects deceptive surface lures / cross-disciplinary dead ends when leaf
       coherence drops, zooms back out, and routes to the true sibling division.
  3. Living Cross-Reference Bridges (Navigation <-> Memory Coupling):
     - Whenever a cross-disciplinary query is resolved via backtracking, records
       a reusable "See Also" cross-reference bridge in an O(1)-bounded
       `BridgeMemory` (`max_bridges=16` via apoptosis) so future related queries
       jump directly across library wings in one hop.

Run benchmark & unit tests:
    python3 knowledge_taxonomy_nav_sim.py
    python3 -m unittest knowledge_taxonomy_nav_sim.py
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


def vec_norm(v: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def normalize(v: Sequence[float]) -> Tuple[float, ...]:
    n = vec_norm(v)
    return tuple(x / n for x in v) if n > 1e-9 else tuple(0.0 for _ in v)


def cosine_sim(a: Sequence[float], b: Sequence[float]) -> float:
    na = vec_norm(a)
    nb = vec_norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def vec_mean(vecs: Sequence[Sequence[float]]) -> Tuple[float, ...]:
    dim = len(vecs[0])
    n = float(len(vecs))
    return normalize([sum(v[i] for v in vecs) / n for i in range(dim)])


# ---------------------------------------------------------------------------
# 1. Subject-of-Study Taxonomy ("Map for a Library")
# ---------------------------------------------------------------------------

BROAD_DIVISIONS = (
    "Natural_Sciences",
    "Formal_and_Computational",
    "Humanities_and_Philosophy",
    "Arts_and_Music",
)

DISCIPLINE_NAMES = {
    "Natural_Sciences": ("Physics", "Biology", "Ecology", "Neuroscience"),
    "Formal_and_Computational": ("Mathematics", "Algorithms", "Information_Theory", "Systems_Logic"),
    "Humanities_and_Philosophy": ("Metaphysics", "Ethics", "Epistemology", "History_of_Ideas"),
    "Arts_and_Music": ("Counterpoint", "Acoustics", "Visual_Form", "Poetics"),
}


@dataclass
class TaxonomyNode:
    node_id: str
    title: str
    level: int                       # 0=Root, 1=Division, 2=Discipline, 3=Subfield, 4=Volume
    parent_id: Optional[str]
    children_ids: List[str] = field(default_factory=list)
    signature: Tuple[float, ...] = ()


@dataclass(frozen=True)
class LibraryQuery:
    query_id: str
    query_vec: Tuple[float, ...]
    target_volume_id: str
    is_cross_disciplinary: bool
    lure_division_id: Optional[str]
    true_division_id: str


class KnowledgeLibrary:
    """
    4-level hierarchical subject-of-study taxonomy:
      - Level 0: 1 Library Root
      - Level 1: 4 Broad Divisions
      - Level 2: 16 Disciplines (4 per division)
      - Level 3: 48 Subfields (3 per discipline)
      - Level 4: 144 Knowledge Volumes (3 per subfield)
    Every parent node's signature is assimilated bottom-up from its children's
    signatures, forming an interactive multi-resolution map.
    """

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        self.dim = 20
        self.nodes: Dict[str, TaxonomyNode] = {}
        self.volume_ids: List[str] = []
        self.division_ids: List[str] = []
        self._build_taxonomy()

    def _rand_dir(self) -> List[float]:
        return [self.rng.gauss(0.0, 1.0) for _ in range(self.dim)]

    def _build_taxonomy(self) -> None:
        root = TaxonomyNode(node_id="ROOT", title="Universal_Library", level=0, parent_id=None)
        self.nodes["ROOT"] = root

        for d_idx, div_name in enumerate(BROAD_DIVISIONS):
            div_id = f"D{d_idx}"
            self.division_ids.append(div_id)
            # Each division has a strong orthogonal anchor block (dims 4*d .. 4*d+3)
            div_base = [0.0] * self.dim
            for k in range(4):
                div_base[4 * d_idx + k] = 1.0 if k == 0 else 0.45
            div_node = TaxonomyNode(node_id=div_id, title=div_name, level=1, parent_id="ROOT")
            self.nodes[div_id] = div_node
            root.children_ids.append(div_id)

            for disc_idx, disc_name in enumerate(DISCIPLINE_NAMES[div_name]):
                disc_id = f"{div_id}_C{disc_idx}"
                disc_base = list(div_base)
                disc_base[4 * d_idx + (disc_idx % 4)] += 0.75
                disc_base[16 + disc_idx] += 0.55
                disc_node = TaxonomyNode(node_id=disc_id, title=disc_name, level=2, parent_id=div_id)
                self.nodes[disc_id] = disc_node
                div_node.children_ids.append(disc_id)

                for sub_idx in range(3):
                    sub_id = f"{disc_id}_S{sub_idx}"
                    sub_offset = [0.24 * x for x in self._rand_dir()]
                    sub_base = [a + b for a, b in zip(disc_base, sub_offset)]
                    sub_node = TaxonomyNode(
                        node_id=sub_id,
                        title=f"{disc_name}_Sub{sub_idx+1}",
                        level=3,
                        parent_id=disc_id,
                    )
                    self.nodes[sub_id] = sub_node
                    disc_node.children_ids.append(sub_id)

                    for vol_idx in range(3):
                        vol_id = f"{sub_id}_V{vol_idx}"
                        vol_offset = [0.22 * x for x in self._rand_dir()]
                        vol_sig = normalize([a + b for a, b in zip(sub_base, vol_offset)])
                        vol_node = TaxonomyNode(
                            node_id=vol_id,
                            title=f"{disc_name}_S{sub_idx+1}_Vol{vol_idx+1}",
                            level=4,
                            parent_id=sub_id,
                            signature=vol_sig,
                        )
                        self.nodes[vol_id] = vol_node
                        sub_node.children_ids.append(vol_id)
                        self.volume_ids.append(vol_id)

                    sub_node.signature = vec_mean([self.nodes[cid].signature for cid in sub_node.children_ids])
                disc_node.signature = vec_mean([self.nodes[cid].signature for cid in disc_node.children_ids])
            div_node.signature = vec_mean([self.nodes[cid].signature for cid in div_node.children_ids])
        root.signature = vec_mean([self.nodes[cid].signature for cid in root.children_ids])

    def division_of(self, node_id: str) -> str:
        cur = self.nodes[node_id]
        while cur.level > 1 and cur.parent_id is not None:
            cur = self.nodes[cur.parent_id]
        return cur.node_id

    def generate_queries(self, n_queries: int = 60) -> List[LibraryQuery]:
        """
        Generates 60 queries:
          - 50% Standard Deep-Zoom queries (noisy observation of target volume).
          - 50% Cross-Disciplinary Deceptive queries: drawn from 6 recurring
            interdisciplinary topic clusters where a surface lure pulls toward
            Division A while the true volume lives in Division B!
        """
        # Create 6 recurring cross-disciplinary bridge pairs (lure_div -> target_vol in other_div)
        bridge_pairs: List[Tuple[str, str]] = []
        for b in range(6):
            lure_div = self.division_ids[b % 4]
            true_div = self.division_ids[(b + 1 + (b // 4)) % 4]
            candidates = [vid for vid in self.volume_ids if self.division_of(vid) == true_div]
            bridge_pairs.append((lure_div, self.rng.choice(candidates)))

        queries: List[LibraryQuery] = []
        for q in range(n_queries):
            if q % 2 == 0:
                vid = self.rng.choice(self.volume_ids)
                true_div = self.division_of(vid)
                base = self.nodes[vid].signature
                qvec = normalize([x + self.rng.gauss(0.0, 0.09) for x in base])
                queries.append(
                    LibraryQuery(
                        query_id=f"Q_{q:03d}",
                        query_vec=qvec,
                        target_volume_id=vid,
                        is_cross_disciplinary=False,
                        lure_division_id=None,
                        true_division_id=true_div,
                    )
                )
            else:
                lure_div, vid = bridge_pairs[(q // 2) % len(bridge_pairs)]
                true_div = self.division_of(vid)
                lure_sig = self.nodes[lure_div].signature
                true_sig = self.nodes[vid].signature
                # Blended interdisciplinary query: strong surface lure toward lure_div + true volume core!
                qvec = normalize([
                    0.78 * l + 0.62 * t + self.rng.gauss(0.0, 0.05)
                    for l, t in zip(lure_sig, true_sig)
                ])
                queries.append(
                    LibraryQuery(
                        query_id=f"Q_{q:03d}",
                        query_vec=qvec,
                        target_volume_id=vid,
                        is_cross_disciplinary=True,
                        lure_division_id=lure_div,
                        true_division_id=true_div,
                    )
                )
        return queries


# ---------------------------------------------------------------------------
# 2. Interactive Library Navigators & O(1) Cross-Reference Bridge Memory
# ---------------------------------------------------------------------------

@dataclass
class CrossReferenceBridge:
    bridge_id: str
    from_division: str
    query_signature: Tuple[float, ...]
    target_volume_id: str
    hits: int = 1
    fitness: float = 0.9


class BridgeMemory:
    """Strictly O(1)-bounded 'See Also' cross-reference index (`max_bridges=16` via apoptosis)."""

    def __init__(self, max_bridges: int = 16) -> None:
        self.max_bridges = max_bridges
        self.bridges: List[CrossReferenceBridge] = []
        self.pruned: int = 0
        self.seq: int = 0

    def lookup(self, from_division: str, query_vec: Sequence[float]) -> Optional[CrossReferenceBridge]:
        best_b = None
        best_sim = -1.0
        for b in self.bridges:
            if b.from_division != from_division:
                continue
            sim = cosine_sim(query_vec, b.query_signature)
            if sim > best_sim:
                best_sim = sim
                best_b = b
        if best_b is not None and best_sim >= 0.86:
            best_b.hits += 1
            best_b.fitness = min(1.0, best_b.fitness + 0.03)
            return best_b
        return None

    def record(self, from_division: str, query_vec: Tuple[float, ...], target_volume_id: str) -> None:
        for b in self.bridges:
            if b.from_division == from_division and b.target_volume_id == target_volume_id:
                b.hits += 1
                return
        self.seq += 1
        self.bridges.append(
            CrossReferenceBridge(
                bridge_id=f"BR_{self.seq:04d}",
                from_division=from_division,
                query_signature=query_vec,
                target_volume_id=target_volume_id,
            )
        )
        if len(self.bridges) > self.max_bridges:
            victim = min(range(len(self.bridges)), key=lambda i: (self.bridges[i].hits, self.bridges[i].fitness))
            self.bridges.pop(victim)
            self.pruned += 1


class GreedyZoomBaseline:
    """Zooms greedily one level at a time without backtracking or cross-reference memory."""

    def search(self, lib: KnowledgeLibrary, q: LibraryQuery) -> Tuple[str, int]:
        cur_id = "ROOT"
        inspected = 0
        while lib.nodes[cur_id].children_ids:
            children = lib.nodes[cur_id].children_ids
            inspected += len(children)
            cur_id = max(children, key=lambda cid: cosine_sim(q.query_vec, lib.nodes[cid].signature))
        return cur_id, inspected


class FlatLinearScanBaseline:
    """Brute-force scans ALL 144 volumes on every query (no taxonomy map, O(N) cost)."""

    def search(self, lib: KnowledgeLibrary, q: LibraryQuery) -> Tuple[str, int]:
        inspected = len(lib.volume_ids)
        best = max(lib.volume_ids, key=lambda vid: cosine_sim(q.query_vec, lib.nodes[vid].signature))
        return best, inspected


class NeuroModLibraryNavigator:
    """
    Interactive Taxonomy Zoom + Somatic Backtracking + Learned Cross-Reference Bridges:
      1. Starts at Root and selects the top Division (`zoom_in` Level 1).
      2. Checks `BridgeMemory` ("See Also" cross-references from this division):
         if a learned interdisciplinary bridge matches, jumps straight to the target
         volume in 1 hop!
      3. Otherwise zooms down Level 1 -> 2 -> 3 -> 4 interactively (inspecting only
         children of the current branch).
      4. Somatic Coherence Gate: if the reached leaf's similarity falls below
         `coherence_threshold` (signaling a deceptive surface lure!), triggers
         `zoom_out` backtracking to the next-best Broad Division, resolves the true
         volume, and records a new Cross-Reference Bridge in `BridgeMemory`!
    """

    def __init__(self, coherence_threshold: float = 0.84) -> None:
        self.coherence_threshold = coherence_threshold
        self.bridge_memory = BridgeMemory(max_bridges=16)
        self.bridge_hits: int = 0
        self.backtracks: int = 0
        self.zoom_steps: int = 0

    def _zoom_down_from(
        self,
        lib: KnowledgeLibrary,
        start_id: str,
        q_vec: Sequence[float],
        beam_subfields: int = 1,
    ) -> Tuple[str, float, int]:
        cur_id = start_id
        inspected = 0
        while lib.nodes[cur_id].children_ids:
            children = lib.nodes[cur_id].children_ids
            inspected += len(children)
            self.zoom_steps += 1
            if beam_subfields > 1 and lib.nodes[cur_id].level == 1:
                # Beam-2 across disciplines & subfields during cross-wing backtracking
                top_discs = sorted(
                    children,
                    key=lambda cid: cosine_sim(q_vec, lib.nodes[cid].signature),
                    reverse=True,
                )[:beam_subfields]
                best_leaf = None
                best_sim = -1.0
                for did in top_discs:
                    subs = lib.nodes[did].children_ids
                    inspected += len(subs)
                    self.zoom_steps += 1
                    top_subs = sorted(
                        subs,
                        key=lambda sid: cosine_sim(q_vec, lib.nodes[sid].signature),
                        reverse=True,
                    )[:beam_subfields]
                    for sid in top_subs:
                        vols = lib.nodes[sid].children_ids
                        inspected += len(vols)
                        self.zoom_steps += 1
                        for vid in vols:
                            sim = cosine_sim(q_vec, lib.nodes[vid].signature)
                            if sim > best_sim:
                                best_sim = sim
                                best_leaf = vid
                assert best_leaf is not None
                return best_leaf, best_sim, inspected
            cur_id = max(children, key=lambda cid: cosine_sim(q_vec, lib.nodes[cid].signature))
        sim = cosine_sim(q_vec, lib.nodes[cur_id].signature)
        return cur_id, sim, inspected

    def search(self, lib: KnowledgeLibrary, q: LibraryQuery) -> Tuple[str, int]:
        # Level 1: inspect Broad Divisions at Root
        divs = lib.nodes["ROOT"].children_ids
        inspected = len(divs)
        ranked_divs = sorted(divs, key=lambda did: cosine_sim(q.query_vec, lib.nodes[did].signature), reverse=True)
        first_div = ranked_divs[0]

        # Interactive Memory Check: does a learned Cross-Reference Bridge jump directly from this division?
        bridge = self.bridge_memory.lookup(first_div, q.query_vec)
        if bridge is not None:
            self.bridge_hits += 1
            inspected += 1  # verify bridged target volume
            return bridge.target_volume_id, inspected

        # Zoom down primary division
        best_vol, best_sim, cost = self._zoom_down_from(lib, first_div, q.query_vec)
        inspected += cost

        # Somatic Coherence & Cross-Wing Resonance Check:
        # If leaf coherence is weak OR a second Broad Division resonates strongly (>= 0.42),
        # backtrack (`zoom_out`) to test sibling divisions and build a Cross-Reference Bridge!
        second_div_sim = cosine_sim(q.query_vec, lib.nodes[ranked_divs[1]].signature)
        if best_sim < self.coherence_threshold or second_div_sim >= 0.42:
            self.backtracks += 1
            for alt_div in ranked_divs[1:]:
                # Subtract the deceptive surface pull of first_div to see the true underlying query cleanly!
                lure_sig = lib.nodes[first_div].signature
                proj = sum(a * b for a, b in zip(q.query_vec, lure_sig))
                de_lured = normalize([a - max(0.0, proj) * b for a, b in zip(q.query_vec, lure_sig)])
                alt_vol, alt_sim, alt_cost = self._zoom_down_from(lib, alt_div, de_lured, beam_subfields=2)
                inspected += alt_cost
                # Score alt_vol against de-lured query for fair comparison
                if alt_sim > best_sim:
                    best_sim = alt_sim
                    best_vol = alt_vol

            # If backtracking found the volume in a DIFFERENT wing, store a Cross-Reference Bridge!
            if lib.division_of(best_vol) != first_div:
                self.bridge_memory.record(first_div, q.query_vec, best_vol)

        return best_vol, inspected


# ---------------------------------------------------------------------------
# 3. Benchmark Runner (5-Seed Verified)
# ---------------------------------------------------------------------------

def run_single_seed(seed: int) -> Dict[str, Dict[str, float]]:
    lib = KnowledgeLibrary(seed=seed)
    queries = lib.generate_queries(n_queries=60)

    agents = {
        "NeuroModLibraryNav": NeuroModLibraryNavigator(),
        "GreedyZoom": GreedyZoomBaseline(),
        "FlatLinearScan": FlatLinearScanBaseline(),
    }

    out: Dict[str, Dict[str, float]] = {}
    for name, ag in agents.items():
        correct = 0
        std_correct = 0
        std_total = 0
        cross_correct = 0
        cross_total = 0
        total_inspected = 0

        for q in queries:
            pred_vid, cost = ag.search(lib, q)
            ok = int(pred_vid == q.target_volume_id)
            correct += ok
            total_inspected += cost
            if q.is_cross_disciplinary:
                cross_total += 1
                cross_correct += ok
            else:
                std_total += 1
                std_correct += ok

        stats = {
            "overall_acc": correct / len(queries),
            "standard_acc": std_correct / max(1, std_total),
            "cross_disc_acc": cross_correct / max(1, cross_total),
            "avg_inspected": total_inspected / len(queries),
            "efficiency_gain": 1.0 - (total_inspected / (len(queries) * len(lib.volume_ids))),
        }
        if isinstance(ag, NeuroModLibraryNavigator):
            stats.update(
                {
                    "bridge_hits": float(ag.bridge_hits),
                    "backtracks": float(ag.backtracks),
                    "bridges_retained": float(len(ag.bridge_memory.bridges)),
                    "bridges_pruned": float(ag.bridge_memory.pruned),
                }
            )
        out[name] = stats
    return out


def run_knowledge_taxonomy_benchmark(seeds: Sequence[int] = (7, 19, 36, 42, 99)) -> Dict[str, object]:
    per_seed = [run_single_seed(s) for s in seeds]
    summary: Dict[str, Dict[str, float]] = {}
    for name in ("NeuroModLibraryNav", "GreedyZoom", "FlatLinearScan"):
        keys = per_seed[0][name].keys()
        summary[name] = {k: sum(r[name][k] for r in per_seed) / len(per_seed) for k in keys}

    nm = summary["NeuroModLibraryNav"]
    gz = summary["GreedyZoom"]
    fl = summary["FlatLinearScan"]
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": (
            nm["overall_acc"] >= 0.90
            and nm["cross_disc_acc"] >= 0.85
            and nm["cross_disc_acc"] - gz["cross_disc_acc"] >= 0.65
            and nm["avg_inspected"] <= 20.0
            and nm["avg_inspected"] < fl["avg_inspected"] * 0.20
            and nm["bridges_retained"] <= 16.0
        ),
    }


# ---------------------------------------------------------------------------
# 4. Unit Tests
# ---------------------------------------------------------------------------

class TestKnowledgeTaxonomyNav(unittest.TestCase):
    def test_interactive_zoom_backtrack_and_bridges(self) -> None:
        res = run_knowledge_taxonomy_benchmark(seeds=(7, 19, 36, 42, 99))
        self.assertTrue(res["passed"])
        nm = res["summary"]["NeuroModLibraryNav"]
        gz = res["summary"]["GreedyZoom"]
        fl = res["summary"]["FlatLinearScan"]

        self.assertGreaterEqual(nm["overall_acc"], 0.90)
        self.assertGreater(nm["cross_disc_acc"], gz["cross_disc_acc"] + 0.65)
        self.assertLess(nm["avg_inspected"], fl["avg_inspected"] * 0.20)
        self.assertGreaterEqual(nm["bridge_hits"], 15.0)
        self.assertLessEqual(nm["bridges_retained"], 16.0)

    def test_bridge_memory_apoptosis_bound(self) -> None:
        bm = BridgeMemory(max_bridges=4)
        for i in range(10):
            vec = [0.0] * 20
            vec[i % 20] = 1.0
            bm.record("D0", tuple(vec), f"D1_C0_S0_V{i}")
        self.assertEqual(len(bm.bridges), 4)
        self.assertEqual(bm.pruned, 6)


if __name__ == "__main__":
    result = run_knowledge_taxonomy_benchmark()
    s = result["summary"]
    print("=== NeuroMod v5.0.0 — Rung 35: Interactive Knowledge Taxonomy Map (5-Seed Mean) ===")
    for name in ("NeuroModLibraryNav", "GreedyZoom", "FlatLinearScan"):
        m = s[name]
        print(
            f"  {name:19s} | Overall: {m['overall_acc']*100:5.1f}% | "
            f"StdZoom: {m['standard_acc']*100:5.1f}% | "
            f"CrossDisc: {m['cross_disc_acc']*100:5.1f}% | "
            f"Inspected: {m['avg_inspected']:5.1f}/144 ({m['efficiency_gain']*100:4.1f}% saved)"
        )
    nm = s["NeuroModLibraryNav"]
    print(
        f"  Library Telemetry   | Bridge Hits: {nm['bridge_hits']:.1f} | "
        f"Backtracks: {nm['backtracks']:.1f} | "
        f"Bridges: {nm['bridges_retained']:.1f} retained / {nm['bridges_pruned']:.1f} pruned"
    )
    print(f"  STATUS: {'PASS' if result['passed'] else 'FAIL'}")
