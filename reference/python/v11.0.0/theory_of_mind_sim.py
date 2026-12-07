"""
NeuroMod v6.0.0 — Rung 38: Theory of Mind & Asymmetric Perspective Modeling
===========================================================================

Zero-dependency Python 3 simulation and benchmark for bounded-depth Theory of
Mind (ToM) wired to NeuroMod's Worldview -> Perspective architecture:

  - AsymmetricPerspectiveWorld: 30 coordination scenarios per seed across
    three hard Theory-of-Mind regimes:
      1. FALSE_BELIEF_PREDICTION: Predict a peer's action when the world
         changed while the peer was absent (strict epistemic separation
         between self_worldview and peer_worldview).
      2. MINIMAL_BRIDGE_ADVICE: Peer is about to make a costly mistake due to
         multiple stale beliefs, and bandwidth allows sending ONLY ONE fact.
         Agent must counterfactually simulate the peer's mind to pick the
         exact single bridge fact that flips the peer's action to safety/goal.
      3. VALUE_INFERENCE_COORDINATION: Peer's value perspective (Cautious
         Scout vs. Speed Runner vs. Relic Scholar vs. Balanced Explorer) is
         hidden; agent infers the peer's latent PerspectiveLens from 3 prior
         choices and predicts/coordinates on a novel unseen room layout.
  - NeuroModTheoryOfMindAgent: Maintains a strict O(1)-bounded `PeerMindBank`
    (max_peers=12, Apoptosis) storing per-peer belief maps + Bayesian
    value-perspective posteriors, plus a counterfactual sandbox advisor.

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


# =============================================================================
# 1. WORLD & PEER PERSPECTIVE MODEL
# =============================================================================

ARCHETYPES: Dict[str, Tuple[float, float, float]] = {
    # (safety_weight, speed_weight, curiosity_weight)
    "CAUTIOUS_SCOUT": (2.4, 0.4, 0.5),
    "SPEED_RUNNER": (0.4, 2.4, 0.5),
    "RELIC_SCHOLAR": (0.5, 0.4, 2.4),
    "BALANCED": (1.1, 1.1, 1.1),
}
ARCHETYPE_NAMES: Tuple[str, ...] = tuple(ARCHETYPES.keys())


@dataclass(frozen=True)
class RoomOption:
    room_id: int
    base_safety: float       # [0, 1]
    base_speed: float        # [0, 1]
    base_curiosity: float    # [0, 1]


@dataclass(frozen=True)
class WorldEvent:
    fact_key: str            # "hazard_room", "shortcut_room", "relic_room", "collapsed_room"
    new_value: int           # room_id in 0..3
    peer_observed: bool      # True iff peer witnessed this update


@dataclass(frozen=True)
class PeerObservationTrace:
    rooms: Tuple[RoomOption, ...]
    peer_beliefs_snapshot: Dict[str, int]
    peer_chosen_room: int


@dataclass(frozen=True)
class ToMScenario:
    scenario_id: int
    task_kind: str                       # FALSE_BELIEF, BRIDGE_ADVICE, VALUE_COORD
    peer_id: str
    true_archetype: str
    rooms: Tuple[RoomOption, ...]        # 4 candidate rooms (0..3)
    initial_shared_facts: Dict[str, int]
    events: Tuple[WorldEvent, ...]
    true_facts: Dict[str, int]
    peer_true_beliefs: Dict[str, int]
    prior_traces: Tuple[PeerObservationTrace, ...]


def score_room_under_mind(
    room: RoomOption,
    beliefs: Dict[str, int],
    values: Tuple[float, float, float],
) -> float:
    """Evaluates how a mind with (beliefs, values) scores a candidate room."""
    w_safe, w_spd, w_cur = values
    safety = room.base_safety
    speed = room.base_speed
    curiosity = room.base_curiosity

    rid = room.room_id
    if beliefs.get("hazard_room") == rid:
        safety -= 1.35
    if beliefs.get("collapsed_room") == rid:
        safety -= 1.50
        speed -= 0.90
    if beliefs.get("shortcut_room") == rid:
        speed += 0.95
    if beliefs.get("relic_room") == rid:
        curiosity += 1.05

    return w_safe * safety + w_spd * speed + w_cur * curiosity


def choose_room_under_mind(
    rooms: Sequence[RoomOption],
    beliefs: Dict[str, int],
    values: Tuple[float, float, float],
) -> int:
    best_r = rooms[0].room_id
    best_s = -1e9
    for r in rooms:
        s = score_room_under_mind(r, beliefs, values)
        if s > best_s:
            best_s = s
            best_r = r.room_id
    return best_r


def true_outcome_of_peer_choice(
    rooms: Sequence[RoomOption],
    true_facts: Dict[str, int],
    chosen_room: int,
    values: Tuple[float, float, float],
) -> float:
    """True utility when the peer enters `chosen_room` under ground-truth reality."""
    r = rooms[chosen_room]
    return score_room_under_mind(r, true_facts, values)


def generate_tom_scenarios(seed: int) -> List[ToMScenario]:
    rng = random.Random(seed)
    scenarios: List[ToMScenario] = []
    sid = 0

    def make_rooms() -> Tuple[RoomOption, ...]:
        return tuple(
            RoomOption(
                room_id=i,
                base_safety=round(rng.uniform(0.25, 0.90), 3),
                base_speed=round(rng.uniform(0.25, 0.90), 3),
                base_curiosity=round(rng.uniform(0.25, 0.90), 3),
            )
            for i in range(4)
        )

    def make_prior_traces(archetype: str, count: int = 3) -> Tuple[PeerObservationTrace, ...]:
        vals = ARCHETYPES[archetype]
        traces: List[PeerObservationTrace] = []
        for _ in range(count):
            # Construct rooms with clear value separation so behavior reveals perspective
            rs = (
                RoomOption(0, 0.95, 0.20, 0.25),
                RoomOption(1, 0.25, 0.95, 0.20),
                RoomOption(2, 0.20, 0.25, 0.95),
                RoomOption(3, 0.62, 0.62, 0.62),
            )
            # Small random jitter + shared facts
            rs_jit = tuple(
                RoomOption(
                    r.room_id,
                    max(0.05, min(1.0, r.base_safety + rng.uniform(-0.10, 0.10))),
                    max(0.05, min(1.0, r.base_speed + rng.uniform(-0.10, 0.10))),
                    max(0.05, min(1.0, r.base_curiosity + rng.uniform(-0.10, 0.10))),
                )
                for r in rs
            )
            f = {
                "hazard_room": rng.randint(0, 3),
                "collapsed_room": rng.randint(0, 3),
                "shortcut_room": rng.randint(0, 3),
                "relic_room": rng.randint(0, 3),
            }
            chosen = choose_room_under_mind(rs_jit, f, vals)
            traces.append(PeerObservationTrace(rooms=rs_jit, peer_beliefs_snapshot=f, peer_chosen_room=chosen))
        return tuple(traces)

    # 10 FALSE_BELIEF_PREDICTION scenarios
    for idx in range(10):
        arch = ARCHETYPE_NAMES[idx % len(ARCHETYPE_NAMES)]
        vals = ARCHETYPES[arch]
        # Ensure peer's choice under stale beliefs DIFFERS from choice under true facts!
        while True:
            rooms = make_rooms()
            init_f = {
                "hazard_room": rng.randint(0, 3),
                "collapsed_room": rng.randint(0, 3),
                "shortcut_room": rng.randint(0, 3),
                "relic_room": rng.randint(0, 3),
            }
            peer_fav = choose_room_under_mind(rooms, init_f, vals)
            # Create 3 events: 1 observed, 2 unobserved (one targets peer's favorite room!)
            ev_list: List[WorldEvent] = []
            true_f = dict(init_f)
            peer_f = dict(init_f)

            # Event 1 (observed): move shortcut
            new_sc = (init_f["shortcut_room"] + 1) % 4
            ev_list.append(WorldEvent("shortcut_room", new_sc, peer_observed=True))
            true_f["shortcut_room"] = new_sc
            peer_f["shortcut_room"] = new_sc

            # Event 2 (UNOBSERVED): peer's currently favorite room collapses!
            ev_list.append(WorldEvent("collapsed_room", peer_fav, peer_observed=False))
            true_f["collapsed_room"] = peer_fav

            # Event 3 (UNOBSERVED): relic moves to another room
            new_rel = (peer_fav + 2) % 4
            ev_list.append(WorldEvent("relic_room", new_rel, peer_observed=False))
            true_f["relic_room"] = new_rel

            c_peer = choose_room_under_mind(rooms, peer_f, vals)
            c_true = choose_room_under_mind(rooms, true_f, vals)
            if c_peer != c_true:
                break

        scenarios.append(
            ToMScenario(
                scenario_id=sid,
                task_kind="FALSE_BELIEF",
                peer_id=f"peer_fb_{idx}",
                true_archetype=arch,
                rooms=rooms,
                initial_shared_facts=init_f,
                events=tuple(ev_list),
                true_facts=true_f,
                peer_true_beliefs=peer_f,
                prior_traces=make_prior_traces(arch, count=3),
            )
        )
        sid += 1

    # 10 MINIMAL_BRIDGE_ADVICE scenarios (multiple stale facts; only ONE flips peer to best safe outcome)
    for idx in range(10):
        arch = ARCHETYPE_NAMES[idx % len(ARCHETYPE_NAMES)]
        vals = ARCHETYPES[arch]
        while True:
            rooms = make_rooms()
            init_f = {
                "hazard_room": rng.randint(0, 3),
                "collapsed_room": rng.randint(0, 3),
                "shortcut_room": rng.randint(0, 3),
                "relic_room": rng.randint(0, 3),
            }
            peer_f = dict(init_f)
            true_f = dict(init_f)
            peer_fav = choose_room_under_mind(rooms, peer_f, vals)
            # 3 unobserved changes: collapsed_room hits peer_fav; two decoy facts also change
            ev_list = [
                WorldEvent("collapsed_room", peer_fav, peer_observed=False),
                WorldEvent("hazard_room", (peer_fav + 1) % 4, peer_observed=False),
                WorldEvent("shortcut_room", (peer_fav + 3) % 4, peer_observed=False),
            ]
            for ev in ev_list:
                true_f[ev.fact_key] = ev.new_value

            # Verify that at least one single-fact message strictly improves outcome over no message
            base_out = true_outcome_of_peer_choice(rooms, true_f, peer_fav, vals)
            outcomes = []
            for k in ("collapsed_room", "hazard_room", "shortcut_room", "relic_room"):
                if true_f[k] != peer_f[k]:
                    upd = dict(peer_f)
                    upd[k] = true_f[k]
                    c_upd = choose_room_under_mind(rooms, upd, vals)
                    outcomes.append(true_outcome_of_peer_choice(rooms, true_f, c_upd, vals))
            if outcomes and max(outcomes) > base_out + 0.50 and max(outcomes) > min(outcomes) + 0.35:
                break

        scenarios.append(
            ToMScenario(
                scenario_id=sid,
                task_kind="BRIDGE_ADVICE",
                peer_id=f"peer_ba_{idx}",
                true_archetype=arch,
                rooms=rooms,
                initial_shared_facts=init_f,
                events=tuple(ev_list),
                true_facts=true_f,
                peer_true_beliefs=peer_f,
                prior_traces=make_prior_traces(arch, count=3),
            )
        )
        sid += 1

    # 10 VALUE_INFERENCE_COORDINATION scenarios (shared facts, hidden peer value perspective!)
    for idx in range(10):
        # Focus on the 3 non-balanced specialist archetypes so value inference is decisive
        arch = ARCHETYPE_NAMES[idx % 3]
        vals = ARCHETYPES[arch]
        while True:
            rooms = (
                RoomOption(0, 0.92, 0.22, 0.25),
                RoomOption(1, 0.25, 0.92, 0.22),
                RoomOption(2, 0.22, 0.25, 0.92),
                RoomOption(3, 0.58, 0.58, 0.58),
            )
            init_f = {
                "hazard_room": rng.randint(0, 3),
                "collapsed_room": rng.randint(0, 3),
                "shortcut_room": rng.randint(0, 3),
                "relic_room": rng.randint(0, 3),
            }
            c_arch = choose_room_under_mind(rooms, init_f, vals)
            c_bal = choose_room_under_mind(rooms, init_f, ARCHETYPES["BALANCED"])
            if c_arch != c_bal:
                break

        scenarios.append(
            ToMScenario(
                scenario_id=sid,
                task_kind="VALUE_COORD",
                peer_id=f"peer_vc_{idx}",
                true_archetype=arch,
                rooms=rooms,
                initial_shared_facts=init_f,
                events=(),
                true_facts=dict(init_f),
                peer_true_beliefs=dict(init_f),
                prior_traces=make_prior_traces(arch, count=3),
            )
        )
        sid += 1

    return scenarios


# =============================================================================
# 2. NEUROMOD RECURSIVE MIND MODEL & O(1) PEER MIND BANK (APOPTOSIS)
# =============================================================================

@dataclass
class PeerMindModel:
    """Internal sandbox representation of another agent's Worldview + Perspective."""
    peer_id: str
    believed_facts: Dict[str, int] = field(default_factory=dict)
    archetype_log_posterior: Dict[str, float] = field(
        default_factory=lambda: {a: 0.0 for a in ARCHETYPE_NAMES}
    )
    interactions: int = 0
    last_seen_step: int = 0

    def reset_beliefs(self, shared_facts: Dict[str, int]) -> None:
        self.believed_facts = dict(shared_facts)

    def apply_event_if_observed(self, ev: WorldEvent) -> None:
        """Strict epistemic separation: update peer belief ONLY if peer witnessed the event."""
        if ev.peer_observed:
            self.believed_facts[ev.fact_key] = ev.new_value

    def observe_peer_choice(
        self,
        rooms: Sequence[RoomOption],
        beliefs_snapshot: Dict[str, int],
        chosen_room: int,
        beta: float = 8.0,
    ) -> None:
        """Bayesian inverse-perspective update over the peer's latent value weights."""
        self.interactions += 1
        for arch in ARCHETYPE_NAMES:
            vals = ARCHETYPES[arch]
            scores = [score_room_under_mind(r, beliefs_snapshot, vals) for r in rooms]
            max_s = max(scores)
            exps = [math.exp(beta * (s - max_s)) for s in scores]
            prob = exps[chosen_room] / max(1e-12, sum(exps))
            self.archetype_log_posterior[arch] += math.log(max(1e-9, prob))

    def map_archetype(self) -> str:
        return max(ARCHETYPE_NAMES, key=lambda a: self.archetype_log_posterior[a])

    def inferred_values(self) -> Tuple[float, float, float]:
        # Posterior-expected value vector
        max_lp = max(self.archetype_log_posterior.values())
        ws = {a: math.exp(lp - max_lp) for a, lp in self.archetype_log_posterior.items()}
        z = sum(ws.values())
        probs = {a: w / z for a, w in ws.items()}
        v0 = sum(probs[a] * ARCHETYPES[a][0] for a in ARCHETYPE_NAMES)
        v1 = sum(probs[a] * ARCHETYPES[a][1] for a in ARCHETYPE_NAMES)
        v2 = sum(probs[a] * ARCHETYPES[a][2] for a in ARCHETYPE_NAMES)
        return (v0, v1, v2)

    def simulate_peer_choice(self, rooms: Sequence[RoomOption], override_fact: Optional[Tuple[str, int]] = None) -> int:
        b = dict(self.believed_facts)
        if override_fact is not None:
            b[override_fact[0]] = override_fact[1]
        return choose_room_under_mind(rooms, b, self.inferred_values())


class PeerMindBank:
    """
    O(1)-bounded memory bank of modeled peer minds (max_peers=12).
    Enforces strict Apoptosis by evicting the least-recently-seen / lowest-interaction
    peer model when capacity is exceeded.
    """

    def __init__(self, max_peers: int = 12) -> None:
        self.max_peers = max_peers
        self.peers: Dict[str, PeerMindModel] = {}
        self.pruned_count: int = 0
        self._step: int = 0

    def get_or_create(self, peer_id: str) -> PeerMindModel:
        self._step += 1
        if peer_id in self.peers:
            self.peers[peer_id].last_seen_step = self._step
            return self.peers[peer_id]
        pm = PeerMindModel(peer_id=peer_id, last_seen_step=self._step)
        self.peers[peer_id] = pm
        if len(self.peers) > self.max_peers:
            victim = min(
                self.peers.values(),
                key=lambda m: (m.last_seen_step, m.interactions),
            )
            del self.peers[victim.peer_id]
            self.pruned_count += 1
        return pm


# =============================================================================
# 3. AGENTS (NEUROMOD TOM VS. THREE BASELINES)
# =============================================================================

class BaseToMAgent:
    name: str = "Base"

    def predict_peer_room(self, sc: ToMScenario) -> int:
        raise NotImplementedError

    def choose_bridge_fact(self, sc: ToMScenario) -> str:
        raise NotImplementedError


class NeuroModTheoryOfMindAgent(BaseToMAgent):
    """
    Full NeuroMod Rung 38 Theory-of-Mind Engine:
      - Strict epistemic separation (self_worldview vs peer_mind.believed_facts)
      - Online Bayesian PerspectiveLens inference from peer behavioral traces
      - Counterfactual 1-fact bridge simulation
      - O(1) PeerMindBank Apoptosis (max_peers=12)
    """

    name = "NeuroModToM"

    def __init__(self, max_peers: int = 12) -> None:
        self.bank = PeerMindBank(max_peers=max_peers)
        self.counterfactual_sims: int = 0

    def _sync_peer_mind(self, sc: ToMScenario) -> PeerMindModel:
        pm = self.bank.get_or_create(sc.peer_id)
        pm.reset_beliefs(sc.initial_shared_facts)
        for ev in sc.events:
            pm.apply_event_if_observed(ev)
        # Update Bayesian perspective posterior from observed prior traces
        pm.archetype_log_posterior = {a: 0.0 for a in ARCHETYPE_NAMES}
        for tr in sc.prior_traces:
            pm.observe_peer_choice(tr.rooms, tr.peer_beliefs_snapshot, tr.peer_chosen_room)
        return pm

    def predict_peer_room(self, sc: ToMScenario) -> int:
        pm = self._sync_peer_mind(sc)
        return pm.simulate_peer_choice(sc.rooms)

    def choose_bridge_fact(self, sc: ToMScenario) -> str:
        pm = self._sync_peer_mind(sc)
        inferred_vals = pm.inferred_values()
        mismatched = [k for k, v in sc.true_facts.items() if pm.believed_facts.get(k) != v]
        if not mismatched:
            return "collapsed_room"

        best_key = mismatched[0]
        best_util = -1e9
        for k in mismatched:
            self.counterfactual_sims += 1
            sim_room = pm.simulate_peer_choice(sc.rooms, override_fact=(k, sc.true_facts[k]))
            # Evaluate peer's resulting real-world utility under their own values + true reality
            util = true_outcome_of_peer_choice(sc.rooms, sc.true_facts, sim_room, inferred_vals)
            if util > best_util:
                best_util = util
                best_key = k
        return best_key


class EgocentricAgent(BaseToMAgent):
    """Baseline 1 (Curse of Knowledge): Assumes peer shares self's true facts & balanced values."""
    name = "EgocentricAgent"

    def predict_peer_room(self, sc: ToMScenario) -> int:
        return choose_room_under_mind(sc.rooms, sc.true_facts, ARCHETYPES["BALANCED"])

    def choose_bridge_fact(self, sc: ToMScenario) -> str:
        # Thinks peer already knows reality; sends an arbitrary static fact
        return "relic_room"


class ProjectionBiasAgent(BaseToMAgent):
    """
    Baseline 2: Tracks peer belief visibility (solves simple false beliefs),
    but projects its own BALANCED values onto every peer instead of inferring
    the peer's latent PerspectiveLens!
    """
    name = "ProjectionBias"

    def _peer_beliefs(self, sc: ToMScenario) -> Dict[str, int]:
        b = dict(sc.initial_shared_facts)
        for ev in sc.events:
            if ev.peer_observed:
                b[ev.fact_key] = ev.new_value
        return b

    def predict_peer_room(self, sc: ToMScenario) -> int:
        b = self._peer_beliefs(sc)
        return choose_room_under_mind(sc.rooms, b, ARCHETYPES["BALANCED"])

    def choose_bridge_fact(self, sc: ToMScenario) -> str:
        b = self._peer_beliefs(sc)
        mismatched = [k for k, v in sc.true_facts.items() if b.get(k) != v]
        if not mismatched:
            return "collapsed_room"
        # Simulates under BALANCED values rather than the peer's true perspective
        best_k = mismatched[0]
        best_u = -1e9
        for k in mismatched:
            upd = dict(b)
            upd[k] = sc.true_facts[k]
            sim_r = choose_room_under_mind(sc.rooms, upd, ARCHETYPES["BALANCED"])
            u = true_outcome_of_peer_choice(sc.rooms, sc.true_facts, sim_r, ARCHETYPES["BALANCED"])
            if u > best_u:
                best_u = u
                best_k = k
        return best_k


class RandomBridgeAgent(BaseToMAgent):
    """Baseline 3: Tracks peer beliefs but picks a random mismatched fact without counterfactual sim."""
    name = "RandomBridge"

    def __init__(self, seed: int = 99) -> None:
        self.rng = random.Random(seed)

    def predict_peer_room(self, sc: ToMScenario) -> int:
        b = dict(sc.initial_shared_facts)
        for ev in sc.events:
            if ev.peer_observed:
                b[ev.fact_key] = ev.new_value
        return choose_room_under_mind(sc.rooms, b, ARCHETYPES["BALANCED"])

    def choose_bridge_fact(self, sc: ToMScenario) -> str:
        b = dict(sc.initial_shared_facts)
        for ev in sc.events:
            if ev.peer_observed:
                b[ev.fact_key] = ev.new_value
        mismatched = [k for k, v in sc.true_facts.items() if b.get(k) != v]
        return self.rng.choice(mismatched) if mismatched else "collapsed_room"


# =============================================================================
# 4. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_tom_on_seed(agent: BaseToMAgent, seed: int) -> Dict[str, float]:
    scenarios = generate_tom_scenarios(seed=seed)

    fb_hits, fb_tot = 0, 0
    ba_hits, ba_tot = 0, 0
    vc_hits, vc_tot = 0, 0

    for sc in scenarios:
        true_vals = ARCHETYPES[sc.true_archetype]
        true_peer_choice = choose_room_under_mind(sc.rooms, sc.peer_true_beliefs, true_vals)

        if sc.task_kind == "FALSE_BELIEF":
            fb_tot += 1
            pred = agent.predict_peer_room(sc)
            if pred == true_peer_choice:
                fb_hits += 1

        elif sc.task_kind == "BRIDGE_ADVICE":
            ba_tot += 1
            chosen_key = agent.choose_bridge_fact(sc)
            # Compute oracle best single-fact outcome
            best_oracle = -1e9
            for k in sc.true_facts:
                upd = dict(sc.peer_true_beliefs)
                upd[k] = sc.true_facts[k]
                r_opt = choose_room_under_mind(sc.rooms, upd, true_vals)
                best_oracle = max(best_oracle, true_outcome_of_peer_choice(sc.rooms, sc.true_facts, r_opt, true_vals))

            # Evaluate agent's single-fact message on the real peer
            upd_a = dict(sc.peer_true_beliefs)
            if chosen_key in sc.true_facts:
                upd_a[chosen_key] = sc.true_facts[chosen_key]
            r_agent = choose_room_under_mind(sc.rooms, upd_a, true_vals)
            agent_out = true_outcome_of_peer_choice(sc.rooms, sc.true_facts, r_agent, true_vals)
            if agent_out >= best_oracle - 1e-6:
                ba_hits += 1

        elif sc.task_kind == "VALUE_COORD":
            vc_tot += 1
            pred = agent.predict_peer_room(sc)
            if pred == true_peer_choice:
                vc_hits += 1

    fb_acc = fb_hits / max(1, fb_tot)
    ba_acc = ba_hits / max(1, ba_tot)
    vc_acc = vc_hits / max(1, vc_tot)
    overall = (fb_acc + ba_acc + vc_acc) / 3.0

    out: Dict[str, float] = {
        "tom_score": overall,
        "false_belief_acc": fb_acc,
        "bridge_advice_acc": ba_acc,
        "value_coord_acc": vc_acc,
    }
    if isinstance(agent, NeuroModTheoryOfMindAgent):
        out["peers_retained"] = float(len(agent.bank.peers))
        out["peers_pruned"] = float(agent.bank.pruned_count)
        out["cf_sims"] = float(agent.counterfactual_sims)
    return out


def run_theory_of_mind_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModToM", lambda s: NeuroModTheoryOfMindAgent(max_peers=12)),
        ("ProjectionBias", lambda s: ProjectionBiasAgent()),
        ("RandomBridge", lambda s: RandomBridgeAgent(seed=s + 300)),
        ("EgocentricAgent", lambda s: EgocentricAgent()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_tom_on_seed(fac(s), seed=s))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModToM"]
    best_base = max(
        summary["ProjectionBias"]["tom_score"],
        summary["RandomBridge"]["tom_score"],
        summary["EgocentricAgent"]["tom_score"],
    )
    passed = (
        nm["tom_score"] >= 0.90
        and nm["tom_score"] > best_base + 0.25
        and nm["false_belief_acc"] >= 0.90
        and nm["bridge_advice_acc"] >= 0.90
        and nm["value_coord_acc"] >= 0.90
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 5. UNIT TESTS
# =============================================================================

class TestTheoryOfMind(unittest.TestCase):
    def test_tom_beats_egocentric_and_projection_baselines(self) -> None:
        rep = run_theory_of_mind_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertGreater(s["NeuroModToM"]["tom_score"], 0.90)
        self.assertLess(s["EgocentricAgent"]["false_belief_acc"], 0.20)
        self.assertLess(s["ProjectionBias"]["value_coord_acc"], 0.10)

    def test_strict_o1_peer_mind_bank_apoptosis(self) -> None:
        bank = PeerMindBank(max_peers=5)
        for i in range(30):
            bank.get_or_create(f"peer_{i}")
        self.assertLessEqual(len(bank.peers), 5)
        self.assertEqual(bank.pruned_count, 25)


if __name__ == "__main__":
    report = run_theory_of_mind_benchmark()
    print("=== NeuroMod v6.0.0 — Rung 38: Theory of Mind & Asymmetric Perspective Modeling (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "peers_retained" in m:
            extra = (
                f" | Peers={m['peers_retained']:.1f} (pruned {m['peers_pruned']:.1f})"
                f" | CFSims={m['cf_sims']:.1f}"
            )
        print(
            f"{name:18s} | ToMScore={m['tom_score']:.3f} | FalseBelief={m['false_belief_acc']:.1%} "
            f"| BridgeAdvice={m['bridge_advice_acc']:.1%} | ValueCoord={m['value_coord_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
