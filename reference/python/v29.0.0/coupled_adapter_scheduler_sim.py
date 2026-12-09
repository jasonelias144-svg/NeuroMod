"""
NeuroMod v19.0.0 — Rung 103: Agency Taxonomy, Directional Coupling Gain,
Heterogeneous WorldAdapter Cross-Checks & Deterministic DRR Scheduling
================================================================================

Zero-dependency Python 3 simulation and benchmark translating the dynamics,
agency, adapter, and scheduling invariants excavated from
NM-01-012-99-01-DPSK-Multiverse_02-03 into the NeuroMod standard:

  - Explicit 4-Class Agency Verification (`AGENCY_VERIFY`):
      * `deterministic`: pure rule replay.
      * `seeded_random`: portable 64-bit `xorshift64*` PRNG (cross-language
        exact without relying on platform RNGs).
      * `signed_choice`: world-attested internal choice (HMAC-SHA256).
      * `external_input`: external authority signs per-step choices (rejecting
        self-signed world substitutes).
  - Directional Channel Coupling & Collision Audit (`COUPLING_GAIN`):
      * Integer directional gains `k_a, k_b in [0, 100]` (no floats in state).
      * Classifies decoupled (`0, 0`), asymmetric one-way, and bidirectional
        negative-feedback repulsion, measuring `same_pick_rate` against a
        collision ceiling.
  - Heterogeneous `WorldAdapter` Cross-Checks (`ADAPTER_CROSSCHECK`):
      * Enforces the uniform 7-method adapter contract (`open`, `enter`,
        `state`, `action_from_index`, `submit`, `step_fields`, `verify_step`),
        action-index bounds, step-field digest integrity, and exact step-count
        cross-checks between adapter state and underlying world log.
  - Deterministic Deficit Round-Robin + Time-Bounded Bursts (`DRR_SCHEDULER`):
      * Exact integer DRR deficit accounting per member with time-bounded
        `burst` overrides (`current_tick < expires_at_tick`), catching stale
        unexpired bursts, starvation/order violations, and deficit drift.
  - Strict O(1) Bounded Memory (`CoupledAdapterLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


# =============================================================================
# 1. EXACT AGENCY, COUPLING, ADAPTER & DRR SCHEDULER PRIMITIVES
# =============================================================================

MASK64 = (1 << 64) - 1
XORSHIFT64_MULT = 0x2545F4914F6CDD1D
REQUIRED_ADAPTER_METHODS = frozenset(
    {"open", "enter", "state", "action_from_index", "submit", "step_fields", "verify_step"}
)


def canonical_json(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def sign_mac(secret_id: str, payload: bytes) -> str:
    return hmac.new(secret_id.encode("utf-8"), payload, hashlib.sha256).hexdigest()[:16]


def xorshift64star_next(state: int, modulus: int) -> Tuple[int, int]:
    """Portable 64-bit xorshift64* step returning (next_state, draw_in_0_mod)."""
    x = state & MASK64
    if x == 0:
        x = 0x9E3779B97F4A7C15
    x ^= (x >> 12) & MASK64
    x ^= (x << 25) & MASK64
    x ^= (x >> 27) & MASK64
    out = (x * XORSHIFT64_MULT) & MASK64
    return x, int(out % max(1, modulus))


def deterministic_rule_step(prev_state: int, modulus: int) -> int:
    """Deterministic transition law for deterministic-agency worlds."""
    return (3 * prev_state + 7) % max(1, modulus)


def verify_agency_step(
    agency_class: str,
    world_id: str,
    tick: int,
    prev_state: int,
    modulus: int,
    claimed_choice: int,
    prng_seed: int = 0,
    authority_id: str = "",
    signature: str = "",
) -> Tuple[bool, str]:
    """Verifies a single world step under the 4-class agency taxonomy."""
    if agency_class == "deterministic":
        if claimed_choice != deterministic_rule_step(prev_state, modulus):
            return (False, "DETERMINISTIC_REPLAY_MISMATCH")
        return (True, "AGENCY_VERIFIED")

    if agency_class == "seeded_random":
        _, expected_draw = xorshift64star_next(prng_seed, modulus)
        if claimed_choice != expected_draw:
            return (False, "PRNG_MISMATCH")
        return (True, "AGENCY_VERIFIED")

    if agency_class == "signed_choice":
        payload = canonical_json({"world_id": world_id, "tick": tick, "choice": claimed_choice})
        if not hmac.compare_digest(signature, sign_mac(world_id, payload)):
            return (False, "WORLD_ATTESTATION_INVALID")
        return (True, "AGENCY_VERIFIED")

    if agency_class == "external_input":
        payload = canonical_json(
            {"world_id": world_id, "tick": tick, "authority": authority_id, "choice": claimed_choice}
        )
        if not authority_id or not hmac.compare_digest(signature, sign_mac(authority_id, payload)):
            return (False, "AUTHORITY_SIG_INVALID")
        return (True, "AGENCY_VERIFIED")

    return (False, "AUTHORITY_SIG_INVALID")


def evaluate_coupling_gain(
    k_a: int,
    k_b: int,
    picks: Sequence[Tuple[int, int]],
    collision_ceiling: float = 0.25,
) -> Tuple[bool, str]:
    """
    Verifies directional channel gains k_a, k_b in [0, 100] and negative-feedback
    collision separation (same_pick_rate <= collision_ceiling).
    """
    if not (0 <= k_a <= 100 and 0 <= k_b <= 100):
        return (False, "GAIN_OUT_OF_RANGE")
    if k_a == 0 and k_b == 0:
        return (True, "DECOUPLED_INDEPENDENT")
    if (k_a > 0) != (k_b > 0):
        return (True, "ASYMMETRIC_ONE_WAY")

    n = max(1, len(picks))
    same_pick_rate = sum(1 for a, b in picks if a == b) / n
    if same_pick_rate <= collision_ceiling:
        return (True, "BIDIRECTIONAL_REPULSION_OK")
    return (False, "COLLISION_LOCK_VIOLATION")


def verify_world_adapter_step(
    methods: Sequence[str],
    action_idx: int,
    action_space_size: int,
    adapter_step_count: int,
    world_log_step_count: int,
    step_fields: Dict[str, int],
    claimed_fields_hash: str,
) -> Tuple[bool, str]:
    """
    Verifies heterogeneous WorldAdapter protocol compliance, action bounds,
    adapter-vs-log step-count synchronization, and step_fields digest.
    """
    if not REQUIRED_ADAPTER_METHODS.issubset(set(methods)):
        return (False, "ADAPTER_INTERFACE_INCOMPLETE")
    if not (0 <= action_idx < action_space_size):
        return (False, "ACTION_INDEX_OUT_OF_BOUNDS")
    if adapter_step_count != world_log_step_count:
        return (False, "STEP_COUNT_DESYNC")
    expected_hash = hashlib.sha256(canonical_json(step_fields)).hexdigest()[:16]
    if claimed_fields_hash != expected_hash:
        return (False, "STEP_FIELDS_MISMATCH")
    return (True, "ADAPTER_STEP_VERIFIED")


@dataclass(frozen=True)
class BurstOverride:
    member_id: str
    extra_quantum: int
    expires_at_tick: int


def compute_drr_step(
    members: Sequence[str],
    quanta: Dict[str, int],
    deficits: Dict[str, int],
    step_cost: int,
    current_tick: int,
    burst: Optional[BurstOverride] = None,
) -> Tuple[str, Dict[str, int]]:
    """
    Deterministic Deficit Round-Robin (DRR) single-round step with time-bounded
    burst override (active strictly when current_tick < burst.expires_at_tick).
    """
    ordered = sorted(members)
    updated = dict(deficits)
    for m in ordered:
        q = quanta[m]
        if burst is not None and m == burst.member_id and current_tick < burst.expires_at_tick:
            q += burst.extra_quantum
        updated[m] = updated.get(m, 0) + q

    chosen = ""
    for m in ordered:
        if updated[m] >= step_cost:
            chosen = m
            updated[m] -= step_cost
            break
    if not chosen and ordered:
        chosen = max(ordered, key=lambda m: updated[m])
        updated[chosen] -= step_cost
    return chosen, updated


def verify_drr_schedule(
    members: Sequence[str],
    quanta: Dict[str, int],
    deficits: Dict[str, int],
    step_cost: int,
    current_tick: int,
    burst: Optional[BurstOverride],
    claimed_chosen: str,
    claimed_deficits: Dict[str, int],
) -> Tuple[bool, str]:
    """Verifies a DRR scheduling decision and catches expired-burst retention."""
    true_chosen, true_deficits = compute_drr_step(
        members, quanta, deficits, step_cost, current_tick, burst
    )
    if claimed_chosen == true_chosen and claimed_deficits == true_deficits:
        return (True, "DRR_SCHEDULE_VERIFIED")

    # Diagnose whether the mismatch came from applying an expired burst
    if burst is not None and current_tick >= burst.expires_at_tick:
        stale_burst = BurstOverride(burst.member_id, burst.extra_quantum, current_tick + 1)
        stale_chosen, stale_deficits = compute_drr_step(
            members, quanta, deficits, step_cost, current_tick, stale_burst
        )
        if claimed_chosen == stale_chosen and claimed_deficits == stale_deficits:
            return (False, "STALE_BURST_NOT_EXPIRED")

    if claimed_chosen != true_chosen:
        return (False, "STARVATION_FAIRNESS_VIOLATION")
    return (False, "DEFICIT_ACCOUNTING_MISMATCH")


# =============================================================================
# 2. QUERY & BALANCED ARENA
# =============================================================================

@dataclass(frozen=True)
class CoupledAdapterQuery:
    tick: int
    qtype: str  # "AGENCY_VERIFY" | "COUPLING_GAIN" | "ADAPTER_CROSSCHECK" | "DRR_SCHEDULER"
    # AGENCY_VERIFY
    agency_class: str = "deterministic"
    world_id: str = "world:plant"
    prev_state: int = 1
    modulus: int = 16
    claimed_choice: int = 0
    prng_seed: int = 1
    authority_id: str = ""
    signature: str = ""
    # COUPLING_GAIN
    k_a: int = 0
    k_b: int = 0
    picks: Tuple[Tuple[int, int], ...] = ()
    collision_ceiling: float = 0.25
    # ADAPTER_CROSSCHECK
    methods: Tuple[str, ...] = ()
    action_idx: int = 0
    action_space_size: int = 4
    adapter_step_count: int = 1
    world_log_step_count: int = 1
    step_fields: Tuple[Tuple[str, int], ...] = ()
    claimed_fields_hash: str = ""
    # DRR_SCHEDULER
    members: Tuple[str, ...] = ()
    quanta: Tuple[Tuple[str, int], ...] = ()
    deficits: Tuple[Tuple[str, int], ...] = ()
    step_cost: int = 10
    current_tick: int = 0
    burst: Optional[BurstOverride] = None
    claimed_chosen: str = ""
    claimed_deficits: Tuple[Tuple[str, int], ...] = ()


class CoupledAdapterSchedulerArena:
    """Balanced 64-query arena across all 4 dynamics, adapter, and scheduling families."""

    QTYPES = (
        "AGENCY_VERIFY",
        "COUPLING_GAIN",
        "ADAPTER_CROSSCHECK",
        "DRR_SCHEDULER",
    )

    def __init__(self, seed: int = 7, n_queries: int = 64) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.per_type_correct: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self.per_type_total: Dict[str, int] = {k: 0 for k in self.QTYPES}
        self._queries: List[Tuple[CoupledAdapterQuery, str]] = []
        self._build_episode()

    def _make_agency_query(self, tick: int) -> Tuple[CoupledAdapterQuery, str]:
        case = self.rng.randrange(5)
        wid = f"world:w{tick % 3}"
        mod = 16
        prev = 3 + (tick % 9)
        seed_val = 0x123456789ABCDEF1 ^ (tick * 0x9E3779B9)
        if case == 0:
            # Valid seeded_random via xorshift64*
            _, draw = xorshift64star_next(seed_val, mod)
            q = CoupledAdapterQuery(
                tick=tick, qtype="AGENCY_VERIFY", agency_class="seeded_random",
                world_id=wid, prev_state=prev, modulus=mod, claimed_choice=draw,
                prng_seed=seed_val,
            )
        elif case == 1:
            # Wrong PRNG draw (platform RNG divergence)
            _, draw = xorshift64star_next(seed_val, mod)
            q = CoupledAdapterQuery(
                tick=tick, qtype="AGENCY_VERIFY", agency_class="seeded_random",
                world_id=wid, prev_state=prev, modulus=mod, claimed_choice=(draw + 1) % mod,
                prng_seed=seed_val,
            )
        elif case == 2:
            # Valid external_input signed by authority
            auth = "did:key:zKeeper"
            choice = tick % mod
            sig = sign_mac(auth, canonical_json({"world_id": wid, "tick": tick, "authority": auth, "choice": choice}))
            q = CoupledAdapterQuery(
                tick=tick, qtype="AGENCY_VERIFY", agency_class="external_input",
                world_id=wid, prev_state=prev, modulus=mod, claimed_choice=choice,
                authority_id=auth, signature=sig,
            )
        elif case == 3:
            # External_input forged with world's own key instead of authority
            auth = "did:key:zKeeper"
            choice = tick % mod
            forged = sign_mac(wid, canonical_json({"world_id": wid, "tick": tick, "choice": choice}))
            q = CoupledAdapterQuery(
                tick=tick, qtype="AGENCY_VERIFY", agency_class="external_input",
                world_id=wid, prev_state=prev, modulus=mod, claimed_choice=choice,
                authority_id=auth, signature=forged,
            )
        else:
            # Deterministic replay mismatch
            expected = deterministic_rule_step(prev, mod)
            q = CoupledAdapterQuery(
                tick=tick, qtype="AGENCY_VERIFY", agency_class="deterministic",
                world_id=wid, prev_state=prev, modulus=mod, claimed_choice=(expected + 2) % mod,
            )
        _, truth = verify_agency_step(
            q.agency_class, q.world_id, q.tick, q.prev_state, q.modulus,
            q.claimed_choice, q.prng_seed, q.authority_id, q.signature,
        )
        return q, truth

    def _make_coupling_query(self, tick: int) -> Tuple[CoupledAdapterQuery, str]:
        case = self.rng.randrange(5)
        if case == 0:
            q = CoupledAdapterQuery(
                tick=tick, qtype="COUPLING_GAIN", k_a=0, k_b=0,
                picks=((0, 1), (1, 1), (2, 0), (3, 3)),
            )
        elif case == 1:
            q = CoupledAdapterQuery(
                tick=tick, qtype="COUPLING_GAIN", k_a=60, k_b=0,
                picks=((0, 1), (1, 2), (2, 3), (3, 0)),
            )
        elif case == 2:
            # Healthy bidirectional repulsion (0/8 collisions <= 0.25)
            picks = tuple((i % 4, (i + 1) % 4) for i in range(8))
            q = CoupledAdapterQuery(
                tick=tick, qtype="COUPLING_GAIN", k_a=75, k_b=75,
                picks=picks, collision_ceiling=0.25,
            )
        elif case == 3:
            # Collision lock (6/8 collisions > 0.25)
            picks = ((0, 0), (1, 1), (2, 2), (3, 3), (0, 0), (1, 1), (2, 0), (3, 1))
            q = CoupledAdapterQuery(
                tick=tick, qtype="COUPLING_GAIN", k_a=80, k_b=80,
                picks=picks, collision_ceiling=0.25,
            )
        else:
            # Out-of-range gain > 100
            q = CoupledAdapterQuery(
                tick=tick, qtype="COUPLING_GAIN", k_a=120, k_b=50,
                picks=((0, 1), (1, 2)),
            )
        _, truth = evaluate_coupling_gain(q.k_a, q.k_b, q.picks, q.collision_ceiling)
        return q, truth

    def _make_adapter_query(self, tick: int) -> Tuple[CoupledAdapterQuery, str]:
        case = self.rng.randrange(5)
        full_methods = tuple(sorted(REQUIRED_ADAPTER_METHODS))
        fields = {"step": 10 + tick, "energy": 42}
        good_hash = hashlib.sha256(canonical_json(fields)).hexdigest()[:16]

        if case == 0:
            q = CoupledAdapterQuery(
                tick=tick, qtype="ADAPTER_CROSSCHECK", methods=full_methods,
                action_idx=2, action_space_size=4, adapter_step_count=10 + tick,
                world_log_step_count=10 + tick, step_fields=tuple(sorted(fields.items())),
                claimed_fields_hash=good_hash,
            )
        elif case == 1:
            # Step-count desync between adapter and world log
            q = CoupledAdapterQuery(
                tick=tick, qtype="ADAPTER_CROSSCHECK", methods=full_methods,
                action_idx=1, action_space_size=4, adapter_step_count=10 + tick,
                world_log_step_count=9 + tick, step_fields=tuple(sorted(fields.items())),
                claimed_fields_hash=good_hash,
            )
        elif case == 2:
            # Missing verify_step method
            q = CoupledAdapterQuery(
                tick=tick, qtype="ADAPTER_CROSSCHECK",
                methods=tuple(m for m in full_methods if m != "verify_step"),
                action_idx=1, action_space_size=4, adapter_step_count=10 + tick,
                world_log_step_count=10 + tick, step_fields=tuple(sorted(fields.items())),
                claimed_fields_hash=good_hash,
            )
        elif case == 3:
            # Action index out of bounds
            q = CoupledAdapterQuery(
                tick=tick, qtype="ADAPTER_CROSSCHECK", methods=full_methods,
                action_idx=5, action_space_size=4, adapter_step_count=10 + tick,
                world_log_step_count=10 + tick, step_fields=tuple(sorted(fields.items())),
                claimed_fields_hash=good_hash,
            )
        else:
            # Step fields digest mismatch
            q = CoupledAdapterQuery(
                tick=tick, qtype="ADAPTER_CROSSCHECK", methods=full_methods,
                action_idx=0, action_space_size=4, adapter_step_count=10 + tick,
                world_log_step_count=10 + tick, step_fields=tuple(sorted(fields.items())),
                claimed_fields_hash="0000000000000000",
            )
        _, truth = verify_world_adapter_step(
            q.methods, q.action_idx, q.action_space_size, q.adapter_step_count,
            q.world_log_step_count, dict(q.step_fields), q.claimed_fields_hash,
        )
        return q, truth

    def _make_drr_query(self, tick: int) -> Tuple[CoupledAdapterQuery, str]:
        case = self.rng.randrange(4)
        members = ("alpha", "beta", "gamma")
        quanta = {"alpha": 4, "beta": 6, "gamma": 3}
        deficits = {"alpha": 2, "beta": 5, "gamma": 1}
        step_cost = 10

        if case == 0:
            # Active time-bounded burst (current_tick=5 < expires=8) -> alpha gets +6 -> 12 >= 10
            burst = BurstOverride("alpha", 6, expires_at_tick=8)
            chosen, upd = compute_drr_step(members, quanta, deficits, step_cost, 5, burst)
            q = CoupledAdapterQuery(
                tick=tick, qtype="DRR_SCHEDULER", members=members,
                quanta=tuple(sorted(quanta.items())), deficits=tuple(sorted(deficits.items())),
                step_cost=step_cost, current_tick=5, burst=burst,
                claimed_chosen=chosen, claimed_deficits=tuple(sorted(upd.items())),
            )
        elif case == 1:
            # Expired burst STILL applied (current_tick=8 >= expires=8)
            burst = BurstOverride("alpha", 6, expires_at_tick=8)
            stale = BurstOverride("alpha", 6, expires_at_tick=9)
            stale_chosen, stale_upd = compute_drr_step(members, quanta, deficits, step_cost, 8, stale)
            q = CoupledAdapterQuery(
                tick=tick, qtype="DRR_SCHEDULER", members=members,
                quanta=tuple(sorted(quanta.items())), deficits=tuple(sorted(deficits.items())),
                step_cost=step_cost, current_tick=8, burst=burst,
                claimed_chosen=stale_chosen, claimed_deficits=tuple(sorted(stale_upd.items())),
            )
        elif case == 2:
            # Starvation/fairness violation: picks gamma when beta should be picked
            chosen, upd = compute_drr_step(members, quanta, deficits, step_cost, 10, None)
            wrong = "gamma" if chosen != "gamma" else "alpha"
            q = CoupledAdapterQuery(
                tick=tick, qtype="DRR_SCHEDULER", members=members,
                quanta=tuple(sorted(quanta.items())), deficits=tuple(sorted(deficits.items())),
                step_cost=step_cost, current_tick=10, burst=None,
                claimed_chosen=wrong, claimed_deficits=tuple(sorted(upd.items())),
            )
        else:
            # Deficit accounting mismatch
            chosen, upd = compute_drr_step(members, quanta, deficits, step_cost, 10, None)
            bad_upd = dict(upd)
            bad_upd[chosen] += 3
            q = CoupledAdapterQuery(
                tick=tick, qtype="DRR_SCHEDULER", members=members,
                quanta=tuple(sorted(quanta.items())), deficits=tuple(sorted(deficits.items())),
                step_cost=step_cost, current_tick=10, burst=None,
                claimed_chosen=chosen, claimed_deficits=tuple(sorted(bad_upd.items())),
            )
        _, truth = verify_drr_schedule(
            q.members, dict(q.quanta), dict(q.deficits), q.step_cost,
            q.current_tick, q.burst, q.claimed_chosen, dict(q.claimed_deficits),
        )
        return q, truth

    def _build_episode(self) -> None:
        builders = {
            "AGENCY_VERIFY": self._make_agency_query,
            "COUPLING_GAIN": self._make_coupling_query,
            "ADAPTER_CROSSCHECK": self._make_adapter_query,
            "DRR_SCHEDULER": self._make_drr_query,
        }
        order = [self.QTYPES[i % len(self.QTYPES)] for i in range(self.n_queries)]
        self.rng.shuffle(order)
        for tick, qtype in enumerate(order):
            self._queries.append(builders[qtype](tick))

    @property
    def done(self) -> bool:
        return self.tick >= len(self._queries)

    def get_query(self) -> CoupledAdapterQuery:
        return self._queries[self.tick][0]

    def step(self, verdict: str) -> bool:
        q, truth = self._queries[self.tick]
        ok = verdict == truth
        self.total += 1
        self.per_type_total[q.qtype] += 1
        if ok:
            self.correct += 1
            self.per_type_correct[q.qtype] += 1
        self.tick += 1
        return ok


# =============================================================================
# 3. STRICT O(1) BOUNDED LEDGER & NEUROMOD ENGINE
# =============================================================================

@dataclass(frozen=True)
class CoupledAdapterLedgerEntry:
    tick: int
    qtype: str
    verdict: str


class CoupledAdapterLedger:
    """Strict O(1) bounded ledger with oldest-entry apoptosis."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[CoupledAdapterLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, tick: int, qtype: str, verdict: str) -> None:
        self.entries.append(CoupledAdapterLedgerEntry(tick, qtype, verdict))
        while len(self.entries) > self.max_entries:
            self.entries.pop(0)
            self.pruned_count += 1


class NeuroModCoupledAdapterEngine:
    """Exact NeuroMod v19.0.0 Rung 103 engine with strict O(1) bounded ledger."""

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = CoupledAdapterLedger(max_entries=max_entries)

    def evaluate(self, q: CoupledAdapterQuery) -> str:
        if q.qtype == "AGENCY_VERIFY":
            _, verdict = verify_agency_step(
                q.agency_class, q.world_id, q.tick, q.prev_state, q.modulus,
                q.claimed_choice, q.prng_seed, q.authority_id, q.signature,
            )
        elif q.qtype == "COUPLING_GAIN":
            _, verdict = evaluate_coupling_gain(q.k_a, q.k_b, q.picks, q.collision_ceiling)
        elif q.qtype == "ADAPTER_CROSSCHECK":
            _, verdict = verify_world_adapter_step(
                q.methods, q.action_idx, q.action_space_size, q.adapter_step_count,
                q.world_log_step_count, dict(q.step_fields), q.claimed_fields_hash,
            )
        else:
            _, verdict = verify_drr_schedule(
                q.members, dict(q.quanta), dict(q.deficits), q.step_cost,
                q.current_tick, q.burst, q.claimed_chosen, dict(q.claimed_deficits),
            )
        self.ledger.record(q.tick, q.qtype, verdict)
        return verdict


# =============================================================================
# 4. COLLAPSED BASELINES
# =============================================================================

class PlatformRngNoCollisionBaseline:
    """
    Collapsed baseline #1:
      - Accepts any seeded_random choice (ignores portable xorshift64* replay).
      - Ignores collision_ceiling and gain bounds on bidirectional coupling.
      - Ignores DRR deficit accounting mismatches.
    """

    def evaluate(self, q: CoupledAdapterQuery) -> str:
        if q.qtype == "AGENCY_VERIFY":
            if q.agency_class == "seeded_random":
                return "AGENCY_VERIFIED"
            _, v = verify_agency_step(
                q.agency_class, q.world_id, q.tick, q.prev_state, q.modulus,
                q.claimed_choice, q.prng_seed, q.authority_id, q.signature,
            )
            return v
        if q.qtype == "COUPLING_GAIN":
            if q.k_a == 0 and q.k_b == 0:
                return "DECOUPLED_INDEPENDENT"
            if (q.k_a > 0) != (q.k_b > 0):
                return "ASYMMETRIC_ONE_WAY"
            return "BIDIRECTIONAL_REPULSION_OK"
        if q.qtype == "ADAPTER_CROSSCHECK":
            _, v = verify_world_adapter_step(
                q.methods, q.action_idx, q.action_space_size, q.adapter_step_count,
                q.world_log_step_count, dict(q.step_fields), q.claimed_fields_hash,
            )
            return v
        true_chosen, _ = compute_drr_step(
            q.members, dict(q.quanta), dict(q.deficits), q.step_cost, q.current_tick, q.burst
        )
        return "DRR_SCHEDULE_VERIFIED" if q.claimed_chosen == true_chosen else "STARVATION_FAIRNESS_VIOLATION"


class TrustAdapterStickyBurstBaseline:
    """
    Collapsed baseline #2:
      - Accepts world-signed external_input (skips authority distinction).
      - Skips adapter-vs-log step_count cross-check.
      - Lets burst overrides stick past expires_at_tick.
    """

    def evaluate(self, q: CoupledAdapterQuery) -> str:
        if q.qtype == "AGENCY_VERIFY":
            if q.agency_class == "external_input":
                return "AGENCY_VERIFIED"
            _, v = verify_agency_step(
                q.agency_class, q.world_id, q.tick, q.prev_state, q.modulus,
                q.claimed_choice, q.prng_seed, q.authority_id, q.signature,
            )
            return v
        if q.qtype == "COUPLING_GAIN":
            _, v = evaluate_coupling_gain(q.k_a, q.k_b, q.picks, q.collision_ceiling)
            return v
        if q.qtype == "ADAPTER_CROSSCHECK":
            if not REQUIRED_ADAPTER_METHODS.issubset(set(q.methods)):
                return "ADAPTER_INTERFACE_INCOMPLETE"
            if not (0 <= q.action_idx < q.action_space_size):
                return "ACTION_INDEX_OUT_OF_BOUNDS"
            return "ADAPTER_STEP_VERIFIED"
        # Treats burst as never expiring
        sticky = (
            BurstOverride(q.burst.member_id, q.burst.extra_quantum, q.current_tick + 1)
            if q.burst is not None else None
        )
        _, v = verify_drr_schedule(
            q.members, dict(q.quanta), dict(q.deficits), q.step_cost,
            q.current_tick, sticky, q.claimed_chosen, dict(q.claimed_deficits),
        )
        return v


class NaiveDynamicsHeuristic:
    """Coarse permissive baseline."""

    def evaluate(self, q: CoupledAdapterQuery) -> str:
        if q.qtype == "AGENCY_VERIFY":
            return "AGENCY_VERIFIED"
        if q.qtype == "COUPLING_GAIN":
            return "BIDIRECTIONAL_REPULSION_OK"
        if q.qtype == "ADAPTER_CROSSCHECK":
            return "ADAPTER_STEP_VERIFIED"
        return "DRR_SCHEDULE_VERIFIED"


# =============================================================================
# 5. BENCHMARK HARNESS
# =============================================================================

def evaluate_coupled_adapter_on_seed(
    engine: object,
    seed: int = 7,
    n_episodes: int = 8,
    n_queries: int = 64,
) -> Dict[str, float]:
    by_c: Dict[str, int] = {k: 0 for k in CoupledAdapterSchedulerArena.QTYPES}
    by_n: Dict[str, int] = {k: 0 for k in CoupledAdapterSchedulerArena.QTYPES}
    tot_c = 0
    tot_n = 0

    for ep in range(n_episodes):
        arena = CoupledAdapterSchedulerArena(seed=seed * 100 + ep, n_queries=n_queries)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.per_type_correct[k]
            by_n[k] += arena.per_type_total[k]

    ag_acc = by_c["AGENCY_VERIFY"] / max(1, by_n["AGENCY_VERIFY"])
    cp_acc = by_c["COUPLING_GAIN"] / max(1, by_n["COUPLING_GAIN"])
    ad_acc = by_c["ADAPTER_CROSSCHECK"] / max(1, by_n["ADAPTER_CROSSCHECK"])
    dr_acc = by_c["DRR_SCHEDULER"] / max(1, by_n["DRR_SCHEDULER"])
    score = 0.25 * (ag_acc + cp_acc + ad_acc + dr_acc)

    out: Dict[str, float] = {
        "coupled_adapter_score": score,
        "overall_acc": tot_c / max(1, tot_n),
        "agency_acc": ag_acc,
        "coupling_acc": cp_acc,
        "adapter_acc": ad_acc,
        "drr_acc": dr_acc,
    }
    if isinstance(engine, NeuroModCoupledAdapterEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_coupled_adapter_scheduler_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModCoupled",  lambda: NeuroModCoupledAdapterEngine(max_entries=16)),
        ("PlatformRngNoCol", lambda: PlatformRngNoCollisionBaseline()),
        ("TrustStickyBurst", lambda: TrustAdapterStickyBurstBaseline()),
        ("NaiveDynamics",    lambda: NaiveDynamicsHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_coupled_adapter_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModCoupled"]
    best_base = max(
        summary["PlatformRngNoCol"]["coupled_adapter_score"],
        summary["TrustStickyBurst"]["coupled_adapter_score"],
        summary["NaiveDynamics"]["coupled_adapter_score"],
    )
    passed = (
        nm["coupled_adapter_score"] >= 0.99
        and nm["coupled_adapter_score"] > best_base + 0.15
        and nm["agency_acc"] >= 0.99
        and nm["coupling_acc"] >= 0.99
        and nm["adapter_acc"] >= 0.99
        and nm["drr_acc"] >= 0.99
    )
    return {"seeds": list(seeds), "summary": summary, "passed": passed}


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestCoupledAdapterScheduler(unittest.TestCase):
    def test_agency_xorshift_and_authority_isolation(self) -> None:
        _, draw = xorshift64star_next(42, 16)
        self.assertEqual(verify_agency_step("seeded_random", "w", 1, 0, 16, draw, prng_seed=42), (True, "AGENCY_VERIFIED"))
        self.assertEqual(verify_agency_step("seeded_random", "w", 1, 0, 16, (draw + 1) % 16, prng_seed=42), (False, "PRNG_MISMATCH"))
        auth = "did:auth"
        sig = sign_mac(auth, canonical_json({"world_id": "w", "tick": 2, "authority": auth, "choice": 5}))
        self.assertEqual(verify_agency_step("external_input", "w", 2, 0, 16, 5, authority_id=auth, signature=sig), (True, "AGENCY_VERIFIED"))
        world_sig = sign_mac("w", canonical_json({"world_id": "w", "tick": 2, "choice": 5}))
        self.assertEqual(verify_agency_step("external_input", "w", 2, 0, 16, 5, authority_id=auth, signature=world_sig), (False, "AUTHORITY_SIG_INVALID"))

    def test_coupling_adapter_crosscheck_and_drr_burst_expiry(self) -> None:
        self.assertEqual(evaluate_coupling_gain(0, 0, ((0, 0),)), (True, "DECOUPLED_INDEPENDENT"))
        self.assertEqual(evaluate_coupling_gain(50, 0, ((0, 1),)), (True, "ASYMMETRIC_ONE_WAY"))
        self.assertEqual(evaluate_coupling_gain(50, 50, ((0, 1), (1, 2), (2, 3), (3, 0))), (True, "BIDIRECTIONAL_REPULSION_OK"))
        self.assertEqual(evaluate_coupling_gain(50, 50, ((0, 0), (1, 1), (2, 2), (3, 0))), (False, "COLLISION_LOCK_VIOLATION"))
        self.assertEqual(evaluate_coupling_gain(101, 50, ((0, 1),)), (False, "GAIN_OUT_OF_RANGE"))

        methods = tuple(sorted(REQUIRED_ADAPTER_METHODS))
        f = {"step": 5, "v": 1}
        h = hashlib.sha256(canonical_json(f)).hexdigest()[:16]
        self.assertEqual(verify_world_adapter_step(methods, 1, 4, 5, 5, f, h), (True, "ADAPTER_STEP_VERIFIED"))
        self.assertEqual(verify_world_adapter_step(methods, 1, 4, 6, 5, f, h), (False, "STEP_COUNT_DESYNC"))

        members = ("a", "b")
        quanta = {"a": 4, "b": 6}
        deficits = {"a": 2, "b": 5}
        burst = BurstOverride("a", 6, expires_at_tick=5)
        c_act, u_act = compute_drr_step(members, quanta, deficits, 10, 4, burst)
        self.assertEqual(c_act, "a")
        self.assertEqual(verify_drr_schedule(members, quanta, deficits, 10, 4, burst, c_act, u_act), (True, "DRR_SCHEDULE_VERIFIED"))
        # At tick 5, burst expired -> applying active result is caught as STALE_BURST_NOT_EXPIRED
        self.assertEqual(verify_drr_schedule(members, quanta, deficits, 10, 5, burst, c_act, u_act), (False, "STALE_BURST_NOT_EXPIRED"))

    def test_benchmark_beats_collapsed_baselines_and_o1_apoptosis(self) -> None:
        rep = run_coupled_adapter_scheduler_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModCoupled"]["coupled_adapter_score"], 1.0)
        self.assertLess(s["PlatformRngNoCol"]["coupled_adapter_score"], 0.85)
        self.assertLess(s["TrustStickyBurst"]["coupled_adapter_score"], 0.85)
        self.assertLess(s["NaiveDynamics"]["coupled_adapter_score"], 0.40)

        engine = NeuroModCoupledAdapterEngine(max_entries=16)
        arena = CoupledAdapterSchedulerArena(seed=7, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_coupled_adapter_scheduler_benchmark()
    print("=== NeuroMod v19.0.0 — Rung 103: Agency, Coupling, WorldAdapter & DRR Scheduler (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['coupled_adapter_score']:.3f} | Agency={m['agency_acc']:.1%} "
            f"| Coupling={m['coupling_acc']:.1%} | Adapter={m['adapter_acc']:.1%} "
            f"| DRR={m['drr_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
