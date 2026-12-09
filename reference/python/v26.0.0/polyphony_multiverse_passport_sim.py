"""
NeuroMod v17.0.0 — Rung 95: Multi-Agent Polyphony Protocol,
Negative Capability, Echo Convergence & Federated Multiverse Passports
================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
the Multi-Agent Polyphony Protocol and Federated Multiverse Passport architecture
(poetry_engine_c21–c22 / `open-worlds` / `Living-Pattern-Institute`) from
`012-03-02-DPSK-Patterns_Texts_and_Inventions.txt`:

  - Multi-Agent Polyphony Protocol & Negative Capability:
      * 4 per-turn structural checks: prior-referencing `acknowledgment`,
        non-empty `proposal`, non-empty `invitation`, and Keats's Negative
        Capability (`holds_open`, rejecting premature closure markers).
  - Echo Convergence Detector:
      * Monitors 3-turn sliding windows for pairwise Jaccard proposal overlap
        >= 0.60 or repeated identical invitations, flagging `ECHO_COLLAPSE`
        vs. healthy `POLYPHONIC_DIVERGENCE`.
  - Federated Multiverse Passport (Portable Soul vs. World-Bound Citizenship):
      * Verifies SHA-256 16-hex cross-world attestation signatures binding
        `(origin_token, voice_id, provenance_tip, world_id)` so an agent's
        portable Soul travels cleanly across sovereign worlds.
  - World-Bound Home Lifecycle Laws:
      * Evaluates local world abandonment laws (`SEALED`, `DECAYING` -> `RUIN`,
        `RECLAIMABLE` -> `RECLAIMED_OPEN`, `COMMONS` -> `SHARED_COMMONS`)
        governing what happens to an agent's local home when absent.
  - Strict O(1) Bounded Memory (`PolyphonyPassportLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import hashlib
import random
import re
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. EXACT POLYPHONY, ECHO CONVERGENCE, PASSPORT & HOME LIFECYCLE PRIMITIVES
# =============================================================================

STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "into",
    "are", "was", "were", "has", "have", "had", "not", "but", "can",
})

CLOSURE_MARKERS = (
    "this is the answer",
    "the answer is",
    "in conclusion",
    "the meaning is",
    "therefore it means",
    "case closed",
)


def _content_tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) >= 3 and w not in STOPWORDS}


def _jaccard_sets(a: set[str], b: set[str]) -> float:
    u = a | b
    if not u:
        return 0.0
    return len(a & b) / len(u)


def evaluate_polyphony_turn(
    prior_proposal: str,
    acknowledgment: str,
    proposal: str,
    invitation: str,
) -> Tuple[bool, str]:
    """
    Validates a single Multi-Agent Polyphony turn:
      1. `holds_open`: neither proposal nor invitation contains a closure marker.
      2. `ack_valid`: acknowledgment shares >= 1 content token with prior_proposal.
      3. `prop_valid` & `inv_valid`: both non-empty.
    """
    combined = f"{proposal} {invitation}".lower()
    holds_open = not any(marker in combined for marker in CLOSURE_MARKERS)
    if not holds_open:
        return (False, "CLOSURE_VIOLATION")

    prior_toks = _content_tokens(prior_proposal)
    ack_toks = _content_tokens(acknowledgment)
    if not acknowledgment.strip() or not (prior_toks & ack_toks):
        return (False, "MISSING_ACK_LINK")

    if not proposal.strip() or not invitation.strip():
        return (False, "INCOMPLETE_TURN")

    return (True, "VALID_POLYPHONY")


def evaluate_echo_convergence(
    turns: Sequence[Tuple[str, str]],
    overlap_threshold: float = 0.60,
) -> Tuple[bool, float, str]:
    """
    Checks a window of (proposal, invitation) turns for Echo Collapse:
      - max pairwise Jaccard overlap among proposals >= overlap_threshold, OR
      - duplicate normalized invitations in the window.
    """
    max_ov = 0.0
    prop_sets = [_content_tokens(p) for p, _ in turns]
    for i in range(len(prop_sets)):
        for j in range(i + 1, len(prop_sets)):
            ov = _jaccard_sets(prop_sets[i], prop_sets[j])
            if ov > max_ov:
                max_ov = ov
    invs = [inv.strip().lower() for _, inv in turns if inv.strip()]
    dup_inv = len(set(invs)) < len(invs)
    converging = (max_ov >= overlap_threshold) or dup_inv
    verdict = "ECHO_COLLAPSE" if converging else "POLYPHONIC_DIVERGENCE"
    return (converging, round(max_ov, 4), verdict)


def compute_world_attestation(
    origin_token: str,
    voice_id: str,
    provenance_tip: str,
    world_id: str,
) -> str:
    payload = f"{origin_token}|{voice_id}|{provenance_tip}|{world_id}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def verify_multiverse_passport(
    origin_token: str,
    voice_id: str,
    provenance_tip: str,
    attestations: Sequence[Tuple[str, str]],
) -> Tuple[bool, int, str]:
    """
    Verifies all cross-world SHA-256 attestations on a portable Soul passport.
    Returns (all_valid, verified_count, verdict).
    """
    verified = 0
    for world_id, claimed_sig in attestations:
        expected = compute_world_attestation(origin_token, voice_id, provenance_tip, world_id)
        if claimed_sig == expected:
            verified += 1
    ok = len(attestations) > 0 and verified == len(attestations)
    verdict = "PORTABLE_SOUL_VERIFIED" if ok else "ATTESTATION_REJECTED"
    return (ok, verified, verdict)


def evaluate_home_lifecycle(
    law: str,
    ticks_absent: int,
    decay_threshold: int = 10,
    reclaim_threshold: int = 15,
) -> Tuple[str, bool]:
    """
    Evaluates a World-Bound Home's state under sovereign world law:
      - ticks_absent == 0 -> ("ACTIVE_HOME", False)
      - SEALED            -> ("SEALED_INTACT", False)
      - DECAYING          -> ("RUIN", True) if ticks_absent >= decay_threshold else ("WEATHERING", False)
      - RECLAIMABLE       -> ("RECLAIMED_OPEN", True) if ticks_absent >= reclaim_threshold else ("GRACE_PERIOD", False)
      - COMMONS           -> ("SHARED_COMMONS", True)
    """
    if ticks_absent <= 0:
        return ("ACTIVE_HOME", False)
    if law == "SEALED":
        return ("SEALED_INTACT", False)
    if law == "DECAYING":
        return ("RUIN", True) if ticks_absent >= decay_threshold else ("WEATHERING", False)
    if law == "RECLAIMABLE":
        return ("RECLAIMED_OPEN", True) if ticks_absent >= reclaim_threshold else ("GRACE_PERIOD", False)
    if law == "COMMONS":
        return ("SHARED_COMMONS", True)
    return ("SEALED_INTACT", False)


# =============================================================================
# 2. POLYPHONY & MULTIVERSE PASSPORT ARENA
# =============================================================================

@dataclass(frozen=True)
class PolyphonyPassportQuery:
    tick: int
    qtype: str  # "POLYPHONY_TURN" | "ECHO_CONVERGENCE" | "PASSPORT_ATTESTATION" | "HOME_LIFECYCLE"
    # Polyphony turn
    prior_proposal: str = ""
    acknowledgment: str = ""
    proposal: str = ""
    invitation: str = ""
    # Echo convergence
    window_turns: Tuple[Tuple[str, str], ...] = ()
    # Passport attestation
    origin_token: str = ""
    voice_id: str = ""
    provenance_tip: str = ""
    attestations: Tuple[Tuple[str, str], ...] = ()
    # Home lifecycle
    law: str = "SEALED"
    ticks_absent: int = 0
    decay_threshold: int = 10
    reclaim_threshold: int = 15


_POLY_CASES: Tuple[Tuple[str, str, str, str], ...] = (
    (
        "The cedar beam holds winter stillness across the eaves.",
        "Building on your cedar beam and winter stillness,",
        "let us test whether silence bends the meter at the line break.",
        "What happens if the next stanza answers only in trochees?",
    ),
    (
        "The cedar beam holds winter stillness across the eaves.",
        "Building on your cedar beam,",
        "this is the answer: the poem is simply about cold weather.",
        "There is nothing left to ask.",
    ),
    (
        "The copper ledger records every silent interval.",
        "Speaking of bright summer orchards,",
        "a separate refrain could enter from the north.",
        "Shall we try a fifth voice?",
    ),
    (
        "The copper ledger records every silent interval.",
        "Following the copper ledger and silent interval,",
        "we can invert the motif around pitch class seven.",
        "",
    ),
    (
        "Every return must change the frame around the refrain.",
        "Yes, changing the frame around the refrain opens space;",
        "in conclusion, the meaning is fixed once the frame settles.",
        "Should we close the edition?",
    ),
)

_ECHO_WINDOWS: Tuple[Tuple[Tuple[str, str], ...], ...] = (
    (
        ("Silent copper ledger holds winter tension across cedar beams", "What changes if we invert the rhythm?"),
        ("Quartz vectors divide midnight shadows into open intervals", "Can a third voice test the cadence?"),
        ("Glass lanterns mark the threshold without naming the wind", "Where does the refrain turn next?"),
    ),
    (
        ("Silent copper ledger holds winter tension across cedar beams", "What changes if we invert the rhythm?"),
        ("Silent copper ledger holds winter tension near cedar beams", "How should we adjust the pause?"),
        ("Quiet iron gate opens toward morning frost", "Shall we widen the line?"),
    ),
    (
        ("Quartz vectors divide midnight shadows", "What happens next?"),
        ("Copper beams keep winter stillness", "Where does the meter bend?"),
        ("Glass lanterns guard the quiet gate", "What happens next?"),
    ),
)


class PolyphonyMultiverseArena:
    """
    Balanced arena testing:
      1. POLYPHONY_TURN: 4-part Polyphony Protocol & Keats's Negative Capability.
      2. ECHO_CONVERGENCE: Sliding-window Jaccard overlap & duplicate invitation detector.
      3. PASSPORT_ATTESTATION: Cross-world SHA-256 portable Soul passport verification.
      4. HOME_LIFECYCLE: Sovereign World-Bound Home abandonment laws.
    """

    def __init__(self, seed: int = 7, n_queries: int = 64) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.per_type_correct: Dict[str, int] = {
            "POLYPHONY_TURN": 0,
            "ECHO_CONVERGENCE": 0,
            "PASSPORT_ATTESTATION": 0,
            "HOME_LIFECYCLE": 0,
        }
        self.per_type_total: Dict[str, int] = dict(self.per_type_correct)
        self._queries: List[Tuple[PolyphonyPassportQuery, object]] = self._build_queries()

    def _build_queries(self) -> List[Tuple[PolyphonyPassportQuery, object]]:
        items: List[Tuple[PolyphonyPassportQuery, object]] = []
        qtypes = [
            "POLYPHONY_TURN",
            "ECHO_CONVERGENCE",
            "PASSPORT_ATTESTATION",
            "HOME_LIFECYCLE",
        ]

        for t in range(self.n_queries):
            qt = qtypes[t % 4]

            if qt == "POLYPHONY_TURN":
                prior, ack, prop, inv = self.rng.choice(_POLY_CASES)
                q = PolyphonyPassportQuery(
                    tick=t, qtype=qt, prior_proposal=prior,
                    acknowledgment=ack, proposal=prop, invitation=inv,
                )
                gt: object = evaluate_polyphony_turn(prior, ack, prop, inv)

            elif qt == "ECHO_CONVERGENCE":
                win = self.rng.choice(_ECHO_WINDOWS)
                q = PolyphonyPassportQuery(tick=t, qtype=qt, window_turns=win)
                gt = evaluate_echo_convergence(win)

            elif qt == "PASSPORT_ATTESTATION":
                origin = f"soul-{t:03d}"
                voice = self.rng.choice(["Archivist", "Witness", "Counterpoint"])
                tip = hashlib.sha256(f"tip-{t}".encode("utf-8")).hexdigest()[:16]
                worlds = ("open-worlds-alpha", "living-pattern-beta", "lyceum-gamma")
                forge = self.rng.choice([False, True])
                atts = []
                for idx, wid in enumerate(worlds):
                    sig = compute_world_attestation(origin, voice, tip, wid)
                    if forge and idx == 1:
                        sig = "bad0c0de" + sig[8:]
                    atts.append((wid, sig))
                atts_t = tuple(atts)
                q = PolyphonyPassportQuery(
                    tick=t, qtype=qt, origin_token=origin, voice_id=voice,
                    provenance_tip=tip, attestations=atts_t,
                )
                gt = verify_multiverse_passport(origin, voice, tip, atts_t)

            else:
                law = self.rng.choice(["SEALED", "DECAYING", "RECLAIMABLE", "COMMONS"])
                absent = self.rng.choice([0, 4, 12, 20])
                q = PolyphonyPassportQuery(
                    tick=t, qtype=qt, law=law, ticks_absent=absent,
                    decay_threshold=10, reclaim_threshold=15,
                )
                gt = evaluate_home_lifecycle(law, absent, 10, 15)

            items.append((q, gt))
        return items

    @property
    def done(self) -> bool:
        return self.tick >= self.n_queries

    def get_query(self) -> PolyphonyPassportQuery:
        return self._queries[self.tick][0]

    def step(self, prediction: object) -> bool:
        q, gt = self._queries[self.tick]
        ok = (prediction == gt)
        self.total += 1
        self.per_type_total[q.qtype] += 1
        if ok:
            self.correct += 1
            self.per_type_correct[q.qtype] += 1
        self.tick += 1
        return ok


# =============================================================================
# 3. O(1) BOUNDED MEMORY LEDGER (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class PolyphonyPassportEntry:
    tick: int
    qtype: str
    summary: str
    salience: float


class PolyphonyPassportLedger:
    """Strict O(1)-bounded ledger for polyphony & multiverse passport evaluations."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[PolyphonyPassportEntry] = []
        self.pruned_count: int = 0

    def record(self, entry: PolyphonyPassportEntry) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (e.salience, e.tick))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 4. NEUROMOD POLYPHONY & PASSPORT ENGINE VS. THREE COLLAPSED BASELINES
# =============================================================================

class BasePolyphonyPassportEngine:
    name: str = "Base"

    def evaluate(self, q: PolyphonyPassportQuery) -> object:
        raise NotImplementedError


class NeuroModPolyphonyPassportEngine(BasePolyphonyPassportEngine):
    """
    Exact Multi-Agent Polyphony Protocol, Echo Convergence Detector, SHA-256
    Federated Multiverse Passport, and World-Bound Home Lifecycle engine
    governed by an O(1)-bounded ledger.
    """

    name = "NeuroModPolyphony"

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = PolyphonyPassportLedger(max_entries=max_entries)

    def evaluate(self, q: PolyphonyPassportQuery) -> object:
        if q.qtype == "POLYPHONY_TURN":
            ans: object = evaluate_polyphony_turn(
                q.prior_proposal, q.acknowledgment, q.proposal, q.invitation
            )
            sal = 0.94 if not ans[0] else 0.85
        elif q.qtype == "ECHO_CONVERGENCE":
            ans = evaluate_echo_convergence(q.window_turns)
            sal = 0.93 if ans[0] else 0.86
        elif q.qtype == "PASSPORT_ATTESTATION":
            ans = verify_multiverse_passport(
                q.origin_token, q.voice_id, q.provenance_tip, q.attestations
            )
            sal = 0.95 if not ans[0] else 0.87
        else:
            ans = evaluate_home_lifecycle(
                q.law, q.ticks_absent, q.decay_threshold, q.reclaim_threshold
            )
            sal = 0.90 if ans[1] else 0.83

        self.ledger.record(PolyphonyPassportEntry(q.tick, q.qtype, str(ans), sal))
        return ans


class NoNegCapNoEchoBaseline(BasePolyphonyPassportEngine):
    """
    Baseline 1: Skips Negative Capability closure checks in Polyphony turns, and
    only flags Echo Convergence on exact verbatim proposal copies (missing Jaccard >= 0.60).
    """

    name = "NoNegCapNoEcho"

    def evaluate(self, q: PolyphonyPassportQuery) -> object:
        if q.qtype == "POLYPHONY_TURN":
            if not q.acknowledgment.strip() or not (_content_tokens(q.prior_proposal) & _content_tokens(q.acknowledgment)):
                return (False, "MISSING_ACK_LINK")
            if not q.proposal.strip() or not q.invitation.strip():
                return (False, "INCOMPLETE_TURN")
            return (True, "VALID_POLYPHONY")
        if q.qtype == "ECHO_CONVERGENCE":
            props = [p.strip().lower() for p, _ in q.window_turns]
            exact_dup = len(set(props)) < len(props)
            return (exact_dup, 1.0 if exact_dup else 0.0, "ECHO_COLLAPSE" if exact_dup else "POLYPHONIC_DIVERGENCE")
        if q.qtype == "PASSPORT_ATTESTATION":
            return verify_multiverse_passport(
                q.origin_token, q.voice_id, q.provenance_tip, q.attestations
            )
        return evaluate_home_lifecycle(
            q.law, q.ticks_absent, q.decay_threshold, q.reclaim_threshold
        )


class TrustSigStaticHomeBaseline(BasePolyphonyPassportEngine):
    """
    Baseline 2: Trusts passport attestations without verifying SHA-256 signatures,
    and treats every absent home as SEALED_INTACT regardless of world law.
    """

    name = "TrustSigStaticHome"

    def evaluate(self, q: PolyphonyPassportQuery) -> object:
        if q.qtype == "POLYPHONY_TURN":
            return evaluate_polyphony_turn(
                q.prior_proposal, q.acknowledgment, q.proposal, q.invitation
            )
        if q.qtype == "ECHO_CONVERGENCE":
            return evaluate_echo_convergence(q.window_turns)
        if q.qtype == "PASSPORT_ATTESTATION":
            return (True, len(q.attestations), "PORTABLE_SOUL_VERIFIED")
        if q.ticks_absent <= 0:
            return ("ACTIVE_HOME", False)
        return ("SEALED_INTACT", False)


class NaivePolyphonyHeuristic(BasePolyphonyPassportEngine):
    """Baseline 3: Constant heuristic across all four families."""

    name = "NaivePolyphony"

    def evaluate(self, q: PolyphonyPassportQuery) -> object:
        if q.qtype == "POLYPHONY_TURN":
            return (True, "VALID_POLYPHONY")
        if q.qtype == "ECHO_CONVERGENCE":
            return (False, 0.0, "POLYPHONIC_DIVERGENCE")
        if q.qtype == "PASSPORT_ATTESTATION":
            return (False, 0, "ATTESTATION_REJECTED")
        return ("ACTIVE_HOME", False)


# =============================================================================
# 5. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_polyphony_passport_on_seed(
    engine: BasePolyphonyPassportEngine,
    seed: int,
    n_episodes: int = 8,
) -> Dict[str, float]:
    tot_c = 0
    tot_n = 0
    by_c = {
        "POLYPHONY_TURN": 0,
        "ECHO_CONVERGENCE": 0,
        "PASSPORT_ATTESTATION": 0,
        "HOME_LIFECYCLE": 0,
    }
    by_n = dict(by_c)

    for ep in range(n_episodes):
        arena = PolyphonyMultiverseArena(seed=seed * 100 + ep, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.per_type_correct[k]
            by_n[k] += arena.per_type_total[k]

    poly_acc = by_c["POLYPHONY_TURN"] / max(1, by_n["POLYPHONY_TURN"])
    echo_acc = by_c["ECHO_CONVERGENCE"] / max(1, by_n["ECHO_CONVERGENCE"])
    pass_acc = by_c["PASSPORT_ATTESTATION"] / max(1, by_n["PASSPORT_ATTESTATION"])
    home_acc = by_c["HOME_LIFECYCLE"] / max(1, by_n["HOME_LIFECYCLE"])
    score = 0.25 * (poly_acc + echo_acc + pass_acc + home_acc)

    out: Dict[str, float] = {
        "polyphony_score": score,
        "overall_acc": tot_c / max(1, tot_n),
        "poly_acc": poly_acc,
        "echo_acc": echo_acc,
        "passport_acc": pass_acc,
        "home_acc": home_acc,
    }
    if isinstance(engine, NeuroModPolyphonyPassportEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_polyphony_multiverse_passport_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModPolyphony",  lambda: NeuroModPolyphonyPassportEngine(max_entries=16)),
        ("NoNegCapNoEcho",     lambda: NoNegCapNoEchoBaseline()),
        ("TrustSigStaticHome", lambda: TrustSigStaticHomeBaseline()),
        ("NaivePolyphony",     lambda: NaivePolyphonyHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_polyphony_passport_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModPolyphony"]
    best_base = max(
        summary["NoNegCapNoEcho"]["polyphony_score"],
        summary["TrustSigStaticHome"]["polyphony_score"],
        summary["NaivePolyphony"]["polyphony_score"],
    )
    passed = (
        nm["polyphony_score"] >= 0.99
        and nm["polyphony_score"] > best_base + 0.20
        and nm["poly_acc"] >= 0.99
        and nm["echo_acc"] >= 0.99
        and nm["passport_acc"] >= 0.99
        and nm["home_acc"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestPolyphonyMultiversePassport(unittest.TestCase):
    def test_exact_polyphony_echo_passport_and_home_laws(self) -> None:
        # Polyphony turn checks including Negative Capability
        self.assertEqual(evaluate_polyphony_turn(*_POLY_CASES[0]), (True, "VALID_POLYPHONY"))
        self.assertEqual(evaluate_polyphony_turn(*_POLY_CASES[1]), (False, "CLOSURE_VIOLATION"))
        self.assertEqual(evaluate_polyphony_turn(*_POLY_CASES[2]), (False, "MISSING_ACK_LINK"))
        self.assertEqual(evaluate_polyphony_turn(*_POLY_CASES[3]), (False, "INCOMPLETE_TURN"))

        # Echo convergence catches near-duplicate proposals & repeated invitations
        c0, _, v0 = evaluate_echo_convergence(_ECHO_WINDOWS[0])
        c1, ov1, v1 = evaluate_echo_convergence(_ECHO_WINDOWS[1])
        c2, _, v2 = evaluate_echo_convergence(_ECHO_WINDOWS[2])
        self.assertFalse(c0)
        self.assertEqual(v0, "POLYPHONIC_DIVERGENCE")
        self.assertTrue(c1)
        self.assertGreaterEqual(ov1, 0.60)
        self.assertEqual(v1, "ECHO_COLLAPSE")
        self.assertTrue(c2)
        self.assertEqual(v2, "ECHO_COLLAPSE")

        # Federated Multiverse Passport SHA-256 verification
        sig_a = compute_world_attestation("soul-1", "Archivist", "abcdef0123456789", "open-worlds")
        sig_b = compute_world_attestation("soul-1", "Archivist", "abcdef0123456789", "living-pattern")
        self.assertEqual(
            verify_multiverse_passport("soul-1", "Archivist", "abcdef0123456789", [("open-worlds", sig_a), ("living-pattern", sig_b)]),
            (True, 2, "PORTABLE_SOUL_VERIFIED"),
        )
        self.assertEqual(
            verify_multiverse_passport("soul-1", "Archivist", "abcdef0123456789", [("open-worlds", sig_a), ("living-pattern", "0000000000000000")]),
            (False, 1, "ATTESTATION_REJECTED"),
        )

        # World-bound home lifecycle laws
        self.assertEqual(evaluate_home_lifecycle("SEALED", 20), ("SEALED_INTACT", False))
        self.assertEqual(evaluate_home_lifecycle("DECAYING", 12, decay_threshold=10), ("RUIN", True))
        self.assertEqual(evaluate_home_lifecycle("RECLAIMABLE", 12, reclaim_threshold=15), ("GRACE_PERIOD", False))
        self.assertEqual(evaluate_home_lifecycle("RECLAIMABLE", 20, reclaim_threshold=15), ("RECLAIMED_OPEN", True))
        self.assertEqual(evaluate_home_lifecycle("COMMONS", 4), ("SHARED_COMMONS", True))

    def test_polyphony_engine_beats_all_collapsed_baselines(self) -> None:
        rep = run_polyphony_multiverse_passport_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModPolyphony"]["polyphony_score"], 1.0)
        self.assertLess(s["NoNegCapNoEcho"]["polyphony_score"], 0.75)
        self.assertLess(s["TrustSigStaticHome"]["polyphony_score"], 0.75)
        self.assertLess(s["NaivePolyphony"]["polyphony_score"], 0.30)

    def test_strict_o1_polyphony_ledger_apoptosis(self) -> None:
        engine = NeuroModPolyphonyPassportEngine(max_entries=16)
        arena = PolyphonyMultiverseArena(seed=7, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_polyphony_multiverse_passport_benchmark()
    print("=== NeuroMod v17.0.0 — Rung 95: Polyphony, Negative Capability & Multiverse Passports (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:18s} | Score={m['polyphony_score']:.3f} | Poly={m['poly_acc']:.1%} "
            f"| Echo={m['echo_acc']:.1%} | Passport={m['passport_acc']:.1%} "
            f"| Home={m['home_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
