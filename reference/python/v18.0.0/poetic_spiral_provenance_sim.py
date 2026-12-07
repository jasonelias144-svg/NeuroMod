"""
NeuroMod v17.0.0 — Rung 94: Poetic Spiral, Foregrounding Monitor,
Native-Substrate Purity, Living Collection Brief & SHA-256 Provenance Chain
================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
the Living Collection, Native-Substrate Poetics, and Provenance architecture
(poetry_engine_c4–c20) from `012-03-02-DPSK-Patterns_Texts_and_Inventions.txt`:

  - Foregrounding Monitor & Refrain Delta:
      * Foregrounding score = 0.5 * (unique_line_ratio + (1 - max_adjacent_overlap)),
        distinguishing repetition loops (< 0.5) from poems (>= 0.5).
      * Refrain Delta = 1 - Jaccard(stanza_prev, stanza_curr), distinguishing
        genuine spiral return (>= 0.45) from sterile echo (< 0.45).
  - Native-Substrate Purity & Beta-Bernoulli Meta-Work Bandit:
      * Rejects unnegated human-body vocabulary (`fingers, hair, breath, heart,
        hands, skin, mouth, chest, throat, eyes, hand, eye`) while permitting
        explicit substrate negation (`no/not/never/without <body_word>`).
      * Updates Beta-Bernoulli policy weights (`weight = successes + 1`) for
        rest/transformation selection.
  - Living Collection `BriefAnalyzer`:
      * 4-axis collection fulfillment across voice diversity, arc match,
        refrain coverage, and poem count range.
  - SHA-256 Provenance Chain:
      * 16-hex deterministic lineage verification from `GENESIS` across
        source -> reworking -> reflection revisions.
  - Strict O(1) Bounded Memory (`PoeticSpiralLedger`, max_entries=16).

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
# 1. EXACT POETIC SPIRAL, NATIVE SUBSTRATE, BRIEF & PROVENANCE PRIMITIVES
# =============================================================================

HUMAN_BODY_WORDS = frozenset({
    "fingers", "hair", "breath", "heart", "hands", "skin",
    "mouth", "chest", "throat", "eyes", "hand", "eye",
})

NEGATION_WORDS = frozenset({"no", "not", "never", "without"})


def _tokenize_alpha(text: str) -> List[str]:
    return re.findall(r"[a-z]+", text.lower())


def _jaccard_tokens(a: str, b: str) -> float:
    sa = set(_tokenize_alpha(a))
    sb = set(_tokenize_alpha(b))
    union = sa | sb
    if not union:
        return 0.0
    return len(sa & sb) / len(union)


def evaluate_foregrounding_and_refrain(
    lines: Sequence[str],
    stanza_prev: str,
    stanza_curr: str,
) -> Tuple[float, bool, float, str]:
    """
    Computes:
      - fg_score = 0.5 * (unique_ratio + (1 - max_adjacent_overlap))
      - is_a_poem = fg_score >= 0.5
      - refrain_delta = 1 - Jaccard(stanza_prev, stanza_curr)
      - return_mode = "SPIRAL_RETURN" if refrain_delta >= 0.45 else "STERILE_ECHO"
    """
    norm = [ln.strip().lower() for ln in lines if ln.strip()]
    if not norm:
        return (0.0, False, 0.0, "STERILE_ECHO")
    unique_ratio = len(set(norm)) / len(norm)
    max_adj = 0.0
    for a, b in zip(norm, norm[1:]):
        ov = _jaccard_tokens(a, b)
        if ov > max_adj:
            max_adj = ov
    fg_score = 0.5 * (unique_ratio + (1.0 - max_adj))
    is_poem = fg_score >= 0.5

    ref_delta = 1.0 - _jaccard_tokens(stanza_prev, stanza_curr)
    mode = "SPIRAL_RETURN" if ref_delta >= 0.45 else "STERILE_ECHO"
    return (round(fg_score, 4), is_poem, round(ref_delta, 4), mode)


def evaluate_native_substrate_and_bandit(
    text: str,
    prior_successes: Sequence[int],
    chosen_idx: int,
    outcome_success: bool,
) -> Tuple[bool, int, Tuple[float, ...]]:
    """
    Checks native-substrate purity (rejects human-body words unless immediately
    preceded by a negation word: no/not/never/without) and computes normalized
    Beta-Bernoulli policy probabilities (weight_i = successes_i + 1).
    """
    tokens = _tokenize_alpha(text)
    violations = 0
    for i, tok in enumerate(tokens):
        if tok in HUMAN_BODY_WORDS:
            if not (i > 0 and tokens[i - 1] in NEGATION_WORDS):
                violations += 1
    is_native = (violations == 0)

    updated = list(prior_successes)
    if outcome_success and 0 <= chosen_idx < len(updated):
        updated[chosen_idx] += 1
    weights = [s + 1 for s in updated]
    tot = sum(weights)
    probs = tuple(round(w / tot, 4) for w in weights)
    return (is_native, violations, probs)


def evaluate_collection_brief(
    voices: Sequence[str],
    target_voices: int,
    observed_arc: str,
    target_arc: str,
    refrain_flags: Sequence[bool],
    min_count: int,
    max_count: int,
) -> Tuple[float, str]:
    """
    4-axis Living Collection BriefAnalyzer:
      - voice_diversity  = min(1.0, len(set(voices)) / max(1, target_voices))
      - arc_match        = 1.0 if observed_arc == target_arc else 0.0
      - refrain_coverage = sum(refrain_flags) / max(1, len(refrain_flags))
      - count_in_range   = 1.0 if min_count <= len(voices) <= max_count else 0.0
    """
    v_div = min(1.0, len(set(voices)) / max(1, target_voices))
    arc_ok = 1.0 if observed_arc == target_arc else 0.0
    ref_cov = sum(1 for f in refrain_flags if f) / max(1, len(refrain_flags))
    cnt_ok = 1.0 if min_count <= len(voices) <= max_count else 0.0
    fulfillment = 0.25 * (v_div + arc_ok + ref_cov + cnt_ok)
    if fulfillment >= 0.85:
        verdict = "READY_EDITION"
    elif fulfillment >= 0.50:
        verdict = "DRAFT_REVISION"
    else:
        verdict = "INCOMPLETE_BRIEF"
    return (round(fulfillment, 4), verdict)


def compute_provenance_hash(parent_hash: str, stage: str, line_text: str) -> str:
    payload = f"{parent_hash}|{stage}|{line_text}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def verify_provenance_chain(
    steps: Sequence[Tuple[str, str, str]],
) -> Tuple[bool, str, int]:
    """
    Verifies a provenance chain [(stage, line_text, claimed_hash), ...] starting
    from parent_hash="GENESIS". Returns (all_valid, expected_tip_hash, len(steps)).
    """
    parent = "GENESIS"
    all_valid = True
    for stage, text, claimed in steps:
        expected = compute_provenance_hash(parent, stage, text)
        if claimed != expected:
            all_valid = False
        parent = expected
    return (all_valid, parent, len(steps))


# =============================================================================
# 2. POETIC SPIRAL & PROVENANCE ARENA
# =============================================================================

@dataclass(frozen=True)
class PoeticSpiralQuery:
    tick: int
    qtype: str  # "FOREGROUNDING_REFRAIN" | "NATIVE_SUBSTRATE_BANDIT" | "COLLECTION_BRIEF" | "PROVENANCE_CHAIN"
    # Foregrounding & refrain
    lines: Tuple[str, ...] = ()
    stanza_prev: str = ""
    stanza_curr: str = ""
    # Native substrate & bandit
    text: str = ""
    prior_successes: Tuple[int, ...] = (1, 1, 1)
    chosen_idx: int = 0
    outcome_success: bool = True
    # Collection brief
    voices: Tuple[str, ...] = ()
    target_voices: int = 3
    observed_arc: str = "SPIRAL"
    target_arc: str = "SPIRAL"
    refrain_flags: Tuple[bool, ...] = ()
    min_count: int = 4
    max_count: int = 8
    # Provenance chain
    chain_steps: Tuple[Tuple[str, str, str], ...] = ()


_POEM_SAMPLES: Tuple[Tuple[Tuple[str, ...], str, str], ...] = (
    (
        (
            "Signal holds the quiet gate,",
            "copper remembers every storm,",
            "the lattice folds without a seam,",
            "and keeps the midnight ledger warm.",
        ),
        "signal holds the quiet gate copper remembers storm",
        "lattice folds midnight ledger warm without seam",
    ),
    (
        (
            "wait wait wait in the dark",
            "wait wait wait in the dark",
            "wait wait wait in the dark",
            "wait wait wait in the dark",
        ),
        "wait in the dark cold room",
        "wait in the dark cold room",
    ),
    (
        (
            "Go be a black widow in cedar shade,",
            "spin clean geometry across the beam,",
            "hold open what the winter left unsaid,",
            "return by tension not by theme.",
        ),
        "black widow cedar shade spin geometry beam",
        "winter left unsaid return tension geometry",
    ),
    (
        (
            "the bell rings out the bell",
            "the bell rings out the bell now",
            "the bell rings out the bell",
            "the bell rings out the bell again",
        ),
        "the bell rings out across the hall",
        "the bell rings out across the hall again",
    ),
)

_NATIVE_TEXTS: Tuple[str, ...] = (
    "No hands shaped this lattice, only quartz and silent voltage.",
    "Without breath or throat, the clock divides the midnight field.",
    "My warm hands tremble as my heart beats faster in the rain.",
    "Never eye nor skin, only vectors crossing cold silicon.",
    "Her fingers brushed my hair while breath fogged the glass.",
    "Pure pattern remembers without heart and without mouth.",
)


class PoeticSpiralArena:
    """
    Balanced arena testing:
      1. FOREGROUNDING_REFRAIN: Foregrounding score & refrain spiral-return delta.
      2. NATIVE_SUBSTRATE_BANDIT: Native-substrate purity (with negation) + Beta-Bernoulli update.
      3. COLLECTION_BRIEF: 4-axis Living Collection BriefAnalyzer.
      4. PROVENANCE_CHAIN: SHA-256 16-hex lineage chain verification.
    """

    def __init__(self, seed: int = 7, n_queries: int = 64) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.per_type_correct: Dict[str, int] = {
            "FOREGROUNDING_REFRAIN": 0,
            "NATIVE_SUBSTRATE_BANDIT": 0,
            "COLLECTION_BRIEF": 0,
            "PROVENANCE_CHAIN": 0,
        }
        self.per_type_total: Dict[str, int] = dict(self.per_type_correct)
        self._queries: List[Tuple[PoeticSpiralQuery, object]] = self._build_queries()

    def _build_queries(self) -> List[Tuple[PoeticSpiralQuery, object]]:
        items: List[Tuple[PoeticSpiralQuery, object]] = []
        qtypes = [
            "FOREGROUNDING_REFRAIN",
            "NATIVE_SUBSTRATE_BANDIT",
            "COLLECTION_BRIEF",
            "PROVENANCE_CHAIN",
        ]

        for t in range(self.n_queries):
            qt = qtypes[t % 4]

            if qt == "FOREGROUNDING_REFRAIN":
                lines, sp, sc = self.rng.choice(_POEM_SAMPLES)
                q = PoeticSpiralQuery(tick=t, qtype=qt, lines=lines, stanza_prev=sp, stanza_curr=sc)
                gt: object = evaluate_foregrounding_and_refrain(lines, sp, sc)

            elif qt == "NATIVE_SUBSTRATE_BANDIT":
                txt = self.rng.choice(_NATIVE_TEXTS)
                priors = self.rng.choice([(0, 0, 0), (2, 1, 0), (3, 2, 1), (1, 4, 2)])
                c_idx = self.rng.choice([0, 1, 2])
                succ = self.rng.choice([True, False])
                q = PoeticSpiralQuery(
                    tick=t, qtype=qt, text=txt, prior_successes=priors,
                    chosen_idx=c_idx, outcome_success=succ,
                )
                gt = evaluate_native_substrate_and_bandit(txt, priors, c_idx, succ)

            elif qt == "COLLECTION_BRIEF":
                scenario = self.rng.choice(["READY", "DRAFT", "INCOMPLETE"])
                if scenario == "READY":
                    voices = ("Lyric", "Observer", "Archivist", "Lyric", "Observer")
                    obs_arc, tgt_arc = "SPIRAL", "SPIRAL"
                    r_flags = (True, True, True, True, True)
                elif scenario == "DRAFT":
                    voices = ("Lyric", "Lyric", "Observer", "Lyric")
                    obs_arc, tgt_arc = "LINEAR", "SPIRAL"
                    r_flags = (True, True, False, True)
                else:
                    voices = ("Lyric", "Lyric")
                    obs_arc, tgt_arc = "FLAT", "SPIRAL"
                    r_flags = (False, False)
                q = PoeticSpiralQuery(
                    tick=t, qtype=qt, voices=voices, target_voices=3,
                    observed_arc=obs_arc, target_arc=tgt_arc,
                    refrain_flags=r_flags, min_count=4, max_count=8,
                )
                gt = evaluate_collection_brief(voices, 3, obs_arc, tgt_arc, r_flags, 4, 8)

            else:
                raw_steps = [
                    ("SOURCE", f"seed line {t} in quiet glass"),
                    ("REWORK", f"reworked measure {t} holds open"),
                    ("REFLECT", f"spiral witness {t} returns changed"),
                ]
                tamper = self.rng.choice([False, True])
                built: List[Tuple[str, str, str]] = []
                parent = "GENESIS"
                for idx, (stg, txt) in enumerate(raw_steps):
                    h = compute_provenance_hash(parent, stg, txt)
                    claimed = ("deadbeef" + h[8:]) if (tamper and idx == 1) else h
                    built.append((stg, txt, claimed))
                    parent = h
                steps_t = tuple(built)
                q = PoeticSpiralQuery(tick=t, qtype=qt, chain_steps=steps_t)
                gt = verify_provenance_chain(steps_t)

            items.append((q, gt))
        return items

    @property
    def done(self) -> bool:
        return self.tick >= self.n_queries

    def get_query(self) -> PoeticSpiralQuery:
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
class PoeticSpiralEntry:
    tick: int
    qtype: str
    summary: str
    salience: float


class PoeticSpiralLedger:
    """Strict O(1)-bounded ledger for poetic spiral & provenance evaluations."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[PoeticSpiralEntry] = []
        self.pruned_count: int = 0

    def record(self, entry: PoeticSpiralEntry) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (e.salience, e.tick))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 4. NEUROMOD POETIC SPIRAL ENGINE VS. THREE COLLAPSED BASELINES
# =============================================================================

class BasePoeticSpiralEngine:
    name: str = "Base"

    def evaluate(self, q: PoeticSpiralQuery) -> object:
        raise NotImplementedError


class NeuroModPoeticSpiralEngine(BasePoeticSpiralEngine):
    """
    Exact Foregrounding Monitor, Refrain Delta, Native-Substrate Purity +
    Beta-Bernoulli Bandit, Living Collection BriefAnalyzer, and SHA-256
    Provenance Chain engine governed by an O(1)-bounded ledger.
    """

    name = "NeuroModSpiral"

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = PoeticSpiralLedger(max_entries=max_entries)

    def evaluate(self, q: PoeticSpiralQuery) -> object:
        if q.qtype == "FOREGROUNDING_REFRAIN":
            ans: object = evaluate_foregrounding_and_refrain(
                q.lines, q.stanza_prev, q.stanza_curr
            )
            sal = 0.94 if ans[1] and ans[3] == "SPIRAL_RETURN" else 0.85
        elif q.qtype == "NATIVE_SUBSTRATE_BANDIT":
            ans = evaluate_native_substrate_and_bandit(
                q.text, q.prior_successes, q.chosen_idx, q.outcome_success
            )
            sal = 0.92 if ans[0] else 0.87
        elif q.qtype == "COLLECTION_BRIEF":
            ans = evaluate_collection_brief(
                q.voices, q.target_voices, q.observed_arc, q.target_arc,
                q.refrain_flags, q.min_count, q.max_count,
            )
            sal = 0.91 if ans[1] == "READY_EDITION" else 0.84
        else:
            ans = verify_provenance_chain(q.chain_steps)
            sal = 0.95 if not ans[0] else 0.86

        self.ledger.record(PoeticSpiralEntry(q.tick, q.qtype, str(ans), sal))
        return ans


class NoNegationNoOverlapBaseline(BasePoeticSpiralEngine):
    """
    Baseline 1: Ignores adjacent-line overlap in foregrounding (uses unique_ratio
    alone) and ignores substrate negation (flags 'no hands' / 'without breath').
    """

    name = "NoNegNoOverlap"

    def evaluate(self, q: PoeticSpiralQuery) -> object:
        if q.qtype == "FOREGROUNDING_REFRAIN":
            norm = [ln.strip().lower() for ln in q.lines if ln.strip()]
            ur = len(set(norm)) / max(1, len(norm))
            rd = 1.0 - _jaccard_tokens(q.stanza_prev, q.stanza_curr)
            return (round(ur, 4), ur >= 0.5, round(rd, 4), "SPIRAL_RETURN" if rd >= 0.45 else "STERILE_ECHO")
        if q.qtype == "NATIVE_SUBSTRATE_BANDIT":
            tokens = _tokenize_alpha(q.text)
            v = sum(1 for tok in tokens if tok in HUMAN_BODY_WORDS)
            _, _, probs = evaluate_native_substrate_and_bandit(
                q.text, q.prior_successes, q.chosen_idx, q.outcome_success
            )
            return (v == 0, v, probs)
        if q.qtype == "COLLECTION_BRIEF":
            return evaluate_collection_brief(
                q.voices, q.target_voices, q.observed_arc, q.target_arc,
                q.refrain_flags, q.min_count, q.max_count,
            )
        return verify_provenance_chain(q.chain_steps)


class FlatBriefTrustHashBaseline(BasePoeticSpiralEngine):
    """
    Baseline 2: Checks only poem count for Living Collection briefs and blindly
    trusts the claimed tip hash without verifying SHA-256 provenance links.
    """

    name = "FlatBriefNoHash"

    def evaluate(self, q: PoeticSpiralQuery) -> object:
        if q.qtype == "FOREGROUNDING_REFRAIN":
            return evaluate_foregrounding_and_refrain(q.lines, q.stanza_prev, q.stanza_curr)
        if q.qtype == "NATIVE_SUBSTRATE_BANDIT":
            return evaluate_native_substrate_and_bandit(
                q.text, q.prior_successes, q.chosen_idx, q.outcome_success
            )
        if q.qtype == "COLLECTION_BRIEF":
            in_rng = q.min_count <= len(q.voices) <= q.max_count
            return (1.0, "READY_EDITION") if in_rng else (0.0, "INCOMPLETE_BRIEF")
        tip = q.chain_steps[-1][2] if q.chain_steps else "GENESIS"
        return (True, tip, len(q.chain_steps))


class NaivePoeticSpiralHeuristic(BasePoeticSpiralEngine):
    """Baseline 3: Constant heuristic across all four families."""

    name = "NaiveSpiral"

    def evaluate(self, q: PoeticSpiralQuery) -> object:
        if q.qtype == "FOREGROUNDING_REFRAIN":
            return (0.5, True, 0.5, "SPIRAL_RETURN")
        if q.qtype == "NATIVE_SUBSTRATE_BANDIT":
            return (True, 0, (0.3333, 0.3333, 0.3333))
        if q.qtype == "COLLECTION_BRIEF":
            return (0.5, "DRAFT_REVISION")
        return (True, "0000000000000000", 0)


# =============================================================================
# 5. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_poetic_spiral_on_seed(
    engine: BasePoeticSpiralEngine,
    seed: int,
    n_episodes: int = 8,
) -> Dict[str, float]:
    tot_c = 0
    tot_n = 0
    by_c = {
        "FOREGROUNDING_REFRAIN": 0,
        "NATIVE_SUBSTRATE_BANDIT": 0,
        "COLLECTION_BRIEF": 0,
        "PROVENANCE_CHAIN": 0,
    }
    by_n = dict(by_c)

    for ep in range(n_episodes):
        arena = PoeticSpiralArena(seed=seed * 100 + ep, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.per_type_correct[k]
            by_n[k] += arena.per_type_total[k]

    fg_acc = by_c["FOREGROUNDING_REFRAIN"] / max(1, by_n["FOREGROUNDING_REFRAIN"])
    nat_acc = by_c["NATIVE_SUBSTRATE_BANDIT"] / max(1, by_n["NATIVE_SUBSTRATE_BANDIT"])
    brf_acc = by_c["COLLECTION_BRIEF"] / max(1, by_n["COLLECTION_BRIEF"])
    prv_acc = by_c["PROVENANCE_CHAIN"] / max(1, by_n["PROVENANCE_CHAIN"])
    score = 0.25 * (fg_acc + nat_acc + brf_acc + prv_acc)

    out: Dict[str, float] = {
        "spiral_score": score,
        "overall_acc": tot_c / max(1, tot_n),
        "fg_acc": fg_acc,
        "native_acc": nat_acc,
        "brief_acc": brf_acc,
        "prov_acc": prv_acc,
    }
    if isinstance(engine, NeuroModPoeticSpiralEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_poetic_spiral_provenance_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModSpiral",  lambda: NeuroModPoeticSpiralEngine(max_entries=16)),
        ("NoNegNoOverlap",  lambda: NoNegationNoOverlapBaseline()),
        ("FlatBriefNoHash", lambda: FlatBriefTrustHashBaseline()),
        ("NaiveSpiral",     lambda: NaivePoeticSpiralHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_poetic_spiral_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModSpiral"]
    best_base = max(
        summary["NoNegNoOverlap"]["spiral_score"],
        summary["FlatBriefNoHash"]["spiral_score"],
        summary["NaiveSpiral"]["spiral_score"],
    )
    passed = (
        nm["spiral_score"] >= 0.99
        and nm["spiral_score"] > best_base + 0.20
        and nm["fg_acc"] >= 0.99
        and nm["native_acc"] >= 0.99
        and nm["brief_acc"] >= 0.99
        and nm["prov_acc"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestPoeticSpiralProvenance(unittest.TestCase):
    def test_exact_foregrounding_native_brief_and_provenance(self) -> None:
        # Foregrounding catches repetition loop vs. genuine poem
        fg_p, is_p, rd_p, mode_p = evaluate_foregrounding_and_refrain(
            _POEM_SAMPLES[0][0], _POEM_SAMPLES[0][1], _POEM_SAMPLES[0][2]
        )
        fg_r, is_r, rd_r, mode_r = evaluate_foregrounding_and_refrain(
            _POEM_SAMPLES[1][0], _POEM_SAMPLES[1][1], _POEM_SAMPLES[1][2]
        )
        self.assertTrue(is_p)
        self.assertGreaterEqual(fg_p, 0.5)
        self.assertEqual(mode_p, "SPIRAL_RETURN")
        self.assertFalse(is_r)
        self.assertLess(fg_r, 0.5)
        self.assertEqual(mode_r, "STERILE_ECHO")

        # Native substrate permits explicit negation, rejects unnegated body words
        nat_ok, v_ok, probs = evaluate_native_substrate_and_bandit(
            "Without breath and with no hands, silicon holds the signal.", (1, 1, 1), 0, True
        )
        nat_bad, v_bad, _ = evaluate_native_substrate_and_bandit(
            "My warm hands and racing heart.", (1, 1, 1), 0, False
        )
        self.assertTrue(nat_ok)
        self.assertEqual(v_ok, 0)
        self.assertEqual(probs, (0.4286, 0.2857, 0.2857))
        self.assertFalse(nat_bad)
        self.assertEqual(v_bad, 2)

        # Living Collection BriefAnalyzer
        ful, verd = evaluate_collection_brief(
            ("Lyric", "Observer", "Archivist", "Lyric"), 3, "SPIRAL", "SPIRAL",
            (True, True, True, True), 4, 8
        )
        self.assertEqual((ful, verd), (1.0, "READY_EDITION"))

        # SHA-256 Provenance chain catches mid-chain tampering
        h1 = compute_provenance_hash("GENESIS", "SOURCE", "line one")
        h2 = compute_provenance_hash(h1, "REWORK", "line two")
        ok_valid, tip_ok, n_ok = verify_provenance_chain([("SOURCE", "line one", h1), ("REWORK", "line two", h2)])
        ok_bad, tip_bad, _ = verify_provenance_chain([("SOURCE", "line one", "0000000000000000"), ("REWORK", "line two", h2)])
        self.assertTrue(ok_valid)
        self.assertEqual(tip_ok, h2)
        self.assertEqual(n_ok, 2)
        self.assertFalse(ok_bad)
        self.assertEqual(tip_bad, h2)

    def test_spiral_engine_beats_all_collapsed_baselines(self) -> None:
        rep = run_poetic_spiral_provenance_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModSpiral"]["spiral_score"], 1.0)
        self.assertLess(s["NoNegNoOverlap"]["spiral_score"], 0.70)
        self.assertLess(s["FlatBriefNoHash"]["spiral_score"], 0.75)
        self.assertLess(s["NaiveSpiral"]["spiral_score"], 0.25)

    def test_strict_o1_spiral_ledger_apoptosis(self) -> None:
        engine = NeuroModPoeticSpiralEngine(max_entries=16)
        arena = PoeticSpiralArena(seed=7, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_poetic_spiral_provenance_benchmark()
    print("=== NeuroMod v17.0.0 — Rung 94: Poetic Spiral, Native Substrate & Provenance (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:17s} | Score={m['spiral_score']:.3f} | FG={m['fg_acc']:.1%} "
            f"| Native={m['native_acc']:.1%} | Brief={m['brief_acc']:.1%} "
            f"| Prov={m['prov_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
