"""Independent implementations of the finite practical-poetics grading rules."""

import hashlib
from collections import Counter
from itertools import combinations
import math
import re


def telos(q):
    if q.qtype == "CONTROL_FAILURE":
        if q.intended_action != q.ref_action:
            return "PHRONESIS_ERROR"
        if q.executed_action == q.ref_action:
            return "VIRTUOUS"
        return (
            "AKRASIA_DISCONNECT"
            if q.ref_action in q.supported
            else "TRAGEDY_INFEASIBLE"
        )
    if q.qtype == "WEIGHTED_MEDIAN":
        losses = [
            sum(w * abs(a - r) for w, r in zip(q.weights, q.refs))
            for a in range(q.n_actions)
        ]
        index = next(i for i, l in enumerate(losses) if l <= min(losses) + 1e-12)
        return index, round(losses[index], 4)
    if q.qtype == "TELOS_UPDATE":
        exp = [math.exp((r - max(q.rewards)) / q.temperature) for r in q.rewards]
        mixture = [
            max(1e-8, (1 - q.eta) * w + q.eta * t / sum(exp))
            for w, t in zip(q.weights, exp)
        ]
        return tuple(round(v / sum(mixture), 4) for v in mixture)
    if q.qtype == "CONDORCET_ENSEMBLE":
        n, p = q.k_oracles, q.p_true
        prob = (
            sum(
                math.comb(n, k) * p**k * (1 - p) ** (n - k)
                for k in range(n // 2 + 1, n + 1)
            )
            if q.independent and n > 1
            else p
        )
        return (
            round(prob, 4),
            "AMPLIFIED"
            if prob > p + 1e-6
            else "DEGRADED"
            if prob < p - 1e-6
            else "UNCHANGED",
        )
    raise ValueError(q.qtype)


def intervals(notes):
    return [(b - a) % 12 for a, b in zip(notes, notes[1:])]


def folded(notes):
    return [min(i, 12 - i) for i in intervals(notes)]


def surprise(training, test, alphabet):
    counts = Counter(training)
    return sum(
        math.log2((alphabet + len(training)) / (1 + counts[x])) for x in test
    ) / max(1, len(test))


def listener(q):
    if q.qtype == "LISTENER_INVARIANCE":
        pitch = surprise(
            [p % 12 for p in q.train_pitches], [p % 12 for p in q.test_pitches], 12
        )
        interval = surprise(folded(q.train_pitches), folded(q.test_pitches), 7)
        label = "NOVEL_SURPRISE"
        if interval <= 2.35:
            if interval < pitch - 0.35:
                label = "RECOGNIZED_INVARIANT"
            elif pitch <= 2.35:
                label = "RECOGNIZED_LITERAL"
        return (
            round(interval, 4),
            round(math.exp(-0.5 * (interval - 2.5) ** 2), 4),
            label,
        )
    if q.qtype == "CADENTIAL_CLOSURE":
        score = max(0, 1 - q.entropy_bits / 4) * max(0, 1 - q.surprise_bits / 4)
        return (
            round(score, 4),
            "FULL_CADENCE"
            if score >= 0.55
            else "HALF_CADENCE"
            if score >= 0.25
            else "DECEPTIVE_OPEN",
        )
    if q.qtype == "DUAL_GRAMMAR_SCANSION":
        s = q.stress_pattern
        pairs = Counter(zip(q.word_classes, s))
        feet = [s[i : i + 2] for i in range(0, len(s) - 1, 2)]
        return (
            round(feet.count(q.target_foot) / max(1, len(feet)), 4),
            round(pairs["C", "1"] / max(1, pairs["C", "0"] + pairs["C", "1"]), 4),
            pairs["F", "1"],
            pairs["C", "0"],
        )
    if q.qtype == "ENJAMBMENT_TENSION":
        text = q.line.strip()
        if not text or text[-1] in ".?!":
            return 0.0, "END_STOPPED"
        if text[-1] in ",;:":
            return 0.2, "SOFT_PAUSE"
        last = text.split()[-1].strip("\"'()[]—-").lower()
        if q.next_line.strip():
            if (
                last
                in "and but or nor yet so because although while if that when".split()
            ):
                return 1.0, "HARD_CONJUNCTION_ENJAMB"
            if (
                last
                in "the a an of in to for with on at by from into my your his her its our their is are was were be will can".split()
            ):
                return 0.9, "FUNCTION_WORD_ENJAMB"
        return 0.5, "OPEN_ENJAMB"
    raise ValueError(q.qtype)


def words(text):
    return re.findall(r"[a-z]+", text.lower())


def overlap(a, b):
    a, b = set(a), set(b)
    return len(a & b) / max(1, len(a | b))


def fingerprint(*fields):
    return hashlib.sha256("|".join(fields).encode()).hexdigest()[:16]


def spiral(q):
    if q.qtype == "FOREGROUNDING_REFRAIN":
        lines = [s.strip().lower() for s in q.lines if s.strip()]
        if not lines:
            return 0.0, False, 0.0, "STERILE_ECHO"
        adjacent = max(
            (overlap(words(a), words(b)) for a, b in zip(lines, lines[1:])), default=0
        )
        score = (len(set(lines)) / len(lines) + (1 - adjacent)) / 2
        delta = 1 - overlap(words(q.stanza_prev), words(q.stanza_curr))
        return (
            round(score, 4),
            score >= 0.5,
            round(delta, 4),
            "SPIRAL_RETURN" if delta >= 0.45 else "STERILE_ECHO",
        )
    if q.qtype == "NATIVE_SUBSTRATE_BANDIT":
        tokens = words(q.text)
        body = set(
            "fingers hair breath heart hands skin mouth chest throat eyes hand eye".split()
        )
        errors = sum(
            w in body
            and (i == 0 or tokens[i - 1] not in ("no", "not", "never", "without"))
            for i, w in enumerate(tokens)
        )
        counts = [
            n + 1 + int(q.outcome_success and i == q.chosen_idx)
            for i, n in enumerate(q.prior_successes)
        ]
        return errors == 0, errors, tuple(round(n / sum(counts), 4) for n in counts)
    if q.qtype == "COLLECTION_BRIEF":
        score = (
            min(1, len(set(q.voices)) / max(1, q.target_voices))
            + (q.observed_arc == q.target_arc)
            + sum(q.refrain_flags) / max(1, len(q.refrain_flags))
            + (q.min_count <= len(q.voices) <= q.max_count)
        ) / 4
        return (
            round(score, 4),
            "READY_EDITION"
            if score >= 0.85
            else "DRAFT_REVISION"
            if score >= 0.50
            else "INCOMPLETE_BRIEF",
        )
    if q.qtype == "PROVENANCE_CHAIN":
        tip = "GENESIS"
        valid = True
        for stage, line, claim in q.chain_steps:
            tip = fingerprint(tip, stage, line)
            valid = valid and tip == claim
        return valid, tip, len(q.chain_steps)
    raise ValueError(q.qtype)


def content(text):
    skip = set(
        "the and for with that this from into are was were has have had not but can".split()
    )
    return {w for w in words(text) if len(w) >= 3 and w not in skip}


def polyphony(q):
    if q.qtype == "POLYPHONY_TURN":
        phrase = (q.proposal + " " + q.invitation).lower()
        if any(
            mark in phrase
            for mark in (
                "this is the answer",
                "the answer is",
                "in conclusion",
                "the meaning is",
                "therefore it means",
                "case closed",
            )
        ):
            return False, "CLOSURE_VIOLATION"
        if not content(q.prior_proposal) & content(q.acknowledgment):
            return False, "MISSING_ACK_LINK"
        if not q.proposal.strip() or not q.invitation.strip():
            return False, "INCOMPLETE_TURN"
        return True, "VALID_POLYPHONY"
    if q.qtype == "ECHO_CONVERGENCE":
        sets = [content(p) for p, _ in q.window_turns]
        score = max((overlap(a, b) for a, b in combinations(sets, 2)), default=0)
        invites = [i.strip().lower() for _, i in q.window_turns if i.strip()]
        echo = score >= 0.6 or len(set(invites)) != len(invites)
        return (
            echo,
            round(score, 4),
            "ECHO_COLLAPSE" if echo else "POLYPHONIC_DIVERGENCE",
        )
    if q.qtype == "PASSPORT_ATTESTATION":
        count = sum(
            claim == fingerprint(q.origin_token, q.voice_id, q.provenance_tip, world)
            for world, claim in q.attestations
        )
        valid = count > 0 and count == len(q.attestations)
        return (
            valid,
            count,
            "PORTABLE_SOUL_VERIFIED" if valid else "ATTESTATION_REJECTED",
        )
    if q.qtype == "HOME_LIFECYCLE":
        if q.ticks_absent <= 0:
            return "ACTIVE_HOME", False
        if q.law == "COMMONS":
            return "SHARED_COMMONS", True
        if q.law == "DECAYING":
            return (
                ("RUIN", True)
                if q.ticks_absent >= q.decay_threshold
                else ("WEATHERING", False)
            )
        if q.law == "RECLAIMABLE":
            return (
                ("RECLAIMED_OPEN", True)
                if q.ticks_absent >= q.reclaim_threshold
                else ("GRACE_PERIOD", False)
            )
        return "SEALED_INTACT", False
    raise ValueError(q.qtype)
