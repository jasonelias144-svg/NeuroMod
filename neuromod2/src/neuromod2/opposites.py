"""Finite models for predicate opposition, transformation families and path lifting."""

from functools import lru_cache
from itertools import product
from math import acos, atan2, cos, log, pi, sin

import numpy as np
import torch


REGIONS = ("COMPLEMENTARY", "SUBCONTRARY", "CONTRARY", "OVERLAP_AND_GAP")
CUBE = frozenset(product((0, 1), repeat=3))
PARITY_LABELS = {
    frozenset(row for row in CUBE if sum(row) % 2 == 0): "EVEN_PARITY",
    frozenset(row for row in CUBE if sum(row) % 2 == 1): "ODD_PARITY",
    CUBE: "FULL_CUBE",
}
WORDS = tuple(product((0, 1), repeat=6))
FAMILIES = {
    "C6_ROTATION": ("T",),
    "C2_3_COMMUTING_8": ("C", "R", "S"),
    "G24_FULL_24": ("C", "R", "T"),
}


def classify(q):
    active = set(q.active_subset).intersection(q.eligible_subset)
    if not active:
        return "UNRESOLVED"
    # A mask records whether a completion contains a both or a neither witness.
    possible = {0}
    for key in active:
        pair = (q.p_obs.get(key), q.q_obs.get(key))
        options = {
            int(a == b == 1) + 2 * int(a == b == 0)
            for a, b in product((0, 1), repeat=2)
            if all(v is None or v == bit for v, bit in zip(pair, (a, b)))
        }
        possible = {prior | fresh for prior in possible for fresh in options}
    return REGIONS[next(iter(possible))] if len(possible) == 1 else "UNRESOLVED"


def transform(word, seq):
    for op in reversed(seq):
        if op == "C":
            word = tuple(1 - x for x in word)
        elif op == "R":
            word = word[::-1]
        elif op in ("S", "T", "Tinv"):
            shift = {"S": 3, "T": -1, "Tinv": 1}[op]
            word = word[shift:] + word[:shift]
        elif op != "I":
            raise ValueError(op)
    return word


@lru_cache(maxsize=3)
def partition(family):
    unseen = set(WORDS)
    groups = []
    while unseen:
        first = min(unseen)
        reached = {first}
        todo = [first]
        while todo:
            x = todo.pop()
            for op in FAMILIES[family]:
                y = transform(x, (op,))
                if y not in reached:
                    reached.add(y)
                    todo.append(y)
        unseen -= reached
        groups.append(frozenset(reached))
    return tuple(groups)


def orbit_answer(q):
    if q.kind == "ORBIT_EQUIV":
        return any(
            q.word_x in group and q.word_y in group for group in partition(q.family)
        )
    if q.kind == "RECIP_LOG":
        return "A" if log(q.x_val) < (log(q.a) + log(q.b)) / 2 else "B"
    image = transform(q.word_x, q.seq)
    if q.kind == "NON_COMMUTE" or q.mode == "INVERT_TWICE":
        return image
    if q.mode == "APPLY_TWICE":
        return transform(image, q.seq)
    return all(transform(x, q.seq + q.seq) == x for x in WORDS)


def phase_minimum(anchor, weights):
    """Minimize over phase three analytically, then over u = cos(phase two - anchor)."""
    a, b, c = weights
    if min(weights) <= 0:
        raise ValueError("positive weights required")
    u = ((b * c / a) ** 2 - b * b - c * c) / (2 * b * c)
    angle = acos(max(-1.0, min(1.0, u)))
    opposite = atan2(-b * sin(angle), -c - b * cos(angle))
    return ((anchor + angle) % (2 * pi), (anchor + opposite) % (2 * pi))


def joint_answer(q):
    if q.kind == "MULTI_KIND":
        return q.target_triple in q.triples
    if q.kind == "PARITY_JOINT":
        observed = frozenset(q.observed_bits)
        return PARITY_LABELS.get(observed, "OTHER_RELATION"), q.test_bit in observed
    if q.kind == "CYCLE_SAT":
        return q.cycle_edges.count("NEQ") % 2 == 0
    return phase_minimum(q.anchor_phase, q.weights)


def endpoints(fine, view, path):
    """Enumerate single fine trajectories consistent with an entire coarse path."""
    surviving = set()
    if path:
        for start in fine:
            x = start
            for idx, label in enumerate(path):
                if view[x] != label:
                    break
                if idx + 1 == len(path):
                    surviving.add(x)
                else:
                    x = fine[x]
    return surviving


def fiber_answer(q):
    if q.kind == "FIBER_CRIT":
        transitions = {(q.h_map[x], q.h_map[y]) for x, y in q.f_map.items()}
        return len(transitions) == len(set(q.h_map.values()))
    if q.kind == "ISO_REFLECT":
        return {(q.bijection[x], q.bijection[y]) for x, y in q.rel_x} == q.rel_y
    surviving = endpoints(q.f_map, q.h_map, q.coarse_path)
    if q.kind == "STITCHED_LIFT":
        return bool(surviving) or not q.coarse_path
    return min((q.h_map[q.f_map[x]] for x in surviving), default=-1)


class BridgeHead(torch.nn.Module):
    """Fit four local arrival/departure logits, then pool across all intermediate rooms."""

    def __init__(self, logits):
        super().__init__()
        weights = torch.as_tensor(logits, dtype=torch.float64)
        if weights.shape != (2, 2) or not torch.isfinite(weights).all():
            raise ValueError("expected a finite 2-by-2 table")
        self.logits = torch.nn.Parameter(weights.clone(), requires_grad=False)

    @classmethod
    def fit(cls, rows):
        counts = np.ones((2, 2, 2), dtype=np.int64)
        for arrival, departure, outcome in rows:
            counts[arrival, departure, outcome] += 1
        freq = torch.tensor(counts, dtype=torch.float64)
        return cls((freq[:, :, 1] / freq[:, :, 0]).log())

    def forward(self, ports):
        bits = torch.as_tensor(ports)
        if bits.ndim != 2 or bits.shape[1] != 2 or len(bits) == 0:
            raise ValueError("expected one or more pairs of ports")
        if not ((bits == 0) | (bits == 1)).all():
            raise ValueError("ports must be binary")
        bits = bits.long()
        return self.logits[bits[:, 0], bits[:, 1]].max().sigmoid()

    def snapshot(self):
        return self.logits.tolist()
