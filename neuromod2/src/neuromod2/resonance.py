"""Independent solvers for the four finite resonant-pattern question families."""

from itertools import product
from math import log, log2, pi, remainder, sqrt

import numpy as np


def resonance(q):
    if q.qtype == "STANDING_FREQ":
        harmonic = 2 * q.mode_n - 1 if q.boundary == "QUARTER_WAVE" else 2 * q.mode_n
        return round(q.wave_speed * harmonic / (4 * q.length), 3)
    if q.qtype == "COUPLED_ETA":
        if min(q.gamma_1, q.gamma_2) <= 0:
            return 0.0
        root = sqrt(1 + q.kappa**2 / (q.gamma_1 * q.gamma_2))
        return round((root - 1) / (root + 1), 4)
    if q.qtype == "SCHUMANN_MODE":
        return round(
            sqrt(q.mode_l * (q.mode_l + 1)) * 299792458 / (2 * pi * 6371000), 2
        )
    if q.qtype == "OPTICAL_4F":
        spacing = q.order_m * q.wavelength_m
        if spacing >= q.grating_d_m - 1e-15:
            return -1.0
        return round(100.0 * spacing * q.focal_len_m / q.grating_d_m, 3)
    raise ValueError(q.qtype)


def pattern_type(expr):
    if expr.op == "ATOM":
        return expr.sort if expr.sort in ("G", "S", "R", "T") else "TYPE_ERROR"
    if expr.op in ("UNIT", "ZERO"):
        return "I" if expr.op == "UNIT" else "0"
    left, right = pattern_type(expr.left), pattern_type(expr.right)
    if "TYPE_ERROR" in (left, right):
        return "TYPE_ERROR"
    if expr.op == "SUM":
        if left == "0":
            return right
        return left if right in (left, "0") else "TYPE_ERROR"
    if "0" in (left, right):
        return "0"
    if expr.op == "SEQ":
        return f"({left}->{right})"
    if expr.op == "TENSOR":
        atoms = [part for t in (left, right) if t != "I" for part in t.split("*")]
        return "*".join(sorted(atoms)) or "I"
    raise ValueError(expr.op)


def format_terms(terms):
    def show(term):
        if len(term) > 1:
            return "(" + " * ".join(term) + ")"
        return term[0] if term else "I"

    return " + ".join(show(t) for t in sorted(terms)) or "0"


def terms(expr):
    if expr.op == "ATOM":
        return [(f"{expr.name}:{expr.sort}",)]
    if expr.op == "UNIT":
        return [()]
    if expr.op == "ZERO":
        return []
    lhs, rhs = terms(expr.left), terms(expr.right)
    if expr.op == "SUM":
        return lhs + rhs
    if expr.op == "TENSOR":
        return [tuple(sorted(x + y)) for x, y in product(lhs, rhs)]
    if expr.op == "SEQ":
        return (
            [(f"({format_terms(lhs)} o {format_terms(rhs)})",)] if lhs and rhs else []
        )
    raise ValueError(expr.op)


def calculus(q):
    if q.qtype == "TYPE_CHECK":
        return pattern_type(q.expr)
    if q.qtype == "NORMAL_FORM":
        return format_terms(terms(q.expr))
    if q.qtype == "PURITY_SCORE":
        fidelity = sum(
            sqrt(max(0.0, a) * max(0.0, b)) for a, b in zip(q.p_dist, q.q_dist)
        )
        entropy = -sum(p * log2(p) for p in q.p_dist if p > 1e-15)
        return round(fidelity / max(0.05, entropy), 4)
    if q.qtype == "PPL_LOSS_SELECT":
        winner, best = -1, float("inf")
        for i, (valid, overlap, entropy, gradient) in enumerate(q.candidates):
            loss = q.lam * entropy + q.gamma * gradient**2 - overlap
            if valid and loss < best - 1e-12:
                winner, best = i, loss
        return winner
    raise ValueError(q.qtype)


def topology(q):
    if q.qtype == "GALOIS_SOLID":
        # Lookup signatures are conventions of the supplied benchmark.
        return {
            "TETRAHEDRON": "Td|24|SOLVABLE|4",
            "CUBE": "Oh|48|SOLVABLE|4",
            "OCTAHEDRON": "Oh|48|SOLVABLE|4",
            "ICOSAHEDRON": "Ih|120|UNSOLVABLE|7",
            "DODECAHEDRON": "Ih|120|UNSOLVABLE|7",
        }[q.solid]
    if q.qtype == "HYBRID_SOUND":
        if (q.c_s * q.c_phi) ** 2 - q.g**2 <= 1e-12:
            return "INSTABILITY"
        eigen = np.linalg.eigvalsh([[q.c_s**2, q.g], [q.g, q.c_phi**2]])
        return tuple(round(sqrt(x), 4) for x in reversed(eigen))
    if q.qtype == "SSH_TOPOLOGY":
        if abs(q.t1 - q.t2) < 1e-9:
            return ("CRITICAL_GAP_CLOSING", -1.0)
        if q.t1 < q.t2:
            return ("TRIVIAL", 0.0)
        return ("TOPOLOGICAL", round(1 / log(q.t1 / q.t2), 3))
    if q.qtype == "FIBER_BUNDLE":
        if len(set(q.projection_pairs)) != len(dict(q.projection_pairs)):
            return "DISJOINTNESS_VIOLATION"
        angle = abs(remainder(sum(q.loop_phases), 2 * pi))
        if angle < 0.0001:
            return "TRIVIAL_FLAT"
        return "PI_BERRY_PHASE" if abs(angle - pi) < 0.001 else "NONTRIVIAL_HOLONOMY"
    raise ValueError(q.qtype)


def analog(q):
    if q.qtype == "FLASH_ADC":
        return sum(q.v_in >= q.v_ref * k / 8 - 1e-12 for k in range(1, 8))
    if q.qtype == "WINDOW_XOR":
        v = q.bias + q.x1 * q.w1 + q.x2 * q.w2
        lo, hi = sorted((q.low_th, q.high_th))
        return int(lo - 1e-12 <= v < hi - 1e-12)
    if q.qtype == "HAMMING_ASSOC":
        distances = [((q.probe ^ p) & 15).bit_count() for p in q.prototypes]
        if not distances:
            return -1
        best = min(distances)
        return distances.index(best) if distances.count(best) == 1 else -1
    if q.qtype == "ANALOG_TD0":
        # Both updates use the prior episode's B estimate.
        a = b = 0.0
        for _ in range(q.episodes):
            a += q.alpha * (q.gamma * b - a)
            b += q.alpha * (q.reward - b)
        return (round(a, 4), round(b, 4))
    raise ValueError(q.qtype)
