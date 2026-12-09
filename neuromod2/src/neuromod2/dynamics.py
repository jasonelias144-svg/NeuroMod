"""Independent v12 dynamics solvers and a learned finite-delay feedback predictor."""

from math import asin, copysign, cosh, exp, isclose, pi, sinh, sqrt

import numpy as np
import torch


def feedback_regime(mode, gain):
    if mode == "IMMEDIATE":
        radius = abs(1 - gain)
    elif mode == "DELAYED":
        radius = max(abs(np.roots([1, -1, gain])))
    else:
        raise ValueError(mode)
    if isclose(radius, 1, rel_tol=0, abs_tol=1e-9):
        return "BOUNDED_PERSISTENCE"
    return "ASYMPTOTIC_DECAY" if radius < 1 else "OSCILLATORY_GROWTH"


def phase_lock(detuning, coupling):
    if coupling < 0:
        raise ValueError("model requires nonnegative coupling")
    boundary = 2 * coupling
    if abs(detuning) == boundary:
        if not boundary:
            return "NEUTRAL", 0.0
        return "MARGINAL", copysign(pi / 2, detuning)
    if abs(detuning) < boundary:
        return "LOCKED", asin(detuning / boundary)
    return "SLIPPING", copysign(
        sqrt((abs(detuning) - boundary) * (abs(detuning) + boundary)), detuning
    )


def dynamics(q):
    if q.kind == "FEEDBACK_REGIME":
        return feedback_regime(q.mode, q.k_gain)
    if q.kind == "SIGN_VS_GROWTH":
        envelope = np.abs(q.trajectory)
        ratio = envelope[-3:].max() / max(1e-12, envelope[:3].max())
        if ratio < 0.85:
            return "DECAYING"
        return "GROWING_OSCILLATION" if ratio > 1.15 else "BOUNDED_OSCILLATION"
    if q.kind == "LIMIT_CYCLE":
        return True, abs(q.delta_theta) < 1e-9
    if q.kind == "KURAMOTO":
        return phase_lock(q.omega2 - q.omega1, q.k_couple)
    raise ValueError(q.kind)


def capture(q):
    omega = q.omega0
    if q.kind == "TWO_SAMPLE_XI":
        t = omega * q.delta
        # Solve the constant-support trajectory backward for the terminal velocity.
        scaled_v = ((q.x_plus - q.p_hold) * cosh(t) - (q.x_minus - q.p_hold)) / sinh(t)
        return q.x_plus + scaled_v
    if q.kind == "GAP_HANDOVER":
        return (
            abs(q.xi_hat) + (q.eps + q.d_max / omega) * exp(omega * q.tau)
            <= q.b + 1e-12
        )
    if q.kind not in {"ROBUST_PRESERVE", "CAPTURE_VS_STATIC"}:
        raise ValueError(q.kind)
    reserve = q.d_max / omega if q.kind == "ROBUST_PRESERVE" else 0.0
    return abs(q.x + q.v / omega) + reserve <= q.b + 1e-12


# In this six-element lattice the four rays are distinct atoms.
RAYS = {"E0", "E1", "EPLUS", "EMINUS"}
SPACES = {ray: frozenset([ray]) for ray in RAYS}
SPACES.update(ZERO=frozenset(), FULL=frozenset(RAYS))
BASIS = {"E0": "z", "E1": "z", "EPLUS": "x", "EMINUS": "x"}
PREPARATIONS = {
    "PHI_PLUS": (1, 1),
    "PHI_MINUS": (1, -1),
    "PSI_PLUS": (-1, 1),
    "CLASSICAL_Z": (1, 0),
    "MAX_MIXED": (0, 0),
}


def subspaces(a, b, c):
    def span(s):
        return SPACES["FULL"] if len(s) > 1 else s

    x, y, z = (SPACES[k] for k in (a, b, c))
    distributes = (x & span(y | z)) == span((x & y) | (x & z))
    commutes = a not in BASIS or b not in BASIS or BASIS[a] == BASIS[b]
    return distributes, commutes


def lattice(q):
    if q.kind == "QUANTUM_DIST":
        return subspaces(q.sub_a, q.sub_b, q.sub_c)
    if q.kind == "JOINT_QUBIT":
        return min(
            PREPARATIONS,
            key=lambda name: (
                abs(q.exp_zz - PREPARATIONS[name][0])
                + abs(q.exp_xx - PREPARATIONS[name][1])
            ),
        )
    if q.kind == "HEYTING_NEG":
        top = q.n_levels - 1
        neg = top if q.x_level == 0 else 0
        return {
            "NEG": neg,
            "DOUBLE_NEG": top if neg == 0 else 0,
            "EXCL_MID": max(q.x_level, neg),
        }[q.op]
    if q.kind != "GRADED_ALGEBRA":
        raise ValueError(q.kind)
    u = q.u_val
    other = u if q.op == "AND_SELF" else 1 - u
    union = q.op == "OR_COMP"
    if q.algebra == "LUKASIEWICZ":
        return min(1.0, u + other) if union else max(0.0, u + other - 1)
    if q.algebra == "FUZZY_MINMAX":
        return max(u, other) if union else min(u, other)
    if q.algebra == "CLASSICAL_PROB":
        return u if q.op == "AND_SELF" else float(union)
    raise ValueError(q.algebra)


PROFILE_COST = {
    "PARABOLIC": 1.5,
    "COSINE": pi**4 / 64,
    "TRIANGULAR": 2.0,
    "QUARTIC": 15 / 7,
}


def scaling(q):
    if q.kind == "EX13_MIDPOINT":
        field = (q.q_left - q.q_right) / q.a_dist**2
        return (
            abs((q.q_left + q.q_right) / q.a_dist) < 1e-9,
            abs(field) < 1e-9,
            round(field, 4),
        )
    if q.kind == "EX14_VARIATIONAL":
        best = min(q.candidates, key=PROFILE_COST.__getitem__)
        return best, PROFILE_COST[best] * q.mu * q.j0**2 / q.h_half**3
    if q.kind == "G21_SCALING":
        power = q.r_exp * q.alpha - q.beta
        if abs(power) <= 1e-9:
            return "FINITE_POSITIVE", q.a_amp ** (q.beta / q.alpha) * q.b_amp
        return ("ZERO", 0.0) if power > 0 else ("DIVERGES", float("inf"))
    if q.kind == "G22_RESIDUAL":
        ratio = q.p1[2] / q.p1[0]
        return abs(ratio - q.p2[2] / q.p2[0]) <= 1e-6, ratio
    raise ValueError(q.kind)


class FeedbackHead(torch.nn.Module):
    """Fit two candidate response laws; identify a room by its observed timing errors."""

    def __init__(self, weights):
        super().__init__()
        w = torch.as_tensor(weights, dtype=torch.float64)
        if w.shape != (2, 2) or not torch.isfinite(w).all():
            raise ValueError("expected two finite two-tap response laws")
        self.register_buffer("weights", w.clone())

    @classmethod
    def fit(cls, calibration):
        rows = []
        for observations in calibration:
            samples = torch.tensor(observations, dtype=torch.float64)
            features = samples[:, :2] * samples[:, 2:3]
            target = samples[:, 3] - samples[:, 1]
            if torch.linalg.matrix_rank(features) < 2:
                raise ValueError("both feedback taps must be independently observable")
            rows.append(torch.linalg.solve(features.T @ features, features.T @ target))
        return cls(torch.stack(rows))

    def forward(self, history, gain, whole_phrase=False):
        x = torch.as_tensor(history, dtype=torch.float64)
        if x.ndim != 1 or len(x) < 3 or not torch.isfinite(x).all():
            raise ValueError("at least three finite timing-error samples required")
        if whole_phrase:
            # Both taps hold the same error at the reset; fit its unknown amplitude.
            units = [torch.ones_like(self.weights[:, 0]) for _ in range(2)]
            for _ in range(len(x) - 2):
                change = self.weights[:, 0] * units[-2] + self.weights[:, 1] * units[-1]
                units.append(units[-1] + gain * change)
            templates = torch.stack(units)
            amplitude = (templates * x[:, None]).sum(dim=0) / templates.square().sum(
                dim=0
            )
            return (templates * amplitude - x[:, None]).square().mean(dim=0)
        features = torch.stack((x[:-2], x[1:-1]), dim=1) * gain
        residual = (x[2:] - x[1:-1]).unsqueeze(1) - features @ self.weights.T
        return residual.square().mean(dim=0)

    def choose(self, history, probe_gain, whole_phrase=False):
        errors = self(history, probe_gain, whole_phrase)
        regime = int(errors.argmin())
        return {
            "regime": regime,
            "gain": (1.25, 0.30)[regime],
            "errors": errors.tolist(),
        }

    def snapshot(self):
        return self.weights.tolist()
