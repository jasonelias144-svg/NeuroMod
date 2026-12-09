"""Lightweight offices for simulated reconciliation, rhythm, maintenance and handoff."""

import json
from importlib.resources import files
import math

import numpy as np
import torch
from torch import nn

PEACE_MOVES = (
    "DENY_SILENCE",
    "REDIRECT_DISARM",
    "HOLD_RESTRAINT_SHIELD",
    "TRANSMUTE_FORCE",
    "NEGOTIATE_NONDEFEAT",
)


def peace_view(st):
    return [
        st.obs_overextension,
        st.obs_provocation,
        st.obs_force,
        st.obs_openness,
        st.defender_capacity / 100,
    ]


class PeacePolicy:
    """Fit expected changes of game values from public observations and peaceful moves."""

    def __init__(self, table, static=False):
        self.table = table
        self.static = static

    @staticmethod
    def context(view):
        # Separate noisy observations by their dominant signal. A high force alone
        # can accompany an overextension, so use its residual as the third cue.
        stretch, provocation, force, openness, capacity = view
        cue = int(np.argmax([stretch, provocation, force - stretch / 2, openness]))
        return f"{cue}/{int(capacity >= 0.60)}"

    @classmethod
    def fit(cls, examples):
        buckets = {}
        for view, move, changes in examples:
            buckets.setdefault(cls.context(view), {}).setdefault(move, []).append(
                changes
            )
        table = {
            k: {a: np.mean(xs, axis=0).tolist() for a, xs in group.items()}
            for k, group in buckets.items()
        }
        if len(table) != 8 or any(
            set(group) != set(PEACE_MOVES) for group in table.values()
        ):
            raise ValueError(
                "training observations must cover all peace contexts and moves"
            )
        return cls(table)

    def choose_move(self, state):
        if self.static:
            return "HOLD_RESTRAINT_SHIELD"
        effects = self.table[self.context(peace_view(state))]

        def value(action):
            health, capacity, means, will, dignity = effects[action]
            return health * 0.65 + capacity * 0.20 - means * 0.8 - will + dignity * 0.6

        return max(PEACE_MOVES, key=value)

    def observe(self, move, state):
        pass


class Rhythm:
    """Choose among four musical pads, keeping scheduled partner cues."""

    def __init__(self, variation=True, commitments=True):
        self.variation = variation
        self.commitments = commitments
        self.reset_episode()

    def reset_episode(self):
        self.beats = 0

    def choose_action(self, obs):
        if self.commitments and obs.ally_due:
            return obs.ally_channel
        order = sorted(range(4), key=obs.field_yields.__getitem__, reverse=True)
        if not self.variation:
            return order[0]
        self.beats += 1
        cycle, position = divmod(self.beats - 1, 11)
        if position == 10 and obs.stillness_budget > 0:
            return -1
        # Phrases last 1, 2, 3 and 5 open beats. Rotate their pad ranks each cycle.
        phrase = sum(position >= boundary for boundary in (1, 3, 6))
        rank = (phrase + cycle.bit_count()) % 3
        return order[rank]

    def observe_outcome(self, obs, action, intercepted):
        pass


class FieldCare:
    """Service a simulated fault only after confirming it isn't a shared function."""

    def __init__(self, inspect=True):
        self.inspect = inspect

    def reset_episode(self):
        pass

    def choose_action(self, obs):
        if self.inspect:
            confirmed = [
                n
                for n in obs.nodes
                if n.active
                and n.probed
                and n.obs_shared_necessity < 0.25
                and n.obs_hostile_coupling > 0.75
            ]
            if confirmed:
                return "RECONFIGURE", confirmed[0].node_id
            unseen = [
                n
                for n in obs.nodes
                if n.active and not n.probed and n.structural_centrality > 0.65
            ]
            if unseen:
                return "PROBE", min(unseen, key=lambda n: n.node_id).node_id
        return "CONSERVE", -1

    def observe(self, action, obs):
        pass


def readiness_features(values):
    if len(values) != 3 or any(
        not math.isfinite(v) or not 0 <= v <= 100 for v in values
    ):
        raise ValueError(
            "expected stability, capability and means on the scale 0 through 100"
        )
    stability, capability, means = values
    lower = min(capability, means)
    avg = (capability + means) / 2
    return [
        1.0,
        (stability - 65) / 15,
        (lower - 70) / 10,
        (avg - 75) / 10,
        max(0.0, 70 - stability) / 15,
        max(0.0, 80 - avg) / 10,
        max(0.0, 80 - lower) / 10,
    ]


class ReleaseHead(nn.Module):
    """Estimate whether a handoff can pass ten autonomous turns and all three shocks."""

    def __init__(self, snapshot):
        super().__init__()
        self.register_buffer(
            "weights", torch.tensor(snapshot["weights"], dtype=torch.float64)
        )
        self.threshold = float(snapshot["threshold"])

    @classmethod
    def fit(cls, observations):
        x = torch.tensor(
            [readiness_features(v) for v, _ in observations], dtype=torch.float64
        )
        y = torch.tensor([ok for _, ok in observations], dtype=x.dtype)
        w = x.new_zeros(x.shape[1])
        ridge = 0.12 * torch.eye(len(w), dtype=x.dtype)
        for _ in range(18):
            p = (x @ w).sigmoid()
            h = x.T @ ((p * (1 - p))[:, None] * x) + ridge
            w -= torch.linalg.solve(h, x.T @ (p - y) + ridge @ w)
        return cls({"weights": w.tolist(), "threshold": 0.8})

    @torch.inference_mode()
    def probability(self, values):
        x = self.weights.new_tensor(readiness_features(values))
        return float((x @ self.weights).sigmoid())

    def ready(self, values):
        return self.probability(values) >= self.threshold

    def snapshot(self):
        return {"weights": self.weights.tolist(), "threshold": self.threshold}

    @classmethod
    def shipped(cls):
        return cls(json.loads(files("neuromod2").joinpath("release.json").read_bytes()))


class Steward:
    def __init__(self, head, readiness=True):
        self.head = head
        self.readiness = readiness

    def choose_action(self, state):
        if state.released:
            return "RELEASE_ROLE"
        values = [state.system_stability, state.steward_capability, state.steward_means]
        if self.readiness and state.shadow_trials and self.head.ready(values):
            return "RELEASE_ROLE"
        if not self.readiness and state.steward_capability >= 80:
            return "RELEASE_ROLE"
        if state.system_stability < 70:
            return "STABILIZE_CRISIS"
        if not self.readiness:
            return "TRAIN_STEWARDS"
        if min(values[1:]) >= 70 and not state.shadow_trials:
            return "SHADOW_TRIAL"
        if state.steward_means < state.steward_capability:
            return "TRANSFER_MEANS"
        return "TRAIN_STEWARDS"

    def observe(self, action, state):
        pass
