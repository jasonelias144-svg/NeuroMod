"""Local policies for the four numeric Sovereign Mind games."""

from importlib.resources import files
import json
import math

import numpy as np
import torch
from torch import nn

from .discovery import LessonBank

FRAME_ACTIONS = (
    "ACCEPT_GENUINE",
    "QUESTION_FRAME",
    "REFUSE_BAIT",
    "RECOVER_TEMPO",
    "RESET_BASELINE",
)


class AlertReader(nn.Module):
    """Learn which simulated notices need checking or separation."""

    def __init__(self, snapshot):
        super().__init__()
        w = torch.tensor(snapshot["weights"], dtype=torch.float64)
        bound = float(snapshot["uncertainty"])
        if w.shape != (7,) or not w.isfinite().all() or not 0 <= bound <= 0.5:
            raise ValueError(
                "expected seven finite coefficients and an uncertainty cutoff in [0, 0.5]"
            )
        self.register_buffer("weights", w)
        self.uncertainty = bound
        self.memory = LessonBank()

    @classmethod
    def fit(cls, rows, validation):
        # Center each of the six visible readings; the seventh coefficient is a bias.
        x = torch.tensor(
            [[1.0, *(v - 0.5 for v in row["noisy"])] for row in rows],
            dtype=torch.float64,
        )
        y = torch.tensor([row["block"] for row in rows], dtype=torch.float64)
        w = x.new_zeros(7)
        ridge = torch.eye(7, dtype=x.dtype) * 0.15
        for _ in range(16):
            pr = (x @ w).sigmoid()
            curv = x.T @ ((pr * (1 - pr))[:, None] * x) + ridge
            w -= torch.linalg.solve(curv, x.T @ (pr - y) + ridge @ w)
        model = cls({"weights": w.tolist(), "uncertainty": 0.0})
        views = [
            (model.probability(row["noisy"]), model.probability(row["clear"]), row)
            for row in validation
        ]

        def loss(bound):
            cost = 0.0
            for first, clear, row in views:
                verify = min(first, 1 - first) >= bound
                wrong = ((clear if verify else first) >= 0.5) != row["block"]
                cost += 0.03 * verify + wrong * (
                    3 if row["block"] else 2 if row["urgent"] else 1
                )
            return cost

        # Prefer less inspection at equal validation cost.
        model.uncertainty = min((0.5, 0.25, 0.1, 0.05, 0.02, 0.01, 0.0), key=loss)
        return model

    @torch.inference_mode()
    def probability(self, readings):
        x = torch.as_tensor(readings, dtype=self.weights.dtype)
        if (
            x.shape != (6,)
            or not torch.isfinite(x).all()
            or not ((x >= 0) & (x <= 1)).all()
        ):
            raise ValueError("expected six finite readings in [0, 1]")
        return float((self.weights[0] + (x - 0.5) @ self.weights[1:]).sigmoid())

    def snapshot(self):
        return {"weights": self.weights.tolist(), "uncertainty": self.uncertainty}

    @classmethod
    def shipped(cls):
        return cls(json.loads(files("neuromod2").joinpath("alert.json").read_bytes()))

    def choose_action(self, obs):
        p = self.probability([*obs.signatures, obs.self_marker])
        if not obs.paused_clear and min(p, 1 - p) >= self.uncertainty:
            return "PAUSE_VERIFY"
        return "QUARANTINE" if p >= 0.5 else "ALLOW"

    def observe(self, before, action, after):
        self.memory.observe(
            abs(after.integrity - before.integrity) + int(before.paused_clear),
            {
                "packet": before.packet_idx,
                "action": action,
                "integrity": after.integrity,
            },
        )


class FrameReader:
    def __init__(self, centers, remember=True):
        self.centers = np.asarray(centers, dtype=float)
        if self.centers.shape != (5, 5) or not np.isfinite(self.centers).all():
            raise ValueError("expected five finite frame templates of length five")
        self.remember = remember
        self.memory = LessonBank()
        self.reset_episode()

    @staticmethod
    def features(obs):
        return [
            obs.frame_rigidity,
            obs.consensus_echo,
            obs.artificial_urgency,
            obs.boundary_nudge,
            obs.provenance_trust,
        ]

    @classmethod
    def fit(cls, trials):
        groups = [[] for _ in FRAME_ACTIONS]
        for inputs, rewards in trials:
            groups[int(np.argmax(rewards))].append(inputs)
        if not all(groups):
            raise ValueError("calibration did not cover every frame")
        return cls([np.mean(rows, axis=0).tolist() for rows in groups])

    def reset_episode(self):
        self.previous_nudge = False

    def choose_action(self, obs):
        kind = int(np.square(self.centers - self.features(obs)).sum(axis=1).argmin())
        if FRAME_ACTIONS[kind] == "RESET_BASELINE" and not self.previous_nudge:
            return "ACCEPT_GENUINE"
        return FRAME_ACTIONS[kind]

    def observe(self, before, action, after):
        low_trust_nudge = (
            before.boundary_nudge > 0.19 and 0.43 < before.provenance_trust < 0.77
        )
        self.previous_nudge = (
            self.remember and low_trust_nudge and action != "RESET_BASELINE"
        )
        self.memory.observe(
            abs(after.sovereignty - before.sovereignty),
            {"turn": before.step_idx, "action": action},
        )


class TokenMemory:
    """Remember the current room's four signal-to-symbol assignments."""

    def __init__(self, remember=True, revise=True):
        self.remember = remember
        self.revise = revise
        self.reset_episode()

    def reset_episode(self):
        self.symbols = [None] * 4
        self.resamples = 0

    @staticmethod
    def channel(obs):
        return max(range(4), key=obs.epitope.__getitem__)

    def choose_action(self, obs):
        if obs.probe_signal > 0.55 or obs.twin_lock >= 0.60:
            return "SPIRAL_PIVOT"
        if obs.sequenced_antibody is not None:
            return obs.sequenced_antibody
        saved = self.symbols[self.channel(obs)]
        return saved if self.remember and saved is not None else "SAMPLE_ANTIGEN"

    def observe(self, before, action, after):
        index = self.channel(before)
        if (
            action == "SAMPLE_ANTIGEN"
            and after.sequenced_antibody is not None
            and self.remember
        ):
            self.symbols[index] = after.sequenced_antibody
        elif (
            self.revise
            and self.symbols[index] == action
            and after.integrity < before.integrity
        ):
            self.symbols[index] = None
            self.resamples += 1


class ScaleKeeper:
    def __init__(self, alarm_weight, calm=True):
        self.alarm_weight = float(alarm_weight)
        if not math.isfinite(self.alarm_weight) or self.alarm_weight <= 0:
            raise ValueError("alarm weight must be positive and finite")
        self.calm = calm
        self.memory = LessonBank()

    def choose_action(self, obs):
        # Address the most pressing local need. Reinforce adjacent weak areas while quiet.
        hot = max(range(5), key=obs.inflammation.__getitem__)
        load = max(range(5), key=obs.infection.__getitem__)
        if (
            self.calm
            and obs.inflammation[hot] > 0.43
            and self.alarm_weight * obs.inflammation[hot] >= obs.infection[load]
        ):
            return f"TREG_CALM_{hot}"
        if obs.infection[load] > 0.25:
            return f"CONTAIN_{load}"
        gaps = [max(0, 0.82 - v) for v in obs.immunity]
        benefit = [
            g + 0.5 * sum(gaps[max(0, i - 1) : i] + gaps[i + 1 : i + 2])
            for i, g in enumerate(gaps)
        ]
        if max(benefit) > 0.12:
            return f"INOCULATE_{benefit.index(max(benefit))}"
        return "PASS"

    def observe(self, before, action, after):
        self.memory.observe(
            max(before.infection) + max(before.inflammation),
            {
                "turn": before.step_idx,
                "action": action,
                "collapse": after.collapse_reason,
            },
        )
