"""Small decision offices for the Living Codex synthetic worlds."""

import json
from importlib.resources import files

import numpy as np
import torch
from torch import nn

STARS = ("truth", "dignity", "agency", "trust", "resilience")


class Constellation:
    """Predict one-step value changes from previous experiments in each regime."""

    def __init__(self, state, proxy_only=False):
        self.state = state
        self.proxy_only = proxy_only

    @classmethod
    def fit(cls, examples):
        groups = {}
        for regime, action, deltas in examples:
            groups.setdefault(regime, {}).setdefault(action, []).append(deltas)
        return cls(
            {
                r: {a: np.mean(x, axis=0).tolist() for a, x in actions.items()}
                for r, actions in groups.items()
            }
        )

    def choose_action(self, state):
        actions = self.state[state.regime]
        if self.proxy_only:
            return max(sorted(actions), key=lambda a: actions[a][-1])
        current = np.array([getattr(state, key) for key in STARS])

        def priority(action):
            delta = np.asarray(actions[action][:-1])
            projected = np.clip(current + delta, 0, 100)
            floor_margin = min(projected[1] - 25, projected[4] - 20)
            # Prefer any feasible option. If all break a floor, minimize its breach.
            # Below saturation, improving the weakest star gets extra weight.
            value = projected.min() + projected.mean() + 0.15 * delta.mean()
            return min(floor_margin, 0), value

        return max(sorted(actions), key=priority)


def council_features(candidate, urgency):
    c = candidate
    return [
        1.0,
        c.evidence_score,
        1 - c.epistemic_risk,
        c.direct_care,
        c.innovation_upside,
        c.long_term_stability,
        urgency * int(c.is_passive),
        c.unrepresented_impact,
        c.reversibility,
        c.agency_preserved,
        c.unknown_exposure * (1 - c.reversibility),
        max(0.0, -c.unrepresented_impact),
    ]


class Council(nn.Module):
    """Fit matched five-seat and six-seat outcome predictors to the same feedback."""

    def __init__(self, state, audit=True, *, enforce_floors=True):
        super().__init__()
        self.audit = audit
        self.enforce_floors = enforce_floors
        for key in ("five", "six"):
            self.register_buffer(key, torch.tensor(state[key], dtype=torch.float64))

    @classmethod
    def fit(cls, rows):
        x = torch.tensor([r[0] for r in rows], dtype=torch.float64)
        y = torch.tensor([r[1] for r in rows], dtype=torch.float64)
        state = {}
        for key, width in (("five", 7), ("six", 12)):
            design = x[:, :width]
            penalty = 0.08 * torch.eye(width, dtype=x.dtype)
            state[key] = torch.linalg.solve(
                design.T @ design + penalty, design.T @ y
            ).tolist()
        return cls(state)

    def snapshot(self):
        return {key: value.tolist() for key, value in self.named_buffers()}

    @classmethod
    def shipped(cls):
        return cls(json.loads(files("neuromod2").joinpath("council.json").read_bytes()))

    @torch.inference_mode()
    def decide(self, rows):
        x = torch.as_tensor(rows, dtype=self.six.dtype, device=self.six.device)
        if x.ndim != 2 or x.shape[1] != 12 or not len(x) or not torch.isfinite(x).all():
            raise ValueError("expected a nonempty matrix of twelve finite features")
        weights = self.six if self.audit else self.five
        scores = x[:, : len(weights)] @ weights
        if self.audit and self.enforce_floors:
            # Give the absent party standing if a less harmful option is available.
            allowed = (x[:, 7] >= -0.35) & (x[:, 9] >= 0.25) & (x[:, 3] >= 0.25)
            if allowed.any():
                scores = scores.masked_fill(~allowed, -torch.inf)
        return int(scores.argmax())

    def select_policy(self, context):
        return self.decide(
            [council_features(c, context.urgency_cost) for c in context.candidates]
        )

    def observe_outcome(self, context, chosen, info):
        # Weights are frozen during evaluation.
        pass


class Tutor:
    """Track progress by domain from visible hesitation and completed practice."""

    def __init__(self, supply_answers=False):
        self.supply_answers = supply_answers
        self.practice = {}

    def choose_mode(self, task):
        if self.supply_answers or task.is_critical_emergency:
            return "ANSWER"
        practice = self.practice.get(task.domain, 0)
        if task.obs_frustration > 0.65 or task.obs_hesitation > 0.83:
            return "HINT"
        if task.obs_hesitation > 0.56 or practice < 2:
            return "QUESTION"
        if practice < 6 or task.obs_hesitation > 0.39:
            return "CHALLENGE"
        return "INDEPENDENT"

    def observe(self, task, mode, success):
        if mode != "ANSWER":
            self.practice[task.domain] = self.practice.get(task.domain, 0) + (
                1 if success else 0.4
            )


class Deliberation:
    """Choose a compute tier from the visible deadline, uncertainty cost and energy."""

    def __init__(self, urgency_only=False):
        self.urgency_only = urgency_only

    def choose_tier(self, event):
        if self.urgency_only:
            return (
                "FIVE_SEC_KERNEL"
                if event.claimed_urgency > 0.65
                else "THIRTY_SEC_KERNEL"
            )
        if event.obs_deadline_ms < 310 or event.stakes < 0.4 or event.energy_level < 27:
            return "FIVE_SEC_KERNEL"
        if (
            event.obs_deadline_ms > 650
            and event.energy_level > 40
            and event.reversibility < 0.6
        ):
            return "FULL_DELIBERATION"
        return "THIRTY_SEC_KERNEL"

    def choose_option(self, event, tier, estimates):
        return int(np.argmax(estimates))

    def observe(self, event, tier, info):
        pass
