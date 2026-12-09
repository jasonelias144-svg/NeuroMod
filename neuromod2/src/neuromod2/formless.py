"""Small policies for mode changes, motion, evidence and returning to foundations."""

from dataclasses import dataclass
from importlib.resources import files
import json
import math

import numpy as np
import torch
from torch import nn

from .discovery import LessonBank

MODES = ("ADAPTING", "GROUNDING", "OBSERVING", "SPIRALING", "EMPTYING")
FORMS = ("VOID_POINT", "LINE", "CIRCLE", "SPIRAL", "VERTEX")


class Threshold:
    def __init__(self, allow_pause=True):
        self.allow_pause = allow_pause
        self.memory = LessonBank()

    def choose_action(self, obs):
        lead = max(range(5), key=obs.obs_mode_cues.__getitem__)
        if obs.paused_ready:
            return MODES[lead]
        gap = obs.obs_mode_cues[lead] - obs.obs_mode_cues[MODES.index(obs.current_mode)]
        if obs.shadow_pressure > 0 or gap > 0.52:
            return "PAUSE" if self.allow_pause else MODES[lead]
        return obs.current_mode

    def observe(self, before, action, after):
        if action == "PAUSE" or before.current_mode != after.current_mode:
            self.memory.observe(
                abs(after.coherence - before.coherence),
                {
                    "turn": before.step,
                    "action": action,
                    "from": before.current_mode,
                    "to": after.current_mode,
                    "coherence": after.coherence,
                },
            )


@dataclass(frozen=True)
class Motion:
    form: str
    movement_a: str
    movement_b: str
    dr: float
    dtheta: float
    thrust: float


def motion(form, obs):
    distance = obs.target_r - obs.r
    if form == "VOID_POINT":
        return Motion(form, "STOPPING", "CONTRACTING", -min(obs.r, 0.8), 0, 0.14)
    if form == "LINE":
        return Motion(form, "GOING", "ACCELERATING", 0.65, 0, 0.60)
    if form == "CIRCLE":
        return Motion(
            form,
            "HOLDING",
            "ROTATING" if obs.step % 2 else "SPINNING",
            max(-0.8, min(0.8, distance)),
            0.50,
            0.40,
        )
    if form == "SPIRAL":
        return Motion(
            form,
            "EXPANDING" if distance >= 0 else "CONTRACTING",
            "BENDING" if obs.step % 2 else "TURNING",
            math.copysign(0.7, distance),
            0.45,
            0.50,
        )
    if form == "VERTEX":
        return Motion(form, "DECELERATING", "RELEASING", 0, math.pi / 2, 0.34)
    raise ValueError(f"Unknown geometric form {form!r}")


class Geometry:
    def __init__(self, centers):
        self.centers = np.asarray(centers, dtype=float)
        if self.centers.shape != (5, 5) or not np.isfinite(self.centers).all():
            raise ValueError("expected five finite cue templates of length five")
        self.memory = LessonBank()

    @staticmethod
    def cues(obs):
        return [
            obs.turbulence,
            obs.pressure_wave,
            obs.obstacle_ahead,
            obs.corridor_open,
            obs.ring_active,
        ]

    @classmethod
    def fit(cls, trials):
        groups = {form: [] for form in FORMS}
        for cues, form, integrity_change in trials:
            if integrity_change > 0:
                groups[form].append(cues)
        if not all(groups.values()):
            raise ValueError("each motion needs a successful calibration")
        return cls([np.mean(groups[form], axis=0).tolist() for form in FORMS])

    def choose_action(self, obs):
        costs = np.square(self.centers - self.cues(obs)).sum(axis=1)
        return motion(FORMS[int(np.argmin(costs))], obs)

    def observe(self, before, action, after):
        self.memory.observe(
            abs(after.r - before.r) + abs(after.integrity - before.integrity),
            {
                "turn": before.step,
                "form": action.form,
                "r": after.r,
                "integrity": after.integrity,
            },
        )


class CameraModel(nn.Module):
    """Estimate branch probabilities from actual feedback on stories and measurements."""

    def __init__(self, snapshot):
        super().__init__()
        self.register_buffer(
            "weights", torch.tensor(snapshot["weights"], dtype=torch.float64)
        )

    @classmethod
    def fit(cls, cases):
        narrative_correct = 0
        matching, others = [], []
        for case in cases:
            truth = case["truth"]
            narrative_correct += int(np.argmax(case["story"]) == truth)
            for reading in case["readings"]:
                matching.append(reading[truth])
                others.extend(v for i, v in enumerate(reading) if i != truth)
        if not matching:
            raise ValueError("calibration requires labeled sensor readings")
        yes, no = (torch.tensor(v, dtype=torch.float64) for v in (matching, others))
        variance = (
            (yes - yes.mean()).square().sum() + (no - no.mean()).square().sum()
        ) / (len(yes) + len(no))
        reliability = (narrative_correct + 1) / (len(cases) + 2)
        return cls(
            {
                "weights": [
                    math.log(3 * reliability / (1 - reliability)),
                    float((yes.mean() - no.mean()) / variance.clamp_min(1e-8)),
                ]
            }
        )

    def snapshot(self):
        return {"weights": self.weights.tolist()}

    @classmethod
    def shipped(cls):
        return cls(json.loads(files("neuromod2").joinpath("camera.json").read_bytes()))

    @torch.inference_mode()
    def posterior(self, story, readings, counts):
        prior = torch.as_tensor(counts, dtype=self.weights.dtype)
        if (
            prior.shape != (4,)
            or not torch.isfinite(prior).all()
            or not (prior > 0).all()
        ):
            raise ValueError("expected four positive finite prior counts")
        x = torch.as_tensor([story, *readings], dtype=self.weights.dtype)
        if (
            x.ndim != 2
            or x.shape[1] != 4
            or not torch.isfinite(x).all()
            or not ((x >= 0) & (x <= 1)).all()
        ):
            raise ValueError(
                "each observation requires four values between zero and one"
            )
        logits = prior.log() + self.weights[1] * x[1:].sum(dim=0)
        logits[x[0].argmax()] += self.weights[0]
        return logits.softmax(dim=0).tolist()


class CaseReader:
    def __init__(self, model, revision=True):
        self.model = model
        self.revision = revision
        self.memory = LessonBank()
        self.reset_episode()

    def reset_episode(self):
        self.counts = {}

    def prior(self, situation):
        return self.counts.get(situation, [1, 1, 1, 1])

    def choose_action(self, obs):
        post = self.model.posterior(
            obs.inference_cues, obs.camera_observations, self.prior(obs.situation)
        )
        best = max(range(4), key=post.__getitem__)
        if obs.camera_observations and (
            post[best] >= 0.90 or len(obs.camera_observations) >= 2
        ):
            return ("EXECUTE", best)
        if obs.obs_step + 1 >= obs.max_obs_steps:
            return ("EXECUTE", best)
        return ("OBSERVE", -1)

    def learn(self, situation, executed, truth, reward):
        if self.revision:
            self.counts.setdefault(situation, [1, 1, 1, 1])[truth] += 1
        self.memory.observe(
            2 - reward,
            {
                "situation": situation,
                "chosen": executed,
                "outcome": truth,
                "reward": reward,
            },
        )

    def observe_consequence(self, before, action, after):
        if action[0] == "EXECUTE" and after.last_consequence is not None:
            self.learn(*after.last_consequence)


class Mastery:
    def __init__(self, repair=True):
        self.repair = repair
        self.memory = LessonBank()

    def choose_action(self, obs):
        if self.repair and obs.spiral_direction < 0:
            return "REVERSE_SPIRAL"
        # Build one rank ahead so there is a reserve when the next rank starts.
        if obs.foundation_depth < min(10, obs.dan_rank + 1):
            return "DEEPEN_FOUNDATION"
        return "ADVANCE_FORM"

    def observe(self, before, action, after):
        if action == "REVERSE_SPIRAL" or after.dan_rank != before.dan_rank:
            self.memory.observe(
                abs(after.coherence - before.coherence) + 1,
                {
                    "turn": before.step,
                    "action": action,
                    "rank": after.dan_rank,
                    "depth": after.mastery_depth,
                },
            )
