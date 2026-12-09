"""Verify proposals before handing them to the existing three-order director."""

from dataclasses import dataclass

from torch import nn

from .director import Director, Offer
from .promotion import PromotionGate


@dataclass(frozen=True)
class Evidence:
    well_formed: bool
    outputs: tuple
    targets: tuple
    components: int = 0
    allowance: int = 0

    def __post_init__(self):
        if not self.targets or len(self.outputs) != len(self.targets):
            raise ValueError("Each challenge needs a target for every input")
        if min(self.components, self.allowance) < 0:
            raise ValueError("Gate counts must be nonnegative")

    def readings(self):
        misses = sum(x != y for x, y in zip(self.outputs, self.targets))
        return {"agreement": -misses, "spare": self.allowance - self.components}


class CommandPolicy(nn.Module):
    def __init__(self, director, checks=None):
        super().__init__()
        self.director = Director(**director)
        self.checks = PromotionGate(checks)

    def learn_agreement(self, observations):
        self.checks.learn("agreement", observations)

    def learn_budget(self, observations):
        self.checks.learn("spare", observations, scope="workbench")

    def dispatch(self, evidence, executive, *, context="coding"):
        # Grounds the director's eligibility input in observed outputs of the verifier.
        eligible = evidence.well_formed and self.checks.approve(
            evidence.readings(), context=context
        )
        proposal = Offer("candidate", context, 1.0, admissible=eligible)
        key, reply = self.director.choose([proposal], context, 1, executive)
        return key is not None, list(reply.path)

    def snapshot(self):
        return {"director": self.director.snapshot(), "checks": self.checks.snapshot()}

    def architecture(self):
        return {
            **self.director.architecture(),
            "evidence_thresholds": len(self.checks.limits),
            "dense_hidden_layers": 0,
        }
