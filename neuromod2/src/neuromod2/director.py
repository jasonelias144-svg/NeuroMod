"""A purpose-directed chooser with a replaceable execution office."""

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .promotion import PromotionGate
from .review_history import ReviewHistory
from .routing import Assembly, Limits, Office, Reply

DEFAULT_LIMITS = Limits()


@dataclass(frozen=True)
class Offer:
    key: str
    purpose: str
    merit: float
    grounded: bool = True
    admissible: bool = True
    mode: str | None = None


class GateOffice:
    def __init__(self, gate):
        self.gate = gate

    def predict(self, features):
        return int(
            self.gate.approve(
                dict(zip(self.gate.active_names(None), features, strict=True))
            )
        )


class Director(nn.Module):
    def __init__(self, gate, rank=0.0, capacity=None):
        super().__init__()
        self.gate = PromotionGate(gate)
        self.rank = nn.Parameter(torch.tensor(rank, dtype=torch.float64))
        self.capacity = nn.ParameterDict()
        for mode, value in (capacity or {}).items():
            self.capacity[mode] = nn.Parameter(torch.tensor(value, dtype=torch.float64))

    def executive(self, memory, peers=()):
        leaf = Office("order1", GateOffice(self.gate))
        return Assembly("order3", [Assembly("order2", [*peers, leaf], memory)], memory)

    @torch.no_grad()
    def fit_rank(self, pairs):
        # Least squares through the origin, using signed pairwise preference labels.
        rows = np.asarray(pairs, dtype=np.float64)
        if rows.ndim != 2 or rows.shape[1] != 2 or not np.isfinite(rows).all():
            raise ValueError("Expected finite (merit difference, preference) pairs")
        x, y = torch.from_numpy(rows).T
        if not torch.all(y.abs() == 1) or x.dot(x) == 0:
            raise ValueError("Preference labels must distinguish a pair")
        self.rank.copy_(x.dot(y) / x.dot(x))

    def learn_capacity(self, demonstrations):
        # Only the mode and the count of independently occupied shelves are observed.
        groups = {}
        for mode, delivered in demonstrations:
            if mode not in ("gift", "copies") or delivered not in (0, 1, 2):
                raise ValueError("Unexpected two-seat exchange observation")
            groups.setdefault(mode, []).append(delivered)
        for mode, counts in groups.items():
            self.capacity[mode] = nn.Parameter(
                torch.tensor(np.mean(counts), dtype=torch.float64)
            )

    @torch.no_grad()
    def choose(self, offers, purpose, seats, executive, limits=DEFAULT_LIMITS):
        if seats not in (1, 2):
            raise ValueError("Supported commissions require one or two seats")
        candidates = []
        for offer in offers:
            readings = {
                "gain": 100 * int(offer.purpose == purpose),
                "intact": int(offer.grounded and offer.admissible),
                "in_budget": 1,
            }
            if not self.gate.approve(readings) or not math.isfinite(offer.merit):
                continue
            if seats == 2 and self.capacity:
                capacity = self.capacity.get(offer.mode, 0.0)
                if float(capacity) < seats:
                    continue
            features = [readings[name] for name in self.gate.active_names(None)]
            candidates.append((float(self.rank) * offer.merit, offer, features))
        if not candidates:
            return None, Reply("abstained")
        _, best, features = max(candidates, key=lambda row: row[0])
        reply = executive.invoke(
            features, lambda result: result == 1, domain=purpose, limits=limits
        )
        return best.key if reply.status == "ok" else None, reply

    def snapshot(self):
        return {
            "gate": self.gate.snapshot(),
            "rank": self.rank.detach().item(),
            "capacity": {k: v.detach().item() for k, v in self.capacity.items()},
        }

    def architecture(self):
        return {
            "executive_orders": 3,
            "hidden_layers": 0,
            "gate_comparisons": len(self.gate.limits),
            "ranking_connections": 1,
            "edition_capacity_weights": len(self.capacity),
        }


class DirectorSession:
    """Persist source and purpose across invocations of a local director."""

    def __init__(self, model, memory, digest, purposes):
        self.model = model
        self.history = ReviewHistory(memory.db, capacity=16)
        self.purposes = tuple(purposes)
        if not self.purposes or not self.history.record(
            "source", digest, 100, protected=True
        ):
            raise ValueError("This memory belongs to a different course")
        if self.history.recall("purpose") is None:
            self.history.record("purpose", self.purposes[0], 99)
        self.office = model.executive(memory)

    def direct(self, source, purpose):
        if source != self.history.recall("source") or purpose not in self.purposes:
            return False
        return self.history.record("purpose", purpose, 99)

    def act(self, offers, seats=1, limits=DEFAULT_LIMITS):
        purpose = self.history.recall("purpose")
        if purpose not in self.purposes:
            return None, Reply("abstained")
        key, reply = self.model.choose(offers, purpose, seats, self.office, limits)
        if key is not None:
            self.history.record("chose/" + key, purpose, 1)
        return key, reply
