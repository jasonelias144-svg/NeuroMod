"""An order-one office and a recursive verified fallback have one call contract."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from .model import BinaryNeuron
from .storage import Memory


@dataclass(frozen=True)
class Limits:
    depth: int = 4
    attempts: int = 8

    def __post_init__(self):
        if min(self.depth, self.attempts) < 0:
            raise ValueError("budgets must be nonnegative")


@dataclass(frozen=True)
class Reply:
    status: str
    value: int | None = None
    path: tuple[str, ...] = ()


class Occupant(Protocol):
    def predict(self, features: Sequence[float]) -> int | None: ...


@dataclass
class _Call:
    remaining: int
    verify: Callable[[int], bool]
    domain: str
    trace: list[str] = field(default_factory=list)


class Node:
    name: str
    order: int

    def invoke(
        self,
        features: Sequence[float],
        verify: Callable[[int], bool],
        *,
        domain: str = "default",
        limits: Limits = Limits(),
    ) -> Reply:
        call = _Call(limits.attempts, verify, domain)
        result = self._visit(features, call, limits.depth)
        return Reply(result.status, result.value, tuple(call.trace))

    def _visit(self, features, call, depth) -> Reply:
        raise NotImplementedError


class Office(Node):
    order = 1

    def __init__(self, name: str, occupant: Occupant | None = None):
        self.name = name
        self.occupant = BinaryNeuron() if occupant is None else occupant

    def _visit(self, features, call, depth):
        if call.remaining == 0:
            return Reply("exhausted")
        call.remaining -= 1
        call.trace.append(self.name)
        value = self.occupant.predict(features)
        if value is None:
            return Reply("abstained")
        if call.verify(value):
            return Reply("ok", value)
        return Reply("unverified")


class Assembly(Node):
    def __init__(self, name: str, children: Sequence[Node], memory: Memory):
        self.name = name
        self.children = tuple(children)
        if not self.children or len({c.name for c in self.children}) != len(
            self.children
        ):
            raise ValueError("a group requires children with distinct names")
        self.order = 1 + max(c.order for c in self.children)
        self.memory = memory

    def _visit(self, features, call, depth):
        if depth == 0 or call.remaining == 0:
            return Reply("exhausted")
        call.trace.append(self.name)
        candidates = sorted(
            self.children,
            key=lambda c: self.memory.trust(self.name, call.domain, c.name),
            reverse=True,
        )
        incomplete = False
        for child in candidates:
            if call.remaining == 0:
                return Reply("exhausted")
            result = child._visit(features, call, depth - 1)
            if result.status == "exhausted":
                incomplete = True
                continue
            if result.status == "abstained":
                continue
            self.memory.feedback(
                self.name, call.domain, child.name, result.status == "ok"
            )
            if result.status == "ok":
                return result
        return Reply("exhausted" if incomplete else "unverified")
