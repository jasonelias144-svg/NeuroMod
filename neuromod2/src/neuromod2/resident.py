"""A native resident combining fast verified episodes with a general learned rule."""

from dataclasses import dataclass

from .model import BinaryNeuron
from .routing import Assembly, Limits, Office
from .storage import Memory

DEFAULT_LIMITS = Limits()


@dataclass
class _EpisodeReader:
    memory: Memory
    task: str

    def predict(self, features):
        # Equality in both task and observation keeps a nearby episode from
        # silently substituting its answer for the current case.
        return self.memory.exact_answer(self.task, features)


class Resident:
    def __init__(self, name: str, memory: Memory):
        self.name = name
        self.memory = memory
        try:
            self.model = memory.load(name)
        except KeyError:
            self.model = BinaryNeuron()

    def decide(self, task, features, verify, *, limits: Limits = DEFAULT_LIMITS):
        nodes = [
            Office("episode", _EpisodeReader(self.memory, task)),
            Office("neuron", self.model),
        ]
        group = Assembly(self.name, nodes, self.memory)
        reply = group.invoke(features, verify, domain=task, limits=limits)
        if reply.status == "ok":
            self.memory.remember(
                task, {"features": list(features), "answer": reply.value}, verified=True
            )
        return reply
