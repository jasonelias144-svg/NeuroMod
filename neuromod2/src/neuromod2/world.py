"""A local interface between a resident's verified advice, radio, and host world."""

from .radio import RadioPair
from .society import Advice, AdviceDesk


class WorldPort:
    """Use a separate Memory per resident. The host supplies ticks and observed outcomes."""

    def __init__(self, memory, *, inbox_capacity=256):
        self.memory = memory
        self.advice = AdviceDesk(memory, capacity=inbox_capacity)

    def exchange(self, tick, *, claim=None, rule=None, encode=None, decode=None):
        """Accept one optional claim and return JSON-compatible results for this tick.

        A claim describes a peer's suggestion. The host calls advice.record_probe
        separately after checking it against the actual environment.
        """
        if type(tick) is not int or tick < 0:
            raise ValueError("tick must be a nonnegative integer")
        reply = {}
        if rule is not None:
            reply["action"] = self.advice.rule(rule["domain"], rule["stage"])
        if encode is not None or decode is not None:
            radio = RadioPair.from_memory(self.memory)
            if encode is not None:
                reply["signal"] = list(radio.send((encode["category"], encode["mode"])))
            if decode is not None:
                category, mode = radio.hear(decode)
                reply["meaning"] = {"category": category, "mode": mode}
        if claim is not None:
            self.advice.receive(Advice(tick=tick, **claim))
        reply["ready_for_probe"] = [item.event for item in self.advice.pending(tick)]
        return reply
