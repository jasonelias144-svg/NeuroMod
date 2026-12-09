"""Public interfaces for the NeuroMod2 v1 Python edition."""

from importlib.metadata import version

from .model import BinaryNeuron
from .resident import Resident
from .routing import Assembly, Limits, Office, Reply
from .storage import Memory

__version__ = version("neuromod2")
__all__ = [
    "Assembly",
    "BinaryNeuron",
    "Limits",
    "Memory",
    "Office",
    "Reply",
    "Resident",
    "__version__",
]
