"""Act, observe the emitted artifact, and retain only checked settings."""

import json
import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Performance:
    command: object
    observed: object
    attempts: int
    accepted: bool


class Studio:
    def __init__(self, memory, capacity=32):
        if capacity < 1:
            raise ValueError("positive setting capacity required")
        self.db = memory.db
        self.capacity = capacity
        self.db.execute("""CREATE TABLE IF NOT EXISTS n3_settings(
            id INTEGER PRIMARY KEY, instrument TEXT NOT NULL,intent TEXT NOT NULL,command TEXT NOT NULL,
            UNIQUE(instrument,intent))""")

    def setting(self, instrument, intent):
        row = self.db.execute(
            "SELECT command FROM n3_settings WHERE instrument=? AND intent=?",
            (instrument, intent),
        ).fetchone()
        return json.loads(row[0]) if row else None

    def perform(self, instrument, intent, candidates, emit, recognize, *, budget=48):
        if budget < 0:
            raise ValueError("negative performance budget")
        old = self.setting(instrument, intent)
        from itertools import chain, islice

        choices = chain([old] if old is not None else [], candidates)
        tried = set()
        last = Performance(None, None, 0, False)
        for command in islice(choices, budget):
            key = json.dumps(command, allow_nan=False, sort_keys=True)
            if key in tried:
                continue
            tried.add(key)
            observed = emit(command)
            accepted = observed is not None and recognize(observed) == intent
            last = Performance(command, observed, len(tried), accepted)
            if accepted:
                with self.db:
                    self.db.execute(
                        "INSERT OR REPLACE INTO n3_settings(instrument,intent,command) VALUES(?,?,?)",
                        (instrument, intent, key),
                    )
                    self.db.execute(
                        "DELETE FROM n3_settings WHERE id IN (SELECT id FROM n3_settings ORDER BY id DESC LIMIT -1 OFFSET ?)",
                        (self.capacity,),
                    )
                break
            if old is not None and key == json.dumps(old, sort_keys=True):
                with self.db:
                    self.db.execute(
                        "DELETE FROM n3_settings WHERE instrument=? AND intent=? AND command=?",
                        (instrument, intent, key),
                    )
        return last


def tone(command, shift=0.0):
    """32 samples covering a reference window, with a bounded detunable oscillator."""
    frequency = float(np.clip(float(command) + shift, 1, 15))
    if not math.isfinite(frequency):
        raise ValueError("invalid oscillator frequency")
    return np.sin(2 * np.pi * frequency * np.arange(32) / 32).tolist()
