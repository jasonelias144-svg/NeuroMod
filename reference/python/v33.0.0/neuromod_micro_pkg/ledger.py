"""Strict O(1) bounded memory ledger (max_entries=16)."""
import kernel
MAX_ENTRIES = 16
class MicroLedger:
    def __init__(self, cap=MAX_ENTRIES):
        self.cap = cap
        self.records = {}
    def add_scored(self, key, scores, weights):
        val = kernel.weighted_salience(scores, weights)
        if key not in self.records and len(self.records) >= self.cap:
            victim = min(self.records, key=lambda k: self.records[k])
            del self.records[victim]
        self.records[key] = val
        return val
