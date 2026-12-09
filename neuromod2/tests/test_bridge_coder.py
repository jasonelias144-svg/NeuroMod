import sqlite3
from contextlib import closing

import pytest
import torch
from neuromod2.bridge_coder import BridgeCoder
from neuromod2.growing_coder import GrowingCoder
from neuromod2.telemetry_bridge import ingest


def test_two_switches_identify_a_station_but_one_does_not():
    model = BridgeCoder(GrowingCoder(8, 16), {})
    pairs = [([1, 0, 1, 0], [0, 0, 1, 1]), ([0, 0, 1, 1], [0, 1, 0, 1])]
    before = model.decoders["garden"].weight.detach().clone()
    assert not model.calibrate("garden", pairs[:1])
    assert torch.equal(before, model.decoders["garden"].weight)
    assert model.calibrate("garden", pairs)
    assert model.decode("garden", [1, 0, 0, 0]) == [0, 0, 1, 0]
    assert model.decode("gallery", [1, 0, 0, 0]) == [1, 0, 0, 0]


def test_batch_retention_ties_and_atomic_rejection():
    rows = [{"event_key": str(i), "language": "js", "salience": 1} for i in range(18)]
    with closing(sqlite3.connect(":memory:")) as db:
        saved = ingest(db, reversed(rows))
        assert [r[0] for r in saved] == sorted(r["event_key"] for r in rows)[:16]
        with pytest.raises(ValueError):
            ingest(db, [{**rows[0], "salience": 0}, {**rows[-1], "salience": True}])
        assert ingest(db, []) == saved
