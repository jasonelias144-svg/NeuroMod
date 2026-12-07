import hashlib
import sqlite3
from contextlib import closing

import pytest

from neuromod2.inquiry import (
    CommonsSteward,
    Journal,
    Perspective,
    PerspectiveLedger,
    synthesize,
)
from neuromod2.oak import OakArchive, OakRecall


def test_sealed_shard_recovers_only_from_verified_backup(tmp_path):
    rows = [(0, 1, [1.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0, 0.0])]
    archive = OakArchive.restore(tmp_path, [rows])
    archive.save_year(0, rows)
    with pytest.raises(ValueError, match="different snapshot"):
        archive.save_year(0, [(0, 1, [1.0, 0.0], [1.0] * 6)])
    with closing(archive.catalog()) as db:
        (sig,) = db.execute("SELECT digest FROM years WHERE year=0").fetchone()
    data = tmp_path / (sig + ".sqlite")
    data.write_bytes(b"missing page")
    with OakRecall(archive, [0]) as model:
        assert model.predict(0, 1, [1.0, 0.0]) == rows[0][-1]
    assert hashlib.sha256(data.read_bytes()).hexdigest() == sig
    data.unlink()
    (tmp_path / (sig + ".backup")).write_bytes(b"broken backup")
    with pytest.raises(ValueError, match="neither"):
        archive.open_year(0)
    assert not data.exists()


def test_immutable_observation_survives_a_model_change_and_reopen(tmp_path):
    model = Perspective.shipped()
    x = [0.25] * 12
    path = tmp_path / "history.sqlite"
    with closing(sqlite3.connect(path)) as db:
        ledger = PerspectiveLedger(db)
        ledger.observe("once", 1, x)
        ledger.revisit(model)
    with closing(sqlite3.connect(path)) as db:
        ledger = PerspectiveLedger(db)
        ledger.observe("once", 1, x)
        with pytest.raises(ValueError, match="cannot change"):
            ledger.observe("once", 0, x)
        ledger.revisit(model)
        assert list(ledger.records()) == [
            {"id": "once", "context": 1, "x": x, "predictions": [model.predict(x, 1)]}
        ]
        other = Perspective.restore(model.snapshot())
        import torch

        with torch.no_grad():
            other.head.weight.zero_()
            other.head.weight[(model.predict(x, 1) + 1) % 4, 0] = 1
        with pytest.raises(ValueError, match="another interpretation"):
            ledger.revisit(other)


def test_partner_filter_anchor_and_observed_distress():
    assert synthesize([0, 1, 0], [[0, -2, 0.6]], {1: 0.2}) == [0.0, 0.0, 0.6]
    journal = Journal(3)
    for i in range(15):
        journal.add(i, i % 3)
    assert (
        len(journal.entries) == 3
        and journal.entries[0][0] == 0
        and journal.entries[-1][0] == 14
    )
    steward = CommonsSteward()
    obs = [("a", 0.8, "EXTRACT_GREEDY", 0.1)]
    assert steward.choose(obs, 0.9) == ("CONTRIBUTE_FAIR", None)
    assert steward.choose(obs, 0.9) == ("ENFORCE_BOUNDARY", "a")
    assert steward.choose([("b", 0.3, "LOW_CONTRIBUTION_CRISIS", 0.8)], 0.9) == (
        "MUTUAL_AID",
        "b",
    )
