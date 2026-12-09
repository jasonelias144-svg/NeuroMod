from contextlib import closing
import sqlite3
import pytest
from neuromod2.promotion import PromotionGate
from neuromod2.review_history import ReviewHistory


def test_learn_independent_constraint_and_restore():
    model = PromotionGate()
    model.learn("gain", [(4, False), (5, True)])
    old = model.snapshot()
    model.learn("height", [(1, False), (2, True)])
    grown = PromotionGate(model.snapshot())
    assert grown.approve(dict(height=2, gain=5)) and not grown.approve(
        dict(gain=5, height=1)
    )
    assert not grown.approve(dict(gain=5)) and not grown.approve(
        dict(gain=float("nan"), height=3)
    )
    assert PromotionGate(old).approve(dict(height=1, gain=5))
    with pytest.raises(ValueError):
        grown.learn("height", [(3, False), (4, True)])
    with pytest.raises(ValueError):
        grown.learn("other", [(3, False), (3, True)])


def test_protected_lessons_survive_return_and_flood(tmp_path):
    path = tmp_path / "notes.db"
    with closing(sqlite3.connect(path)) as db:
        ledger = ReviewHistory(db, 2)
        assert ledger.record("source", "hash", protected=True)
        assert ledger.record("low", "seen")
        assert ledger.record("medium", "kept", priority=1)
        assert not ledger.record("source", "spurious")
    with closing(sqlite3.connect(path)) as db:
        ledger = ReviewHistory(db, 2)
        assert ledger.recall("source") == "hash" and ledger.recall("low") is None
        assert ledger.record("medium", "kept", protected=True)
        assert not ledger.record("extra", "cannot fit", priority=99)


def test_construction_gate_preserves_unmodified_software_inputs():
    model = PromotionGate()
    model.learn("gain", [(4, False), (5, True)])
    model.learn("space", [(1, False), (2, True)], scope="construction")
    restored = PromotionGate(model.snapshot())
    assert restored.approve({"gain": 5})
    assert not restored.approve({"gain": 5}, context="construction")
    assert not restored.approve({"gain": 5, "space": 1}, context="construction")
