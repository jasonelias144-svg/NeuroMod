import itertools

import pytest
from neuromod2.craft import Form, VerseEditor, Word
from neuromod2.designs import DesignDesk, proposals
from neuromod2.horizon import HorizonPlanner, Step
from neuromod2.practice import Practice
from neuromod2.senses import SensorBank, encode
from neuromod2.studio import Studio, tone

from neuromod2 import Memory


def test_supplied_sensor_reads_a_real_wave():
    bank = SensorBank.packaged()
    assert bank.read(tone(6)).label == "RESOURCE_SIGNAL"
    assert bank.read(tone(2)).label == "HARMONIC_SAFE"
    assert (
        bank.fuse([tone(2)] * 4 + ["calm steady harmonic equilibrium green"])
        == "HARMONIC_SAFE"
    )
    assert bank.fuse([]) is None
    blank = SensorBank(["a", "b"])
    blank.study("book", "a")
    assert blank.read("book").label is None
    assert encode({"untyped": "a"})[0] == "GENERAL"
    with pytest.raises(ValueError):
        encode([float("nan")] * 4)


def test_motor_has_bounded_attempts_invalidates_and_restores(tmp_path):
    db = tmp_path / "local"
    with Memory(db) as m:
        s = Studio(m)
        assert s.perform("bell", "2", range(4), int, str).command == 2
    with Memory(db) as m:
        s = Studio(m)
        assert s.perform("bell", "2", [], int, str).attempts == 1
        result = s.perform(
            "bell", "2", itertools.repeat(2), lambda _: None, str, budget=3
        )
        assert not result.accepted and s.setting("bell", "2") is None
        assert not s.perform("bell", "2", range(4), int, str, budget=0).accepted


def test_practice_requires_an_observed_creation():
    p = Practice({"listening": [], "playing": ["listening"]})
    for _ in range(5):
        p.record("listening", 1, 0)
    assert p.choose() is None and p.progress["listening"].stalled
    with pytest.raises(ValueError):
        p.record("playing", 1, 1)


def test_revise_preserves_suitable_lines_and_abstains():
    words = [
        Word("pale", "ADJ", 1, "ale", "sea"),
        Word("tides", "NOUN", 1, "ides", "sea"),
        Word("turn", "VERB", 1, "urn", "sea"),
        Word("wide", "ADV", 1, "ide", "sea"),
    ]
    e = VerseEditor(words)
    f = Form("sea", (4,), (None,), "P")
    assert e.revise(f, [tuple(words)]) == (tuple(words),)
    assert e.revise(Form("sea", (1,), (None,)), [tuple(words)]) is None


def test_only_verified_designs_persist(tmp_path):
    db = tmp_path / "desk"
    pool = list(proposals([[1, 2], [3, 4]], 2))
    assert len(set(pool)) == 4
    with Memory(db) as m:
        desk = DesignDesk(m, capacity=2)
        selected, n = desk.search(
            "primary",
            pool,
            lambda task, x: sum(x) if task == "side" and x[0] == 2 else None,
            side_briefs=["side"],
        )
        assert n == 4 and selected == {"side": (2, 4)}
    with Memory(db) as m:
        desk = DesignDesk(m, 2)
        assert desk.recall("primary") is None and desk.recall("side") == (2, 4)
        desk.search("side", [], lambda *args: None)
        assert desk.recall("side") is None


def test_failed_action_triggers_a_real_recall():
    original = Step("cross", frozenset(), frozenset({"home"}))
    p = HorizonPlanner(["home"], [original])
    assert p.choose([]) == ("home", ("cross",))
    p.record("home", "cross", False)
    assert p.choose([]) == ("home", ("REVIEW_MEMORY",))
    p.record(
        "home",
        "REVIEW_MEMORY",
        True,
        recalled=[Step("detour", frozenset(), frozenset({"home"}))],
    )
    assert p.choose([]) == ("home", ("detour",))
    assert p.choose({"home"}) == (None, ())
