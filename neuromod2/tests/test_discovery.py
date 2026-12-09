import itertools

import pytest

from neuromod2.discovery import LessonBank, PeerPerspective, investigate, plan
from neuromod2.triage import Triage


def test_checkpoint_decisions_and_missing_or_shifted_values():
    model = Triage.shipped()
    restored = Triage(model.snapshot())
    x = model.center[0].tolist()
    assert model.decide(x) == restored.decide(x)
    assert model.decide(x)["action"] == "answer"
    assert model.decide(x[:-1] + [None]) == {"action": "zoom"}
    assert model.decide(x[:-1] + [x[-1] + 100]) == {
        "action": "flag",
        "reason": "relation",
    }
    assert (
        model.decide(x[:-1] + [x[-1] + 100], check_structure=False)["action"]
        == "answer"
    )
    with pytest.raises(ValueError):
        model.decide([float("nan")] * len(x))


def test_intervention_budget_and_effect_direction():
    samples = [
        (row, 4 * row[1] - 2 * row[3]) for row in itertools.product(range(2), repeat=4)
    ]

    def set_one(index, value):
        row = [0] * 4
        row[index] = value
        return row, 4 * row[1] - 2 * row[3]

    effects, log = investigate(samples, set_one, 40)
    assert effects == pytest.approx([0, 4, 0, -2])
    assert len(log) == 40
    assert all(sum(r[:2] == [i, v] for r in log) == 5 for i in range(4) for v in (0, 1))
    with pytest.raises(ValueError):
        investigate(samples, set_one, 9)


def test_peer_information_and_planning_horizon_change_choices():
    peer = PeerPerspective([[1, 0, 0]], [])
    rooms = [(1, 0, 0), (0.5, 0, 0)]
    assert peer.choice(rooms, {}) == 0
    assert peer.choice(rooms, {"hazard_room": 0}) == 1

    def step(r, pipe, act, storm):
        new = r - (8 if act == "take" else 0) - storm
        return new, pipe, 9 if act == "take" else 0, new < 40

    assert plan(50, (), [0], ("take", "wait"), step) == "take"
    assert plan(50, (), [0, 5], ("take", "wait"), step) == "wait"


def test_salience_survives_turnover_and_recent_ties_win():
    bank = LessonBank()
    bank.observe(3, "rare error")
    for i in range(40):
        bank.observe(1, i)
    assert [r["lesson"] for r in bank.snapshot()] == ["rare error", *range(25, 40)]
