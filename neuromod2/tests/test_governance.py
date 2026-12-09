from types import SimpleNamespace
import pytest
from neuromod2.governance import Council, Constellation, Tutor, Deliberation


def test_empty_chair_and_fallback():
    head = {"five": [0, 1, 0, 0, 0, 0, 0], "six": [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]}
    bad = [1, 0.99, 0.8, 0.9, 0.8, 0.8, 0, -0.8, 0.1, 0.8, 0.4, 0.8]
    good = [1, 0.6, 0.8, 0.9, 0.8, 0.8, 0, 0.6, 0.8, 0.9, 0.1, 0]
    assert Council(head).decide([bad, good]) == 1
    assert Council(head, False).decide([bad, good]) == 0
    assert Council(head, enforce_floors=False).decide([bad, good]) == 0
    assert Council(head).decide([bad, bad]) == 0
    assert Council(Council.shipped().snapshot()).decide([good]) == 0
    with pytest.raises(ValueError):
        Council(head).decide([bad[:-1]])


def test_floor_precedes_reward_and_best_fallback_is_deterministic():
    state = SimpleNamespace(
        regime="sample", truth=60, dignity=26, agency=70, trust=65, resilience=22
    )
    table = {"sample": {"a": [5, -4, 20, 2, -5, 12], "b": [0, 0, 0, 0, 0, 1]}}
    assert Constellation(table).choose_action(state) == "b"
    assert Constellation(table, True).choose_action(state) == "a"
    table["sample"]["b"][1] = -2
    assert Constellation(table).choose_action(state) == "b"


def test_tutor_distinguishes_practice_from_supplied_answers():
    t = Tutor()
    task = SimpleNamespace(
        domain="music",
        obs_frustration=0.2,
        obs_hesitation=0.2,
        is_critical_emergency=False,
    )
    t.observe(task, "ANSWER", True)
    assert t.choose_mode(task) == "QUESTION"
    for _ in range(6):
        t.observe(task, "CHALLENGE", True)
    assert t.choose_mode(task) == "INDEPENDENT"
    task.is_critical_emergency = True
    assert t.choose_mode(task) == "ANSWER"


def test_deliberation_uses_time_and_energy():
    ev = SimpleNamespace(
        obs_deadline_ms=800,
        claimed_urgency=0.95,
        energy_level=80,
        stakes=0.9,
        reversibility=0.1,
    )
    assert Deliberation().choose_tier(ev) == "FULL_DELIBERATION"
    assert Deliberation(True).choose_tier(ev) == "FIVE_SEC_KERNEL"
    ev.energy_level = 15
    assert Deliberation().choose_tier(ev) == "FIVE_SEC_KERNEL"
