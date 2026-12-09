import pytest

from neuromod2 import Memory
from neuromod2.embodiment import BodyPolicy, Expedition, Recent


def test_default_can_be_restored_and_produces_independent_joints():
    policy = BodyPolicy.shipped()
    other = BodyPolicy.restore(policy.snapshot())
    assert other.joints(0.1, 0.2, 0.1, 0, 0.2) == policy.joints(0.1, 0.2, 0.1, 0, 0.2)
    assert len(set(policy.joints(0, 0, 0, 0, 0))) > 2
    assert policy.joints(0.1, 0, 0, 0, 0) != policy.joints(0.1, 0, 0, 0, 1)


def test_reopening_history_controls_only_the_opt_in_prior(tmp_path):
    path = tmp_path / "resident.db"
    with Memory(path) as mem:
        resident = Expedition(mem)
        resident.finish("navigator", 0.5)
        with pytest.raises(ValueError):
            resident.finish("manta", 1.1)
    with Memory(path) as mem:
        on, off = Expedition(mem), Expedition(mem, transfer=False)
        assert on.history == off.history
        assert on.caution == 0.5 and off.caution == 0
        for agent in (on, off):
            assert agent.room(1, "library", [], ["library"], False) == ("engage", 1)
        for i in range(10):
            on.finish("manta", i / 10)
        assert len(on.history) == 4


def test_chart_overwrites_a_changed_echo_and_bounds_its_size(tmp_path):
    with Memory(tmp_path / "dive.db") as mem:
        agent = Expedition(mem)
        agent.dive((0, 0), [((1, 0), "REEF_WALL", 0)])
        assert agent.dive((0, 0), [((1, 0), "OPEN_WATER", 0.7)])[0] == "probe"
        assert agent.chart[1, 0] == ("OPEN_WATER", 0.7)
        assert agent.dive((0, 0), [((1, 0), "OPEN_WATER", 0.7)])[0] == "glide"
        for i in range(100):
            agent.dive((i, 0), [((i, 0), "OPEN_WATER", 0)])
        assert len(agent.chart) <= 48 and len(agent.visits) <= 48
    table = Recent(2)
    table.update([(1, 0), (2, 0), (1, 1), (3, 0)])
    assert list(table) == [1, 3]
