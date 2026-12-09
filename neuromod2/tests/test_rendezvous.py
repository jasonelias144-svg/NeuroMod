import pytest
from neuromod2.rendezvous import Rendezvous


def test_scoped_consolidation_survives_loss_of_temporary_state():
    head = Rendezvous()
    head.learn_clock([(1, 3, 2), (4, 3, -1)])
    head.observe_duration("cycle", 9000)
    head.observe_duration("walker", 15000)
    before = head.snapshot()
    head.consolidate("cycle")
    assert head.wait(50000, 75000, "cycle") == 16000
    assert head.wait(50000, 75000, "walker") == 10000
    state = head.snapshot()
    assert before["stable"] != state["stable"] and before["clock"] == state["clock"]
    state["fast"] = [0] * 4
    cold = Rendezvous(state)
    assert cold.wait(50000, 75000, "walker") == 25000
    assert cold.wait(50000, 75000, "cycle") == 16000
    assert cold.wait(50000, 50001, "cycle") == 0


def test_clock_rejects_ambiguous_training():
    with pytest.raises(ValueError):
        Rendezvous().learn_clock([(2, 2, 0), (3, 3, 0)])
