import pytest
from neuromod2.errands import RouteCost


def test_cost_transfer_preserves_entry_and_distinguishes_the_price_of_a_stop():
    direct = ["a", "d"]
    detour = ["a", "b", "d"]
    before = RouteCost([1, 0])
    model = RouteCost(before.snapshot())
    for _ in range(100):
        model.train_cost([1, 1], 3.5, 0.4)
        model.train_cost([1, 0], 1, 0.4)
    assert before.choose([direct, detour], "b") == 0
    assert model.choose([direct, detour], "b") == 1
    assert model.choose([direct, detour]) == 0
    assert model.choose([direct, ["a", "b", "c", "e", "d"]], "b") == 0
    assert RouteCost(model.snapshot()).snapshot() == model.snapshot()


def test_route_shape_and_stop_at_endpoints():
    assert RouteCost.features(["a", "b"], "a") == [1, 0]
    assert RouteCost.features(["a", "b"], "b") == [1, 0]
    assert RouteCost.features(["a", "b"], "c") == [1, 1]
    with pytest.raises(ValueError):
        RouteCost([1, float("nan")])
