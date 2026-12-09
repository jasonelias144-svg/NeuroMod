import pytest
from neuromod2.greeting import Greeting
from neuromod2.multiverse_rules import pin_status
from types import SimpleNamespace


def test_inclusive_earshot_and_strict_integer_expiry_survive_learning():
    model = Greeting()
    model.fit_boundary(0, [(0, False), (1, True)])
    entry = model.snapshot()
    model.fit_boundary(1, [(18.0, True)])
    assert model.snapshot() == entry
    model.fit_boundary(1, [(18.0, True), (18.01, False)])
    assert model.choose(0, 0) == "quiet"
    assert model.choose(1, 18) == "chime"
    assert model.choose(1, 18.01) == "wave"
    assert Greeting(model.snapshot()).choose(-1, 1) == "quiet"
    assert Greeting(entry).choose(1, 30) == "chime"
    with pytest.raises(ValueError):
        model.fit_boundary(1, [(18, False), (18, True)])


def test_directory_reports_depth_before_missing_and_does_not_loop():
    query = SimpleNamespace(
        start_dir="a",
        target="book",
        directories=(
            ("a", (), ("b", "unknown")),
            ("b", (), ("a", "c")),
            ("c", (), ("d",)),
            ("d", (), ("e",)),
        ),
    )
    assert pin_status(query) == "depth_blocked"
