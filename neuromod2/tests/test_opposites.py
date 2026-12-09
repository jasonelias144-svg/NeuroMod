from itertools import product
from math import cos, isclose, pi
from types import SimpleNamespace

import numpy as np
import pytest

from neuromod2.opposites import (
    BridgeHead,
    classify,
    endpoints,
    partition,
    phase_minimum,
    transform,
    joint_answer,
)


def test_unknown_is_distinct_from_neither_and_scope_matters():
    def classify_one(p, q):
        return classify(
            SimpleNamespace(
                active_subset=("x", "extra"),
                eligible_subset=("x",),
                p_obs={"x": p, "extra": 0},
                q_obs={"x": q, "extra": 0},
            )
        )

    assert classify_one(1, 0) == "COMPLEMENTARY"
    assert classify_one(None, 0) == "UNRESOLVED"
    assert classify_one(0, 0) == "CONTRARY"
    assert classify_one(1, 1) == "SUBCONTRARY"


def test_equal_orbit_counts_different_partitions_and_order():
    a, b = (partition(name) for name in ("C6_ROTATION", "C2_3_COMMUTING_8"))
    assert len(a) == len(b) == 14 and set(a) != set(b)
    assert len(partition("G24_FULL_24")) == 8
    x = (1, 0, 0, 0, 0, 0)
    assert transform(x, ("T", "R")) != transform(x, ("R", "T"))
    assert transform(x, ("T", "Tinv")) == x


def test_projection_collision():
    for parity, label in [(0, "EVEN_PARITY"), (1, "ODD_PARITY")]:
        rows = [x for x in product(range(2), repeat=3) if sum(x) % 2 == parity]
        assert len({r[:2] for r in rows}) == 4
        assert joint_answer(
            SimpleNamespace(kind="PARITY_JOINT", observed_bits=rows, test_bit=(0, 0, 0))
        ) == (label, parity == 0)


@pytest.mark.parametrize(
    "weights", [(1, 1, 1), (0.9, 1.3, 1.1), (8, 0.2, 1), (0.2, 3, 3)]
)
def test_three_phase_solution_against_independent_grid(weights):
    anchor = 0.34
    a, b, c = weights
    x, y = phase_minimum(anchor, weights)
    energy = (
        a * (1 + cos(x - anchor)) + b * (1 + cos(x - y)) + c * (1 + cos(y - anchor))
    )
    grid = np.linspace(0, 2 * pi, 201)
    energies = (
        a * (1 + np.cos(grid[:, None] - anchor))
        + b * (1 + np.cos(grid[:, None] - grid))
        + c * (1 + np.cos(grid - anchor))
    )
    assert energy <= energies.min() + 1e-10
    if weights == (1, 1, 1):
        assert isclose(energy, 1.5)


def test_fine_trajectory_and_empty_history():
    f = {"a": "b1", "b1": "b1", "b2": "c", "c": "c"}
    view = {"a": "A", "b1": "B", "b2": "B", "c": "C"}
    assert endpoints(f, view, "AB") and endpoints(f, view, "BC")
    assert not endpoints(f, view, "ABC") and not endpoints(f, view, "")
    f["a"] = "b2"
    assert endpoints(f, view, "ABCC") == {"c"}


def test_bridge_fitted_values_and_port_permutation():
    rows = [[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 1]]
    head = BridgeHead.fit(rows)
    restored = BridgeHead(head.snapshot())
    assert restored([[1, 1], [0, 0]]).item() > 0.5
    assert restored([[0, 1], [1, 0]]).item() < 0.5
    assert restored([[1, 0], [0, 1]]).item() == restored([[0, 1], [1, 0]]).item()
    with pytest.raises(ValueError):
        restored([[1, 2]])


def test_arbitrary_ternary_subset_is_not_the_full_cube():
    q = SimpleNamespace(
        kind="PARITY_JOINT", observed_bits=[(0, 0, 0), (0, 0, 1)], test_bit=(1, 1, 1)
    )
    assert joint_answer(q) == ("OTHER_RELATION", False)
