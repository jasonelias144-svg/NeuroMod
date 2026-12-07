from importlib.resources import files
import json
from types import SimpleNamespace

import pytest

from neuromod2.lantern import LanternReader
from neuromod2.patterns import dimension, hysteresis, quotient, sparse


def test_future_values_split_silent_states():
    assert (
        quotient(
            SimpleNamespace(
                qtype="MOORE_COUNT",
                n_states=4,
                f_next=(1, 2, 3, 3),
                task_vals=(0, 0, 0, 1),
            )
        )
        == 4
    )


def test_same_dynamics_different_task():
    q = SimpleNamespace(
        qtype="STOCH_TRADEOFF",
        p_mat=[[0.5, 0.5], [0.5, 0.5]],
        blocks=((0, 1),),
        task_vals=(0, 1),
    )
    assert quotient(q) == "DYN_EXACT_TASK_APPROX"


@pytest.mark.parametrize(
    "noise,expected",
    [(0, "NOISELESS_D1"), (0.1, "PACKING_DOMINATED"), (0.8, "HARD_CEILING_EXCEEDED")],
)
def test_dimension_limits(noise, expected):
    assert (
        dimension(
            SimpleNamespace(
                qtype="REGIME_CLASS", c_classes=9, radius=1.0, sigma=noise, err=0.01
            )
        )
        == expected
    )


def test_task_lost_by_projection():
    q = SimpleNamespace(
        qtype="LINEAR_SVD",
        t_rows=((1.0, 0.0),),
        q_vec=(0.0, 1.0),
        singular_vals=(3.0, 2.0),
        rank_k=1,
    )
    assert sparse(q) == -1
    q.q_vec = (1.0, 0.0)
    assert sparse(q) == 2.0


def test_distinct_relay_states_and_reset():
    q = SimpleNamespace(
        qtype="ID_SEPARATION",
        relays_a=((0.5, -0.5, 1.0),),
        relays_b=((0.5, -0.5, 1.0),),
        inputs_a=(-1.0, 0.8, 0.0),
        inputs_b=(-1.0, -0.8, 0.0),
    )
    assert hysteresis(q) == "SAME_OPERATOR_DIFF_STATE"
    q.inputs_a += (-1.0, 0.0)
    assert hysteresis(q) == "SAME_OPERATOR_SAME_STATE"


def test_restored_readout_compares_two_histories():
    s = json.loads(files("neuromod2").joinpath("lantern.json").read_text())
    model = LanternReader(s)
    a, b = [-1.0, 0.95, 0.0], [-1.0, -0.4, 0.0]
    assert model.snapshot() == s
    assert model.predict(a) - model.predict(b) > 0.65
    assert model.predict(a, False) == model.predict(b, False)
    assert model.predict(a + [-1.0, 0.0]) == model.predict(b)
    with pytest.raises(ValueError):
        model.predict([])
