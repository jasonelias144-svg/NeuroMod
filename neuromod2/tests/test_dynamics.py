from itertools import product
from math import cosh, isclose, pi, sinh
from types import SimpleNamespace

import pytest
from neuromod2.dynamics import (
    FeedbackHead,
    capture,
    dynamics,
    feedback_regime,
    lattice,
    phase_lock,
    scaling,
    subspaces,
)


@pytest.mark.parametrize(
    "gain,immediate,delayed",
    [
        (1.25, "ASYMPTOTIC_DECAY", "OSCILLATORY_GROWTH"),
        (1, "ASYMPTOTIC_DECAY", "BOUNDED_PERSISTENCE"),
        (0, "BOUNDED_PERSISTENCE", "BOUNDED_PERSISTENCE"),
    ],
)
def test_delay_changes_gain_window(gain, immediate, delayed):
    assert feedback_regime("IMMEDIATE", gain) == immediate
    assert feedback_regime("DELAYED", gain) == delayed


def test_lock_threshold_and_radial_recovery():
    assert phase_lock(2, 1) == ("MARGINAL", pi / 2)
    assert phase_lock(0, 0) == ("NEUTRAL", 0)
    assert phase_lock(-3, 1)[1] < 0
    assert dynamics(
        SimpleNamespace(kind="LIMIT_CYCLE", delta_r=0.1, delta_theta=0.3)
    ) == (True, False)


def test_capture_reconstructs_a_held_trajectory():
    initial, v, omega, dt, hold = 0.4, -0.6, 1.7, 0.3, 0.1
    offset = initial - hold
    x = hold + offset * cosh(omega * dt) + v / omega * sinh(omega * dt)
    dx = omega * offset * sinh(omega * dt) + v * cosh(omega * dt)
    assert isclose(
        capture(
            SimpleNamespace(
                kind="TWO_SAMPLE_XI",
                omega0=omega,
                delta=dt,
                p_hold=hold,
                x_minus=initial,
                x_plus=x,
            )
        ),
        x + dx / omega,
    )


def test_handover_with_unobserved_interval():
    q = SimpleNamespace(
        kind="GAP_HANDOVER", omega0=1, b=0.5, d_max=0.1, xi_hat=0.25, eps=0.1, tau=0
    )
    assert capture(q)
    q.tau = 1
    assert not capture(q)


def test_lattices_and_correlations():
    assert subspaces("E0", "EPLUS", "EMINUS") == (False, False)
    assert subspaces("E0", "E0", "E1") == (True, True)
    q = SimpleNamespace(
        kind="GRADED_ALGEBRA", algebra="FUZZY_MINMAX", u_val=0.3, op="AND_COMP"
    )
    assert lattice(q) == 0.3
    q.algebra = "CLASSICAL_PROB"
    assert lattice(q) == 0
    assert (
        lattice(
            SimpleNamespace(kind="HEYTING_NEG", n_levels=4, x_level=1, op="DOUBLE_NEG")
        )
        == 3
    )
    assert (
        lattice(SimpleNamespace(kind="JOINT_QUBIT", exp_zz=1, exp_xx=-1)) == "PHI_MINUS"
    )


def test_critical_limit_preserves_amplitude_and_field():
    q = SimpleNamespace(
        kind="G21_SCALING", a_amp=2, b_amp=3, alpha=0.5, beta=1, r_exp=2
    )
    assert scaling(q) == ("FINITE_POSITIVE", 12)
    assert scaling(
        SimpleNamespace(kind="EX13_MIDPOINT", q_left=-1, q_right=1, a_dist=2)
    ) == (True, False, -0.5)


def test_feedback_fit_and_frozen_replay():
    data = [
        [[p, n, 1, n - (p if lag else n)] for p, n in product((-1, 1), repeat=2)]
        for lag in (0, 1)
    ]
    model = FeedbackHead(FeedbackHead.fit(data).snapshot())
    for whole in (True, False):
        assert model.choose([1, 1, 0.5, 0, -0.25], 0.5, whole)["regime"] == 1
        assert model.choose([1, 1, 0.5, 0.25, 0.125], 0.5, whole)["regime"] == 0
    with pytest.raises(ValueError):
        model.choose([1, 2], 0.5)
