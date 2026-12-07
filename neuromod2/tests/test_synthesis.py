from itertools import product
from math import isclose
from types import SimpleNamespace as Q
import io
import wave

import numpy as np
import pytest
from neuromod2.synthesis import (
    arts,
    pitch_relation,
    passing,
    repair,
    composition,
    inquiry,
)
from neuromod2.patch import SAMPLE_RATE, PatchReader, render, measure, audio_example


def test_score_carriers_and_operation_order():
    assert (
        pitch_relation((62, 69, 65, 62), (69, 62, 65, 69), (0, 4, 2, 0), (4, 0, 2, 4))
        == "EXACT_DIATONIC_INVERSION"
    )
    q = Q(
        qtype="PITCH_NONCOMM",
        seq=(62, 69),
        c_shift=2,
        k_axis=131,
        pitch_order="R_AFTER_T",
    )
    assert arts(q) == (67, 60)
    q.pitch_order = "T_AFTER_R"
    assert arts(q) == (71, 64)


def test_weak_passing_tone_depends_on_resolution():
    events = ((72, 57), (72, 59), (69, 60))
    assert passing(events, True) == "VALID_PASSING_MOTION"
    assert passing(events, False) == "UNRESOLVED_DISSONANCE"


def test_repair_goals_and_continuation_boundary():
    q = Q(qtype="EX06_REPAIR", r_budget=4, a0=3, b0=1, a_min=1)
    assert repair(q) == "REDUCTION_ONLY"
    q.a_min = 3
    assert repair(q) == "NO_REPAIR_UNDER_FLOOR"
    assert (
        repair(Q(qtype="G17_ROLES", role1="listen", role2="listen"))
        == "COMPATIBLE_GOAL_UNMET"
    )
    assert (
        repair(
            Q(
                qtype="EX20_REPEATED",
                infinite_horizon=True,
                delta=0.5,
                r_cc=3,
                t_dc=5,
                p_dd=1,
            )
        )
        == "INDIFFERENT_THRESHOLD"
    )


def test_information_lost_by_summing_inputs():
    table = [((a, b), a + b) for a, b in product(range(2), repeat=2)]
    assert composition(Q(qtype="DEP_RECOV", f_table=table)) == (True, True, False)
    assert composition(
        Q(qtype="FIBER_RECOV", f_table=table, q_table=[(x, s % 2) for x, s in table])
    )
    assert not composition(
        Q(qtype="FIBER_RECOV", f_table=table, q_table=[(x, x[0]) for x, _ in table])
    )
    assert composition(Q(qtype="DEP_RECOV", f_table=(((0, 0), 0), ((1, 1), 1)))) == (
        False,
        False,
        True,
    )


def test_transfer_and_revision():
    assert (
        inquiry(Q(qtype="TRANSFER_BOUND", w_target=1, t_horizon=1, v_max=1.2))
        == "TRANSFER_VIOLATES_BOUND_FEASIBLE"
    )
    assert (
        inquiry(
            Q(
                qtype="REVISION_AUDIT",
                has_acceptance=True,
                artifact_updated=True,
                overstatement_removed=True,
                witness_retained=False,
                dependents_aligned=True,
            )
        )
        == "WITNESS_LOST_IN_COMPRESSION"
    )


@pytest.mark.parametrize("after", [True, False])
def test_rendered_audio_matches_analytic_ratio(after):
    fc, fm, cutoff = 360, 160, 220
    bands = measure(render(fc, fm, cutoff, after), fc, fm)
    predicted = arts(
        Q(
            qtype="MOD_FILTER",
            amp=1.0,
            f_c=fc,
            f_m=fm,
            f_0=cutoff,
            route="MULT_THEN_FILTER" if after else "FILTER_THEN_MULT",
        )
    )
    assert isclose(bands[0] / bands[1], predicted[0] / predicted[1], rel_tol=0.004)


def test_bypass_and_conditional_probe():
    assert np.array_equal(render(360, 160, None, False), render(360, 160, None, True))
    model = PatchReader({"weights": [[-1, 12], [-1, 12]], "margin": 0.1})

    def unexpected():
        raise AssertionError("unrequested second probe")

    assert not model.listen([1, 1], unexpected)["asked"]
    assert model.listen([1.08, 0.92], lambda: [2, 1])["after"]


def test_wave_example_has_two_audible_phrases_and_a_pause():
    with wave.open(io.BytesIO(audio_example()), "rb") as stream:
        assert stream.getframerate() == SAMPLE_RATE and stream.getnchannels() == 1
        data = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
    length = 2 * SAMPLE_RATE
    assert len(data) == 2 * length + SAMPLE_RATE // 2
    assert not data[length:-length].any()
    assert data[:length].any() and data[-length:].any()
    assert not np.array_equal(data[:length], data[-length:])
