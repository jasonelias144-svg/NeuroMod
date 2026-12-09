from types import SimpleNamespace
import numpy as np
import pytest

from neuromod2.sovereignty import AlertReader, FrameReader, ScaleKeeper, TokenMemory


def test_a_grounded_alert_can_change_the_first_decision():
    model = AlertReader({"weights": [0, 0, 0, 0, 0, 0, -4], "uncertainty": 0.2})
    obs = SimpleNamespace(signatures=[0.4] * 5, self_marker=0.3, paused_clear=False)
    assert model.choose_action(obs) == "PAUSE_VERIFY"
    obs.paused_clear = True
    obs.self_marker = 0.9
    assert model.choose_action(obs) == "ALLOW"
    assert AlertReader(model.snapshot()).probability(
        [0.4] * 5 + [0.9]
    ) == model.probability([0.4] * 5 + [0.9])
    with pytest.raises(ValueError):
        model.probability([float("nan")] * 6)


def test_old_token_can_be_relearned_without_erasing_others():
    p = TokenMemory()
    p.symbols = ["ANTIBODY_1", "ANTIBODY_0", None, None]
    before = SimpleNamespace(
        epitope=[0.9, 0.1, 0.1, 0.1],
        probe_signal=0.1,
        twin_lock=0.12,
        sequenced_antibody=None,
        integrity=90,
    )
    action = p.choose_action(before)
    p.observe(before, action, SimpleNamespace(integrity=79))
    assert p.symbols == [None, "ANTIBODY_0", None, None] and p.resamples == 1
    assert p.choose_action(before) == "SAMPLE_ANTIGEN"
    p.observe(
        before, "SAMPLE_ANTIGEN", SimpleNamespace(sequenced_antibody="ANTIBODY_3")
    )
    assert p.choose_action(before) == "ANTIBODY_3"
    p.reset_episode()
    assert p.symbols == [None] * 4


def test_frame_remembers_only_confirmed_sequence_in_this_episode():
    signal = [0.2, 0.18, 0.22, 0.28, 0.62]
    model = FrameReader(np.array([[1, 1, 1, 1, 1]] * 4 + [signal]))
    first = SimpleNamespace(
        frame_rigidity=0.2,
        consensus_echo=0.18,
        artificial_urgency=0.22,
        boundary_nudge=0.28,
        provenance_trust=0.62,
        step_idx=0,
        sovereignty=90,
    )
    assert model.choose_action(first) == "ACCEPT_GENUINE"
    model.observe(first, "ACCEPT_GENUINE", first)
    assert model.choose_action(first) == "RESET_BASELINE"
    model.reset_episode()
    assert model.choose_action(first) == "ACCEPT_GENUINE"


def test_scales_distinguish_local_pressure_and_alarm():
    state = SimpleNamespace(
        infection=[0.1, 0.2, 0.35, 0.1, 0.1],
        inflammation=[0.1, 0.9, 0.1, 0.1, 0.1],
        immunity=[0.5] * 5,
    )
    assert ScaleKeeper(1.0).choose_action(state) == "TREG_CALM_1"
    assert ScaleKeeper(1.0, calm=False).choose_action(state) == "CONTAIN_2"
