from types import SimpleNamespace

import pytest

from neuromod2.formless import (
    CameraModel,
    CaseReader,
    FORMS,
    Geometry,
    Mastery,
    Threshold,
)


def test_story_and_camera_remain_distinct_after_restore():
    head = CameraModel.shipped()
    restored = CameraModel(head.snapshot())
    story = [0.1, 0.9, 0.1, 0.1]
    readings = [[0.2, 0.1, 0.9, 0.25]]
    prior = [1, 1, 1, 1]
    result = restored.posterior(story, readings, prior)
    assert result == head.posterior(story, readings, prior)
    assert sum(result) == pytest.approx(1.0) and result[2] > 0.9
    with pytest.raises(ValueError):
        head.posterior(story, readings, [0, 1, 1, 1])


def test_uncertain_case_can_ask_again_and_must_decide_before_deadline():
    reader = CaseReader(CameraModel.shipped())
    obs = SimpleNamespace(
        situation="test",
        inference_cues=[0.25] * 4,
        camera_observations=[[0.5] * 4],
        obs_step=1,
        max_obs_steps=6,
    )
    assert reader.choose_action(obs) == ("OBSERVE", -1)
    obs.max_obs_steps = 2
    assert reader.choose_action(obs)[0] == "EXECUTE"
    reader.learn("test", 2, 0, 0)
    assert reader.prior("test") == [2, 1, 1, 1]
    reader.reset_episode()
    assert reader.prior("test") == [1, 1, 1, 1]


def test_swapping_two_geometry_cue_channels_changes_the_trained_mapping():
    trials = []
    sensors = [
        "turbulence",
        "pressure_wave",
        "obstacle_ahead",
        "corridor_open",
        "ring_active",
    ]
    for i, form in enumerate(FORMS):
        cues = [int(k == i) for k in range(5)]
        trials.append([cues, form, 2])
        trials.append([cues, FORMS[(i + 1) % 5], -5])
    trained = Geometry.fit(trials)
    observation = SimpleNamespace(
        **dict(zip(sensors, [0, 1, 0, 0, 0])), r=4, target_r=5, step=1
    )
    assert trained.choose_action(observation).form == "LINE"
    observation.pressure_wave, observation.obstacle_ahead = 0, 1
    assert trained.choose_action(observation).form == "CIRCLE"


def test_pause_and_recovery_can_be_switched_off_independently():
    obs = SimpleNamespace(
        current_mode="ADAPTING",
        paused_ready=False,
        obs_mode_cues=[0, 1, 0, 0, 0],
        shadow_pressure=0,
    )
    assert Threshold().choose_action(obs) == "PAUSE"
    assert Threshold(False).choose_action(obs) == "GROUNDING"
    obs.paused_ready = True
    assert Threshold().choose_action(obs) == "GROUNDING"
    shock = SimpleNamespace(spiral_direction=-1, dan_rank=3, foundation_depth=4)
    assert Mastery().choose_action(shock) == "REVERSE_SPIRAL"
    assert Mastery(False).choose_action(shock) == "ADVANCE_FORM"
