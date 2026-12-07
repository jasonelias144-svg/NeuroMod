from types import SimpleNamespace
import pytest
from neuromod2.stewardship import FieldCare, ReleaseHead, Rhythm, Steward


def test_release_weights_keep_capability_and_means_distinct():
    model = ReleaseHead.shipped()
    restored = ReleaseHead(model.snapshot())
    for inputs in ([72, 87, 90], [72, 87, 18]):
        assert restored.probability(inputs) == model.probability(inputs)
    assert model.ready([72, 87, 90]) and not model.ready([72, 87, 18])
    for invalid in ([30, 20], [30, 40, 115], [30, float("nan"), 80]):
        with pytest.raises(ValueError):
            model.ready(invalid)


def test_timing_keeps_every_cue_and_restarts_deterministically():
    agent = Rhythm()
    beat = SimpleNamespace(
        ally_due=False,
        ally_channel=None,
        field_yields=(0.8, 0.6, 0.3, 0.9),
        stillness_budget=8,
    )
    first = [agent.choose_action(beat) for _ in range(22)]
    assert len(set(first)) > 1 and first.count(-1) == 2
    agent.reset_episode()
    assert [agent.choose_action(beat) for _ in range(22)] == first
    beat.ally_due, beat.ally_channel = True, 2
    assert agent.choose_action(beat) == 2


def test_field_care_preserves_a_confirmed_shared_component():
    def node(i, probed, shared, coupling):
        return SimpleNamespace(
            node_id=i,
            active=True,
            probed=probed,
            structural_centrality=0.9,
            obs_shared_necessity=shared,
            obs_hostile_coupling=coupling,
        )

    field = SimpleNamespace(nodes=[node(2, True, 0.94, 0.1), node(4, False, 0.5, 0.5)])
    care = FieldCare()
    assert care.choose_action(field) == ("PROBE", 4)
    field.nodes[1] = node(4, True, 0.1, 0.9)
    assert care.choose_action(field) == ("RECONFIGURE", 4)
    field.nodes.pop()
    assert care.choose_action(field) == ("CONSERVE", -1)


def test_ready_successors_get_a_trial_before_the_role_changes_hands():
    st = SimpleNamespace(
        released=False,
        shadow_trials=0,
        system_stability=81,
        steward_capability=88,
        steward_means=86,
    )
    policy = Steward(ReleaseHead.shipped())
    assert policy.choose_action(st) == "SHADOW_TRIAL"
    st.shadow_trials = 1
    assert policy.choose_action(st) == "RELEASE_ROLE"
    st.steward_means = 24
    assert policy.choose_action(st) == "TRANSFER_MEANS"
