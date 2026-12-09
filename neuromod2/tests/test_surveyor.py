import pytest
from neuromod2.surveyor import Surveyor


def test_rotated_route_and_retained_pace():
    model = Surveyor()
    model.fit_metric([(1, 0, 1), (0, 1, 1), (1, 1, 2)])
    model.calibrate_pace([[0, 2], [0, 2]], "heron", 1200)
    model.calibrate_bend([[3, 0], [0, 4]], "heron", 2100)
    restored = Surveyor(model.snapshot())
    assert restored.duration([[0, -3], [4, 0]], "heron") == 2100
    assert restored.duration([[0, -3], [4, 0]], "kite") == 2800
    with pytest.raises(ValueError):
        model.calibrate_bend([[3, 0], [4, 0]], "heron", 2100)
    with pytest.raises(ValueError):
        model.fit_metric([(1, 0, 1), (2, 0, 4), (3, 0, 9)])
