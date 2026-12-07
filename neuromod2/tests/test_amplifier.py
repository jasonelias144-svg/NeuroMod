import pytest
import torch

from neuromod2.amplifier import Amplifier, fit


@pytest.mark.parametrize("clipped,expected_width", [(True, 2), (False, 0)])
def test_width_tracks_the_response(clipped, expected_width):
    def observations(step, offset):
        rows = []
        for i in range(90):
            x = ((i * step + offset) % 101) / 100
            y = min(0.7, max(0.2, x)) if clipped else x
            rows.append([x, y])
        return rows

    model, trace = fit(observations(13, 1), observations(17, 2))
    arch = model.architecture()
    assert arch["hidden_width"] == expected_width
    assert arch["connections"] == 1 + 2 * expected_width
    assert arch["trainable_scalars"] == 2 + 2 * expected_width
    assert len(trace) == 3
    x = torch.linspace(0, 1, 100, dtype=torch.float64)
    assert torch.allclose(model(x), x.clamp(0.2, 0.7) if clipped else x, atol=1e-7)
    assert torch.equal(model(x), Amplifier(model.snapshot())(x))
