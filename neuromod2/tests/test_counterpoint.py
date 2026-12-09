import pytest
import torch
from neuromod2.counterpoint import MotifEar
from neuromod2 import developmental_math as dm


def test_growth_preserves_a_transposed_subject_and_rejects_cross_voice_impostor():
    ear = MotifEar()
    ear.learn("subject", [[60, 62, 68, 67], [62, 64, 70, 69]])
    entry = ear.snapshot()
    ear.learn("inversion", [[62, 60, 54, 55], [72, 70, 64, 65]])
    restored = MotifEar(ear.snapshot())
    assert entry["subjects"]["subject"] == restored.snapshot()["subjects"]["subject"]
    assert sum(p.numel() for p in restored.parameters()) == 6
    frames = [("a", 60), ("b", 62), ("a", 68), ("b", 67)]
    assert list(restored.listen(frames)) == []
    assert [h.name for h in restored.listen(frames, separate=False)] == ["subject"]
    assert [h.name for h in restored.listen(("b", p) for p in [56, 54, 48, 49])] == [
        "inversion"
    ]
    with pytest.raises(ValueError):
        ear.learn("subject", [[60, 62, 68, 67], [62, 64, 70, 69]])
    with pytest.raises(ValueError):
        ear.learn("disagreement", [[60, 62, 68, 67], [62, 64, 70, 72]])


def test_consolidated_encoder_keeps_weights_while_probe_adapts():
    model = dm.FeatureTrunk(2, seed=7)
    model.encoder_frozen = True
    encoder = model.encoder.detach().clone()
    decoder = model.decoder.detach().clone()
    model.step_train([1.0, -1.0], 1)
    assert torch.equal(model.encoder, encoder)
    assert not torch.equal(model.decoder, decoder)
