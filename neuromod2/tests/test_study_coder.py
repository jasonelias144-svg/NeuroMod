import pytest
import torch
from neuromod2.growing_coder import GrowingCoder, WorkshopCoder
from neuromod2.study_coder import StudyCoder, open_commission, seal


def test_growth_preserves_existing_readout_and_trains_conventions_separately():
    tokens = {s: i for i, s in enumerate(["<PAD>", "<UNK>", "&", "|", "^"])}
    prev = WorkshopCoder(GrowingCoder(5, 8, 4), tokens)
    prev.learn_examples([("&", "AND"), ("|", "OR"), ("^", "XOR")])
    old = prev.scores("&").detach()
    new = StudyCoder.continue_from(prev, 12)
    torch.testing.assert_close(new.scores("&"), old)
    new.learn_convention("dusk", True)
    assert new.complement("dusk") and not new.complement("dawn")
    torch.testing.assert_close(new.scores("&"), old)


def test_changed_commission_stops_before_workbench():
    q = {"gates": [["OR", "A", "B"]], "budget": 1}
    digest = seal(q)
    calls = []
    open_commission(q, digest, calls.append)
    assert len(calls) == 1
    q["budget"] = 2
    with pytest.raises(ValueError, match="after sealing"):
        open_commission(q, digest, calls.append)
    assert len(calls) == 1
