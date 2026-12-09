import pytest
import torch
from neuromod2.growing_coder import GrowingCoder
from neuromod2.runtime_coder import RuntimeCoder
from neuromod2.study_coder import StudyCoder


def test_runtime_growth_retains_previous_house_and_language():
    tokens = {s: i for i, s in enumerate(("<PAD>", "<UNK>", "&", "|", "^"))}
    earlier = StudyCoder(GrowingCoder(5, 8, 4), tokens)
    earlier.learn_examples([("&", "AND"), ("|", "OR"), ("^", "XOR")])
    earlier.learn_convention("dawn", True)
    with torch.no_grad():
        old = earlier.scores("&").clone()
        logits = earlier.coder(earlier.encode("&")).clone()
    resident = RuntimeCoder.from_study(earlier)
    assert resident.complement("dawn") and not resident.complement("dusk")
    torch.testing.assert_close(old, resident.scores("&"))
    torch.testing.assert_close(logits, resident.coder(resident.encode("&")))


def test_repair_transfers_to_a_different_requested_table():
    model = RuntimeCoder(GrowingCoder(5, 8, 4), {})
    target = [0, 0, 0, 0]
    model.learn_repairs(
        [
            (target, target, "keep"),
            ([1, 1, 1, 1], target, "invert"),
            ([0, 0, 1, 1], target, "xor_a"),
            ([0, 1, 0, 1], target, "xor_b"),
        ]
    )
    assert model.select_repair([1, 1, 0, 1], [1, 0, 0, 0]) == "xor_b"
    with pytest.raises(ValueError):
        model.select_repair([1, 0], [0, 0])
