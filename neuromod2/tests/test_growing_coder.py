import sqlite3

import pytest
import torch
from neuromod2.growing_coder import GrowingCoder, restore, sqlite_tensors


def test_widen_preserves_logits_and_allows_new_features_to_learn():
    torch.manual_seed(27)
    model = GrowingCoder(vocabulary=13, hidden=5, embedding=4, context=2)
    tokens = torch.tensor([[1, 2], [3, 4], [5, 6]])
    before = model(tokens).detach()
    model.widen(9)
    torch.testing.assert_close(model(tokens), before)
    model(tokens).square().mean().backward()
    assert model.output.weight.grad[:, 5:].abs().sum().item() > 0
    with pytest.raises(ValueError):
        model.widen(4)


def test_sqlite_tensor_roundtrip_detects_corruption():
    model = GrowingCoder(8, 4, 3, 2)
    with sqlite3.connect(":memory:") as db:
        records = sqlite_tensors(db, model)
        copy = GrowingCoder(8, 4, 3, 2)
        restore(db, copy, records)
        for a, b in zip(model.parameters(), copy.parameters()):
            assert torch.equal(a, b)
        db.execute("UPDATE coder_tensors SET data=?", (b"missing",))
        with pytest.raises(ValueError, match="Damaged"):
            restore(db, copy, records)
