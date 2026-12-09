import json
import os

import pytest
import torch
from neuromod2.judan.qwen_executive import (
    FrozenQwen,
    circuit_decision,
    coder_reading,
    decide,
    transformer_scores,
)


class Substitute:
    identity = "test substitute"

    def scores(self, prompt, labels):
        options = json.loads(prompt)["choices"]
        assert list(labels) == [opt["label"] for opt in options]
        # A large first-letter preference and a smaller content preference.
        return [
            100 * (label == "A") + (opt["choice"] == "pass")
            for label, opt in zip(labels, options)
        ]


def test_action_scores_and_executive_are_separate():
    menu = ["attend", "pass", "withdraw"]
    native = [2.0, -3.0, 1.0]
    direct = decide(None, "Class invitation", menu, native)
    assert direct["selected_choice"] == "attend"
    assert direct["executive_scores"] is None
    advised = decide(Substitute(), "Class invitation", menu, native)
    assert advised["selected_choice"] == "pass"
    assert advised["native_index"] == 0 and advised["native_scores"] == native
    assert len(advised["rotations"]) == 3 and advised["executive"] == "test substitute"
    for i in range(3):
        assert sorted(row["choice_indices"][i] for row in advised["rotations"]) == [
            0,
            1,
            2,
        ]


def test_equal_scores_keep_all_tied_choices():
    # Substitute's first-letter bias cancels over all rotations.
    result = decide(Substitute(), "Pick one", ["red", "blue"], [1, -1])
    assert result["max_indices"] == [0, 1]
    assert result["selected_index"] == 0 and result["tie_break"]


def test_invalid_receipts_fail_closed(tmp_path):
    with pytest.raises(FileNotFoundError):
        FrozenQwen(tmp_path)
    (tmp_path / "model.safetensors").write_bytes(b"other weights")
    with pytest.raises(ValueError, match="digest mismatch"):
        FrozenQwen(tmp_path)
    with pytest.raises(ValueError):
        decide(Substitute(), "Pick", ["same", "same"], [1, 0])
    with pytest.raises(ValueError):
        decide(None, "Pick", ["a", "b"], [float("nan"), 0])


def test_r6_channel_projection():
    import numpy as np
    from neuromod2.judan.models import SparseTransformer

    # Small fixture with the real embedding, normalization and vocabulary projection.
    model = SparseTransformer(
        {
            "meta": np.array([0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 16]),
            "W_tok": np.array([[2, 3], [5, 7], [11, 13]]),
            "W_lm": np.array([[1, 4, 3], [5, 2, 6]]),
            "rms_final_g": np.ones(2),
        }
    )
    values = transformer_scores(model, [0, 2], [2, 0])
    assert values == model(torch.tensor([0, 2]))[0][-1, [2, 0]].tolist()
    with pytest.raises(ValueError):
        transformer_scores(model, [0, 2], [-1, 0])


def test_circuit_receipt_distinguishes_proposal_and_native_coder():
    class Native:
        W_tok = torch.zeros(512, 1)

        def __call__(self, ids):
            return torch.zeros(len(ids), 512), []

    class Coder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base = torch.nn.ParameterDict({"E": torch.nn.Parameter(torch.ones(1))})

        def forward(self, ids):
            assert ids.shape == (1, 6)
            return torch.arange(1024)[None]

    class Proposals:
        def propose(self, prompt, max_tokens):
            assert max_tokens == 112
            return "The gates could be X and CX."

    class GateExecutive:
        identity = "fixture"
        backend = Proposals()

        def scores(self, prompt, labels):
            options = json.loads(prompt)["choices"]
            assert all("native_coder_score" in opt for opt in options)
            return [float(json.loads(opt["choice"]) == [["X", 1]]) for opt in options]

    coder = coder_reading(Coder(), "flip")
    assert coder["context_ids"] == [0, 102, 108, 105, 112, 63]
    receipt = circuit_decision(
        Native(), GateExecutive(), "flip", generate=True, coder=coder
    )
    assert receipt["generated_proposal"]["valid_gate_data"] is False
    assert receipt["selected_matches"] == receipt["truth_table_cases"] == 4
    assert receipt["decision"]["native_coder_scores"] == [65.0, 66.0, 67.0]


@pytest.mark.skipif(
    "JUDAN_QWEN_WEIGHTS" not in os.environ, reason="needs the original v33 Qwen weights"
)
def test_local_qwen_checkpoint():
    backend = FrozenQwen(os.environ["JUDAN_QWEN_WEIGHTS"])
    assert not any(p.requires_grad for p in backend.model.parameters())
    assert sum(p.numel() for p in backend.model.parameters()) == 494032768
    receipt = decide(backend, "Select a color.", ["red", "blue"], [0.0, 1.0])
    assert receipt["selected_choice"] in receipt["choices"]
    assert len(receipt["rotations"]) == 2
    assert len({tuple(r["label_scores"]) for r in receipt["rotations"]}) > 1
