"""Check resident binding and dynamic ONNX batches with a small honest graph."""

import json

import numpy as np
import pytest
import torch
from neuromod2.growing_coder import GrowingCoder


def test_resident_graph_binding(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from neuromod2.portable_graph import graph_bytes
    from neuromod2.portable_studio import Studio, digest

    coder = GrowingCoder(vocabulary=8, hidden=9, embedding=4)
    graph = graph_bytes(coder, 7)
    raw = json.dumps(["<PAD>", "<UNK>", "a", "b", "c", "d", "e", "f"]).encode()
    (tmp_path / "vocabulary.json").write_bytes(raw)
    for seed in (7, 19):
        (tmp_path / f"coder-{seed}.onnx").write_bytes(graph)
    manifest = {
        "release": "33.0.0",
        "residents": {"7": digest(graph), "19": digest(graph)},
        "vocabulary_sha256": digest(raw),
    }
    (tmp_path / "index.json").write_text(json.dumps(manifest))
    studio = Studio(tmp_path)
    assert studio.residents == (7, 19)
    for rows in (1, 7):
        ids = torch.arange(rows * 6).reshape(rows, 6) % 8
        expected = coder(ids).detach().numpy()
        actual = studio.session(7).run(["logits"], {"ids": ids.numpy()})[0]
        np.testing.assert_allclose(expected, actual, atol=1e-6)
    assert len(studio.complete(7, "a b??")["tokens"]) == 5
    with pytest.raises(ValueError, match="different resident"):
        studio.session(19)
    (tmp_path / "coder-7.onnx").write_bytes(graph + b".")
    with pytest.raises(ValueError, match="checksum"):
        Studio(tmp_path).session(7)
