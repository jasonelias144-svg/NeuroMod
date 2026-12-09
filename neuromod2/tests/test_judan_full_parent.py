"""Offline full-parent reconstruction tests. Large archived weights are optional."""
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from neuromod2.judan import full_parent as fp


class FullParentTest(unittest.TestCase):
    def test_historical_numpy_envelope(self):
        # Independent fixture from the original first two local and central
        # records, with only the end-of-directory count and offsets adjusted.
        arrays = {"meta": np.array([512, 192, 8, 48, 256, 256, 95, 2, 12, 2, 192, 16, 50], np.int64),
                  "coefs": np.array([0.08, 0.35], np.float32)}
        expected = "c185c990917f4e2be357a245308f89c24093889cc4a4843f3970839896552caa"
        self.assertEqual(fp._archive_sha256(arrays), expected)

    def test_rejects_different_parent_before_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "wrong.npz"
            np.savez(path, meta=np.array([512]))
            for loader in (fp.load_coder, fp.load_transformer):
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    loader(path, stage=None)

    def test_growth_and_patch_retain_unmodified_rows(self):
        arrays = {"meta": np.array([9, 2, 1, 1, 3, 3, 2, 1, 2])}
        for block in range(2):
            for name, shape in (("W_gate", (2, 2, 3)), ("W_up", (2, 2, 3)),
                                ("W_down", (2, 3, 2)), ("W_router", (2, 2)),
                                ("b_router", (2,))):
                arrays[f"b{block}_{name}"] = np.ones(shape, np.float32)
        fp._grow(arrays, 1)
        self.assertEqual(arrays["meta"][6], 3)
        rng = np.random.default_rng(145)
        for block in range(2):
            for name in ("W_gate", "W_up"):
                bank = arrays[f"b{block}_{name}"]
                np.testing.assert_array_equal(bank[:-1], 1)
                birth = (rng.standard_normal((2, 3)) * (1.0 / np.sqrt(2))).astype(np.float32)
                np.testing.assert_array_equal(bank[-1], birth)
            np.testing.assert_array_equal(arrays[f"b{block}_W_down"][-1], 0)
            self.assertEqual(arrays[f"b{block}_b_router"][-1], -12)

        original = arrays["b0_W_gate"].copy()
        sink = io.BytesIO()
        np.savez(sink, b0_W_gate__idx=np.array([0]), b0_W_gate__val=np.zeros_like(original[:1]))
        sink.seek(0)
        with np.load(sink, allow_pickle=False) as patch:
            fp._overlay(arrays, patch)
        np.testing.assert_array_equal(arrays["b0_W_gate"][0], 0)
        np.testing.assert_array_equal(arrays["b0_W_gate"][1:], original[1:])


@unittest.skipUnless(os.environ.get("JUDAN_FULL_WEIGHTS"), "Requires original NPZs")
class HistoricalWeightsTest(unittest.TestCase):
    """Set JUDAN_FULL_WEIGHTS to the parent directory, JUDAN_PATCHES to patch root."""
    def setUp(self):
        self.weights = Path(os.environ["JUDAN_FULL_WEIGHTS"])
        self.patches = Path(os.environ.get("JUDAN_PATCHES", self.weights))
        self.parent = self.weights / "golden_414m_v144_weights.npz"
        self.coder = self.weights / "weights_judan_10dan.npz"

    def test_full_transformer(self):
        model = fp.load_transformer(self.parent, self.patches, stage=6)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 182433852)
        for block in model.blocks:
            for bank in block.banks.values():
                self.assertTrue(torch.equal(bank.ids, torch.arange(101)))
        with torch.inference_mode():
            for ids in ([0], [48], [511], [1, 2, 3], list(range(19))):
                main, auxiliary = model(torch.tensor(ids, dtype=torch.long))
                for output in (main, *auxiliary):
                    self.assertEqual(tuple(output.shape), (len(ids), 512))
                    self.assertTrue(torch.isfinite(output).all())

    def test_full_coder(self):
        model = fp.load_coder(self.coder, self.patches, stage=6)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 245914816)
        indices = torch.tensor([[0, 1, 2, 3, 4, 5], [1023, 7, 13, 19, 23, 29]])
        with torch.inference_mode():
            out = model(indices)
        self.assertEqual(tuple(out.shape), (2, 1024))
        self.assertTrue(torch.isfinite(out).all())

    @unittest.skipUnless(os.environ.get("JUDAN_NUMPY_SOURCE"), "Requires archived NumPy forward")
    def test_archived_transformer_parity(self):
        # Reuse the earlier port's reference adapter and the actual historical
        # NumPy forward. Compute and release the reference model before PyTorch.
        study = Path(__file__).resolve().parents[2] / "study/judan"
        with patch.object(sys, "path", [os.environ["JUDAN_NUMPY_SOURCE"], str(study), *sys.path]):
            from verify import native

        stage_env = os.environ.get("JUDAN_TEST_STAGE", "6")
        stage = None if stage_env == "v144" else int(stage_env)
        arrays = fp.reconstruct_transformer(self.parent, self.patches, stage=stage)
        expert_ids = np.arange(arrays["meta"][6])
        for layer in range(arrays["meta"][8]):
            for bank in ("W_gate", "W_up", "W_down"):
                key = f"b{layer}_{bank}"
                arrays[key + "__idx"] = expert_ids
                arrays[key + "__val"] = arrays.pop(key)
        ref = native(arrays, 1)  # use the complete saved metadata for all editions
        del arrays
        singles = range(512) if os.environ.get("JUDAN_ALL_IDS") else (0, 1, 7, 48, 206, 511)
        probes = [[n] for n in singles]
        probes.extend(([0, 1, 2, 511], [48, 49], [17] * 16, list(range(19))))
        expected = []
        for ids in probes:
            main, auxiliary, _ = ref.forward(np.asarray(ids))
            expected.append([main, *auxiliary])
        del ref

        model = fp.load_transformer(self.parent, self.patches, stage=stage)
        heads = ("main", "auxiliary_1", "auxiliary_2")
        maximum = dict.fromkeys(heads, 0.0)
        disagreements = []
        with torch.inference_mode():
            for ids, reference in zip(probes, expected, strict=True):
                main, auxiliary = model(torch.tensor(ids, dtype=torch.long))
                for head, original, tensor in zip(heads, reference, [main, *auxiliary], strict=True):
                    actual = tensor.numpy()
                    row_error = np.max(np.abs(actual - original), axis=1)
                    maximum[head] = max(maximum[head], float(row_error.max()))
                    np.testing.assert_allclose(actual, original, atol=2e-4, rtol=2e-4, equal_nan=False)
                    other = actual.argmax(axis=1)
                    best = original.argmax(axis=1)
                    if stage is None or (stage == 6 and head != "auxiliary_1"):
                        np.testing.assert_array_equal(other, best, err_msg=f"{stage_env} {head} {ids}")
                    for pos in np.flatnonzero(best != other):
                        gap = float(original[pos, best[pos]] - original[pos, other[pos]])
                        if stage == 6:
                            # On a different CPU the two libraries may agree on these
                            # rows. Any actual disagreement must be this same near-tie.
                            self.assertEqual((head, int(pos)), ("auxiliary_1", 0))
                            self.assertIn(ids, ([48], [48, 49]))
                            self.assertEqual({int(best[pos]), int(other[pos])}, {42, 427})
                            self.assertLessEqual(gap, 2e-5)
                        self.assertLessEqual(gap, 2 * row_error[pos])
                        disagreements.append({"input_ids": ids, "head": head, "position_zero_based": int(pos),
                                              "numpy": int(best[pos]), "torch": int(other[pos]),
                                              "numpy_logit_gap": gap, "maximum_row_absolute_error": float(row_error[pos])})
        print(json.dumps({"transformer": stage_env, "probes": len(probes), "positions": sum(map(len, probes)),
                          "vocabulary_size": len(model.W_tok),
                          "parameters": sum(p.numel() for p in model.parameters()),
                          "maximum_absolute_logit_difference_by_head": maximum,
                          "greedy_disagreements": disagreements}))

    def test_archived_coder_parity(self):
        stage_env = os.environ.get("JUDAN_TEST_STAGE", "6")
        ids = np.random.default_rng(1975).integers(0, 1024, (8, 6), dtype=np.int64)
        ids[0] = 0
        ids[1] = 1023
        if stage_env == "v144":
            source = os.environ.get("JUDAN_NUMPY_SOURCE")
            if not source:
                self.skipTest("Requires archived NumPy coder source")
            with patch.object(sys, "path", [source, *sys.path]):
                from neurogenic_coder_weights import NeurogenicCoderNet
            # The original loader also allocates optimizer moments. Its actual
            # forward only needs the seven published parameters and input width.
            native_model = NeurogenicCoderNet.__new__(NeurogenicCoderNet)
            with fp._verified_npz(self.coder, fp.CODER_SHA256) as parent:
                for name in parent.files:
                    setattr(native_model, name, parent[name])
            native_model.in_dim = native_model.W1.shape[0]
            expected, _ = native_model.forward(ids)
            del native_model
            stage = None
        else:
            source = os.environ.get("JUDAN_CODER_REFERENCE")
            if stage_env != "6" or not source:
                self.skipTest("Requires stage 6 and its archived NumPy coder source")
            with patch.object(sys, "path", [source, *sys.path]):
                from reconstruct_judan_coder_r06 import load_and_forward
            with fp._patch(self.patches, 6, fp._CODER_DELTA) as checkpoint:
                packed = io.BytesIO()
                np.savez(packed, **{name: checkpoint[name] for name in checkpoint.files})
            packed.seek(0)
            expected = load_and_forward(self.coder, packed, ids)
            stage = 6
        model = fp.load_coder(self.coder, self.patches, stage=stage)
        with torch.inference_mode():
            actual = model(torch.from_numpy(ids)).numpy()
        np.testing.assert_allclose(actual, expected, atol=2e-3, rtol=2e-4, equal_nan=False)
        np.testing.assert_array_equal(actual.argmax(1), expected.argmax(1))
        print(json.dumps({"coder": stage_env, "contexts": len(ids), "output_width": actual.shape[1],
                          "parameters": sum(p.numel() for p in model.parameters()),
                          "maximum_absolute_logit_difference": float(np.abs(actual - expected).max()),
                          "greedy_ids": actual.argmax(1).tolist()}))


if __name__ == "__main__":
    unittest.main()
