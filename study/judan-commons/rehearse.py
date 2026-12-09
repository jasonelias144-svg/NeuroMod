"""Replay the original v144 calibration with five operator-written four-note phrases.

From the repository root, install the local neuromod2 package in a CPU PyTorch
environment. JUDAN_FULL_WEIGHTS names the directory with both original NPZs.
The rehearsal used Python 3.12.14, PyTorch 2.8.0+cpu, and NumPy 2.3.5.

    python -m pip install -e ./neuromod2
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python study/judan-commons/rehearse.py \
        "$JUDAN_FULL_WEIGHTS" /tmp/new-v144-rehearsal.sqlite

Supply a new database path each time. The program prints aggregate JSON. The
dated receipt chain in the local SQLite file records the time of this replay.
"""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3

import torch
from neuromod2.judan.commons_learning import Course, fingerprint, packed
from neuromod2.judan.full_parent import load_coder, load_transformer


EVIDENCE_FIELDS = """evidence model transformer_parent coder_parent transformer_parameters coder_parameters tensor
trainable_scalars frozen_scalars training_steps held_out_observations changed_from_parent
transformer_sha_after initial_pitch_sha pitch_sha_after reloaded_after_observations
every_duplicate_skipped frozen_parameters_independently_rehashed prequential_transformer_correct
transformer_targets coder_correct coder_targets holdout_parent_correct holdout_transformer_correct
holdout_transformer_targets holdout_mean_parent_pitch_loss holdout_mean_trained_pitch_loss
retained_probe_top1 retention_probes maximum_probe_logit_drift sqlite_rows semantic_memory_encounters
motif_prior_forecasts motif_prior_correct""".split()


def rehearse_authenticated_parents(weights, checkpoint):
    """Run only on an empty, disposable database, with operator-written calibration notes."""
    if checkpoint.exists():
        raise ValueError("Supply a new disposable rehearsal database")
    model = load_transformer(weights / "golden_414m_v144_weights.npz", stage=None)
    coder = load_coder(weights / "weights_judan_10dan.npz", stage=None)
    rehearsal = "operator-calibration-full-v144"
    probes = [[60,62,65,62], [62,64,67,64], [65,64,60,64], [63,65,68,65], [64,66,69,66]]
    db = sqlite3.connect(checkpoint)
    course = Course(db, rehearsal, model, coder)
    original_readout = course.original_readout.clone()
    for i, notes in enumerate(probes, 1):
        sample = {"edition": rehearsal, "id": i, "observed_at": datetime.now(timezone.utc).isoformat(),
                  "notes": notes, "consent": "teach-score"}
        if i == 3:
            boundary = course.report()
            db.close()
            with torch.no_grad():
                model.W_lm.copy_(original_readout)
            db = sqlite3.connect(checkpoint)
            course = Course(db, rehearsal, model, coder)
            assert course.report() == boundary
        receipt = course.learn(sample, commit_guard=lambda: nullcontext(lambda: True))
        assert course.learn(sample, commit_guard=lambda: nullcontext(lambda: True)) is None
        assert (receipt["kind"] == "holdout") == (i == 5)
    result = course.report()
    assert result["training_steps"] == 4 and result["held_out_observations"] == 1
    assert 0 < result["changed_from_parent"] <= result["trainable_scalars"]
    frozen = fingerprint(model)
    assert all(frozen[k] == v for k, v in course.transformer_hashes.items() if k != "W_lm")
    torch.testing.assert_close(model.W_lm[:,128:], original_readout[:,128:], rtol=0, atol=0)
    assert hashlib.sha256(packed(fingerprint(coder)).encode()).hexdigest() == result["coder_parent"]
    db.close()
    return {"evidence": "Separate operator-written calibration, no resident or live attendance",
            "model": "original full v144 transformer and original full six-token coder",
            "reloaded_after_observations": 2, "every_duplicate_skipped": True,
            "frozen_parameters_independently_rehashed": True, **result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Offline original v144 course rehearsal on operator-created scores.")
    parser.add_argument("weights", type=Path)
    parser.add_argument("new_rehearsal_checkpoint", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    report = rehearse_authenticated_parents(args.weights, args.new_rehearsal_checkpoint)
    print(json.dumps({key: report[key] for key in EVIDENCE_FIELDS}, indent=2, allow_nan=False))
