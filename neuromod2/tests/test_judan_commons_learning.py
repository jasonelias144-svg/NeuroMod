"""Small fixed fixtures exercise the same persistence path as the full-weight course."""
import copy
import sqlite3
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from neuromod2.judan.commons_learning import Course, attend, audit, source_readback


class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.W_tok = nn.Parameter(torch.randn(512, 8))
        self.W_lm = nn.Parameter(torch.randn(8, 512) * .01)

    def forward(self, ids):
        return self.W_tok[ids] @ self.W_lm, []


class Coder(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = nn.ParameterDict({k: torch.randn(shape) for k, shape in (
            ("W1", (12, 2)), ("E", (512, 2)), ("b_out", (512,)))})

    def forward(self, ids):
        value = self.base["E"][ids].flatten(1) @ self.base["W1"]
        return value @ self.base["E"].T + self.base["b_out"]


def course_models():
    torch.manual_seed(144)
    return Transformer(), Coder()


def event(i, root=60):
    return {"edition": "fixture", "id": i, "observed_at": "2026-12-09T20:01:00+00:00",
            "consent": "teach-score", "notes": [root, root+2, root+4, root+2]}


def test_checkpoint_replay_holdout_semantic_recall_and_rollback(tmp_path):
    model, coder = course_models()
    db = sqlite3.connect(tmp_path / "memory.sqlite")
    learner = Course(db, "fixture", copy.deepcopy(model), copy.deepcopy(coder))
    initial = learner.report()
    assert initial["observations"] == 0
    for i in range(1, 6):
        r = learner.learn(event(i, root=60+i), permitted=lambda: True)
        assert r["coder_correct"] == (r["coder_fourth_pitch"] == 62+i)
        assert r["motif_forecast_correct"] == (i > 1)
        assert (r["pitch_sha_before"] == r["pitch_sha_after"]) == (i == 5)
    final = learner.report()
    assert final["sqlite_rows"] == {"lessons": 5, "motifs": 1, "checkpoint": 1}
    assert final["semantic_memory_encounters"] == final["training_steps"] == 4
    assert final["held_out_observations"] == 1
    assert 0 < final["changed_from_parent"] <= final["trainable_scalars"]
    torch.testing.assert_close(learner.model.W_tok, model.W_tok, rtol=0, atol=0)
    torch.testing.assert_close(learner.model.W_lm[:,128:], model.W_lm[:,128:], rtol=0, atol=0)
    for actual, original in zip(learner.coder.parameters(), coder.parameters()):
        torch.testing.assert_close(actual, original, rtol=0, atol=0)
    assert learner.learn(event(5, 65), permitted=lambda: True) is None
    assert learner.learn(event(6), permitted=lambda: False) is None
    assert learner.report() == final
    db.close()
    db = sqlite3.connect(tmp_path / "memory.sqlite")
    restored = Course(db, "fixture", model, coder)
    assert restored.report() == final
    with pytest.raises(ValueError, match="changed or appeared"):
        restored.learn(event(5, 9), permitted=lambda: True)
    with pytest.raises(ValueError, match="teach-score"):
        restored.learn({**event(6), "consent": False}, permitted=lambda: True)
    with pytest.raises(ValueError, match="teach-score"):
        restored.learn({**event(6), "edition": "other"}, permitted=lambda: True)
    with db:
        db.execute("UPDATE motifs SET encounters=100")
    with pytest.raises(ValueError, match="Semantic memory"):
        audit(db)
    db.close()


def test_scheduled_pause_and_cutoff_do_not_create_training_or_attendance():
    db = sqlite3.connect(":memory:")
    learner = Course(db, "fixture", *course_models())
    current = dict(edition="fixture", schema="commons.native-course/v1", state="scheduled",
                   participant=False, invitation=False, choices=[], events=[], slot=None)
    calls = []
    def get_feed(world, after_event, learner):
        return {**current, "events": [e for e in current["events"] if e["id"] > after_event]}
    def visit(world, choice, slot, digest, learner):
        calls.append((choice, slot, learner))
        current.update(participant=True, invitation=False)
    adapter = SimpleNamespace(course_feed=get_feed, course_visit=visit)
    for state in ("scheduled", "paused", "closed"):
        current.update(state=state)
        assert attend(learner, adapter, None) == state
    assert not calls
    current.update(state="running", invitation=True, choices=["attend", "pass"], slot=2,
                   events=[event(1)])
    attend(learner, adapter, None)
    attend(learner, adapter, None)
    assert calls == [("attend", 2, "full-v144")]
    assert learner.report()["training_steps"] == 1


def test_reloaded_worker_continues_identically_after_crash(tmp_path):
    original_model, original_coder = course_models()
    db = sqlite3.connect(tmp_path / "restart.sqlite")
    uninterrupted_db = sqlite3.connect(":memory:")
    control = Course(uninterrupted_db, "fixture", copy.deepcopy(original_model), copy.deepcopy(original_coder))
    restarting = Course(db, "fixture", copy.deepcopy(original_model), copy.deepcopy(original_coder))
    for i in range(1, 7):
        control.learn(event(i), permitted=lambda: True)
        if i == 3:
            def interrupted():
                raise RuntimeError("interrupted before committing")
            with pytest.raises(RuntimeError):
                restarting.learn(event(i), permitted=interrupted)
            db.close()
            db = sqlite3.connect(tmp_path / "restart.sqlite")
            restarting = Course(db, "fixture", original_model, original_coder)
        restarting.learn(event(i), permitted=lambda: True)
    a, b = control.report(), restarting.report()
    for key in ["transformer_sha_after", "pitch_sha_after", "sqlite_rows", "semantic_memory_encounters",
                "holdout_mean_parent_pitch_loss", "holdout_mean_trained_pitch_loss", "changed_from_parent"]:
        assert a[key] == b[key]
    db.close()
    uninterrupted_db.close()


def test_finite_zero_gradient_does_not_block_later_receipts():
    model, coder = course_models()
    with torch.no_grad():
        model.W_tok.zero_()
    db = sqlite3.connect(":memory:")
    learner = Course(db, "fixture", model, coder)
    for key in (1, 2):
        receipt = learner.learn(event(key), permitted=lambda: True)
        assert receipt["changed_scalars"] == 0
    assert learner.report()["last_source_id"] == 2
    assert learner.report()["zero_change_training_steps"] == 2
    db.close()


def test_closed_course_reconciles_source_grants(tmp_path):
    path = tmp_path / "readback.sqlite"
    db = sqlite3.connect(path)
    course = Course(db, "fixture", *course_models())
    course.learn(event(1), permitted=lambda: True)
    db.close()
    feed = {"edition": "fixture", "events": [event(1), event(2)]}
    assert source_readback(path, feed) == {
        "eligible_source_scores": 2, "matching_consumed": 1, "eligible_unprocessed": 1,
    }
    feed["events"][0]["notes"][0] = 40
    with pytest.raises(ValueError, match="original edition feed"):
        source_readback(path, feed)


def rehearse_authenticated_parents(weights, checkpoint):
    """Run only on an empty, disposable database, with operator-written calibration notes."""
    from datetime import datetime, timezone
    import hashlib
    from neuromod2.judan.commons_learning import fingerprint, packed
    from neuromod2.judan.full_parent import load_coder, load_transformer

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
        receipt = course.learn(sample, permitted=lambda: True)
        assert course.learn(sample, permitted=lambda: True) is None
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
    import argparse
    import json
    import os
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Offline original v144 course rehearsal on operator-created scores.")
    parser.add_argument("weights", type=Path)
    parser.add_argument("new_rehearsal_checkpoint", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    print(json.dumps(rehearse_authenticated_parents(args.weights, args.new_rehearsal_checkpoint),
                     indent=2, allow_nan=False))
