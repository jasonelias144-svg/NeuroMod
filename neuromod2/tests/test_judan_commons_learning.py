"""Small fixed fixtures exercise the same persistence path as the full-weight course."""
import copy
from contextlib import contextmanager, nullcontext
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
        r = learner.learn(event(i, root=60+i), commit_guard=lambda: nullcontext(lambda: True))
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
    assert learner.learn(event(5, 65), commit_guard=lambda: nullcontext(lambda: True)) is None
    assert learner.learn(event(6), commit_guard=lambda: nullcontext(lambda: False)) is None
    assert learner.report() == final
    db.close()
    db = sqlite3.connect(tmp_path / "memory.sqlite")
    restored = Course(db, "fixture", model, coder)
    assert restored.report() == final
    with pytest.raises(ValueError, match="changed or appeared"):
        restored.learn(event(5, 9), commit_guard=lambda: nullcontext(lambda: True))
    with pytest.raises(ValueError, match="teach-score"):
        restored.learn({**event(6), "consent": False}, commit_guard=lambda: nullcontext(lambda: True))
    with pytest.raises(ValueError, match="teach-score"):
        restored.learn({**event(6), "edition": "other"}, commit_guard=lambda: nullcontext(lambda: True))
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
    adapter = SimpleNamespace(course_feed=get_feed, course_visit=visit,
                              course_commit_guard=lambda *a, **kw: nullcontext(lambda: True))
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
        control.learn(event(i), commit_guard=lambda: nullcontext(lambda: True))
        if i == 3:
            def interrupted():
                raise RuntimeError("interrupted before committing")
            with pytest.raises(RuntimeError):
                restarting.learn(event(i), commit_guard=lambda: nullcontext(interrupted))
            db.close()
            db = sqlite3.connect(tmp_path / "restart.sqlite")
            restarting = Course(db, "fixture", original_model, original_coder)
        restarting.learn(event(i), commit_guard=lambda: nullcontext(lambda: True))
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
        receipt = learner.learn(event(key), commit_guard=lambda: nullcontext(lambda: True))
        assert receipt["changed_scalars"] == 0
    assert learner.report()["last_source_id"] == 2
    assert learner.report()["zero_change_training_steps"] == 2
    db.close()


def test_closed_course_reconciles_source_grants(tmp_path):
    path = tmp_path / "readback.sqlite"
    db = sqlite3.connect(path)
    course = Course(db, "fixture", *course_models())
    course.learn(event(1), commit_guard=lambda: nullcontext(lambda: True))
    db.close()
    feed = {"edition": "fixture", "events": [event(1), event(2)]}
    assert source_readback(path, feed) == {
        "eligible_source_scores": 2, "matching_consumed": 1, "eligible_unprocessed": 1,
    }
    feed["events"][0]["notes"][0] = 40
    with pytest.raises(ValueError, match="original edition feed"):
        source_readback(path, feed)


def test_source_write_lock_is_held_through_checkpoint_commit(tmp_path):
    source_path = tmp_path / "world.sqlite"
    source = sqlite3.connect(source_path)
    contender = sqlite3.connect(source_path, timeout=0)
    source.execute("CREATE TABLE desk(eligible INTEGER NOT NULL)")
    with source:
        source.execute("INSERT INTO desk VALUES(1)")
    course_db = sqlite3.connect(tmp_path / "course.sqlite")
    course = Course(course_db, "fixture", *course_models())

    @contextmanager
    def guard():
        source.execute("BEGIN IMMEDIATE")
        try:
            yield lambda: source.execute("SELECT eligible FROM desk").fetchone() == (1,)
        finally:
            source.rollback()

    competing_writes = []
    def on_commit(sql):
        if sql == "COMMIT":
            try:
                with contender:
                    contender.execute("UPDATE desk SET eligible=0")
            except sqlite3.OperationalError as exc:
                competing_writes.append(str(exc))
            else:
                competing_writes.append("committed")
    course_db.set_trace_callback(on_commit)
    assert course.learn(event(1), commit_guard=guard)
    assert competing_writes == ["database is locked"]
    with contender:
        contender.execute("UPDATE desk SET eligible=0")
    assert course.learn(event(2), commit_guard=guard) is None
    assert course.report()["last_source_id"] == 1
    course_db.close()
    source.close()
    contender.close()
