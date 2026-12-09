"""Continual pitch prediction by the original full v144 models at an enrolled Commons desk.

Each four-note teach-score receipt supplies three causal next-note targets. MIDI
pitches occupy token IDs 0..127 in this transfer task. Only the first 128
columns of the transformer's existing vocabulary readout receive SGD updates.
Every fifth observation is reserved prospectively for evaluation only.
The frozen coder separately predicts the fourth note from three zero pads and
the first three notes. Neither model executes programs. Interval triples are
transposition-independent semantic memories, consulted before adding a score.
"""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sqlite3
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F


# These fixed contexts occur in the archived independent Judan replay. Preserve
# the original full model's predictions as a behavioral retention control.
PROBES = ((153, 153), (272, 272), (391, 391), (510, 510))
LEARNER = "full-v144"
SCHEMA = "commons.native-course/v1"
ALGORITHM = "full-v144-midi-next-note/1"
RATE = .002


def packed(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def tensor_bytes(tensor):
    return tensor.detach().cpu().contiguous().numpy().astype("<f4", copy=False).tobytes()


def fingerprint(model):
    """Per-parameter hashes; avoid copying either complete multi-gigabyte model."""
    rows = {}
    for name, value in model.named_parameters():
        array = value.detach().cpu().contiguous().numpy().astype("<f4", copy=False)
        rows[name] = [list(array.shape), sha(memoryview(array).cast("B"))]
    return rows


def score_event(edition, source):
    """Keep only the expressly offered score, its provenance, and observation time."""
    if source.get("edition") != edition or source.get("consent") != "teach-score":
        raise ValueError("Expected a teach-score receipt from this edition")
    event_id, notes = source.get("id"), source.get("notes")
    if type(event_id) is not int or event_id <= 0:
        raise ValueError("Invalid source receipt number")
    if not isinstance(notes, list) or len(notes) != 4 or any(
        type(n) is not int or not 0 <= n < 128 for n in notes
    ):
        raise ValueError("Expected four MIDI pitches")
    observed = source.get("observed_at")
    if not isinstance(observed, str) or datetime.fromisoformat(observed).utcoffset() is None:
        raise ValueError("Expected the original timezone-aware observation time")
    return {"edition": edition, "id": event_id, "observed_at": observed,
            "notes": notes, "consent": "teach-score"}


class Course:
    def __init__(self, db, edition, transformer, coder):
        if not edition:
            raise ValueError("Expected the edition ID")
        self.db = db
        self.edition = edition
        self.model = transformer.eval().requires_grad_(False)
        self.coder = coder.eval().requires_grad_(False)
        self.readout = self.model.W_lm
        if self.readout.dtype != torch.float32 or self.readout.shape[1] < 512:
            raise ValueError("Unexpected full-transformer vocabulary readout")
        context, remainder = divmod(self.coder.base["W1"].shape[0], self.coder.base["E"].shape[1])
        if remainder or context < 3 or self.coder.base["b_out"].numel() < 128:
            raise ValueError("Unexpected coder context or vocabulary")
        self.padding = [0] * (context - 3)
        self.readout.requires_grad_(True)
        self.transformer_hashes = fingerprint(self.model)
        coder_hash = sha(packed(fingerprint(self.coder)).encode())
        self.initial_slice = tensor_bytes(self.pitch_weights)
        self.original_readout = self.readout.detach().clone()
        self.identity = {
            "algorithm": ALGORITHM, "edition": edition, "learner": LEARNER,
            "transformer_parent": sha(packed(self.transformer_hashes).encode()),
            "coder_parent": coder_hash, "tensor": "W_lm[:,0:128]",
            "slice_shape": list(self.pitch_weights.shape), "learning_rate": RATE,
            "initial_pitch_sha": sha(self.initial_slice), "held_out_every": 5,
            "retention_contexts": [list(seq) for seq in PROBES],
            "transformer_parameters": sum(p.numel() for p in self.model.parameters()),
            "coder_parameters": sum(p.numel() for p in self.coder.parameters()),
            "trainable_scalars": self.pitch_weights.numel(),
        }
        self.identity["frozen_scalars"] = (self.identity["transformer_parameters"]
                                           + self.identity["coder_parameters"]
                                           - self.identity["trainable_scalars"])
        self.reference = self.probe_logits()
        db.executescript("""
            CREATE TABLE IF NOT EXISTS checkpoint(
                singleton INTEGER PRIMARY KEY CHECK(singleton=1), identity TEXT NOT NULL,
                cursor INTEGER NOT NULL, weights BLOB NOT NULL, weight_sha TEXT NOT NULL,
                transformer_sha TEXT NOT NULL, chain TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS lessons(
                id INTEGER PRIMARY KEY, observed_at TEXT NOT NULL, score TEXT NOT NULL,
                source_sha TEXT NOT NULL, receipt TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS motifs(
                rise1 INTEGER, rise2 INTEGER, rise3 INTEGER, encounters INTEGER NOT NULL,
                PRIMARY KEY(rise1,rise2,rise3));
        """)
        with db:
            db.execute("INSERT OR IGNORE INTO checkpoint VALUES(1,?,0,?,?,?,?)", (
                packed(self.identity), self.initial_slice, sha(self.initial_slice),
                self.identity["transformer_parent"], sha(packed(self.identity).encode()),
            ))
        self.restore()
        audit(db)

    @property
    def pitch_weights(self):
        return self.readout[:, :128]

    def digest(self):
        rows = self.transformer_hashes.copy()
        rows["W_lm"] = [list(self.readout.shape), sha(tensor_bytes(self.readout))]
        return sha(packed(rows).encode())

    def restore(self):
        identity, cursor, blob, expected, full, chain = self.db.execute(
            "SELECT identity,cursor,weights,weight_sha,transformer_sha,chain FROM checkpoint"
        ).fetchone()
        if identity != packed(self.identity):
            raise ValueError("Edition, parent checkpoint or learning algorithm changed")
        if sha(blob) != expected:
            raise ValueError("Stored pitch readout digest mismatch")
        with torch.no_grad():
            values = np.frombuffer(blob, dtype="<f4").reshape(self.pitch_weights.shape).copy()
            self.pitch_weights.copy_(torch.from_numpy(values))
        if self.digest() != full:
            raise ValueError("Restored transformer digest mismatch")
        return cursor, chain

    @torch.no_grad()
    def probe_logits(self):
        return torch.stack([self.model(torch.tensor(tokens))[0][-1] for tokens in PROBES])

    def learn(self, raw, *, commit_guard):
        """Commit one lesson, its memory, and its trained readout atomically."""
        event = score_event(self.edition, raw)
        event_id, notes = event["id"], event["notes"]
        source_sha = sha(packed(event).encode())
        self.db.execute("BEGIN IMMEDIATE")
        try:
            cursor, chain = self.restore()
            if event_id <= cursor:
                old = self.db.execute("SELECT source_sha FROM lessons WHERE id=?", (event_id,)).fetchone()
                if old != (source_sha,):
                    raise ValueError("Source receipt changed or appeared out of order")
                self.db.rollback()
                return None
            prior = self.db.execute("SELECT count(*) FROM lessons").fetchone()[0]
            holdout = (prior + 1) % self.identity["held_out_every"] == 0
            intervals = [b-a for a, b in zip(notes, notes[1:])]
            prediction = self.db.execute("""
                SELECT rise3 FROM motifs WHERE rise1=? AND rise2=?
                ORDER BY encounters DESC, rise3 ASC LIMIT 1
            """, intervals[:2]).fetchone()
            with torch.no_grad():
                logits = self.coder(torch.tensor([self.padding + notes[:3]]))
                coder_pitch = int(logits[0, :128].argmax())
            x = torch.tensor(notes[:3])
            targets = torch.tensor(notes[1:])
            main = self.model(x)[0][:, :128]
            before = F.cross_entropy(main, targets)
            prev = tensor_bytes(self.pitch_weights)
            if not holdout:
                gradient, = torch.autograd.grad(before, self.readout)
                if not bool(torch.isfinite(gradient).all()):
                    raise ArithmeticError("Nonfinite readout gradient")
                with torch.no_grad():
                    self.pitch_weights.add_(gradient[:, :128], alpha=-RATE)
            with torch.no_grad():
                updated = self.model(x)[0][:, :128]
                loss = float(F.cross_entropy(updated, targets))
                probes = self.probe_logits()
            blob = tensor_bytes(self.pitch_weights)
            changed = int(np.count_nonzero(np.frombuffer(blob, "<f4") != np.frombuffer(prev, "<f4")))
            if not np.isfinite(loss):
                raise ArithmeticError("Readout update failed")
            holdout_comparison = {}
            if holdout:
                with torch.no_grad():
                    parent = torch.func.functional_call(
                        self.model, {"W_lm": self.original_readout}, (x,)
                    )[0][:, :128]
                holdout_comparison = {
                    "parent_correct": int((parent.argmax(1) == targets).sum()),
                    "parent_pitch_loss": float(F.cross_entropy(parent, targets)),
                }
            receipt = {
                **holdout_comparison,
                "kind": "holdout" if holdout else "training",
                "processed_at": datetime.now(timezone.utc).isoformat(),
                "source_sha": source_sha, "previous_chain": chain,
                "pitch_sha_before": sha(prev), "pitch_sha_after": sha(blob),
                "transformer_sha_after": self.digest(), "changed_scalars": changed,
                "changed_from_parent": int(np.count_nonzero(
                    np.frombuffer(blob, "<f4") != np.frombuffer(self.initial_slice, "<f4"))),
                "pitch_loss_before": float(before.detach()), "pitch_loss_after": loss,
                "prequential_transformer_correct": int((main.argmax(1) == targets).sum()),
                "transformer_targets": 3, "coder_fourth_pitch": coder_pitch,
                "coder_correct": coder_pitch == notes[3], "motif_forecast_available": bool(prediction),
                "motif_forecast_correct": bool(prediction and prediction[0] == intervals[2]),
                "retained_probe_top1": int((probes.argmax(1) == self.reference.argmax(1)).sum()),
                "retention_probes": len(PROBES),
                "maximum_probe_logit_drift": float((probes-self.reference).abs().max()),
            }
            encoded = packed(receipt)
            self.db.execute("INSERT INTO lessons VALUES(?,?,?,?,?)", (
                event_id, event["observed_at"], packed(notes), source_sha, encoded,
            ))
            if not holdout:
                self.db.execute("""
                    INSERT INTO motifs VALUES(?,?,?,1) ON CONFLICT(rise1,rise2,rise3)
                    DO UPDATE SET encounters=encounters+1
                """, intervals)
            self.db.execute("""
                UPDATE checkpoint SET cursor=?,weights=?,weight_sha=?,transformer_sha=?,chain=?
                WHERE singleton=1
            """, (event_id, blob, sha(blob), receipt["transformer_sha_after"], sha(encoded.encode())))
            # Hold the source edition's writer lock from the final consent read
            # through our checkpoint commit. Source writers never acquire this
            # checkpoint's lock. No model computation occurs under both locks.
            with commit_guard() as permitted:
                if permitted():
                    self.db.commit()
                    return receipt
            self.db.rollback()
            self.restore()
            return None
        except BaseException:
            self.db.rollback()
            self.restore()
            raise

    def report(self):
        self.restore()
        result = audit(self.db)
        result["changed_from_parent"] = int(np.count_nonzero(
            np.frombuffer(self.initial_slice, "<f4") != self.pitch_weights.detach().numpy().ravel()
        ))
        return result


def audit(db):
    """Replay stored receipt hashes, verify semantic memory, report aggregate evidence."""
    identity_raw, cursor, weights, weight_sha, full, chain = db.execute(
        "SELECT identity,cursor,weights,weight_sha,transformer_sha,chain FROM checkpoint"
    ).fetchone()
    identity = json.loads(identity_raw)
    previous = sha(identity_raw.encode())
    pitch = identity["initial_pitch_sha"]
    expected_motifs = {}
    observations = []
    last_id = 0
    before = identity["transformer_parent"]
    for key, observed, score, source_sha, raw in db.execute(
        "SELECT id,observed_at,score,source_sha,receipt FROM lessons ORDER BY id"
    ):
        notes = json.loads(score)
        source = score_event(identity["edition"], {"edition": identity["edition"], "id": key,
                             "notes": notes, "consent": "teach-score", "observed_at": observed})
        receipt = json.loads(raw)
        holdout = (len(observations) + 1) % identity["held_out_every"] == 0
        if (source_sha != sha(packed(source).encode()) or receipt["source_sha"] != source_sha
                or receipt["previous_chain"] != previous or receipt["pitch_sha_before"] != pitch
                or receipt["kind"] != ("holdout" if holdout else "training")):
            raise ValueError("Course receipt chain mismatch")
        if holdout:
            if receipt["pitch_sha_after"] != pitch or receipt["transformer_sha_after"] != before:
                raise ValueError("A held-out observation changed the checkpoint")
        else:
            motif = tuple(b-a for a, b in zip(notes, notes[1:]))
            expected_motifs[motif] = expected_motifs.get(motif, 0) + 1
        previous, pitch = sha(raw.encode()), receipt["pitch_sha_after"]
        before, last_id = receipt["transformer_sha_after"], key
        observations.append((observed, receipt))
    actual_motifs = {tuple(row[:3]): row[3] for row in db.execute("SELECT * FROM motifs")}
    if actual_motifs != expected_motifs:
        raise ValueError("Semantic memory does not match the training receipts")
    if (chain != previous or sha(weights) != pitch or weight_sha != pitch
            or cursor != last_id or before != full):
        raise ValueError("Final checkpoint diverges from the receipt chain")
    receipts = [r for _, r in observations]
    heldout = [r for r in receipts if r["kind"] == "holdout"]
    return {
        **identity, "last_source_id": cursor, "receipt_chain": chain,
        "observations": len(receipts), "training_steps": len(receipts)-len(heldout),
        "held_out_observations": len(heldout), "unique_motifs": len(actual_motifs),
        "zero_change_training_steps": sum(r["changed_scalars"] == 0 for r in receipts
                                         if r["kind"] == "training"),
        "semantic_memory_encounters": sum(actual_motifs.values()),
        "sqlite_rows": {"lessons": len(receipts), "motifs": len(actual_motifs), "checkpoint": 1},
        "changed_from_parent": receipts[-1]["changed_from_parent"] if receipts else 0,
        "first_processed_at": receipts[0]["processed_at"] if receipts else None,
        "last_processed_at": receipts[-1]["processed_at"] if receipts else None,
        "first_observation": observations[0][0] if receipts else None,
        "last_observation": observations[-1][0] if receipts else None,
        "transformer_sha_after": full, "pitch_sha_after": pitch,
        "prequential_transformer_correct": sum(r["prequential_transformer_correct"] for r in receipts),
        "transformer_targets": 3*len(receipts), "coder_correct": sum(r["coder_correct"] for r in receipts),
        "coder_targets": len(receipts),
        "holdout_transformer_correct": sum(r["prequential_transformer_correct"] for r in heldout),
        "holdout_transformer_targets": 3*len(heldout),
        "holdout_parent_correct": sum(r["parent_correct"] for r in heldout),
        "holdout_mean_parent_pitch_loss": (sum(r["parent_pitch_loss"] for r in heldout)
                                          / len(heldout)) if heldout else None,
        "holdout_mean_trained_pitch_loss": (sum(r["pitch_loss_before"] for r in heldout)
                                           / len(heldout)) if heldout else None,
        "motif_prior_forecasts": sum(r["motif_forecast_available"] for r in receipts),
        "motif_prior_correct": sum(r["motif_forecast_correct"] for r in receipts),
        "retained_probe_top1": receipts[-1]["retained_probe_top1"] if receipts else len(PROBES),
        "retention_probes": len(PROBES),
        "maximum_probe_logit_drift": receipts[-1]["maximum_probe_logit_drift"] if receipts else 0.,
    }


def load_adapter(world):
    path = world.parent / "course_feed.py"
    spec = importlib.util.spec_from_file_location("course_feed", path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(world.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    return module


def snapshot(adapter, world, edition, after):
    view = adapter.course_feed(world, after_event=after, learner=LEARNER)
    if view["edition"] != edition or view["schema"] != SCHEMA:
        raise ValueError("Unexpected edition or course feed")
    return view


def live(view):
    return view["state"] == "running" and view["participant"] is True


def attend(course, adapter, world):
    cursor, _ = course.restore()
    view = snapshot(adapter, world, course.edition, cursor)
    if view["state"] == "running" and view["invitation"] and "attend" in view["choices"]:
        # This is an operator-enrolled technical participant. A visit receipt is
        # separate from an observation, and only offered scores can train.
        evidence = sha(packed({"kind": "operator-enrolled", "slot": view["slot"],
                               "identity": course.identity}).encode())
        try:
            adapter.course_visit(world, "attend", view["slot"], evidence, learner=LEARNER)
        except ValueError:
            refreshed = snapshot(adapter, world, course.edition, cursor)
            if refreshed["invitation"] and refreshed["slot"] == view["slot"]:
                raise
            return refreshed["state"]
        view = snapshot(adapter, world, course.edition, cursor)
    if live(view):
        for event in view["events"]:
            def guard():
                return adapter.course_commit_guard(world, learner=LEARNER, source_event=event,
                                                   expected_slot=view["slot"])
            if course.learn(event, commit_guard=guard) is None:
                break
    return view["state"]


def read_checkpoint(path, *, report=False):
    if not path.exists():
        return None
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro", uri=True)) as reader:
        reader.execute("BEGIN")
        if not reader.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='checkpoint'").fetchone():
            return None
        row = reader.execute("SELECT cursor,identity FROM checkpoint WHERE singleton=1").fetchone()
        if row is None:
            return None
        return audit(reader) if report else (row[0], json.loads(row[1])["edition"])


def source_readback(checkpoint, feed):
    """Reconcile the consumed source hashes with the edition's actual authorized feed."""
    eligible = {}
    for raw in feed["events"]:
        event = score_event(feed["edition"], raw)
        if event["id"] in eligible:
            raise ValueError("Duplicate source receipt in course feed")
        eligible[event["id"]] = sha(packed(event).encode())
    consumed = {}
    if checkpoint.exists():
        with closing(sqlite3.connect(checkpoint.as_uri()+"?mode=ro", uri=True)) as db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='lessons'").fetchone():
                consumed = dict(db.execute("SELECT id,source_sha FROM lessons"))
    if any(eligible.get(key) != digest for key, digest in consumed.items()):
        raise ValueError("A consumed score disagrees with the original edition feed")
    return {"eligible_source_scores": len(eligible), "matching_consumed": len(consumed),
            "eligible_unprocessed": len(eligible)-len(consumed)}


def main():
    if sys.argv[1:2] == ["--audit"]:
        parser = argparse.ArgumentParser(description="Verify a course checkpoint and its teaching receipts.")
        parser.add_argument("--audit", type=Path, required=True)
        parser.add_argument("--world-db", type=Path)
        args = parser.parse_args()
        path = args.audit.resolve(strict=True)
        report = read_checkpoint(path, report=True)
        if report is None:
            parser.error("No initialized course checkpoint in this file")
        if args.world_db:
            world = args.world_db.resolve(strict=True)
            view = snapshot(load_adapter(world), world, report["edition"], 0)
            report["source_readback"] = source_readback(path, view)
        print(packed(report), flush=True)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", type=Path, required=True)
    parser.add_argument("--coder", type=Path, required=True)
    parser.add_argument("--edition-root", type=Path, required=True)
    parser.add_argument("--world-db", type=Path, required=True)
    parser.add_argument("--edition-id", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=15.)
    args = parser.parse_args()
    if not 1 <= args.poll_seconds <= 300:
        parser.error("--poll-seconds must be in [1,300]")
    os.umask(0o077)
    torch.set_num_threads(1)
    from .full_parent import load_coder, load_transformer

    world = args.world_db.resolve(strict=True)
    dest = args.checkpoint.resolve()
    if dest == world:
        parser.error("The course checkpoint requires its own SQLite file")
    adapter = load_adapter(world)

    def inspect():
        previous = read_checkpoint(dest)
        if previous and previous[1] != args.edition_id:
            raise ValueError("Existing checkpoint belongs to another edition")
        return snapshot(adapter, world, args.edition_id, previous[0] if previous else 0)

    def due(view):
        return view["state"] == "running" and (view["invitation"] or (live(view) and view["events"]))

    def output(view):
        attendance = {k: view[k] for k in ("attended_slots", "first_visit", "last_visit") if k in view}
        result = {"state": view["state"], "attendance": attendance,
                  "unprocessed_eligible_scores": len(view["events"]),
                  "course": read_checkpoint(dest, report=True)}
        if view["state"] == "closed":
            result["source_readback"] = source_readback(dest, snapshot(adapter, world, args.edition_id, 0))
        print(packed(result), flush=True)

    while True:
        view = inspect()
        if due(view):
            # One lease per course even if two launch requests arrive together.
            with open(str(dest)+".lock", "a") as guard:
                try:
                    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    print("Existing course worker holds the lease", flush=True)
                    return
                if due(inspect()):
                    transformer = load_transformer(args.golden, args.edition_root, stage=None)
                    coder = load_coder(args.coder, args.edition_root, stage=None)
                    with closing(sqlite3.connect(dest, timeout=30)) as db:
                        course = Course(db, args.edition_id, transformer, coder)
                        attend(course, adapter, world)
                    del course, transformer, coder
            view = inspect()
        if args.once or view["state"] == "closed":
            output(view)
            return
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
