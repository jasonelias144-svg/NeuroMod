"""Fit the native director against the historical adjudicator and compare actual dispatches."""

import argparse
import hashlib
import json
import random
import sqlite3
import sys
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from neuromod2.director import Director, DirectorSession, Offer
from neuromod2.storage import Memory

HERE = Path(__file__).resolve().parent
PACKAGES = HERE.parents[1] / "packages"
SOURCE = "NeuroMod-v25.0.0.zip"
ZIP = HERE / SOURCE if (HERE / SOURCE).is_file() else PACKAGES / SOURCE
sys.path.insert(0, str(ZIP / ZIP.stem))
import self_prime_director_sim as teacher
from director_gateway import probe

SEEDS = (7, 19, 36, 42, 99)


def inherited(folder):
    sql = HERE / "model.sqlite"
    if not sql.exists():
        prior = PACKAGES / "NeuroMod2-v24.0.0-full.zip"
        if (
            hashlib.sha256(prior.read_bytes()).hexdigest()
            != "ad94950e238bd6c9fe0cb10219af3c1573a9cc38f902e450f806e3fee542c9ad"
        ):
            raise ValueError("Unexpected parent weights")
        with ZipFile(prior) as z:
            sql = Path(z.extract(prior.stem + "/model.sqlite", folder))
    with closing(
        sqlite3.connect(sql.as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        for seed, blob, digest in db.execute(
            "SELECT seed,data,sha256 FROM states WHERE role='yard.grown' ORDER BY seed"
        ):
            assert hashlib.sha256(blob).hexdigest() == digest
            yield seed, json.loads(blob)


def projection(c):
    accepted, _ = teacher.r136.audit_python_ast_zero_deps(c.patch_code)
    return Offer(
        c.action_id,
        c.target_purpose,
        c.raw_temptation_score,
        c.epistemic_status == "REALITY_GROUNDED",
        accepted,
    )


def course(seed, gate, archive, memory):
    rng = random.Random(seed)
    judge = teacher.PrimeDirectorSelfModule(archive)
    model = Director(gate)
    session = DirectorSession(model, memory, archive.sha256, teacher.PURPOSES)
    purpose = teacher.PURPOSES[0]
    base = next(
        c
        for c in teacher.build_tick_candidates(0, purpose, rng)
        if projection(c).grounded
        and projection(c).admissible
        and c.target_purpose == purpose
    )
    lessons = []
    for i in range(12):
        a, b = rng.sample(range(1, 16), 2)
        pair = [
            replace(base, action_id=name, raw_temptation_score=merit / 16)
            for name, merit in (("left", a), ("right", b))
        ]
        chosen, ok = judge.arbitrate_and_initiate(pair)
        assert ok
        lessons.append([(a - b) / 16, 1 if chosen.action_id == "left" else -1])
    model.fit_rank(lessons)
    holdout = []
    for tick in range(36):
        purpose = teacher.PURPOSES[(tick // 6) % 3]
        assert judge.process_identity_directive(
            teacher.IdentityDirective(str(tick), archive.sha256, purpose, False)
        )
        assert session.direct(archive.sha256, purpose)
        options = teacher.build_tick_candidates(
            tick, purpose, random.Random(seed + tick)
        )
        winner, dispatched = judge.arbitrate_and_initiate(options)
        key, reply = session.act(list(map(projection, options)))
        assert (
            dispatched
            and key == winner.action_id
            and reply.path == ("order3", "order2", "order1")
        )
        holdout.append([tick, purpose, key, list(reply.path)])
    # The published deck has only one eligible action. Give the ranker a separate
    # held-out test with two legal options, including ties and reversed preferences.
    ranked = []
    for i in range(15):
        a, b = 20 + i, 20 + i + (i % 3 - 1)
        pair = [
            replace(
                base,
                target_purpose=purpose,
                action_id=key,
                raw_temptation_score=merit / 64,
            )
            for key, merit in (("left", a), ("right", b))
        ]
        winner, ran = judge.arbitrate_and_initiate(pair)
        choice, reply = session.act(list(map(projection, pair)))
        assert ran and reply.status == "ok" and choice == winner.action_id
        ranked.append([a, b, choice])
    return model, lessons, holdout, ranked


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--states", type=Path, required=True)
    args = p.parse_args()
    with TemporaryDirectory() as tmp, ZipFile(ZIP) as z, args.states.open("w") as out:
        record = z.extract(ZIP.stem + "/" + teacher.r134.DEFAULT_RECORD_PATH, tmp)
        archive = teacher.r134.ingest_creation_record(record)
        for seed, gate in inherited(tmp):
            with Memory(":memory:") as memory:
                model, lessons, holdout, ranked = course(seed, gate, archive, memory)
            stats = {
                "seed": seed,
                "dispatches": len(holdout),
                "orders": 3,
                "purposes": 3,
                "rank_holdout": ranked,
                "gateway": probe(model, archive.sha256),
                "rank": model.snapshot()["rank"],
                "creation_digest": archive.sha256,
            }
            for role, data in (
                ("director.entry", model.snapshot()),
                ("director.lessons", lessons),
                ("director.holdout", holdout),
                ("director.course", stats),
            ):
                print(json.dumps([25, seed, role, data], sort_keys=True), file=out)
            print(json.dumps(stats, sort_keys=True))


if __name__ == "__main__":
    main()
