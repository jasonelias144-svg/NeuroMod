"""Restore the five v27 residents, continue their coders, and retain the study evidence."""

import argparse
import hashlib
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from neuromod2.growing_coder import LEX, load_coder, record, sqlite_tensors
from neuromod2.study_coder import StudyCoder
from torch.nn import functional as F

SEEDS = (7, 19, 36, 42, 99)
PRIOR_SHA = "8b729b568e89b42952dcd8f096e41535a4aabff46336e08bbb5b475125d0a4b0"


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def rows(texts, tokens):
    data = set()
    for text in texts:
        ids = [tokens.get(t, 1) for t in LEX.findall(text)]
        data.update(tuple(ids[i : i + 7]) for i in range(len(ids) - 6))
    return sorted(data)


@torch.no_grad()
def metrics(model, data):
    scores = torch.cat([model(b[:, :6]) for b in data.split(128)])
    return {
        "loss": round(F.cross_entropy(scores, data[:, 6]).item(), 6),
        "correct": int((scores.argmax(1) == data[:, 6]).sum()),
        "windows": len(data),
    }


def measure(model, data, unseen, historical):
    return {
        k: metrics(model.coder, d)
        for k, d in (
            ("study", data),
            ("third_program", unseen),
            ("v27", historical),
        )
    }


def run(original, prior, directory):
    from neuromod_self_proposal_sim import PROPOSED_RUNGS_SPEC
    from sqlite_memory_network import KnowledgeRecord, SQLiteMemoryNetwork
    from static_grammar_logic_checker import StaticGrammarLogicChecker
    from textbook_self_study_sim import OPEN_PYTHON_TEXTBOOK

    if hashlib.sha256(prior.read_bytes()).hexdigest() != PRIOR_SHA:
        raise ValueError("Unrecognized native v27 checkpoint")
    directory.mkdir(parents=True, exist_ok=False)
    with ZipFile(prior) as z:
        for member in z.namelist():
            rel = member.split("/", 1)[-1]
            if rel in ("model.sqlite", "holdout.npy") or rel.startswith("tiers/"):
                p = directory / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(z.read(member))
    dbpath = directory / "model.sqlite"
    historical = torch.from_numpy(
        np.load(directory / "holdout.npy", allow_pickle=False)
    )
    with closing(sqlite3.connect(dbpath)) as db:
        inherited = {
            "states": list(
                db.execute("SELECT seed,role,sha256 FROM states ORDER BY seed,role")
            ),
            "tensors": list(
                db.execute("SELECT sha,length(data) FROM coder_tensors ORDER BY sha")
            ),
        }
    dump(directory / "inherited.json", inherited)
    checker = StaticGrammarLogicChecker()
    chapters = OPEN_PYTHON_TEXTBOOK
    drafted = [
        (checker.check(c["buggy_draft"]).passed, checker.check(c["answer_key"]).passed)
        for c in chapters
    ]
    assert drafted == [(False, True)] * 8
    study = [c["answer_key"] for c in chapters] + [
        r[3] for r in PROPOSED_RUNGS_SPEC[:2]
    ]
    reports = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        previous = load_coder(dbpath, seed, workshop=True)
        tokens = previous.tokens
        old_test = {tuple(r[:6]) for r in historical.tolist()}
        train = [r for r in rows(study, tokens) if r[:6] not in old_test]
        used = {r[:6] for r in train}
        excluded = used | old_test
        test = [
            r
            for r in rows([PROPOSED_RUNGS_SPEC[2][3]], tokens)
            if r[:6] not in excluded
        ]
        data, unseen = torch.tensor(train), torch.tensor(test)
        old_logits = previous.coder(historical[:32, :6]).detach()
        model = StudyCoder.continue_from(previous)
        drift = float(
            (model.coder(historical[:32, :6]).detach() - old_logits).abs().max()
        )
        assert drift < 1e-4

        before = measure(model, data, unseen, historical)
        optimizer = torch.optim.AdamW(model.coder.parameters(), lr=0.00028)
        for _ in range(3):
            for indices in torch.randperm(len(data)).split(128):
                b = data[indices]
                optimizer.zero_grad()
                F.cross_entropy(model.coder(b[:, :6]), b[:, 6]).backward()
                optimizer.step()
        result = {
            "seed": seed,
            "widen_max_abs": drift,
            "before": before,
            "after": measure(model, data, unseen, historical),
            "steps": 3 * ((len(data) + 127) // 128),
        }
        reports.append(result)
        bank = SQLiteMemoryNetwork(str(directory / "tiers" / str(seed)))
        for ch in chapters:
            bank.store(
                "order1",
                KnowledgeRecord(
                    "v28_chapter_" + str(ch["chapter"]),
                    "textbook",
                    ch["answer_key"],
                    1.0,
                    11,
                    "order1",
                ),
            )
        with closing(sqlite3.connect(dbpath)) as db, db:
            record(
                db,
                seed,
                "textbook.coder",
                {"width": 832, "tensors": sqlite_tensors(db, model)},
            )
            record(db, seed, "textbook.course", result)
    dump(
        directory / "training.json",
        {
            "chapter_checks": drafted,
            "seeds": reports,
            "held_program": PROPOSED_RUNGS_SPEC[2][1],
            "third_program_note": "Held out in the v28 update. Historical v27 data may contain related syntax.",
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "prior", "directory"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    sys.path.insert(0, str(a.original.resolve()))
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(a.original, a.prior, a.directory)
