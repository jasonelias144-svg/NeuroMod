"""Local studio commands for a saved resident; keep personal notes outside its checkpoint."""

import argparse
import ast
import itertools
import json
import shlex
import sqlite3
from contextlib import closing
from pathlib import Path

import torch

from .bridge_coder import DESKS
from .growing_coder import state
from .portable_coder import load_portable
from .studio_coder import load_studio


def initialize(db):
    db.execute(
        "CREATE TABLE IF NOT EXISTS studio_notes(seed INTEGER, desk TEXT, revision INTEGER NOT NULL, bits TEXT NOT NULL, PRIMARY KEY(seed,desk))"
    )


def recall(db, seed, desk):
    if desk not in DESKS:
        raise ValueError("Unknown desk")
    row = db.execute(
        "SELECT revision,bits FROM studio_notes WHERE seed=? AND desk=?", (seed, desk)
    ).fetchone()
    return {"revision": row[0], "bits": row[1]} if row else None


def review(db, model, seed, desk, received, requested, publish, revision):
    if (
        desk not in DESKS
        or len(received) != 4
        or len(requested) != 4
        or set(received + requested) - set("01")
    ):
        raise ValueError("Expected a known desk and two four-bit readings")
    if type(revision) is not int or revision < 0 or revision > 2**63 - 1:
        raise ValueError("Expected a nonnegative SQLite revision")
    if type(publish) is not bool:
        raise ValueError("Expected a publication choice")
    actual = "".join(map(str, model.decode(desk, list(map(int, received)))))
    matches = actual == requested
    with db:
        # Serialize the read/decision/write sequence across concurrent studio sessions.
        db.execute("BEGIN IMMEDIATE")
        old = recall(db, seed, desk)
        keep = model.remember(
            matches, publish, old is None or revision > old["revision"]
        )
        if keep:
            db.execute(
                "INSERT INTO studio_notes(seed,desk,revision,bits) VALUES(?,?,?,?) ON CONFLICT(seed,desk) DO UPDATE SET revision=excluded.revision,bits=excluded.bits",
                (seed, desk, revision, actual),
            )
    return {"decoded": actual, "matches": matches, "filed": keep}


def lineage(checkpoint, seed):
    # Read the checkpoints in release order so a genuine contraction stays visible.
    roles = ("repo.coder", "bridge.coder", "studio.coder")
    return [state(checkpoint, seed, role)["width"] for role in roles]


def command(prompt, db, model, seed, checkpoint):
    parts = shlex.split(prompt)
    words = [x.lower() for x in parts]
    if words == ["status"]:
        widths = lineage(checkpoint, seed)
        return {
            "seed": seed,
            "widths_v30_to_v32": widths,
            "current_coder_width": model.coder.input.out_features,
            "nondecreasing": all(a <= b for a, b in itertools.pairwise(widths)),
            "notes": db.execute(
                "SELECT count(*) FROM studio_notes WHERE seed=?", (seed,)
            ).fetchone()[0],
        }
    if len(words) == 2 and words[0] == "recall":
        return {"desk": words[1], "last_filed": recall(db, seed, words[1])}
    if len(words) == 6 and words[0] == "review" and words[-1] in ("publish", "draft"):
        return review(
            db,
            model,
            seed,
            words[2],
            words[3],
            words[4],
            words[-1] == "publish",
            int(words[1]),
        )
    if words[:1] == ["complete"] and len(parts) > 1:
        vocab = sorted(model.tokens, key=model.tokens.get)
        with torch.no_grad():
            values, ids = (
                model.coder(model.encode(" ".join(parts[1:]))).softmax(-1)[0].topk(5)
            )
        return {"candidates": [[vocab[i], float(v)] for i, v in zip(ids, values)]}
    if len(parts) == 2 and words[0] == "audit":
        src = Path(parts[1]).read_text(encoding="utf-8")
        try:
            tree = ast.parse(src)
        except SyntaxError as e:
            return {"parsed": False, "line": e.lineno}
        return {
            "parsed": True,
            "functions": [
                node.name
                for node in tree.body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            ],
        }
    raise ValueError(
        "Use status, recall DESK, review REVISION DESK RECEIVED REQUESTED publish|draft, complete TEXT, or audit FILE"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=Path("."))
    p.add_argument("--memory", type=Path, default=Path("studio-notes.sqlite"))
    p.add_argument("--seed", type=int, choices=(7, 19, 36, 42, 99), default=7)
    p.add_argument(
        "--resume-commons",
        action="store_true",
        help="Import the resident’s last filed Commons notes into empty desks",
    )
    p.add_argument("prompt", nargs="?")
    a = p.parse_args()
    dbpath = a.directory / "model.sqlite"
    if a.memory.resolve() == dbpath.resolve():
        p.error("Choose a separate file for studio notes")
    with (
        closing(sqlite3.connect(a.memory)) as db,
        closing(
            sqlite3.connect(dbpath.resolve().as_uri() + "?mode=ro", uri=True)
        ) as base,
    ):
        has_export = base.execute(
            "SELECT 1 FROM states WHERE seed=? AND role='portable.coder'", (a.seed,)
        ).fetchone()
        model = (
            load_portable(dbpath, a.seed) if has_export else load_studio(dbpath, a.seed)
        )
        initialize(db)
        if a.resume_commons:
            notes = state(base, a.seed, "bench.memory.course")["last_filed"]
            with db:
                db.executemany(
                    "INSERT INTO studio_notes(seed,desk,revision,bits) VALUES(?,?,?,?) ON CONFLICT(seed,desk) DO NOTHING",
                    [
                        (a.seed, desk, n["revision"], n["bits"])
                        for desk, n in notes.items()
                    ],
                )

        def dispatch(line):
            print(json.dumps(command(line, db, model, a.seed, base)))

        if a.prompt is not None:
            try:
                dispatch(a.prompt)
            except (ValueError, OSError) as err:
                p.error(str(err))
        else:
            while True:
                try:
                    line = input("studio> ")
                except EOFError:
                    return
                if line.strip().lower() in ("quit", "exit"):
                    return
                try:
                    dispatch(line)
                except (ValueError, OSError) as err:
                    print(json.dumps({"error": str(err)}))


if __name__ == "__main__":
    main()
