"""Load a trained seed locally and predict a token or interpret a workshop nickname."""

import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import torch
from neuromod2.growing_coder import GATES
from neuromod2.study_coder import CONVENTIONS, load_study_coder


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["next", "gate", "convention"])
    p.add_argument("prompt")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--directory", type=Path, default=Path(__file__).resolve().parent)
    args = p.parse_args()
    torch.set_num_threads(1)
    model = load_study_coder(args.directory / "model.sqlite", args.seed)
    with torch.no_grad():
        if args.action == "next":
            vocabulary = sorted(model.tokens, key=model.tokens.get)
            prob = model.coder(model.encode(args.prompt)).softmax(-1)
            values, ids = prob[0].topk(5)
            print(json.dumps([[vocabulary[i], float(v)] for i, v in zip(ids, values)]))
        elif args.action == "convention":
            if args.prompt not in CONVENTIONS:
                p.error("Choose dawn or dusk")
            print(
                json.dumps(
                    {
                        "convention": args.prompt,
                        "complement_output": model.complement(args.prompt),
                    }
                )
            )
        else:
            path = args.directory / "tiers" / str(args.seed) / "apex_command.db"
            with closing(
                sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
            ) as db:
                row = db.execute(
                    "SELECT content,sha256 FROM knowledge_nodes WHERE node_key=?",
                    ("house_alias_" + args.prompt,),
                ).fetchone()
            if not row:
                p.error("This house has no recorded demonstration for that nickname.")
            if hashlib.sha256(row[0].encode()).hexdigest() != row[1]:
                raise ValueError("Damaged house memory")
            print(
                json.dumps(
                    {
                        "nickname": args.prompt,
                        "cue": row[0],
                        "gate": GATES[int(model.scores(row[0]).argmax())],
                    }
                )
            )


if __name__ == "__main__":
    main()
