"""Exercise the native CLI's intent, completion, audit and memory paths on round-one weights."""

import argparse
import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from neuromod2.studio_coder import load_studio

from neuromod2 import coding_studio as studio


def run(directory):
    model = load_studio(directory / "model.sqlite", after=False)
    with tempfile.TemporaryDirectory() as d:
        notes = Path(d) / "notes.db"
        with (
            closing(sqlite3.connect(notes)) as db,
            closing(
                sqlite3.connect(
                    (directory / "model.sqlite").resolve().as_uri() + "?mode=ro",
                    uri=True,
                )
            ) as checkpoint,
        ):
            studio.initialize(db)

            def ask(prompt):
                return studio.command(prompt, db, model, 7, checkpoint)

            result = {
                "status": ask("status"),
                "completion": ask('complete "def pulse(n):"'),
                "source_audit": ask("audit " + str(Path(studio.__file__))),
                "initial_recall": ask("recall garden"),
            }
            try:
                ask("Write a Python function that returns the maximum of a list")
            except ValueError:
                result["unsupported_request"] = "unhandled"
            else:
                raise AssertionError(
                    "A maximum function cannot be supplied by the desk commands"
                )
            assert result["status"]["widths_v30_to_v32"] == [960, 1024, 1088]
            assert (
                len(result["completion"]["candidates"]) == 5
                and result["source_audit"]["parsed"]
            )
            result["review"] = ask("review 4 gallery 1001 1001 publish")
        with closing(sqlite3.connect(notes)) as db:
            result["recall_after_reopening"] = studio.recall(db, 7, "gallery")
            assert result["recall_after_reopening"] == {"bits": "1001", "revision": 4}
            assert studio.recall(db, 19, "gallery") is None
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("edition", type=Path)
    p.add_argument("report", type=Path)
    a = p.parse_args()
    a.report.write_text(json.dumps(run(a.edition), indent=2, sort_keys=True) + "\n")
