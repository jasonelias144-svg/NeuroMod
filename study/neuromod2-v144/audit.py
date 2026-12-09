"""Verify offline release files, inherited checkpoint, course weights and evidence references."""

import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from zipfile import ZipFile

PARENTS = {
    "ccd4505496c6aab85ccd4188229250e36ccda9a8764cfd25bb2ab44b3dacd10e": "native",
    "49e4602c8d3615f5d9644a8c20163bd5bc97690124fa144f1c9be71d3bb38867": "with-Qwen",
}
BASE = "NeuroMod2-v33.0.0-full/"
SEEDS = (7, 19, 36, 42, 99)


def sha(stream):
    return hashlib.file_digest(stream, "sha256").hexdigest()


def audit(root):
    ledger = json.loads((root / "manifest.json").read_bytes())
    for name, h in ledger.items():
        with (root / name).open("rb") as f:
            if sha(f) != h:
                raise ValueError("Bad release member: " + name)
    variant = PARENTS[ledger["parent.zip"]]
    with ZipFile(root / "parent.zip") as z:
        with z.open(BASE + "model.sqlite") as f:
            assert (
                sha(f)
                == "dc8ad7278bb5bfe08eb1514ea83b6418a7bc6312dad6cee420004ef07e67a853"
            )
        assert all(BASE + f"exports/coder-{s}.onnx" in z.namelist() for s in SEEDS)
        if variant == "with-Qwen":
            meta = json.loads(z.read(BASE + "qwen-files.json"))
            for name, details in meta["files"].items():
                with z.open(BASE + "weights/Qwen2.5-Coder-0.5B-Instruct/" + name) as f:
                    assert sha(f) == details["sha256"]
    with closing(
        sqlite3.connect(
            (root / "resident.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as db:
        assert db.execute("pragma integrity_check").fetchone() == ("ok",)
        roles = set()
        for seed, role, data, digest in db.execute("select * from states"):
            assert hashlib.sha256(data).hexdigest() == digest
            layer = json.loads(data)
            n = 0
            for shape, h in layer["tensors"].values():
                raw = db.execute(
                    "select data from coder_tensors where sha=?", (h,)
                ).fetchone()[0]
                assert hashlib.sha256(raw).hexdigest() == h
                import math

                n += math.prod(shape)
                assert len(raw) == 4 * math.prod(shape)
            assert n == 833
            roles.add((seed, role))
        assert roles == {
            (s, "origin." + phase) for s in SEEDS for phase in ("course", "commons")
        }
        count = 0
        for ref, seed, task, payload in db.execute("select * from board"):
            assert hashlib.sha256(payload.encode()).hexdigest() == ref
            event = json.loads(payload)
            assert event["task"] == task and task.startswith(str(seed) + "/after/")
            count += 1
        assert count == 330
    return {
        "parent": variant,
        "residents": len(SEEDS),
        "router_snapshots": len(roles),
        "verified_board_entries": count,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "directory", nargs="?", type=Path, default=Path(__file__).resolve().parent
    )
    print(json.dumps(audit(p.parse_args().directory)))
