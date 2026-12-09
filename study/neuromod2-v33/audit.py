"""Check explicit weights, parent-state ancestry and circuit memories using standard Python."""

import argparse
import hashlib
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path


def verify_file(p, expected):
    h = hashlib.sha256()
    with p.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise ValueError("File checksum differs: " + str(p))


def audit(root):
    for n, h in json.loads((root / "manifest.json").read_bytes()).items():
        verify_file(root / n, h)
    prior = json.loads((root / "inherited.json").read_bytes())

    def database(p):
        return closing(sqlite3.connect(p.resolve().as_uri() + "?mode=ro", uri=True))

    with database(root / "model.sqlite") as db:
        assert db.execute("pragma integrity_check").fetchone() == ("ok",)
        data = {
            (s, r): (d, h)
            for s, r, d, h in db.execute("select seed,role,data,sha256 from states")
        }
        blobs = {
            h: len(b)
            for h, b in db.execute("select sha,data from coder_tensors")
            if hashlib.sha256(b).hexdigest() == h
        }
        assert (
            len(blobs) == db.execute("select count(*) from coder_tensors").fetchone()[0]
        )
        assert all(hashlib.sha256(d).hexdigest() == h for d, h in data.values())
        assert len(prior["states"]) == 1010 and len(prior["tensors"]) == 268
        assert all(data[s, r][1] == h for s, r, h in prior["states"])
        assert all(blobs[h] == n for h, n in prior["tensors"])
        assert len(data) == 1030
        for s in (7, 19, 36, 42, 99):
            for role, key in (
                ("portable.coder", "tensors"),
                ("bench.probes", "tensors"),
            ):
                for shape, h in json.loads(data[s, role][0])[key].values():
                    assert blobs[h] == 4 * math.prod(shape)
            assert (s, "bench.probes.course") in data and (
                s,
                "portable.course",
            ) in data
            paths = sorted((root / "tiers" / str(s)).glob("*.db"))
            assert len(paths) == 4
            for p in paths:
                with database(p) as db2:
                    assert db2.execute("pragma integrity_check").fetchone() == ("ok",)
                    for c, h in db2.execute(
                        "select content,sha256 from knowledge_nodes"
                    ):
                        assert hashlib.sha256(c.encode()).hexdigest() == h
                    if p.name == "order1_substrate.db":
                        assert db2.execute(
                            "select count(*) from knowledge_nodes where node_key glob 'v33_*'"
                        ).fetchone() == (6,)
    index = json.loads((root / "exports/index.json").read_bytes())
    assert index["release"] == "33.0.0" and set(index["residents"]) == {
        "7",
        "19",
        "36",
        "42",
        "99",
    }
    for seed, h in index["residents"].items():
        verify_file(root / "exports" / f"coder-{seed}.onnx", h)
    weights = root / "weights/Qwen2.5-Coder-0.5B-Instruct"
    if weights.exists():
        for n, entry in json.loads((root / "qwen-files.json").read_text())[
            "files"
        ].items():
            verify_file(weights / n, entry["sha256"])
    return {
        "states": len(data),
        "inherited": len(prior["states"]),
        "tensor_blobs": len(blobs),
        "tier_files": 20,
        "onnx_graphs": len(index["residents"]),
        "qwen_files_verified": weights.exists(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "directory", type=Path, nargs="?", default=Path(__file__).resolve().parent
    )
    print(json.dumps(audit(p.parse_args().directory)))
